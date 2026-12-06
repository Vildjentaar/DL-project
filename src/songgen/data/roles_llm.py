"""LLM-based role picking for rhythm and lead tracks (S5).

Deterministic pre-filtering handles drums and obvious bass tracks.
The LLM evaluates remaining non-drum, non-bass candidates to assign:
  - rhythm: harmonic backing, chordal accompaniment (guitars, keyboards, organ, pads)
  - lead: primary melodic voice (solo synth/guitar, vocal melody line)

All decisions are cached, reproducible (temperature 0), and validated through
Pydantic schemas with confidence thresholds.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pydantic import ValidationError

from .roles_rules import pick_bass, pick_drums
from .roles_schema import (
    CandidateTrack,
    RolePickResponse,
    SingleRolePick,
    SongRolePicks,
    gm_family,
    gm_program_name,
)

PROMPT_VERSION = "v1"
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/generate"


SYSTEM_PROMPT = """You are an expert music producer and arranger analyzing MIDI tracks for a song arrangement.
Your task is to assign tracks to two functional roles:
1. RHYTHM: Harmonic accompaniment and chordal backing (e.g., rhythm guitar, piano/keyboards, organ, synth pad). Typically polyphonic (mean polyphony > 1.2) with steady harmonic presence.
2. LEAD: Primary melodic voice (e.g., vocal melody transcription, lead guitar solo, synth lead, solo instrument). Typically monophonic or low polyphony (mean polyphony ~1.0-1.5) with prominent melodic register.

GUIDELINES:
- Output valid JSON only, matching the exact required schema.
- Pick at most ONE track per role using its exact `track_idx`.
- If no track convincingly fits a role, or if candidate tracks are ambiguous, set `track_idx` to null and explain why in `reasoning`.
- Assign confidence from 0.0 to 1.0. If you are guessing or unsure, set confidence < 0.6.
- A single track cannot be both RHYTHM and LEAD.
- Drums and bass are already assigned; do NOT assign bass or drum parts to rhythm/lead unless they clearly function as harmonic rhythm or lead melody.
"""


def format_candidate_table(candidates: list[CandidateTrack]) -> str:
    """Format candidate tracks as a clean Markdown table for the LLM prompt."""
    if not candidates:
        return "No eligible candidate tracks available."
    lines = [
        "| Track | Name | Program | GM Instrument | Family | Polyphony | Notes/Bar | Pitch Range |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in candidates:
        p_min, p_max = c.pitch_range
        lines.append(
            f"| {c.track_idx} | {c.name or '(unnamed)'} | {c.program} | {c.program_name} | "
            f"{c.family} | {c.mean_polyphony:.1f} | {c.notes_per_bar:.1f} | {p_min}-{p_max} |"
        )
    return "\n".join(lines)


def build_role_pick_prompt(song_id: str, candidates: list[CandidateTrack]) -> str:
    """Construct user prompt for the candidate tracks of a song."""
    table = format_candidate_table(candidates)
    prompt = f"""Song: {song_id}

Candidate Tracks:
{table}

Instructions:
Evaluate the candidate tracks above and choose the single best track for 'rhythm' and 'lead'.
Output JSON with this exact structure:
{{
  "rhythm": {{
    "track_idx": <int or null>,
    "confidence": <float 0.0-1.0>,
    "reasoning": "<1 sentence explanation>"
  }},
  "lead": {{
    "track_idx": <int or null>,
    "confidence": <float 0.0-1.0>,
    "reasoning": "<1 sentence explanation>"
  }}
}}
"""
    return prompt


# ---------------------------------------------------------------------------
# LLM Clients
# ---------------------------------------------------------------------------

class LLMClient(ABC):
    """Abstract client for LLM text generation."""

    @abstractmethod
    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        """Generate response text for the given prompt."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass


class MockLLMClient(LLMClient):
    """Mock client for deterministic unit testing without network or GPU."""

    def __init__(self, responses: Optional[dict[str, str]] = None, default_response: str = "{}"):
        self.responses = responses or {}
        self.default_response = default_response
        self.call_history: list[str] = []

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        self.call_history.append(prompt)
        for key, resp in self.responses.items():
            if key in prompt:
                return resp
        return self.default_response

    @property
    def model_name(self) -> str:
        return "mock-model-v1"


class OllamaClient(LLMClient):
    """Client for local Ollama HTTP API (http://127.0.0.1:11434)."""

    def __init__(
        self,
        model: str = "llama3.1:latest",
        endpoint: str = OLLAMA_ENDPOINT,
        num_gpu: Optional[int] = None,
        timeout: float = 60.0,
    ):
        self._model = model
        self.endpoint = endpoint
        self.num_gpu = num_gpu
        self.timeout = timeout

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
            },
        }
        if self.num_gpu is not None:
            payload["options"]["num_gpu"] = self.num_gpu

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("response", "")
        except urllib.error.URLError as err:
            raise RuntimeError(f"Ollama connection error at {self.endpoint}: {err}") from err


# ---------------------------------------------------------------------------
# Response Parsing and Sanitization
# ---------------------------------------------------------------------------

def extract_json_block(text: str) -> str:
    """Extract JSON object from string, handling markdown fences or leading/trailing text."""
    text = text.strip()
    # Check for markdown code fences ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    # Find the outermost { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def parse_llm_response(
    raw_response: str,
    valid_track_indices: set[int],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[RolePickResponse, list[str]]:
    """Parse raw LLM response into validated RolePickResponse.

    Returns (parsed_response, warnings_list).
    Handles malformed JSON, missing keys, invalid indices, and confidence gating.
    """
    warnings: list[str] = []
    cleaned = extract_json_block(raw_response)
    try:
        data = json.loads(cleaned)
    except Exception as exc:
        warnings.append(f"JSON syntax error: {exc}")
        return RolePickResponse(), warnings

    if not isinstance(data, dict):
        warnings.append("Parsed JSON is not an object/dict")
        return RolePickResponse(), warnings

    # Validate with Pydantic
    try:
        resp = RolePickResponse.model_validate(data)
    except ValidationError as err:
        warnings.append(f"Schema validation error: {err}")
        resp = RolePickResponse()

    # Enforce constraints and validity of track indices
    for role_name in ("rhythm", "lead"):
        pick: SingleRolePick = getattr(resp, role_name)
        if pick.track_idx is not None:
            # Check if index exists in candidate tracks
            if pick.track_idx not in valid_track_indices:
                warnings.append(
                    f"{role_name} pick track_idx={pick.track_idx} not in candidate set {valid_track_indices}; abstaining."
                )
                pick.track_idx = None
            # Check confidence threshold
            elif pick.confidence < confidence_threshold:
                warnings.append(
                    f"{role_name} pick confidence={pick.confidence:.2f} < threshold {confidence_threshold}; abstaining."
                )
                pick.track_idx = None

    # Check for mutual exclusivity: a single track cannot be both rhythm and lead
    if resp.rhythm.track_idx is not None and resp.rhythm.track_idx == resp.lead.track_idx:
        warnings.append(
            f"Conflict: track {resp.rhythm.track_idx} picked for both rhythm and lead. Keeping higher confidence pick."
        )
        if resp.rhythm.confidence >= resp.lead.confidence:
            resp.lead.track_idx = None
        else:
            resp.rhythm.track_idx = None

    return resp, warnings


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def cache_key(song_id: str, prompt_version: str, model_version: str) -> str:
    """Stable hash key for caching role pick decisions."""
    content = f"{song_id}|{prompt_version}|{model_version}".encode("utf-8")
    return hashlib.sha256(content).hexdigest()


class RolePickCache:
    """File-backed cache for LLM role picks."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, key: str) -> Path:
        prefix = key[:2]
        sub = self.cache_dir / prefix
        sub.mkdir(exist_ok=True)
        return sub / f"{key}.json"

    def get(self, song_id: str, prompt_version: str, model_version: str) -> Optional[dict]:
        k = cache_key(song_id, prompt_version, model_version)
        p = self._file_path(k)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def put(self, song_id: str, prompt_version: str, model_version: str, data: dict) -> None:
        k = cache_key(song_id, prompt_version, model_version)
        p = self._file_path(k)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Complete Role Pick Pipeline for a Song
# ---------------------------------------------------------------------------

def extract_candidates(tracks_df: pd.DataFrame) -> tuple[list[int], list[int], list[CandidateTrack]]:
    """Separate deterministic drums & bass picks, and identify candidates for rhythm & lead.

    Returns:
      (drum_track_idxs, bass_track_idxs, rhythm_lead_candidates)
    """
    drum_idxs = pick_drums(tracks_df)
    bass_idxs = pick_bass(tracks_df)
    excluded = set(drum_idxs) | set(bass_idxs)

    candidates = []
    for r in tracks_df.itertuples():
        if r.track_idx in excluded:
            continue
        if r.is_drum or r.n_notes < 16:
            continue
        candidates.append(
            CandidateTrack(
                track_idx=int(r.track_idx),
                name=str(r.name) if pd.notna(r.name) else "",
                program=int(r.program),
                program_name=gm_program_name(int(r.program), bool(r.is_drum)),
                family=gm_family(int(r.program), bool(r.is_drum)),
                is_drum=bool(r.is_drum),
                n_notes=int(r.n_notes),
                pitch_range=(int(r.pitch_min), int(r.pitch_max)),
                mean_polyphony=float(r.mean_polyphony),
                notes_per_bar=float(r.notes_per_bar),
            )
        )
    return drum_idxs, bass_idxs, candidates


def pick_roles_for_song(
    song_id: str,
    tracks_df: pd.DataFrame,
    client: LLMClient,
    cache: Optional[RolePickCache] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    force_refresh: bool = False,
) -> SongRolePicks:
    """Run full role picking for a single song:

    1. Deterministically pick drums & bass.
    2. Extract remaining candidate tracks for rhythm & lead.
    3. Query LLM (or read cache) for rhythm & lead picks.
    4. Compile unified SongRolePicks with metadata.
    """
    drum_idxs, bass_idxs, candidates = extract_candidates(tracks_df)

    track_map = {int(r.track_idx): r for r in tracks_df.itertuples()}
    valid_indices = {c.track_idx for c in candidates}

    # Initialize results
    picks: dict[str, Optional[int]] = {
        "drums": drum_idxs[0] if drum_idxs else None,
        "bass": bass_idxs[0] if bass_idxs else None,
        "rhythm": None,
        "lead": None,
    }
    confidences: dict[str, float] = {
        "drums": 1.0 if drum_idxs else 0.0,
        "bass": 1.0 if bass_idxs else 0.0,
        "rhythm": 0.0,
        "lead": 0.0,
    }
    sources: dict[str, str] = {
        "drums": "rule" if drum_idxs else "abstain",
        "bass": "rule" if bass_idxs else "abstain",
        "rhythm": "abstain",
        "lead": "abstain",
    }
    reasonings: dict[str, str] = {
        "drums": "Deterministic drum channel / flag pick" if drum_idxs else "No drum tracks found",
        "bass": "Deterministic bass program / low-register pick" if bass_idxs else "No clear bass track found",
        "rhythm": "",
        "lead": "",
    }

    # If there are candidate tracks, query LLM for rhythm and lead
    if candidates:
        cached = None
        if cache and not force_refresh:
            cached = cache.get(song_id, PROMPT_VERSION, client.model_name)

        if cached is not None:
            raw_response = cached.get("raw_response", "{}")
        else:
            prompt = build_role_pick_prompt(song_id, candidates)
            try:
                raw_response = client.generate(prompt, SYSTEM_PROMPT)
            except Exception as exc:
                raw_response = json.dumps({"error": str(exc)})
            if cache:
                cache.put(
                    song_id,
                    PROMPT_VERSION,
                    client.model_name,
                    {"song_id": song_id, "raw_response": raw_response},
                )

        parsed, _ = parse_llm_response(raw_response, valid_indices, confidence_threshold)

        if parsed.rhythm.track_idx is not None:
            picks["rhythm"] = parsed.rhythm.track_idx
            confidences["rhythm"] = parsed.rhythm.confidence
            sources["rhythm"] = "llm"
            reasonings["rhythm"] = parsed.rhythm.reasoning

        if parsed.lead.track_idx is not None:
            picks["lead"] = parsed.lead.track_idx
            confidences["lead"] = parsed.lead.confidence
            sources["lead"] = "llm"
            reasonings["lead"] = parsed.lead.reasoning

    # Determine instrument families for all assigned roles
    families: dict[str, str] = {}
    for role, idx in picks.items():
        if idx is not None and idx in track_map:
            t = track_map[idx]
            families[role] = gm_family(int(t.program), bool(t.is_drum))
        else:
            families[role] = "none"

    return SongRolePicks(
        song_id=song_id,
        prompt_version=PROMPT_VERSION,
        model_version=client.model_name,
        picks=picks,
        confidences=confidences,
        families=families,
        sources=sources,
        reasonings=reasonings,
    )
