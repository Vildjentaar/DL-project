"""Unit tests for S5 LLM role picking logic and interface validation."""

import json
from pathlib import Path
import pandas as pd
import pytest

from songgen.data.roles_schema import (
    CandidateTrack,
    RolePickResponse,
    SingleRolePick,
    gm_family,
    gm_program_name,
)
from songgen.data.roles_llm import (
    MockLLMClient,
    RolePickCache,
    build_role_pick_prompt,
    extract_candidates,
    extract_json_block,
    format_candidate_table,
    parse_llm_response,
    pick_roles_for_song,
)


def test_gm_families_and_program_names():
    assert gm_family(0) == "piano"
    assert gm_family(25) == "guitar"
    assert gm_family(34) == "bass"
    assert gm_family(81) == "synth_lead"
    assert gm_family(89) == "synth_pad"
    assert gm_family(0, is_drum=True) == "drums"

    assert "Piano" in gm_program_name(0)
    assert "Guitar" in gm_program_name(27)
    assert "Drum" in gm_program_name(0, is_drum=True)


def test_extract_json_block():
    plain = '{"rhythm": {"track_idx": 1}}'
    assert extract_json_block(plain) == plain

    fenced = '```json\n{"rhythm": {"track_idx": 1}}\n```'
    assert extract_json_block(fenced) == plain

    with_surrounding = 'Here is the JSON:\n```json\n{"rhythm": {"track_idx": 1}}\n```\nHope this helps!'
    assert extract_json_block(with_surrounding) == plain

    raw_surrounding = 'Here is the output: {"rhythm": {"track_idx": 1}} thanks'
    assert extract_json_block(raw_surrounding) == plain


def test_parse_valid_response():
    raw = json.dumps({
        "rhythm": {"track_idx": 2, "confidence": 0.85, "reasoning": "Rhythm guitar chords"},
        "lead": {"track_idx": 3, "confidence": 0.90, "reasoning": "Monophonic synth solo"},
    })
    valid_indices = {1, 2, 3, 4}
    resp, warnings = parse_llm_response(raw, valid_indices, confidence_threshold=0.6)
    assert not warnings
    assert resp.rhythm.track_idx == 2
    assert resp.rhythm.confidence == 0.85
    assert resp.lead.track_idx == 3
    assert resp.lead.confidence == 0.90


def test_parse_malformed_json():
    raw = "This is not json at all {broken: True}"
    valid_indices = {1, 2}
    resp, warnings = parse_llm_response(raw, valid_indices)
    assert len(warnings) > 0
    assert resp.rhythm.track_idx is None
    assert resp.lead.track_idx is None


def test_parse_missing_fields_defaults_to_abstain():
    raw = json.dumps({
        "rhythm": {"track_idx": 2, "confidence": 0.85}
        # lead is missing completely
    })
    valid_indices = {1, 2}
    resp, warnings = parse_llm_response(raw, valid_indices)
    assert resp.rhythm.track_idx == 2
    assert resp.lead.track_idx is None
    assert resp.lead.confidence == 0.0


def test_invalid_track_index_is_rejected():
    raw = json.dumps({
        "rhythm": {"track_idx": 99, "confidence": 0.95, "reasoning": "Fake track"},
        "lead": {"track_idx": 2, "confidence": 0.85, "reasoning": "Real track"},
    })
    valid_indices = {1, 2, 3}  # 99 is not in candidate tracks
    resp, warnings = parse_llm_response(raw, valid_indices)
    assert resp.rhythm.track_idx is None  # rejected!
    assert resp.lead.track_idx == 2
    assert any("99 not in candidate set" in w for w in warnings)


def test_low_confidence_abstains():
    raw = json.dumps({
        "rhythm": {"track_idx": 1, "confidence": 0.45, "reasoning": "Unsure"},
        "lead": {"track_idx": 2, "confidence": 0.75, "reasoning": "Confident"},
    })
    valid_indices = {1, 2}
    resp, warnings = parse_llm_response(raw, valid_indices, confidence_threshold=0.6)
    assert resp.rhythm.track_idx is None  # 0.45 < 0.6 threshold -> abstains
    assert resp.lead.track_idx == 2
    assert any("confidence=0.45 < threshold" in w for w in warnings)


def test_track_conflict_resolves_to_higher_confidence():
    raw = json.dumps({
        "rhythm": {"track_idx": 1, "confidence": 0.70, "reasoning": "Chords"},
        "lead": {"track_idx": 1, "confidence": 0.85, "reasoning": "Actually lead"},
    })
    valid_indices = {1, 2}
    resp, warnings = parse_llm_response(raw, valid_indices)
    # Track 1 cannot be both rhythm and lead; lead has higher confidence
    assert resp.lead.track_idx == 1
    assert resp.rhythm.track_idx is None
    assert any("Conflict: track 1 picked for both" in w for w in warnings)


def test_candidate_table_formatting():
    c = CandidateTrack(
        track_idx=3,
        name="Electric Guitar",
        program=27,
        program_name="Electric Guitar (clean)",
        family="guitar",
        is_drum=False,
        n_notes=120,
        pitch_range=(48, 72),
        mean_polyphony=2.4,
        notes_per_bar=15.0,
    )
    table = format_candidate_table([c])
    assert "| 3 | Electric Guitar | 27 |" in table
    assert "guitar" in table
    assert "48-72" in table

    prompt = build_role_pick_prompt("Test/Song.mid", [c])
    assert "Song: Test/Song.mid" in prompt
    assert "| 3 | Electric Guitar" in prompt


def test_cache_put_and_get(tmp_path: Path):
    cache = RolePickCache(tmp_path / "cache")
    assert cache.get("SongA", "v1", "modelA") is None

    payload = {"song_id": "SongA", "raw_response": '{"test": 1}'}
    cache.put("SongA", "v1", "modelA", payload)

    cached = cache.get("SongA", "v1", "modelA")
    assert cached == payload
    # Different version or model is a cache miss
    assert cache.get("SongA", "v2", "modelA") is None
    assert cache.get("SongA", "v1", "modelB") is None


def test_pick_roles_for_song_full_pipeline(tmp_path: Path):
    tracks_df = pd.DataFrame([
        # Track 0: Drums
        {"track_idx": 0, "name": "Drums", "program": 0, "is_drum": True, "n_notes": 200,
         "pitch_min": 35, "pitch_max": 51, "mean_polyphony": 1.8, "notes_per_bar": 20.0},
        # Track 1: Bass
        {"track_idx": 1, "name": "Fingered Bass", "program": 33, "is_drum": False, "n_notes": 100,
         "pitch_min": 28, "pitch_max": 55, "mean_polyphony": 1.0, "notes_per_bar": 10.0},
        # Track 2: Rhythm guitar
        {"track_idx": 2, "name": "Rhythm Gtr", "program": 27, "is_drum": False, "n_notes": 150,
         "pitch_min": 45, "pitch_max": 75, "mean_polyphony": 3.0, "notes_per_bar": 15.0},
        # Track 3: Lead synth
        {"track_idx": 3, "name": "Lead Synth", "program": 80, "is_drum": False, "n_notes": 120,
         "pitch_min": 60, "pitch_max": 88, "mean_polyphony": 1.0, "notes_per_bar": 12.0},
    ])

    mock_json = json.dumps({
        "rhythm": {"track_idx": 2, "confidence": 0.88, "reasoning": "Polyphonic rhythm guitar accompaniment"},
        "lead": {"track_idx": 3, "confidence": 0.92, "reasoning": "Monophonic high register synth melody"}
    })
    client = MockLLMClient(default_response=mock_json)
    cache = RolePickCache(tmp_path / "cache")

    picks = pick_roles_for_song("Artist/Track.mid", tracks_df, client, cache)

    assert picks.song_id == "Artist/Track.mid"
    assert picks.picks["drums"] == 0
    assert picks.sources["drums"] == "rule"
    assert picks.picks["bass"] == 1
    assert picks.sources["bass"] == "rule"
    assert picks.picks["rhythm"] == 2
    assert picks.sources["rhythm"] == "llm"
    assert picks.picks["lead"] == 3
    assert picks.sources["lead"] == "llm"

    assert picks.families["drums"] == "drums"
    assert picks.families["bass"] == "bass"
    assert picks.families["rhythm"] == "guitar"
    assert picks.families["lead"] == "synth_lead"


def test_generation_failure_falls_back_gracefully(tmp_path: Path):
    tracks_df = pd.DataFrame([
        {"track_idx": 0, "name": "Keys", "program": 0, "is_drum": False, "n_notes": 100,
         "pitch_min": 40, "pitch_max": 80, "mean_polyphony": 2.5, "notes_per_bar": 10.0},
    ])

    class FailingClient(MockLLMClient):
        def generate(self, prompt: str, system: str = "") -> str:
            raise ConnectionResetError("Connection dropped")

    client = FailingClient()
    picks = pick_roles_for_song("SongFail", tracks_df, client)
    assert picks.picks["rhythm"] is None
    assert picks.picks["lead"] is None
    assert picks.sources["rhythm"] == "abstain"
    assert picks.sources["lead"] == "abstain"
