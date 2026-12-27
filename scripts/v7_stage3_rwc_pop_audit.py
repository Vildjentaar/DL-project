"""Stage 3A (lead_harmony_v7): RWC-Pop Independent Test Provenance, License, Alignment & Overlap Audit.

STRICT RULES:
- Downloads ONLY open-license TEXT/JSON annotations (NO protected audio, NO MIDI, NO sheet music!):
    1) AIST RWC-MDB-P-2001 BEAT & MELODY text annotations from `rwc-music/rwc-annotations-archive`
       (commit 994499597853664890b517711f97df9f47c0358a, CC BY-NC 4.0 research-only).
    2) ChoCo `rwc-pop` JAMS chord annotations + meta.csv from `smashub/choco`
       (commit 5fe168fd55be5c84512abcfbc4e6f1b1f8f0092a, CC BY 4.0, expert_human Harte chords).
- Does NOT look at chord labels to choose melody processing settings (fixed standard 16th-note median-MIDI
  quantization of voiced F0 frames).
- Does NOT run V4/V7 model evaluation here! Strictly audits provenance, recording-ID matching, meter (pure 4/4),
  time-axis alignment (duration match + chord-change-to-beat snap + 5-track sample inspection), and overlap
  against POP909 (870 songs), clean_band_v2 (1,933 songs), and screened_eval (70 songs), then locks the
  independent RWC-Pop manifest & preprocessed melody-only cache for ONE-SHOT evaluation after V7 is locked.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import math
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from v6_stage1_top3_and_sparse_subtypes import compute_slot_activity_subtypes
from v7_stage1_v4_oof import H, P, V7_OUT

_PC_MAP = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}
_MAJ_SHORTHANDS = {"", "maj", "M", "maj7", "M7", "maj6", "6", "maj9", "9", "7", "11", "13", "maj11", "maj13", "maj(9)", "maj6(9)"}
_MIN_SHORTHANDS = {"min", "m", "min7", "m7", "min6", "m6", "min9", "m9", "min11", "m11", "min13", "minmaj7", "mM7"}

RWC_COMMIT = "994499597853664890b517711f97df9f47c0358a"
CHOCO_COMMIT = "5fe168fd55be5c84512abcfbc4e6f1b1f8f0092a"

RWC_RAW_BASE = f"https://raw.githubusercontent.com/rwc-music/rwc-annotations-archive/{RWC_COMMIT}"
CHOCO_RAW_BASE = f"https://raw.githubusercontent.com/smashub/choco/{CHOCO_COMMIT}/partitions/rwc-pop/choco"

ANN_DIR = V7_OUT / "rwc_pop_annotations"
MANIFEST_CSV = V7_OUT / "rwc_pop_independent_test_manifest.csv"
CACHE_PT = V7_OUT / "rwc_pop_independent_test_cache.pt"
AUDIT_JSON = V7_OUT / "stage3_rwc_pop_provenance_audit.json"

POP909_MANIFEST = H / "outputs/arrangement_lead_harmony_v4/pop909_split_manifest.csv"
CLEAN_V2_MANIFEST = H / "outputs/clean_band_v2/dataset/clean_songs_manifest.csv"
SCREENED_MANIFEST = P / "screened_eval_handoff/screened_eval_handoff/run_manifest.csv"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def norm_str(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def download_cached(url: str, dst: Path) -> bytes:
    if dst.is_file() and dst.stat().st_size > 0:
        return dst.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "rwc-pop-audit-v7"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = r.read()
    dst.write_bytes(data)
    return data


def parse_aist_beat(text: str) -> list[tuple[float, int]]:
    """Parse AIST BEAT.TXT: returns list of (time_sec, beat_code) where 384=downbeat, 48/96/144=quarter beats."""
    beats: list[tuple[float, int]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                t_sec = int(parts[0]) / 100.0
                code = int(parts[2])
                beats.append((t_sec, code))
            except ValueError:
                continue
    return beats


def parse_aist_melody(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse AIST MELODY.TXT: returns (times_sec [N], f0_hz [N])."""
    ts, f0s = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4 and parts[2] == "m":
            try:
                ts.append(int(parts[0]) / 100.0)
                f0s.append(float(parts[3]))
            except ValueError:
                continue
    return np.asarray(ts, dtype=np.float64), np.asarray(f0s, dtype=np.float64)


def parse_choco_jams_chords(jams_obj: dict) -> tuple[list[tuple[float, float, str]], float]:
    """Extract (start_sec, end_sec, harte_value) list and duration from a ChoCo JAMS dict."""
    dur = float(jams_obj.get("file_metadata", {}).get("duration") or 0.0)
    chords: list[tuple[float, float, str]] = []
    for ann in jams_obj.get("annotations", []):
        if ann.get("namespace") in ("chord", "chord_harte"):
            for obs in ann.get("data", []):
                t0 = float(obs["time"])
                d = float(obs["duration"])
                val = str(obs["value"]).strip()
                if d > 0:
                    chords.append((t0, t0 + d, val))
            break
    if dur <= 0.0 and chords:
        dur = chords[-1][1]
    return chords, dur


def harte_to_root_and_mm36(label: str) -> tuple[int, int]:
    """Map standard ChoCo Harte chord string (e.g. 'Ab:min7/b3', 'Gb:maj', 'E:7(9)', 'D:sus4', 'N')
    to (root 0..11 or -1, majmin36 0..35 or -1) using the exact POP909 major_core/minor_core denominator rule:
      - Unambiguous major triad core -> root*3 + 0
      - Unambiguous minor triad core -> root*3 + 1
      - sus/dim/hdim/aug/power/5/1/N/X -> -1 (excluded from maj/min denominator)
    """
    lab = label.strip()
    if not lab or lab in ("N", "X", "N:N"):
        return -1, -1
    # Strip bass degree/inversion after '/'
    core = lab.split("/", 1)[0].strip()
    if ":" in core:
        r_str, q_str = core.split(":", 1)
    else:
        r_str, q_str = core, "maj"
    r_str = r_str.strip()
    if r_str not in _PC_MAP:
        return -1, -1
    root = _PC_MAP[r_str]
    q_raw = q_str.strip()
    # Strip parenthesized added/altered tensions after shorthand (e.g. 'maj(9)' -> 'maj', '7(#9)' -> '7')
    q_base = re.sub(r"\([^)]*\)", "", q_raw).strip()
    if q_base in _MAJ_SHORTHANDS:
        # Exclude explicit omitted-3rd or altered-5th like maj(*3) or 7(b5)
        if "*3" in q_raw or "b5" in q_raw or "#5" in q_raw:
            return root, -1
        return root, root * 3 + 0
    if q_base in _MIN_SHORTHANDS:
        if "*3" in q_raw or "b5" in q_raw or "#5" in q_raw:
            return root, -1
        return root, root * 3 + 1
    return root, -1


def build_44_bars_from_beats(beats: list[tuple[float, int]]) -> tuple[list[list[float]], dict]:
    """Extract consecutive 4/4 bars as 5-element beat-time lists [b0, b1, b2, b3, b4_next].
    Strict meter check: flags non-4/4 bars (e.g., 3/4, 2/4, 6/8) without forcing them into 4/4!"""
    db_indices = [i for i, (_, c) in enumerate(beats) if c == 384]
    if len(db_indices) < 8:
        return [], {"n_downbeats": len(db_indices), "pure_44": False, "reason": "too_few_downbeats"}

    bar_lengths = [db_indices[k + 1] - db_indices[k] for k in range(len(db_indices) - 1)]
    n_4beat = sum(1 for bl in bar_lengths if bl == 4)
    n_other = len(bar_lengths) - n_4beat
    frac_44 = n_4beat / max(1, len(bar_lengths))

    # Require >= 95% of complete measures to be 4-beat measures (and reject pure 3/4 or irregular tracks)
    if frac_44 < 0.95:
        return [], {
            "n_downbeats": len(db_indices),
            "n_bars_total": len(bar_lengths),
            "n_4beat_bars": n_4beat,
            "n_other_bars": n_other,
            "frac_44": round(frac_44, 4),
            "pure_44": False,
            "reason": "non_44_meter",
        }

    # Build contiguous grid of 4/4 bars (skip any single pickup/irregular boundary bar cleanly only at start/end;
    # if an internal non-4/4 bar breaks continuity, reject track so bar indices remain strictly contiguous!)
    first_4 = next(k for k, bl in enumerate(bar_lengths) if bl == 4)
    last_4 = len(bar_lengths) - 1 - next(k for k, bl in enumerate(reversed(bar_lengths)) if bl == 4)
    internal_non4 = sum(1 for bl in bar_lengths[first_4 : last_4 + 1] if bl != 4)
    if internal_non4 > 0:
        return [], {
            "n_downbeats": len(db_indices),
            "n_bars_total": len(bar_lengths),
            "n_4beat_bars": n_4beat,
            "internal_non4_bars": internal_non4,
            "frac_44": round(frac_44, 4),
            "pure_44": False,
            "reason": "internal_meter_change",
        }

    bars_5: list[list[float]] = []
    for k in range(first_4, last_4 + 1):
        i0 = db_indices[k]
        i1 = db_indices[k + 1]
        assert i1 - i0 == 4
        b_times = [beats[i0 + j][0] for j in range(4)] + [beats[i1][0]]
        if any(b_times[j + 1] <= b_times[j] for j in range(4)):
            return [], {"pure_44": False, "reason": "non_monotonic_beats"}
        bars_5.append(b_times)

    return bars_5, {
        "n_downbeats": len(db_indices),
        "n_bars_44": len(bars_5),
        "skipped_edge_bars": len(bar_lengths) - len(bars_5),
        "frac_44": round(frac_44, 4),
        "pure_44": True,
        "first_bar_sec": round(bars_5[0][0], 3),
        "last_bar_end_sec": round(bars_5[-1][-1], 3),
    }


def quantize_f0_to_16th_lead(
    bars_5: list[list[float]],
    mel_t: np.ndarray,
    mel_f0: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Fixed standard acoustic F0 -> 16th-note lead quantization (ZERO tuning on chord labels!).
    Each 4/4 beat is divided into 4 equal 16th-note steps (16 steps/bar).
    A step is voiced if >= 50% of its 100Hz frames have f0 > 0 in [30..108] MIDI; pitch = median MIDI of voiced frames.
    Consecutive steps with identical MIDI pitch are merged into (pos, pitch, dur) notes."""
    n_bars = len(bars_5)
    n_steps = n_bars * 16
    step_pitch = np.full(n_steps, -1, dtype=np.int32)

    for b_idx, bt in enumerate(bars_5):
        for q in range(4):
            q0, q1 = bt[q], bt[q + 1]
            dt = (q1 - q0) / 4.0
            for sub in range(4):
                s_idx = b_idx * 16 + q * 4 + sub
                s0 = q0 + sub * dt
                s1 = s0 + dt
                i0 = int(np.searchsorted(mel_t, s0, side="left"))
                i1 = int(np.searchsorted(mel_t, s1, side="left"))
                if i1 <= i0:
                    continue
                seg_f0 = mel_f0[i0:i1]
                # Expected ~100Hz frame count in step
                n_expected = max(1, int(round((s1 - s0) * 100.0)))
                voiced = seg_f0[seg_f0 > 20.0]
                if len(voiced) >= max(1, int(math.ceil(0.5 * n_expected))):
                    midi_vals = np.rint(69.0 + 12.0 * np.log2(voiced / 440.0)).astype(np.int32)
                    midi_vals = midi_vals[(midi_vals >= 30) & (midi_vals <= 108)]
                    if len(midi_vals) > 0:
                        step_pitch[s_idx] = int(np.median(midi_vals))

    lead: list[tuple[int, int, int]] = []
    pos = 0
    while pos < n_steps:
        p = int(step_pitch[pos])
        if p < 0:
            pos += 1
            continue
        p0 = pos
        while pos < n_steps and int(step_pitch[pos]) == p:
            pos += 1
        lead.append((p0, p, pos - p0))
    return lead


def align_chords_to_half_bar_slots(
    bars_5: list[list[float]],
    chords: list[tuple[float, float, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    """Assign dominant chord (by overlap duration) to each half-bar slot [b0..b2), [b2..b4) and measure beat-snap alignment."""
    n_slots = len(bars_5) * 2
    roots = np.full(n_slots, -1, dtype=np.int64)
    majmin = np.full(n_slots, -1, dtype=np.int64)
    slot_labels: list[str] = ["N"] * n_slots

    slot_bounds = []
    for bt in bars_5:
        slot_bounds.append((bt[0], bt[2]))
        slot_bounds.append((bt[2], bt[4]))

    # Dominant chord by maximum temporal overlap in each half-bar slot
    for sl, (t0, t1) in enumerate(slot_bounds):
        best_ov = 0.0
        best_lab = "N"
        for c0, c1, lab in chords:
            if c1 <= t0:
                continue
            if c0 >= t1:
                break
            ov = min(t1, c1) - max(t0, c0)
            if ov > best_ov:
                best_ov = ov
                best_lab = lab
        slot_labels[sl] = best_lab
        r, mm = harte_to_root_and_mm36(best_lab)
        roots[sl] = r
        majmin[sl] = mm

    # Change labels between consecutive valid maj/min slots (same exact definition as POP909)
    change_lbl = np.full(n_slots, -1.0, dtype=np.float32)
    for sl in range(1, n_slots):
        if majmin[sl] >= 0 and majmin[sl - 1] >= 0:
            change_lbl[sl] = 1.0 if majmin[sl] != majmin[sl - 1] else 0.0

    # Measure chord-change-to-beat boundary snap alignment strictly between ChoCo chord starts and AIST beat times!
    all_beat_times = np.array([bt[q] for bt in bars_5 for q in range(4)] + [bars_5[-1][4]], dtype=np.float64)
    slot_start_times = np.array([b[0] for b in slot_bounds] + [slot_bounds[-1][1]], dtype=np.float64)
    t_min, t_max = bars_5[0][0], bars_5[-1][4]
    beat_res, slot_res = [], []
    for c0, c1, lab in chords:
        if lab in ("N", "X") or c0 < t_min - 0.25 or c0 > t_max + 0.25:
            continue
        d_beat = float(np.min(np.abs(all_beat_times - c0)))
        d_slot = float(np.min(np.abs(slot_start_times - c0)))
        beat_res.append(d_beat)
        slot_res.append(d_slot)

    align_stats = {
        "n_chord_onsets_in_grid": len(beat_res),
        "median_onset_to_beat_ms": round(float(np.median(beat_res)) * 1000.0, 1) if beat_res else None,
        "p90_onset_to_beat_ms": round(float(np.percentile(beat_res, 90)) * 1000.0, 1) if beat_res else None,
        "pct_within_100ms_of_beat": round(100.0 * float(np.mean(np.array(beat_res) <= 0.10)), 1) if beat_res else 0.0,
        "pct_within_150ms_of_beat": round(100.0 * float(np.mean(np.array(beat_res) <= 0.15)), 1) if beat_res else 0.0,
        "median_onset_to_halfbar_ms": round(float(np.median(slot_res)) * 1000.0, 1) if slot_res else None,
    }
    return roots, majmin, change_lbl, slot_labels, align_stats


def main() -> int:
    t0 = time.perf_counter()
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    print("[V7 Stage 3A] Downloading open-license RWC-Pop AIST BEAT/MELODY & ChoCo JAMS annotations...", flush=True)

    # 1. Fetch metadata & license files
    meta_bytes = download_cached(f"{CHOCO_RAW_BASE}/meta.csv", ANN_DIR / "choco_rwc_pop_meta.csv")
    download_cached(f"{RWC_RAW_BASE}/LICENSE", ANN_DIR / "AIST_LICENSE.txt")
    download_cached(f"https://raw.githubusercontent.com/smashub/choco/{CHOCO_COMMIT}/LICENSE.md", ANN_DIR / "CHOCO_LICENSE.md")

    meta_rows = list(csv.DictReader(meta_bytes.decode("utf-8").splitlines()))
    assert len(meta_rows) == 100, f"Expected 100 RWC-Pop rows, got {len(meta_rows)}"

    # Parallel download of the 100 BEAT, 100 MELODY, and 100 JAMS text/JSON annotations (no audio/MIDI!)
    # NOTE: In ChoCo meta.csv, `track` is the per-CD track number (resets to 01 on Disc 2 M02!),
    # while `N(\d{3})` in `file_path` (and `idx + 1`) is the true RWC-Pop song number RM-P001..RM-P100!
    jobs = []
    for row in meta_rows:
        idx = int(row["id"].split("_")[1])
        m_n = re.search(r"N(\d{3})-", row["file_path"])
        rm_num = int(m_n.group(1)) if m_n else (idx + 1)
        rm_id = f"RM-P{rm_num:03d}"
        jobs.append((f"{RWC_RAW_BASE}/AIST_RWC-MDB-P-2001_BEAT/{rm_id}.BEAT.TXT", ANN_DIR / "beat" / f"{rm_id}.BEAT.TXT"))
        jobs.append((f"{RWC_RAW_BASE}/AIST_RWC-MDB-P-2001_MELODY/{rm_id}.MELODY.TXT", ANN_DIR / "melody" / f"{rm_id}.MELODY.TXT"))
        jobs.append((f"{CHOCO_RAW_BASE}/jams/rwc-pop_{idx}.jams", ANN_DIR / "jams" / f"rwc-pop_{idx}.jams"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(lambda j: download_cached(j[0], j[1]), jobs))
    print(f"[V7 Stage 3A] Cached all 300 annotation files in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Load POP909, clean_band_v2, and screened_eval titles/artists for overlap audit
    pop_titles, clean_titles, screened_titles = set(), set(), set()
    if POP909_MANIFEST.is_file():
        with POP909_MANIFEST.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("piece_id", "composition_group", "title", "artist"):
                    if r.get(k):
                        pop_titles.add(norm_str(r[k]))
    if CLEAN_V2_MANIFEST.is_file():
        with CLEAN_V2_MANIFEST.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("title", "song_name", "artist", "group_id"):
                    if r.get(k):
                        clean_titles.add(norm_str(r[k]))
    if SCREENED_MANIFEST.is_file():
        with SCREENED_MANIFEST.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("title", "song_name", "group_id", "source_id"):
                    if r.get(k):
                        screened_titles.add(norm_str(r[k]))

    # 3. Audit every track: ID match, pure 4/4 meter, time-axis alignment, overlap, melody features!
    from songgen.cover.lead_harmony_v4 import extract_lead_v4_full_features

    manifest_rows = []
    valid_songs_cache = []
    sample_5_inspections = []
    exclusion_counts: dict[str, int] = {}
    title_collisions: list[dict] = []

    for row in meta_rows:
        idx = int(row["id"].split("_")[1])
        cd_track_num = int(row["track"])
        raw_fp = row["file_path"]
        # Verify ChoCo raw filename N###-M##-T## matches BOTH idx+1 (RM-P###) AND CD track T## == row["track"]!
        m_num = re.search(r"N(\d{3})-M(\d{2})-T(\d{2})", raw_fp)
        rm_num = int(m_num.group(1)) if m_num else (idx + 1)
        rm_id = f"RM-P{rm_num:03d}"
        title = row["title"].strip()
        performer = row["performer"].strip()
        id_match = (m_num is not None and int(m_num.group(1)) == idx + 1 and int(m_num.group(3)) == cd_track_num)

        beat_p = ANN_DIR / "beat" / f"{rm_id}.BEAT.TXT"
        mel_p = ANN_DIR / "melody" / f"{rm_id}.MELODY.TXT"
        jams_p = ANN_DIR / "jams" / f"rwc-pop_{idx}.jams"

        beat_b, mel_b, jams_b = beat_p.read_bytes(), mel_p.read_bytes(), jams_p.read_bytes()
        beats = parse_aist_beat(beat_b.decode("utf-8", errors="replace"))
        mel_t, mel_f0 = parse_aist_melody(mel_b.decode("utf-8", errors="replace"))
        jams_obj = json.loads(jams_b.decode("utf-8"))
        chords, choco_dur = parse_choco_jams_chords(jams_obj)

        beat_end = beats[-1][0] if beats else 0.0
        mel_end = float(mel_t[-1]) if len(mel_t) else 0.0
        dur_diff_sec = abs(choco_dur - beat_end)

        # Overlap check (exact normalized title+performer OR exact title in POP909/clean_v2/screened)
        nt = norm_str(title)
        np_artist = norm_str(performer)
        in_pop = (nt in pop_titles) or (f"{np_artist} {nt}" in pop_titles)
        in_clean = (nt in clean_titles and len(nt) >= 5)
        in_screened = (nt in screened_titles and len(nt) >= 5)
        if in_pop or in_clean or in_screened:
            title_collisions.append({"rm_id": rm_id, "title": title, "performer": performer, "in_pop": in_pop, "in_clean": in_clean, "in_screened": in_screened})

        bars_5, meter_info = build_44_bars_from_beats(beats)
        status = "included"
        reason = "verified_44_aligned"

        if not id_match:
            status, reason = "excluded", "track_id_mismatch"
        elif not meter_info.get("pure_44", False):
            status, reason = "excluded", meter_info.get("reason", "non_44_meter")
        elif dur_diff_sec > 8.0:
            status, reason = "excluded", f"duration_mismatch_{dur_diff_sec:.1f}s"
        elif in_pop:
            status, reason = "excluded", "pop909_overlap"

        align_stats = {}
        n_slots = n_valid_mm = n_silent_full = n_lead_notes = 0
        if status == "included":
            lead = quantize_f0_to_16th_lead(bars_5, mel_t, mel_f0)
            roots, majmin, change_lbl, slot_labels, align_stats = align_chords_to_half_bar_slots(bars_5, chords)
            n_bars = len(bars_5)
            n_slots = n_bars * 2
            n_valid_mm = int((majmin >= 0).sum())
            n_lead_notes = len(lead)

            # Reject if chord-to-beat alignment is poor (median > 150ms or < 70% within 150ms of a beat) -> recording offset/version mismatch!
            med_ms = align_stats.get("median_onset_to_beat_ms")
            pct_150 = align_stats.get("pct_within_150ms_of_beat", 0.0)
            if med_ms is None or med_ms > 150.0 or pct_150 < 70.0:
                status, reason = "excluded", f"alignment_mismatch_med{med_ms}ms_pct{pct_150}"
            elif n_valid_mm < 16 or n_lead_notes < 16:
                status, reason = "excluded", "too_few_valid_slots_or_notes"
            else:
                feats_v4 = extract_lead_v4_full_features(lead, n_bars)
                song_rec = {
                    "piece_id": rm_id,
                    "group_id": f"rwc_pop_{rm_id}",
                    "choco_id": row["id"],
                    "title": title,
                    "performer": performer,
                    "bars": n_bars,
                    "n_slots": n_slots,
                    "lead": lead,
                    "roots": roots,
                    "majmin": majmin,
                    "change_lbl": change_lbl,
                    "feats_v4": feats_v4.astype(np.float32),
                }
                st = compute_slot_activity_subtypes(song_rec)
                n_silent_full = int((st["sparse_empty_full_bar"] & (majmin >= 0)).sum())
                valid_songs_cache.append(song_rec)

                if len(sample_5_inspections) < 5:
                    bar_preview = []
                    for b in range(min(12, n_bars)):
                        bar_preview.append({
                            "bar": b,
                            "downbeat_s": round(bars_5[b][0], 2),
                            "halfbar_s": round(bars_5[b][2], 2),
                            "active_steps_s0_s1": [float(st["active_steps"][2 * b]), float(st["active_steps"][2 * b + 1])],
                            "silent_full_bar": bool(st["sparse_empty_full_bar"][2 * b]),
                            "choco_chords_s0_s1": [slot_labels[2 * b], slot_labels[2 * b + 1]],
                        })
                    sample_5_inspections.append({
                        "rm_id": rm_id, "choco_id": row["id"], "title": title, "performer": performer,
                        "align_stats": align_stats, "n_bars": n_bars, "n_valid_mm": n_valid_mm,
                        "n_silent_full_valid": n_silent_full, "first_12_bars": bar_preview,
                    })

        if status != "included":
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1

        manifest_rows.append({
            "rm_id": rm_id,
            "choco_id": row["id"],
            "title": title,
            "performer": performer,
            "choco_raw_file": Path(raw_fp).name,
            "id_match": int(id_match),
            "status": status,
            "reason": reason,
            "n_bars_44": meter_info.get("n_bars_44", 0),
            "n_valid_mm_slots": n_valid_mm,
            "n_silent_full_bar_valid": n_silent_full,
            "n_lead_notes": n_lead_notes,
            "choco_dur_s": round(choco_dur, 2),
            "beat_end_s": round(beat_end, 2),
            "dur_diff_s": round(dur_diff_sec, 2),
            "median_chord_to_beat_ms": align_stats.get("median_onset_to_beat_ms", ""),
            "pct_chords_within_150ms_beat": align_stats.get("pct_within_150ms_of_beat", ""),
            "beat_sha256": sha256_bytes(beat_b)[:16],
            "melody_sha256": sha256_bytes(mel_b)[:16],
            "jams_sha256": sha256_bytes(jams_b)[:16],
        })

    # Write manifest CSV
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Save preprocessed cache (melody-only V4 features + ChoCo gold labels) for one-shot evaluation after V7 lock
    torch.save({"songs": valid_songs_cache, "meta": {"rwc_commit": RWC_COMMIT, "choco_commit": CHOCO_COMMIT}}, CACHE_PT)

    inc_rows = [r for r in manifest_rows if r["status"] == "included"]
    med_ms_all = [float(r["median_chord_to_beat_ms"]) for r in inc_rows if r["median_chord_to_beat_ms"] != ""]
    pct150_all = [float(r["pct_chords_within_150ms_beat"]) for r in inc_rows if r["pct_chords_within_150ms_beat"] != ""]
    total_valid_slots = sum(r["n_valid_mm_slots"] for r in inc_rows)
    total_silent_slots = sum(r["n_silent_full_bar_valid"] for r in inc_rows)

    audit = {
        "stage": "V7_stage3_rwc_pop_provenance_and_alignment_audit",
        "sources": {
            "aist_rwc_annotations": {
                "repo": "rwc-music/rwc-annotations-archive",
                "commit": RWC_COMMIT,
                "license": "CC BY-NC 4.0 (research-only annotations; ZERO audio/MIDI/scores downloaded)",
                "subsets": ["AIST_RWC-MDB-P-2001_BEAT", "AIST_RWC-MDB-P-2001_MELODY"],
                "n_tracks": 100,
            },
            "choco_rwc_pop": {
                "repo": "smashub/choco",
                "commit": CHOCO_COMMIT,
                "license": "CC BY 4.0 (expert_human Harte chord JAMS; ZERO audio/MIDI/scores downloaded)",
                "partition": "partitions/rwc-pop/choco/jams",
                "n_tracks": 100,
            },
        },
        "overlap_audit": {
            "pop909_overlap_count": sum(1 for x in title_collisions if x["in_pop"]),
            "clean_band_v2_title_collisions": [x for x in title_collisions if x["in_clean"]],
            "screened_70_title_collisions": [x for x in title_collisions if x["in_screened"]],
            "notes": "RWC-Pop consists of 100 original compositions commissioned by AIST (2001), completely independent of POP909 Chinese pop.",
        },
        "counts": {
            "total_rwc_pop_tracks": 100,
            "verified_included_44_aligned_songs": len(inc_rows),
            "excluded_tracks": 100 - len(inc_rows),
            "exclusion_breakdown": exclusion_counts,
            "total_valid_mm_slots": total_valid_slots,
            "total_silent_full_bar_valid_slots": total_silent_slots,
            "silent_share_pct": round(100.0 * total_silent_slots / max(1, total_valid_slots), 2),
        },
        "alignment_summary_included": {
            "median_of_track_medians_chord_to_beat_ms": round(float(np.median(med_ms_all)), 1) if med_ms_all else None,
            "max_track_median_chord_to_beat_ms": round(float(np.max(med_ms_all)), 1) if med_ms_all else None,
            "mean_pct_chords_within_150ms_of_beat": round(float(np.mean(pct150_all)), 1) if pct150_all else None,
        },
        "sample_5_track_alignment_inspection": sample_5_inspections,
        "manifest_csv": str(MANIFEST_CSV),
        "cache_pt": str(CACHE_PT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "included_songs": len(inc_rows),
        "excluded": exclusion_counts,
        "total_valid_mm_slots": total_valid_slots,
        "total_silent_full_bar_valid_slots": total_silent_slots,
        "median_chord_to_beat_ms": audit["alignment_summary_included"]["median_of_track_medians_chord_to_beat_ms"],
        "mean_pct_within_150ms_beat": audit["alignment_summary_included"]["mean_pct_chords_within_150ms_of_beat"],
        "pop909_overlaps": audit["overlap_audit"]["pop909_overlap_count"],
        "elapsed_s": audit["elapsed_s"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
