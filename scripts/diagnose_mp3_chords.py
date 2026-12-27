"""Stage 1: Half-bar chord error diagnosis on Tubthumping round-trip and observable chord diagnostics on Knock.

Reuses cached HT Demucs stems (bass.wav, other.wav) and Basic Pitch ONNX to separate bass-stem evidence
from other-stem evidence and inspect why G->D:sus4 and A->E:sus4 errors happen in current infer_chords.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile, tempo2bpm

from songgen.cover.audio_analysis import NAMES, PitchModel, decode_notes
from songgen.cover.band_cover import select_lead_key
from songgen.cover.character import VOICINGS, parse_chord, source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
V2 = H / "outputs/full_song_demo/mp3_timing_v2"
CACHE = H / "outputs/full_song_demo/mp3_demo/_cache"
OUT = H / "outputs/release_candidate_local/stage1_chord_diagnosis"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
PITCH_MODEL = M / r"audio_models\basic_pitch.onnx"

LABELS = [(root, label, notes) for root in range(12) for label, notes in
          ((k, VOICINGS[k]) for k in ("M", "m", "7", "m7", "M7", "sus4", "dim", "5"))]
TEMPLATE = np.array([[int((p - root) % 12 in notes) for p in range(12)] for root, _, notes in LABELS])
ROOTS = np.array([root for root, _, _ in LABELS])


def slot_chroma_and_bass(notes, start, end, low_cut=55):
    chroma, low = np.zeros(12), np.zeros(12)
    for n in notes:
        ov = min(end, n.end) - max(start, n.start)
        if ov > 0:
            chroma[n.pitch % 12] += ov * n.velocity
            if n.pitch < low_cut:
                low[n.pitch % 12] += ov * n.velocity
    return chroma, low


def score_slot_legacy(chroma, low):
    strength = float(chroma.sum())
    cn = chroma / max(strength, 1e-6)
    bn = low / max(float(low.sum()), 1e-6)
    missing = TEMPLATE @ (cn < 0.065)
    scores = 2.2 * (TEMPLATE @ cn) + 0.80 * bn[ROOTS] - 0.16 * missing
    active = strength > 8 and np.count_nonzero(cn >= 0.08) >= 2
    order = np.argsort(scores)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    # Also find best candidate with different root from top1
    diff_root = next(int(k) for k in order if ROOTS[k] != ROOTS[top1])
    return {
        "active": bool(active),
        "strength": round(strength, 1),
        "top1": f"{NAMES[LABELS[top1][0]]}:{LABELS[top1][1]}",
        "top1_score": round(float(scores[top1]), 3),
        "top2": f"{NAMES[LABELS[top2][0]]}:{LABELS[top2][1]}",
        "top2_score": round(float(scores[top2]), 3),
        "margin_top1_top2": round(float(scores[top1] - scores[top2]), 3),
        "best_alt_root": f"{NAMES[LABELS[diff_root][0]]}:{LABELS[diff_root][1]}",
        "margin_alt_root": round(float(scores[top1] - scores[diff_root]), 3),
        "scores": scores,
    }


def top_pcs(vec, k=3):
    tot = float(vec.sum())
    if tot <= 1e-6:
        return "none"
    idx = np.argsort(vec)[::-1][:k]
    return ",".join(f"{NAMES[i]}:{vec[i]/tot:.2f}" for i in idx if vec[i] > 0)


def pc_name(c):
    if c is None:
        return "N"
    q = "m" if 3 in c.tones else "M" if 4 in c.tones else "5"
    return f"{NAMES[c.root]}:{q}"


def transcribe_stems(pitch: PitchModel, stems_dir: Path, cache_json: Path):
    if cache_json.is_file():
        data = json.loads(cache_json.read_text(encoding="utf-8"))
        from songgen.cover.audio_analysis import Note
        return {k: [Note(*row) for row in v] for k, v in data.items()}
    bass_wav, _ = sf.read(stems_dir / "bass.wav", dtype="float32", always_2d=True)
    other_wav, _ = sf.read(stems_dir / "other.wav", dtype="float32", always_2d=True)
    comb_notes = decode_notes(*pitch.activations(bass_wav + other_wav))
    bass_notes = decode_notes(*pitch.activations(bass_wav))
    other_notes = decode_notes(*pitch.activations(other_wav))
    payload = {
        "combined": [[n.start, n.end, n.pitch, n.velocity] for n in comb_notes],
        "bass_stem": [[n.start, n.end, n.pitch, n.velocity] for n in bass_notes],
        "other_stem": [[n.start, n.end, n.pitch, n.velocity] for n in other_notes],
    }
    cache_json.write_text(json.dumps(payload), encoding="utf-8")
    return {"combined": comb_notes, "bass_stem": bass_notes, "other_stem": other_notes}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pitch = PitchModel(PITCH_MODEL)

    # Ground-truth MIDI-inferred chords for Tubthumping (explicitly tagged as MIDI inference, NOT human gold)
    gt_mid = MidiFile(TUB_MID)
    gt_bpm = next(tempo2bpm(m.tempo) for m in gt_mid.merged_track if m.type == "set_tempo")
    gt_parts = read_parts(TUB_MID.read_bytes())
    gt_lkey = select_lead_key(gt_parts, 6)
    gt_bars = (max(pos + dur for ns in gt_parts.values() for pos, _, dur in ns) + 15) // 16
    gt_chords = source_harmony(None, gt_parts, gt_lkey, gt_bars * 2, use_markers=False)

    # Locate Tubthumping and Knock stem cache folders
    tub_meta = json.loads((V2 / "roundtrip_tubthumping_auto/cover.json").read_text(encoding="utf-8"))
    tub_sha = tub_meta["source_analysis"]["input_sha256"][:16]
    tub_stems = next(CACHE.glob(f"stems_{tub_sha}_*"))
    tub_notes = transcribe_stems(pitch, tub_stems, OUT / "tubthumping_stem_notes.json")

    knock_meta = json.loads((V2 / "real_mp3_josh_woodward_knock/cover.json").read_text(encoding="utf-8"))
    knock_sha = knock_meta["source_analysis"]["input_sha256"][:16]
    knock_stems = next(CACHE.glob(f"stems_{knock_sha}_*"))
    knock_notes = transcribe_stems(pitch, knock_stems, OUT / "knock_stem_notes.json")

    # Diagnose Tubthumping auto (v2 timing) slot by slot
    beats = np.asarray(tub_meta["source_analysis"]["beats_seconds"], dtype=float)
    markers = tub_meta["source_analysis"]["chord_estimates"]
    rows = []
    categories = Counter()
    confusion = Counter()
    bass_stem_has_gt_root_on_errors = 0
    comb_low_has_gt_root_on_errors = 0
    total_root_errors = 0
    sus4_fifth_errors = []

    for slot, pred_str in enumerate(markers):
        t0, t1 = float(beats[2 * slot]), float(beats[min(len(beats) - 1, 2 * slot + 2)])
        t_mid = 0.5 * (t0 + t1)
        gt_slot = int(t_mid / (2 * 60.0 / gt_bpm))
        gt_c = gt_chords[gt_slot] if 0 <= gt_slot < len(gt_chords) else None
        gt_str = pc_name(gt_c)

        c_comb, l_comb = slot_chroma_and_bass(tub_notes["combined"], t0, t1, low_cut=55)
        c_bass, _ = slot_chroma_and_bass(tub_notes["bass_stem"], t0, t1, low_cut=128)
        c_other, l_other = slot_chroma_and_bass(tub_notes["other_stem"], t0, t1, low_cut=55)
        sc = score_slot_legacy(c_comb, l_comb)

        est_c = parse_chord(pred_str)
        # Categorize error
        if gt_c is None:
            cat = "no_midi_ref"
        elif est_c is None:
            cat = "low_confidence_N"
        elif est_c.root == gt_c.root:
            gt_q = "m" if 3 in gt_c.tones else "M" if 4 in gt_c.tones else "5"
            est_q = "m" if 3 in est_c.tones else "M" if 4 in est_c.tones else "5"
            if gt_q == est_q:
                cat = "exact_root_and_quality_match"
            elif est_q == "5" or "sus4" in pred_str:
                cat = "root_match_sus_or_power"
            else:
                cat = "root_match_quality_diff"
        else:
            # Root mismatch! Check if it's a sus4/5th-root confusion (e.g. G -> D:sus4 where est.root == (gt.root + 7)%12)
            total_root_errors += 1
            bass_top = int(np.argmax(c_bass)) if c_bass.sum() > 0 else -1
            low_top = int(np.argmax(l_comb)) if l_comb.sum() > 0 else -1
            if bass_top == gt_c.root:
                bass_stem_has_gt_root_on_errors += 1
            if low_top == gt_c.root:
                comb_low_has_gt_root_on_errors += 1
            if "sus4" in pred_str and (est_c.root - gt_c.root) % 12 == 7:
                cat = "sus4_fifth_root_confusion"
                sus4_fifth_errors.append({
                    "slot": slot, "bar": slot // 2 + 1, "half": slot % 2 + 1, "t": [round(t0, 2), round(t1, 2)],
                    "gt_midi_inferred": gt_str, "pred": pred_str,
                    "top1": sc["top1"], "top1_score": sc["top1_score"], "top2": sc["top2"], "top2_score": sc["top2_score"],
                    "margin": sc["margin_top1_top2"],
                    "comb_low_lt55": top_pcs(l_comb), "bass_stem": top_pcs(c_bass),
                    "other_stem": top_pcs(c_other), "other_low_lt55": top_pcs(l_other),
                })
            elif gt_slot > 0 and gt_chords[gt_slot - 1] is not None and est_c.root == gt_chords[gt_slot - 1].root:
                cat = "boundary_lag_prev_chord"
            elif gt_slot + 1 < len(gt_chords) and gt_chords[gt_slot + 1] is not None and est_c.root == gt_chords[gt_slot + 1].root:
                cat = "boundary_lead_next_chord"
            else:
                cat = "other_root_error"
            confusion[f"{gt_str} -> {pred_str}"] += 1

        categories[cat] += 1
        rows.append({
            "slot": slot, "bar": slot // 2 + 1, "half": slot % 2 + 1,
            "t_start": round(t0, 3), "t_end": round(t1, 3),
            "gt_slot": gt_slot, "ref_chord_midi_inferred": gt_str,
            "ref_label_type": "midi_inferred_not_human_gold",
            "pred_chord": pred_str, "category": cat,
            "legacy_top1": sc["top1"], "top1_score": sc["top1_score"],
            "legacy_top2": sc["top2"], "top2_score": sc["top2_score"],
            "margin_top1_top2": sc["margin_top1_top2"],
            "best_alt_root": sc["best_alt_root"], "margin_alt_root": sc["margin_alt_root"],
            "comb_low_lt55": top_pcs(l_comb), "bass_stem_pcs": top_pcs(c_bass),
            "other_stem_pcs": top_pcs(c_other), "other_low_lt55": top_pcs(l_other),
        })

    csv_path = OUT / "tubthumping_halfbar_chord_diagnosis.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Diagnose Knock observable chord behavior (NO accuracy %, no human ground truth)
    k_beats = np.asarray(knock_meta["source_analysis"]["beats_seconds"], dtype=float)
    k_markers = knock_meta["source_analysis"]["chord_estimates"]
    k_margins, k_alt_margins, k_bass_disagree = [], [], 0
    k_runs, cur_root, cur_len, cur_start = [], None, 0, 0
    for slot, m_str in enumerate(k_markers):
        t0, t1 = float(k_beats[2 * slot]), float(k_beats[min(len(k_beats) - 1, 2 * slot + 2)])
        c_comb, l_comb = slot_chroma_and_bass(knock_notes["combined"], t0, t1, low_cut=55)
        c_bass, _ = slot_chroma_and_bass(knock_notes["bass_stem"], t0, t1, low_cut=128)
        sc = score_slot_legacy(c_comb, l_comb)
        if m_str != "N":
            k_margins.append(sc["margin_top1_top2"])
            k_alt_margins.append(sc["margin_alt_root"])
            est = parse_chord(m_str)
            if est is not None and c_bass.sum() > 10 and int(np.argmax(c_bass)) != est.root:
                k_bass_disagree += 1
        r_tag = parse_chord(m_str).root if parse_chord(m_str) else None
        if r_tag == cur_root:
            cur_len += 1
        else:
            if cur_len >= 8 and cur_root is not None:
                k_runs.append({"root": NAMES[cur_root], "start_bar": cur_start // 2 + 1, "slots": cur_len})
            cur_root, cur_len, cur_start = r_tag, 1, slot
    if cur_len >= 8 and cur_root is not None:
        k_runs.append({"root": NAMES[cur_root], "start_bar": cur_start // 2 + 1, "slots": cur_len})

    k_flips = [
        {"bar": i // 2 + 1, "half": i % 2 + 1, "t_s": round(float(k_beats[2 * i]), 2),
         "pattern": f"{k_markers[i-1]} -> {k_markers[i]} -> {k_markers[i+1]}"}
        for i in range(1, len(k_markers) - 1)
        if k_markers[i] != k_markers[i - 1] and k_markers[i - 1] == k_markers[i + 1] and k_markers[i] != "N"
    ]
    k_n_slots = [f"{i//2+1}.{i%2+1} ({k_beats[2*i]:.1f}s)" for i, m in enumerate(k_markers) if m == "N"]

    summary = {
        "tubthumping_roundtrip_auto_v2": {
            "reference_label_type": "midi_inferred_not_human_gold",
            "total_slots": len(markers),
            "categories": dict(categories),
            "top_confusions": confusion.most_common(12),
            "root_errors_total": total_root_errors,
            "bass_stem_alone_has_gt_root_on_errors": bass_stem_has_gt_root_on_errors,
            "combined_low_lt55_has_gt_root_on_errors": comb_low_has_gt_root_on_errors,
            "sus4_fifth_root_confusion_count": len(sus4_fifth_errors),
            "sus4_fifth_examples": sus4_fifth_errors[:8],
            "csv": str(csv_path),
        },
        "knock_observable_no_human_gold": {
            "note": "No human chord ground truth exists for Knock; accuracy percentage is intentionally not computed.",
            "total_slots": len(k_markers),
            "n_slots_count": len(k_n_slots),
            "n_slots": k_n_slots,
            "single_slot_flips_count": len(k_flips),
            "single_slot_flips": k_flips,
            "long_single_root_runs_ge8_slots": k_runs,
            "slots_where_bass_stem_top_pc_disagrees_with_pred_root": k_bass_disagree,
            "margin_top1_top2_p10_p50_p90": [round(float(x), 3) for x in np.percentile(k_margins, [10, 50, 90])],
            "margin_alt_root_p10_p50_p90": [round(float(x), 3) for x in np.percentile(k_alt_margins, [10, 50, 90])],
            "unique_chords_predicted": len(set(k_markers) - {"N"}),
        },
    }
    (OUT / "stage1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
