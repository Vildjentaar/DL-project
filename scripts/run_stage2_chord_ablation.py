"""Stage 2 ablation: compare legacy vs bass_only vs bass_aware on identical slots of Tubthumping & Knock."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

from songgen.cover.audio_analysis import NAMES, Note, infer_chords
from songgen.cover.band_cover import select_lead_key
from songgen.cover.character import parse_chord, source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V2 = H / "outputs/full_song_demo/mp3_timing_v2"
S1 = H / "outputs/release_candidate_local/stage1_chord_diagnosis"
OUT = H / "outputs/release_candidate_local/stage2_chord_ablation"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"


def load_notes(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: [Note(*r) for r in v] for k, v in data.items()}


def eval_tubthumping(beats, bars, notes_dict, gt_chords, gt_bpm):
    out = {}
    for mode in ("legacy", "bass_only", "bass_aware"):
        if mode == "legacy":
            markers = infer_chords(notes_dict["combined"], beats, bars, mode="legacy")
        else:
            markers = infer_chords(notes_dict["other_stem"], beats, bars, bass_notes=notes_dict["bass_stem"], mode=mode)
        # Evaluate on identical compared slots (every slot with a MIDI-inferred reference chord)
        total_ref, root_hits, qual_hits, n_count, sus4_fifth = 0, 0, 0, 0, 0
        gt_changes, pred_changes_at_gt_change = 0, 0
        prev_gt, prev_pred = None, None
        flips = 0
        for slot, m_str in enumerate(markers):
            if m_str == "N":
                n_count += 1
            if 0 < slot < len(markers) - 1 and markers[slot] != markers[slot - 1] and markers[slot - 1] == markers[slot + 1] and m_str != "N":
                flips += 1
            t_mid = float(0.5 * (beats[2 * slot] + beats[min(len(beats) - 1, 2 * slot + 2)]))
            gt_slot = int(t_mid / (2 * 60.0 / gt_bpm))
            gt_c = gt_chords[gt_slot] if 0 <= gt_slot < len(gt_chords) else None
            est_c = parse_chord(m_str)
            if gt_c is not None:
                total_ref += 1
                if est_c is not None and est_c.root == gt_c.root:
                    root_hits += 1
                    gt_q = "m" if 3 in gt_c.tones else "M" if 4 in gt_c.tones else "5"
                    est_q = "m" if 3 in est_c.tones else "M" if 4 in est_c.tones else "5"
                    if gt_q == est_q:
                        qual_hits += 1
                elif est_c is not None and "sus4" in m_str and (est_c.root - gt_c.root) % 12 == 7:
                    sus4_fifth += 1
                if prev_gt is not None and gt_c.root != prev_gt:
                    gt_changes += 1
                    if prev_pred is not None and est_c is not None and est_c.root != prev_pred:
                        pred_changes_at_gt_change += 1
                prev_gt = gt_c.root
                prev_pred = est_c.root if est_c is not None else None
        out[mode] = {
            "compared_ref_slots": total_ref,
            "root_accuracy": round(root_hits / total_ref, 4),
            "root_and_quality_accuracy": round(qual_hits / total_ref, 4),
            "sus4_fifth_confusions": sus4_fifth,
            "n_slots": n_count,
            "n_rate": round(n_count / len(markers), 4),
            "true_chord_change_retention": round(pred_changes_at_gt_change / max(1, gt_changes), 4),
            "gt_changes": gt_changes,
            "single_slot_flips": flips,
            "unique_roots": len({parse_chord(m).root for m in markers if parse_chord(m)}),
        }
    return out


def eval_knock_observable(beats, bars, notes_dict):
    out = {}
    for mode in ("legacy", "bass_only", "bass_aware"):
        if mode == "legacy":
            markers = infer_chords(notes_dict["combined"], beats, bars, mode="legacy")
        else:
            markers = infer_chords(notes_dict["other_stem"], beats, bars, bass_notes=notes_dict["bass_stem"], mode=mode)
        flips = sum(
            1 for i in range(1, len(markers) - 1)
            if markers[i] != markers[i - 1] and markers[i - 1] == markers[i + 1] and markers[i] != "N"
        )
        root_flips = sum(
            1 for i in range(1, len(markers) - 1)
            if parse_chord(markers[i]) and parse_chord(markers[i - 1]) and parse_chord(markers[i + 1])
            and parse_chord(markers[i]).root != parse_chord(markers[i - 1]).root
            and parse_chord(markers[i - 1]).root == parse_chord(markers[i + 1]).root
        )
        bass_disagree = 0
        for slot, m_str in enumerate(markers):
            est = parse_chord(m_str)
            if est is None:
                continue
            t0, t1 = float(beats[2 * slot]), float(beats[min(len(beats) - 1, 2 * slot + 2)])
            bv = np.zeros(12)
            for n in notes_dict["bass_stem"]:
                ov = min(t1, n.end) - max(t0, n.start)
                if ov > 0:
                    bv[n.pitch % 12] += ov * n.velocity
            if bv.sum() > 10 and int(np.argmax(bv)) != est.root:
                bass_disagree += 1
        # longest single-root run
        max_run, cur_r, cur_l = 0, None, 0
        for m_str in markers:
            r = parse_chord(m_str).root if parse_chord(m_str) else None
            if r is not None and r == cur_r:
                cur_l += 1
            else:
                cur_r, cur_l = r, (1 if r is not None else 0)
            max_run = max(max_run, cur_l)
        out[mode] = {
            "total_slots": len(markers),
            "n_slots": sum(m == "N" for m in markers),
            "single_slot_label_flips": flips,
            "single_slot_root_flips": root_flips,
            "bass_stem_root_disagreements": bass_disagree,
            "max_single_root_run_slots": max_run,
            "unique_roots": len({parse_chord(m).root for m in markers if parse_chord(m)}),
            "unique_chords": len(set(markers) - {"N"}),
        }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gt_mid = MidiFile(TUB_MID)
    gt_bpm = next(tempo2bpm(m.tempo) for m in gt_mid.merged_track if m.type == "set_tempo")
    gt_parts = read_parts(TUB_MID.read_bytes())
    gt_lkey = select_lead_key(gt_parts, 6)
    gt_bars = (max(pos + dur for ns in gt_parts.values() for pos, _, dur in ns) + 15) // 16
    gt_chords = source_harmony(None, gt_parts, gt_lkey, gt_bars * 2, use_markers=False)

    tub_notes = load_notes(S1 / "tubthumping_stem_notes.json")
    knock_notes = load_notes(S1 / "knock_stem_notes.json")

    tub_auto = json.loads((V2 / "roundtrip_tubthumping_auto/cover.json").read_text(encoding="utf-8"))
    tub_guided = json.loads((V2 / "roundtrip_tubthumping_beat_guided/cover.json").read_text(encoding="utf-8"))
    knock_auto = json.loads((V2 / "real_mp3_josh_woodward_knock/cover.json").read_text(encoding="utf-8"))

    res = {
        "tubthumping_auto_v2_midi_inferred_ref": eval_tubthumping(
            np.asarray(tub_auto["source_analysis"]["beats_seconds"], dtype=float),
            tub_auto["bars"], tub_notes, gt_chords, gt_bpm,
        ),
        "tubthumping_beat_guided_v2_midi_inferred_ref": eval_tubthumping(
            np.asarray(tub_guided["source_analysis"]["beats_seconds"], dtype=float),
            tub_guided["bars"], tub_notes, gt_chords, gt_bpm,
        ),
        "knock_auto_v2_observable_no_gold": eval_knock_observable(
            np.asarray(knock_auto["source_analysis"]["beats_seconds"], dtype=float),
            knock_auto["bars"], knock_notes,
        ),
    }
    (OUT / "stage2_ablation_report.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
