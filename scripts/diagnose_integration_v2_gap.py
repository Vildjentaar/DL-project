"""Stage 1 Diagnosis: 70/70 (screened_eval_full) vs 28/70 (arrangement_integration_eval_v1).

Inspects:
- Commands, runner inputs, MIDI hashes, windows, and reference generation in screened_eval_full vs integration_eval_v1.
- All 34 skipped_parse_or_runtime groups: exact time_signature events (tick, beat, num/den, position relative to approved 8-bar window & song note span), midi.type, pitched tracks.
- All 8 skipped_empty_lead_window groups: full-song lead selected by select_lead_key, all tracks active inside the approved 8-bar window, and the motif source track from screened_eval_full report.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from mido import MidiFile

from songgen.cover import band_cover
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PKG = P / "screened_eval_handoff/screened_eval_handoff"
FULL_EVAL = H / "outputs/screened_eval_full"
V1_EVAL = H / "outputs/arrangement_integration_eval_v1"
OUT = H / "outputs/arrangement_integration_eval_v2"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_full_eval_reports() -> dict[str, tuple[Path, dict]]:
    found = {}
    for sub in ("pilot_rerun", "remaining"):
        for rpt in sorted((FULL_EVAL / sub / "groups").glob("*/report.json")):
            data = json.loads(rpt.read_text(encoding="utf-8"))
            for rec in data["records"]:
                found[rec["group_key"]] = (rpt.parent, rec)
    return found


def inspect_time_signatures(mid: MidiFile, start_bar: int, bars: int) -> dict:
    tpb = mid.ticks_per_beat
    win_start_tick = (start_bar - 1) * 4 * tpb
    win_end_tick = win_start_tick + bars * 4 * tpb

    # Find last note tick across all tracks
    last_note_tick = 0
    first_note_tick = None
    pitched_notes_total = 0
    for tr in mid.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if first_note_tick is None or tick < first_note_tick:
                    first_note_tick = tick
                if tick > last_note_tick:
                    last_note_tick = tick
                if msg.channel != 9:
                    pitched_notes_total += 1

    ts_events = []
    for ti, tr in enumerate(mid.tracks):
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "time_signature":
                ts_events.append({
                    "track": ti,
                    "tick": tick,
                    "beat": round(tick / tpb, 3),
                    "meter": f"{msg.numerator}/{msg.denominator}",
                    "num": msg.numerator,
                    "den": msg.denominator,
                })
    ts_events.sort(key=lambda e: (e["tick"], e["track"]))

    # Deduplicate simultaneous identical time_signature events across tracks
    unique_timeline = []
    for ev in ts_events:
        if not unique_timeline or (unique_timeline[-1]["tick"] != ev["tick"] or unique_timeline[-1]["meter"] != ev["meter"]):
            unique_timeline.append(ev)

    distinct_meters = sorted({e["meter"] for e in ts_events})
    non_44 = [e for e in unique_timeline if e["meter"] != "4/4"]

    # Determine active meter at every tick, specifically before/during/after the 8-bar 4/4-tick window
    non_44_before_win = [e for e in non_44 if e["tick"] < win_start_tick]
    non_44_in_win = [e for e in non_44 if win_start_tick <= e["tick"] < win_end_tick]
    non_44_after_win = [e for e in non_44 if e["tick"] >= win_end_tick]
    non_44_after_last_note = [e for e in non_44 if e["tick"] >= last_note_tick]

    # Check meter active at win_start_tick and the start tick of that 4/4 segment
    meter_at_win_start = "4/4"
    segment_start_tick = 0
    for ev in unique_timeline:
        if ev["tick"] <= win_start_tick:
            if ev["meter"] != meter_at_win_start:
                segment_start_tick = ev["tick"]
            meter_at_win_start = ev["meter"]
        else:
            break
    bar_ticks = 4 * tpb
    downbeat_offset_ticks = (win_start_tick - segment_start_tick) % bar_ticks if meter_at_win_start == "4/4" else None

    # Check if there is any non-4/4 time with actual duration before win_end_tick
    # (i.e. not a zero-tick overwritten meta at tick 0)
    effective_changes = []
    for i, ev in enumerate(unique_timeline):
        next_tick = unique_timeline[i + 1]["tick"] if i + 1 < len(unique_timeline) else max(last_note_tick + 1, ev["tick"] + 1)
        if next_tick > ev["tick"]:
            effective_changes.append({**ev, "end_tick": next_tick})

    eff_non_44 = [e for e in effective_changes if e["meter"] != "4/4"]
    eff_non_44_before_win_end = [e for e in eff_non_44 if e["tick"] < win_end_tick]
    eff_non_44_active_before_notes_end = [e for e in eff_non_44 if e["tick"] < last_note_tick]

    if mid.type == 2 or tpb < 1:
        category = "unsupported_midi_type_or_tpb"
    elif pitched_notes_total == 0:
        category = "no_pitched_notes"
    elif not non_44:
        category = "4_4_but_other_parse_error"
    elif not eff_non_44_active_before_notes_end:
        category = "redundant_or_trailing_meta_event"
    elif len(distinct_meters) == 1 and distinct_meters[0] != "4/4":
        category = "constant_non_4_4"
    elif not eff_non_44_before_win_end:
        category = "genuine_meter_change_after_window_only"
    elif meter_at_win_start == "4/4" and not non_44_in_win:
        if downbeat_offset_ticks == 0:
            category = "genuine_meter_change_before_window_aligned_4_4"
        else:
            category = "genuine_meter_change_before_window_misaligned_downbeat"
    else:
        category = "genuine_meter_change_in_or_spanning_window"

    return {
        "midi_type": mid.type,
        "ticks_per_beat": tpb,
        "pitched_notes_total": pitched_notes_total,
        "first_note_tick": first_note_tick,
        "last_note_tick": last_note_tick,
        "win_start_tick": win_start_tick,
        "win_end_tick": win_end_tick,
        "distinct_meters": distinct_meters,
        "n_ts_events": len(ts_events),
        "unique_ts_timeline": unique_timeline[:16],
        "meter_at_win_start": meter_at_win_start,
        "downbeat_offset_ticks": downbeat_offset_ticks,
        "n_non_44_before_win": len(non_44_before_win),
        "n_non_44_in_win": len(non_44_in_win),
        "n_non_44_after_win": len(non_44_after_win),
        "n_non_44_after_last_note": len(non_44_after_last_note),
        "category": category,
    }


def inspect_empty_lead_window(src_path: Path, start_bar: int, bars: int, full_rec: dict) -> dict:
    raw = src_path.read_bytes()
    parts = read_parts(raw)
    lead_key = band_cover.select_lead_key(parts, None)
    start_step = (start_bar - 1) * 16
    end_step = start_step + bars * 16

    # Check motif source_note_ids from screened_eval_full
    motif_note_ids = full_rec.get("motif", {}).get("source_note_ids", [])
    motif_tracks = sorted({int(nid.split(":")[0][1:]) for nid in motif_note_ids if nid.startswith("t") and ":" in nid})

    active_melodic = []
    active_bass = []
    active_drums = []
    for k, notes in parts.items():
        ti, ch, prog, name = k
        w_notes = [(pos - start_step, p, min(d, end_step - pos)) for pos, p, d in notes if start_step <= pos < end_step]
        if not w_notes:
            continue
        mono_ratio = len({n[0] for n in w_notes}) / len(w_notes)
        info = {
            "track": ti, "channel": ch, "program": prog, "name": name,
            "window_notes": len(w_notes), "song_notes": len(notes),
            "mono_ratio": round(mono_ratio, 3),
            "is_motif_track": ti in motif_tracks,
        }
        if ch == 9:
            active_drums.append(info)
        elif 32 <= prog <= 39:
            active_bass.append(info)
        else:
            active_melodic.append(info)

    active_melodic.sort(key=lambda x: (-x["window_notes"], x["track"]))

    if active_melodic:
        if any(x["is_motif_track"] for x in active_melodic):
            category = "wrong_lead_track_selected_motif_track_active"
        else:
            category = "wrong_lead_track_selected_other_melodic_active"
    elif active_bass or active_drums:
        category = "genuinely_no_melodic_only_bass_or_drums"
    else:
        category = "completely_empty_window"

    return {
        "selected_full_song_lead": {
            "track": lead_key[0], "channel": lead_key[1], "program": lead_key[2],
            "name": lead_key[3], "song_notes": len(parts[lead_key]), "window_notes": 0,
        },
        "screened_eval_motif_tracks": motif_tracks,
        "active_melodic_tracks_in_window": active_melodic,
        "active_bass_tracks_in_window": active_bass,
        "active_drum_tracks_in_window": active_drums,
        "category": category,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}
    with (V1_EVAL / "coverage_status.csv").open(encoding="utf-8-sig", newline="") as f:
        v1_status = list(csv.DictReader(f))
    full_reports = load_full_eval_reports()
    prev_scores = json.loads((FULL_EVAL / "scores/paired_scores.json").read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    # 1. Verify screened_eval_full vs screened_eval_handoff hashes for all 70 groups
    hash_check = {
        "n_manifest": len(manifest),
        "n_full_eval_reports": len(full_reports),
        "source_mid_matches_handoff_sha256": 0,
        "restored_ref_exists": 0,
        "restored_ref_always_4_4": 0,
        "mismatches": [],
    }
    for gk, mrow in manifest.items():
        safe = gk.replace(":", "_")
        gdir, rec = full_reports[gk]
        src_copy = gdir / f"{safe}.source.mid"
        handoff_src = PKG / mrow["midi_file"]
        ref_restored = FULL_EVAL / "scores/restored_reference" / f"{safe}.reference_restored.mid"
        if src_copy.is_file() and sha256_file(src_copy) == mrow["source_midi_sha256"]:
            hash_check["source_mid_matches_handoff_sha256"] += 1
        else:
            hash_check["mismatches"].append(gk)
        if ref_restored.is_file():
            hash_check["restored_ref_exists"] += 1
            rmid = MidiFile(ref_restored)
            rts = [(m.numerator, m.denominator) for tr in rmid.tracks for m in tr if m.type == "time_signature"]
            if rts == [(4, 4)]:
                hash_check["restored_ref_always_4_4"] += 1

    # 2. Diagnose all 42 skipped groups
    diag_rows = []
    detailed = []
    cat_counts = Counter()

    for srow in v1_status:
        if srow["status"] == "evaluated":
            continue
        gk = srow["group_key"]
        mrow = manifest[gk]
        src_path = PKG / mrow["midi_file"]
        win = win_by_group[gk]
        start_bar, bars = int(win["start_bar"]), int(win["bars"])
        _, full_rec = full_reports[gk]

        if srow["status"] == "skipped_parse_or_runtime":
            mid = MidiFile(src_path)
            info = inspect_time_signatures(mid, start_bar, bars)
            cat = info["category"]
            cat_counts[f"parse:{cat}"] += 1
            detail_str = (
                f"meters={info['distinct_meters']}; win=bars {start_bar}-{start_bar+bars-1}; "
                f"at_win_start={info['meter_at_win_start']}; "
                f"non44(before={info['n_non_44_before_win']},in={info['n_non_44_in_win']},"
                f"after={info['n_non_44_after_win']},after_last_note={info['n_non_44_after_last_note']})"
            )
            diag_rows.append({
                "group_key": gk,
                "partition": srow["partition"],
                "artist": srow["artist"],
                "title": srow["title"],
                "v1_status": srow["status"],
                "window_start_bar": start_bar,
                "window_bars": bars,
                "diagnosis_category": cat,
                "distinct_meters": "|".join(info["distinct_meters"]),
                "details": detail_str,
            })
            detailed.append({"group_key": gk, "v1_status": srow["status"], "window": win, "analysis": info})
        elif srow["status"] == "skipped_empty_lead_window":
            info = inspect_empty_lead_window(src_path, start_bar, bars, full_rec)
            cat = info["category"]
            cat_counts[f"empty_lead:{cat}"] += 1
            sel = info["selected_full_song_lead"]
            mel_desc = ", ".join(
                f"t{m['track']}(ch{m['channel']},p{m['program']},n={m['window_notes']}{'*motif' if m['is_motif_track'] else ''})"
                for m in info["active_melodic_tracks_in_window"][:4]
            )
            detail_str = (
                f"full_song_lead=t{sel['track']}(p{sel['program']},name='{sel['name']}',song_n={sel['song_notes']},win_n=0); "
                f"motif_tracks={info['screened_eval_motif_tracks']}; "
                f"active_melodic_in_win=[{mel_desc}]; "
                f"active_bass={len(info['active_bass_tracks_in_window'])}; active_drums={len(info['active_drum_tracks_in_window'])}"
            )
            diag_rows.append({
                "group_key": gk,
                "partition": srow["partition"],
                "artist": srow["artist"],
                "title": srow["title"],
                "v1_status": srow["status"],
                "window_start_bar": start_bar,
                "window_bars": bars,
                "diagnosis_category": cat,
                "distinct_meters": "4/4",
                "details": detail_str,
            })
            detailed.append({"group_key": gk, "v1_status": srow["status"], "window": win, "analysis": info})

    with (OUT / "gap_diagnosis_42.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)

    summary = {
        "screened_eval_full_verification": hash_check,
        "v1_counts": dict(Counter(r["status"] for r in v1_status)),
        "skipped_42_category_counts": dict(cat_counts),
        "detailed_42": detailed,
    }
    (OUT / "gap_diagnosis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== SCREENED_EVAL_FULL HASH & REFERENCE CHECK ===")
    print(json.dumps(hash_check, indent=2))
    print("\n=== 42 SKIPPED GROUPS BY CATEGORY ===")
    for k, v in sorted(cat_counts.items()):
        print(f"  {k}: {v}")
    print("\n=== SAMPLE PER CATEGORY ===")
    seen = set()
    for r in diag_rows:
        if r["diagnosis_category"] not in seen:
            seen.add(r["diagnosis_category"])
            print(f"  [{r['diagnosis_category']}] {r['group_key']} ({r['artist']} - {r['title']}): {r['details']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
