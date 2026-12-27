"""Stage 4 (arrangement_nightly_v1): Isolated MIDI evaluation of Riff, Section Energy, and Solo on motif_dev + synthetic.

Strict isolation (NEVER mixes sectioning, riff, and mix changes in one experiment!):
1. Riff experiment (fixed section_energy=role_guided_v1, fixed tab_pick_v1):
     legacy vs phrase_answer_v1 vs phrase_answer_v2 (context-gated 4th-bar turnaround; no automatic every-4-bar fills!)
   Reports: bars 1-3 riff core preservation, variation count, skipped mid-section bar-4 count, bass-kick lock, lead space.
2. Section energy experiment (fixed riff=legacy, fixed tab_pick_v1):
     legacy (Mode E) vs role_guided_v1 vs role_guided_v2 (keeps chorus drum drive & bass-kick lock while restraining
     rhythm guitar crowding when lead is already dense on chorus/rise!).
   Reports per song on motif_dev 6 full songs: bar_activity_correlation, busy_lead_rhythm_density, chorus_drum_density,
   guitar_bass, bass_kick, root+maj/min, lead/tempo exact match.
3. Solo (`melodic_v2`) verification on motif_dev (songs with natural >=4-bar gaps) + synthetic (full solo & short 2-bar answer):
   Reports: lead_overlap=0, pitchwheel reset to 0, note durations, hanging/same-pitch overlap=0, band re-entry clearance,
   and short-answer zero backing re-segmentation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, tempo2bpm

from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import read_parts

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
CLEAN_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
MOTIF_DEV_MANIFEST = ROOT / "outputs/arrangement_dev/dev_selection.json"
SYNTH_24 = ROOT / "outputs/arrangement_audio_quality_v1/sources/synth_3section_metal_24bar.mid"
OUT = ROOT / "outputs/arrangement_nightly_v1/stage4_riff_energy_solo"
OUT.mkdir(parents=True, exist_ok=True)


def _overlap_f1(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def _measure_arrangement(notes, src_counts: np.ndarray, lead_notes: list[tuple[int, int, int]], bars: int, e_rep: dict) -> dict:
    rhy_steps = {n.step for n in notes if n.role == "rhythm"}
    bas_steps = {n.step for n in notes if n.role == "bass"}
    kick_steps = {n.step for n in notes if n.role == "drums" and n.pitch == sa.KICK}

    rhy_per_bar = np.zeros(bars, dtype=float)
    drum_per_bar = np.zeros(bars, dtype=float)
    all_backing_per_bar = np.zeros(bars, dtype=float)
    for n in notes:
        b = n.step // 16
        if 0 <= b < bars:
            if n.role == "rhythm":
                rhy_per_bar[b] += 1.0
                all_backing_per_bar[b] += 1.0
            elif n.role == "drums":
                drum_per_bar[b] += 1.0
                all_backing_per_bar[b] += 1.0
            elif n.role == "bass":
                all_backing_per_bar[b] += 1.0

    # Unique rhythm attack steps per bar (not multiplied by 3 power-chord strings)
    rhy_att_per_bar = np.zeros(bars, dtype=float)
    for st in rhy_steps:
        b = st // 16
        if 0 <= b < bars:
            rhy_att_per_bar[b] += 1.0

    lead_onsets_bar = np.zeros(bars, dtype=int)
    for p, _, d in lead_notes:
        if d > 0 and (p // 16) < bars:
            lead_onsets_bar[p // 16] += 1

    # Bar activity correlation vs source counts
    if np.std(src_counts) > 1e-6 and np.std(all_backing_per_bar) > 1e-6:
        act_corr = float(np.corrcoef(src_counts, all_backing_per_bar)[0, 1])
    else:
        act_corr = 0.0

    busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
    tiers = e_rep.get("tiers", ["mid"] * bars)
    high_busy_bars = [b for b in busy_bars if b < len(tiers) and tiers[b] == "high"]
    high_bars = [b for b in range(bars) if b < len(tiers) and tiers[b] == "high"]

    return {
        "bar_activity_corr": round(act_corr, 4),
        "guitar_bass_lock": round(_overlap_f1(rhy_steps, bas_steps), 4),
        "bass_kick_lock": round(_overlap_f1(bas_steps, kick_steps), 4),
        "busy_lead_rhy_attacks_per_bar": round(float(np.mean(rhy_att_per_bar[busy_bars])), 3) if busy_bars else None,
        "high_busy_rhy_attacks_per_bar": round(float(np.mean(rhy_att_per_bar[high_busy_bars])), 3) if high_busy_bars else None,
        "high_drum_events_per_bar": round(float(np.mean(drum_per_bar[high_bars])), 2) if high_bars else None,
        "n_busy_bars": len(busy_bars),
        "n_high_busy_bars": len(high_busy_bars),
        "phrase_answer_stops": int(e_rep.get("phrase_answer_stops", 0)),
        "phrase_answer_fills": int(e_rep.get("phrase_answer_fills", 0)),
        "phrase_answer_skipped_core_kept": int(e_rep.get("phrase_answer_skipped_core_kept", 0)),
        "phrase4_turnarounds": int(e_rep.get("phrase4_turnarounds", 0)),
        "role_guided_lead_space_bars": int(e_rep.get("role_guided_lead_space_bars", 0)),
        "role_guided_rise_bars": int(e_rep.get("role_guided_rise_bars", 0)),
        "role_guided_drop_bars": int(e_rep.get("role_guided_drop_bars", 0)),
    }


def _bars_1_to_3_core_match(ref_notes, cand_notes, sections: list[dict]) -> bool:
    """Verify rhythm guitar steps & pitches on bars 1-3 of every section block are 100% identical."""
    core_bars = set()
    for sec in sections:
        sb = int(sec["bars_one_based"][0]) - 1
        eb = int(sec["bars_one_based"][1])
        for b in range(sb, eb):
            if ((b - sb) % 4 != 3) and (b != eb - 1):
                core_bars.add(b)
    ref_sig = sorted((n.step, n.pitch, n.kind) for n in ref_notes if n.role == "rhythm" and (n.step // 16) in core_bars)
    cand_sig = sorted((n.step, n.pitch, n.kind) for n in cand_notes if n.role == "rhythm" and (n.step // 16) in core_bars)
    return ref_sig == cand_sig


def _verify_solo_midi(mid_path: Path, rep: dict, lead_notes: list[tuple[int, int, int]]) -> dict:
    """Inspect guitar_feature track in cover.mid for overlap, hanging notes, pitchwheel reset, and re-entry gap."""
    mid = MidiFile(mid_path)
    tpb = mid.ticks_per_beat
    tps = tpb // 4
    feat = [t for t in mid.tracks if t.name == "guitar_feature"]
    if not feat:
        return {"has_solo_track": False, "solo_notes": 0}
    tr = feat[0]
    active: dict[int, int] = {}
    same_pitch_overlaps = 0
    spans = []
    pw_vals = []
    tick = 0
    for ev in tr:
        tick += ev.time
        if ev.type == "pitchwheel":
            pw_vals.append((tick, ev.pitch))
        elif ev.type == "note_on" and ev.velocity > 0:
            if ev.note in active:
                same_pitch_overlaps += 1
            active[ev.note] = tick
        elif ev.type == "note_off" or (ev.type == "note_on" and ev.velocity == 0):
            if ev.note in active:
                st = active.pop(ev.note)
                spans.append((st, tick, ev.note))
    hanging = len(active)
    # Check overlap with lead notes
    lead_spans = [(p * tps, (p + d) * tps) for p, _, d in lead_notes if d > 0]
    lead_overlaps = 0
    for s0, s1, _ in spans:
        if any(s0 < l1 and l0 < s1 for l0, l1 in lead_spans):
            lead_overlaps += 1
    durs_steps = [(s1 - s0) / float(tps) for s0, s1, _ in spans]
    sw = rep.get("solo_window_one_based")
    reentry_gap_steps = None
    if sw and spans:
        win_end_tick = int(sw[1]) * 16 * tps
        reentry_gap_steps = round((win_end_tick - max(s1 for _, s1, _ in spans)) / float(tps), 2)
    return {
        "has_solo_track": True,
        "solo_notes": len(spans),
        "solo_window_one_based": sw,
        "lead_overlaps": lead_overlaps,
        "same_pitch_overlaps": same_pitch_overlaps,
        "hanging_notes": hanging,
        "pitchwheel_events": len(pw_vals),
        "pitchwheel_ends_at_zero": (pw_vals[-1][1] == 0) if pw_vals else True,
        "min_dur_steps": round(min(durs_steps), 2) if durs_steps else 0.0,
        "max_dur_steps": round(max(durs_steps), 2) if durs_steps else 0.0,
        "reentry_clearance_steps": reentry_gap_steps,
    }


def _make_short_answer_synthetic(path: Path) -> None:
    """Create an 8-bar synthetic MIDI with ONLY a 2-bar lead gap (bars 5-6 -> short guitar answer, no 4-bar solo)."""
    mid = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=500000, time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    lead_tr = MidiTrack([MetaMessage("track_name", name="lead", time=0)])
    rhy_tr = MidiTrack([MetaMessage("track_name", name="guitar", time=0)])
    l_notes = [
        (0, 64, 4), (4, 67, 4), (8, 71, 4), (12, 67, 4),
        (16, 62, 4), (20, 67, 4), (24, 71, 4), (28, 69, 4),
        (32, 64, 4), (36, 67, 4), (40, 71, 4), (44, 74, 4),
        (48, 72, 8), (56, 71, 8),
        # Bars 5-6 (steps 64..95): 2-bar natural lead gap!
        (96, 64, 4), (100, 67, 4), (104, 71, 4), (108, 67, 4),
        (112, 64, 12),
    ]
    r_notes = [(b * 16 + p, 40, 4) for b in range(8) for p in (0, 4, 8, 12)]
    for tr, ns, ch in [(lead_tr, l_notes, 0), (rhy_tr, r_notes, 1)]:
        evs = []
        for pos, pt, dur in ns:
            evs.append((pos * 120, Message("note_on", note=pt, velocity=96, channel=ch)))
            evs.append(((pos + dur) * 120, Message("note_off", note=pt, velocity=0, channel=ch)))
        evs.sort(key=lambda x: x[0])
        prev = 0
        for tick, msg in evs:
            tr.append(msg.copy(time=tick - prev))
            prev = tick
    mid.tracks.extend([t0, lead_tr, rhy_tr])
    mid.save(path)


def main() -> None:
    from run_section_energy_eval_v1 import MOTIF_DEV_6
    planner = band_cover.load_planner(CLEAN_CKPT)

    # Add original synth_24 as well!
    dev_entries = []
    for entry in MOTIF_DEV_6:
        mp = Path(entry["path"])
        if mp.is_file():
            dev_entries.append({"label": entry.get("label") or entry.get("tag") or mp.stem, "path": mp, "kind": "motif_dev"})
    dev_entries.append({"label": "synth_3section_metal_24bar", "path": SYNTH_24, "kind": "synthetic"})

    energy_rows = []
    riff_rows = []
    solo_rows = []

    for item in dev_entries:
        label = item["label"]
        mp = item["path"]
        raw = mp.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lead_key = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lead_key])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)

        harmony, groove = band_cover.plan(planner, win_lead, bars, "metal")
        role_events = band_cover.arrange(win_lead, harmony, groove, "metal", thresholds=planner.groove_thresholds)
        a_notes = sa.to_notes(role_events)
        win_parts = sa.slice_parts(parts, 0, bars)
        chords = source_harmony(src_mid, win_parts, lead_key, bars * 2, use_markers=True)
        bar_cnts = sa.bar_activity(win_parts, lead_key, bars)
        levels, flat = sa.activity_levels(bar_cnts, full_song=True)
        lead_bars = sa.lead_activity(win_lead, bars)

        # --- EXPERIMENT 1: SECTION ENERGY ISOLATION (riff=legacy fixed!) ---
        e_modes = {}
        for se_mode in ("legacy", "role_guided_v1", "role_guided_v2"):
            ns, er = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
                full_song=True, counts=bar_cnts,
                guitar_articulation="tab_pick_v1", riff_phrase_mode="legacy",
                section_energy_mode=se_mode, harmony_color_mode="color_layer_v1",
                window_parts=win_parts, lead_key=lead_key,
            )
            e_modes[se_mode] = _measure_arrangement(ns, bar_cnts, win_lead, bars, er)
        energy_rows.append({"song": label, "kind": item["kind"], "bars": bars, **e_modes})

        # --- EXPERIMENT 2: RIFF PHRASE ISOLATION (section_energy=role_guided_v1 fixed!) ---
        r_modes = {}
        r_notes_map = {}
        r_reps_map = {}
        for rp_mode in ("legacy", "phrase_answer_v1", "phrase_answer_v2"):
            ns, er = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
                full_song=True, counts=bar_cnts,
                guitar_articulation="tab_pick_v1", riff_phrase_mode=rp_mode,
                section_energy_mode="role_guided_v1", harmony_color_mode="color_layer_v1",
                window_parts=win_parts, lead_key=lead_key,
            )
            r_notes_map[rp_mode] = ns
            r_reps_map[rp_mode] = er
            m = _measure_arrangement(ns, bar_cnts, win_lead, bars, er)
            if rp_mode != "legacy":
                m["bars_1_to_3_core_exact_match"] = _bars_1_to_3_core_match(
                    r_notes_map["legacy"], ns, r_reps_map["legacy"].get("sections", [])
                )
            r_modes[rp_mode] = m
        riff_rows.append({"song": label, "kind": item["kind"], "bars": bars, **r_modes})

        # --- EXPERIMENT 3: SOLO (melodic_v2) VERIFICATION ---
        s_mid = OUT / f"solo_check_{label.replace(' ', '_')[:28]}.mid"
        s_rep = band_cover.write_source_aware_cover(
            s_mid, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
            guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v2",
            harmony_color_mode="color_layer_v1",
        )
        solo_rows.append({"song": label, "kind": item["kind"], "bars": bars, **_verify_solo_midi(s_mid, s_rep, win_lead)})

    # Short-answer synthetic check (must NOT re-segment backing!)
    short_in = OUT / "synth_short_answer_8bar.mid"
    _make_short_answer_synthetic(short_in)
    sparts = read_parts(short_in.read_bytes())
    smid = MidiFile(short_in)
    slead_k = band_cover.select_lead_key(sparts, 1)
    slead = monophonic(sparts[slead_k])
    m_nosolo = OUT / "short_ans_nosolo.mid"
    m_solo = OUT / "short_ans_with_melodic_v2.mid"
    rep_no = band_cover.write_source_aware_cover(
        m_nosolo, planner, smid, sparts, slead_k, slead, 8, 120, "metal",
        mode="E", full_song=True, add_solo=False, solo_mode="melodic_v2",
        guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v2",
        harmony_color_mode="color_layer_v1",
    )
    rep_yes = band_cover.write_source_aware_cover(
        m_solo, planner, smid, sparts, slead_k, slead, 8, 120, "metal",
        mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
        guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v2",
        harmony_color_mode="color_layer_v1",
    )
    # Check backing tracks (bass, rhythm, drums, lead) are 100% identical when short answer fires!
    def _track_sig(path: Path, names: tuple[str, ...]):
        m = MidiFile(path)
        return {t.name: [(e.type, getattr(e, "note", None), getattr(e, "velocity", None), e.time) for e in t] for t in m.tracks if t.name in names}

    short_backing_identical = _track_sig(m_nosolo, ("lead", "bass", "rhythm", "drums")) == _track_sig(m_solo, ("lead", "bass", "rhythm", "drums"))
    short_check = {
        "short_answer_fired": rep_yes["solo_notes"] > 0,
        "solo_window_one_based": rep_yes["solo_window_one_based"],
        "backing_tracks_100pct_unchanged": short_backing_identical,
        **_verify_solo_midi(m_solo, rep_yes, slead),
    }

    # Aggregate motif_dev means (excluding synthetic from motif_dev averages)
    md_e = [r for r in energy_rows if r["kind"] == "motif_dev"]
    md_r = [r for r in riff_rows if r["kind"] == "motif_dev"]

    def _avg(rows, mode, key):
        vals = [r[mode][key] for r in rows if r[mode].get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "energy_motif_dev_avg": {
            m: {
                "bar_activity_corr": _avg(md_e, m, "bar_activity_corr"),
                "busy_lead_rhy_attacks_per_bar": _avg(md_e, m, "busy_lead_rhy_attacks_per_bar"),
                "high_busy_rhy_attacks_per_bar": _avg(md_e, m, "high_busy_rhy_attacks_per_bar"),
                "high_drum_events_per_bar": _avg(md_e, m, "high_drum_events_per_bar"),
                "guitar_bass_lock": _avg(md_e, m, "guitar_bass_lock"),
                "bass_kick_lock": _avg(md_e, m, "bass_kick_lock"),
            }
            for m in ("legacy", "role_guided_v1", "role_guided_v2")
        },
        "riff_motif_dev_avg": {
            m: {
                "bar_activity_corr": _avg(md_r, m, "bar_activity_corr"),
                "busy_lead_rhy_attacks_per_bar": _avg(md_r, m, "busy_lead_rhy_attacks_per_bar"),
                "guitar_bass_lock": _avg(md_r, m, "guitar_bass_lock"),
                "bass_kick_lock": _avg(md_r, m, "bass_kick_lock"),
                "total_turnarounds": sum(r[m]["phrase4_turnarounds"] for r in md_r),
                "total_stops": sum(r[m]["phrase_answer_stops"] for r in md_r),
                "total_fills": sum(r[m]["phrase_answer_fills"] for r in md_r),
                "total_skipped_core_kept": sum(r[m]["phrase_answer_skipped_core_kept"] for r in md_r),
                "all_bars_1_to_3_core_exact": all(r[m].get("bars_1_to_3_core_exact_match", True) for r in md_r),
            }
            for m in ("legacy", "phrase_answer_v1", "phrase_answer_v2")
        },
        "energy_per_song": energy_rows,
        "riff_per_song": riff_rows,
        "solo_verification": solo_rows,
        "short_answer_verification": short_check,
    }
    (OUT / "stage4_riff_energy_solo_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== STAGE 4 SUMMARY ===")
    print("ENERGY (motif_dev avg):", json.dumps(summary["energy_motif_dev_avg"], indent=2))
    print("RIFF (motif_dev avg):", json.dumps(summary["riff_motif_dev_avg"], indent=2))
    print("SHORT ANSWER:", json.dumps(short_check, indent=2))
    print("SOLO CHECKS:", json.dumps([
        {k: s[k] for k in ("song", "has_solo_track", "solo_notes", "lead_overlaps", "hanging_notes", "pitchwheel_ends_at_zero", "reentry_clearance_steps") if k in s}
        for s in solo_rows
    ], indent=2))


if __name__ == "__main__":
    main()
