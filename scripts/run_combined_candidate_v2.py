"""Stage 4: Combined Candidate Validation on motif_dev (6 full songs + 18 windows + short-answer check),
followed by ONE frozen regression check on the 48 screened groups (v2 final set remains CLOSED).
Zero MP3/WAV rendering, zero tuning on screened groups, defaults untouched.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from audit_sections_harmony_accent_v1 import MOTIF_DEV_6, per_role_bar_activity
from prepare_screened_bundle import generated_spec, restore_reference
from run_integration_eval_v1 import (
    CLEAN_CKPT,
    EXPECTED_CLEAN_SHA,
    H,
    METRICS,
    PKG,
    PREV_SCORES,
    sha256_file,
    summarize_paired,
)
from run_section_energy_eval_v1 import (
    V2_OUT,
    extract_role_events_simple,
    symbolic_arrangement_metrics,
)
from run_v3_symbolic_evaluation import symbolic_midi_check
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts, read_parts_for_window
from songgen.cover.velocity_accent import load_velocity_models

OUT = H / "outputs/arrangement_quality_v2/combined_eval"
H1_CKPT = H / "outputs/arrangement_quality_v2/harmony_pilot/band_planner_clean_v2_h1_harmony.pt"
VEL_CKPT = H / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"


def mean_role_vel_on_bars(mid_path: Path, role_name: str, bar_indices: set[int]) -> float | None:
    if not bar_indices:
        return None
    evs = extract_role_events_simple(mid_path, role_name)
    tpb = MidiFile(mid_path).ticks_per_beat
    bar_ticks = 4 * tpb
    vels = [v for t0, _, _, v in evs if (t0 // bar_ticks) in bar_indices]
    return round(float(np.mean(vels)), 2) if vels else None


def check_short_guitar_answer_regression(planner, vel_ckpt) -> dict:
    """Build a synthetic 12-bar MIDI with a 2-bar lead gap (bars 5-6, NO 4-bar gap) and verify short_2bar_answer."""
    sdir = OUT / "short_answer_regression"
    sdir.mkdir(parents=True, exist_ok=True)
    src_path = sdir / "synth_short_answer_12bar.mid"
    mid = MidiFile(ticks_per_beat=480)
    t0 = MidiTrack()
    t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0))
    mid.tracks.append(t0)

    # Lead active on bars 1-4 and bars 7-12, empty on bars 5-6 (2-bar natural gap!)
    tl = MidiTrack()
    tl.name = "lead"
    tl.append(Message("program_change", channel=0, program=52, time=0))
    ev_l = []
    for b in list(range(0, 4)) + list(range(6, 12)):
        for st, p in ((0, 69), (4, 72), (8, 76), (12, 74)):
            t = (b * 16 + st) * 120
            ev_l.append((t, 1, Message("note_on", channel=0, note=p, velocity=96)))
            ev_l.append((t + 360, 0, Message("note_off", channel=0, note=p, velocity=0)))
    prev = 0
    for tk, _, m in sorted(ev_l, key=lambda x: (x[0], x[1])):
        tl.append(m.copy(time=tk - prev))
        prev = tk
    mid.tracks.append(tl)

    # Backing A minor chord track on all 12 bars
    tb = MidiTrack()
    tb.name = "piano"
    tb.append(Message("program_change", channel=1, program=0, time=0))
    ev_b = []
    for b in range(12):
        for st in (0, 8):
            t = (b * 16 + st) * 120
            for p in (45, 57, 60, 64):
                ev_b.append((t, 1, Message("note_on", channel=1, note=p, velocity=86)))
                ev_b.append((t + 720, 0, Message("note_off", channel=1, note=p, velocity=0)))
    prev = 0
    for tk, _, m in sorted(ev_b, key=lambda x: (x[0], x[1])):
        tb.append(m.copy(time=tk - prev))
        prev = tk
    mid.tracks.append(tb)
    mid.save(src_path)

    raw = src_path.read_bytes()
    parts = read_parts(raw)
    lead_key = band_cover.select_lead_key(parts, None)
    all_lead = monophonic(parts[lead_key])
    src_mid = MidiFile(src_path)

    mid_no_solo = sdir / "cand_no_solo.mid"
    mid_with_solo = sdir / "cand_with_short_answer.mid"
    meta_no = band_cover.write_source_aware_cover(
        mid_no_solo, planner, src_mid, parts, lead_key, all_lead, 12, 120, "metal",
        mode="E", start_bar=1, use_markers=False, full_song=True,
        add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
        guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
        harmony_color_mode="color_layer_v1", velocity_model_checkpoint=vel_ckpt,
    )
    meta_yes = band_cover.write_source_aware_cover(
        mid_with_solo, planner, src_mid, parts, lead_key, all_lead, 12, 120, "metal",
        mode="E", start_bar=1, use_markers=False, full_song=True,
        add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
        guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
        harmony_color_mode="color_layer_v1", velocity_model_checkpoint=vel_ckpt,
    )
    sym = symbolic_midi_check(mid_with_solo, src_path, lead_key, 1, 12)
    accompaniment_identical = all(
        extract_role_events_simple(mid_no_solo, r) == extract_role_events_simple(mid_with_solo, r)
        for r in ("lead", "bass", "rhythm", "drums", "harmony_color")
    )
    solo_evs = extract_role_events_simple(mid_with_solo, "guitar_feature")
    return {
        "short_answer_triggered": bool(meta_yes.get("solo_notes", 0) > 0),
        "solo_notes": int(meta_yes.get("solo_notes", 0)),
        "solo_event_count": len(solo_evs),
        "solo_window": meta_yes.get("solo_window"),
        "accompaniment_100pct_unchanged": accompaniment_identical,
        "lead_exact_match": sym["lead_exact_match"],
        "tempo_exact_match": sym["tempo_map_exact_match"],
        "overlaps": sym["same_pitch_overlaps_non_lead"],
        "dangling_notes": sym["dangling_unclosed_notes"],
    }


def eval_motif_dev_variant(name: str, planner, vel_ckpt, *, is_control: bool) -> dict:
    vdir = OUT / f"motif_dev_{name}"
    vdir.mkdir(parents=True, exist_ok=True)
    art = "legacy" if is_control else "articulated_v1"
    eng = "legacy" if is_control else "role_guided_v1"
    hcm = "legacy" if is_control else "color_layer_v1"
    vc = None if is_control else vel_ckpt

    full_rows = []
    win_rows = []

    for song in MOTIF_DEV_6:
        tag = song["tag"]
        src_path = song["path"]
        raw = src_path.read_bytes()
        parts = read_parts(raw)
        lead_key = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lead_key])
        bars = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

        sdir = vdir / f"full_{tag}"
        sdir.mkdir(parents=True, exist_ok=True)
        out_mid = sdir / f"{name}.mid"
        ref_mid = sdir / "reference_restored.mid"

        meta = band_cover.write_source_aware_cover(
            out_mid, planner, src_mid, parts, lead_key, all_lead, bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation=art, section_energy_mode=eng,
            harmony_color_mode=hcm, velocity_model_checkpoint=vc,
        )
        g_tracks, _ = restore_reference(src_path, ref_mid, 1, bars)
        case = {
            "id": tag, "bars": bars, "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": g_tracks},
            "rule_based": generated_spec(out_mid),
            "learned": generated_spec(out_mid),
        }
        sc = score_case(sdir, case)["conditions"]["learned"]
        m_arr = symbolic_arrangement_metrics(parts, lead_key, out_mid, 1, bars)
        sym = symbolic_midi_check(out_mid, src_path, lead_key, 1, bars)

        # Explicitly check busy-lead guitar density & velocity on ENERGY RISE bars!
        src_ra = per_role_bar_activity(sa.slice_parts(parts, 0, bars), lead_key, bars)
        sb = src_ra["total_backing"]
        rise_busy_bars = {
            b for b in range(1, bars)
            if sb[b - 1] > 0 and sb[b] >= 1.25 * sb[b - 1] and src_ra["lead"][b] >= 5
        }
        busy_lead_bars = {b for b in range(bars) if src_ra["lead"][b] >= 5}
        gen_parts = read_parts(out_mid.read_bytes())
        gen_ra = per_role_bar_activity(gen_parts, next((k for k in gen_parts if k[3] == "lead"), None), bars)
        rise_busy_g_dens = round(float(np.mean([gen_ra["harmony"][b] for b in rise_busy_bars])), 2) if rise_busy_bars else None
        busy_lead_rhy_vel = mean_role_vel_on_bars(out_mid, "rhythm", busy_lead_bars)
        busy_lead_lead_vel = mean_role_vel_on_bars(out_mid, "lead", busy_lead_bars)
        rise_busy_rhy_vel = mean_role_vel_on_bars(out_mid, "rhythm", rise_busy_bars)

        full_rows.append({
            "tag": tag, "artist": song["artist"], "title": song["title"], "bars": bars,
            "mid_path": str(out_mid),
            "lead_exact_match": sym["lead_exact_match"],
            "tempo_exact_match": sym["tempo_map_exact_match"],
            "overlaps": sym["same_pitch_overlaps_non_lead"],
            "dangling_notes": sym["dangling_unclosed_notes"],
            "solo_notes": int(meta.get("solo_notes", 0)),
            "harmony_color_notes": int(meta["edits"].get("harmony_color_notes_added", 0)),
            "root_accuracy": sc["root_accuracy"],
            "root_and_major_minor": sc["root_and_major_minor_accuracy"],
            "bar_activity_corr_scorer": sc["bar_activity_correlation"],
            "accent_f1": sc["accent_f1"],
            "total_backing_corr": m_arr["role_activity_corr"]["total_backing"],
            "rise_drop_dir_acc": m_arr["rise_drop"]["direction_acc"],
            "guitar_bass_overlap": m_arr["guitar_bass_overlap"],
            "bass_kick_overlap": m_arr["bass_kick_overlap"],
            "lead_busy_guitar_density": m_arr["lead_busy_guitar_density"],
            "rise_busy_lead_bars": len(rise_busy_bars),
            "rise_busy_guitar_density": rise_busy_g_dens,
            "busy_lead_rhy_vel": busy_lead_rhy_vel,
            "busy_lead_lead_vel": busy_lead_lead_vel,
            "rise_busy_rhy_vel": rise_busy_rhy_vel,
        })

        # 3 windows of 8 bars per motif_dev song (18 windows total)
        for sb_bar in (1, max(9, bars // 3), max(17, (2 * bars) // 3)):
            if sb_bar + 7 > bars:
                continue
            lkey_w, _ = band_cover.select_lead_key_for_window(parts, None, sb_bar, 8)
            al_w = monophonic(parts[lkey_w])
            s0 = (sb_bar - 1) * 16
            w_lead = [(p - s0, pt, min(d, s0 + 128 - p)) for p, pt, d in al_w if s0 <= p < s0 + 128]
            if not w_lead:
                continue
            wdir = vdir / f"win_{tag}_b{sb_bar}_{sb_bar+7}"
            wdir.mkdir(parents=True, exist_ok=True)
            w_mid = wdir / f"{name}.mid"
            w_ref = wdir / "reference_restored.mid"
            band_cover.write_source_aware_cover(
                w_mid, planner, src_mid, parts, lkey_w, w_lead, 8, tempo, "metal",
                mode="E", start_bar=sb_bar, use_markers=False, full_song=False,
                add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                guitar_articulation=art, section_energy_mode=eng,
                harmony_color_mode=hcm, velocity_model_checkpoint=vc,
            )
            g_tr_w, _ = restore_reference(src_path, w_ref, sb_bar, 8)
            wcase = {
                "id": f"{tag}_b{sb_bar}", "bars": 8, "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(w_ref), "lead_tracks": [], "riff_tracks": g_tr_w},
                "rule_based": generated_spec(w_mid),
                "learned": generated_spec(w_mid),
            }
            wsc = score_case(wdir, wcase)["conditions"]["learned"]
            wm = symbolic_arrangement_metrics(parts, lkey_w, w_mid, sb_bar, 8)
            win_rows.append({
                "id": f"{tag}_b{sb_bar}_{sb_bar+7}",
                "root_accuracy": wsc["root_accuracy"],
                "root_and_major_minor": wsc["root_and_major_minor_accuracy"],
                "bar_activity_correlation": wsc["bar_activity_correlation"],
                "accent_f1": wsc["accent_f1"],
                "riff_repeat_f1": wsc["riff_consistency"]["mean_f1"],
                "guitar_bass_overlap": wm["guitar_bass_overlap"],
                "bass_kick_overlap": wm["bass_kick_overlap"],
                "rise_drop_dir_acc": wm["rise_drop"]["direction_acc"],
            })

    def m_avg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "name": name,
        "full_summary": {
            "n_songs": len(full_rows),
            "lead_exact": f"{sum(r['lead_exact_match'] for r in full_rows)}/{len(full_rows)}",
            "tempo_exact": f"{sum(r['tempo_exact_match'] for r in full_rows)}/{len(full_rows)}",
            "overlaps_total": sum(r["overlaps"] for r in full_rows),
            "dangling_total": sum(r["dangling_notes"] for r in full_rows),
            "root_accuracy": m_avg(full_rows, "root_accuracy"),
            "root_and_major_minor": m_avg(full_rows, "root_and_major_minor"),
            "total_backing_corr": m_avg(full_rows, "total_backing_corr"),
            "bar_activity_corr_scorer": m_avg(full_rows, "bar_activity_corr_scorer"),
            "rise_drop_dir_acc": m_avg(full_rows, "rise_drop_dir_acc"),
            "accent_f1": m_avg(full_rows, "accent_f1"),
            "guitar_bass_overlap": m_avg(full_rows, "guitar_bass_overlap"),
            "bass_kick_overlap": m_avg(full_rows, "bass_kick_overlap"),
            "lead_busy_guitar_density": m_avg(full_rows, "lead_busy_guitar_density"),
            "rise_busy_guitar_density": m_avg(full_rows, "rise_busy_guitar_density"),
            "busy_lead_rhy_vel": m_avg(full_rows, "busy_lead_rhy_vel"),
            "busy_lead_lead_vel": m_avg(full_rows, "busy_lead_lead_vel"),
        },
        "window_summary": {
            "n_windows": len(win_rows),
            "root_accuracy": m_avg(win_rows, "root_accuracy"),
            "root_and_major_minor": m_avg(win_rows, "root_and_major_minor"),
            "bar_activity_correlation": m_avg(win_rows, "bar_activity_correlation"),
            "accent_f1": m_avg(win_rows, "accent_f1"),
            "riff_repeat_f1": m_avg(win_rows, "riff_repeat_f1"),
            "guitar_bass_overlap": m_avg(win_rows, "guitar_bass_overlap"),
            "bass_kick_overlap": m_avg(win_rows, "bass_kick_overlap"),
            "rise_drop_dir_acc": m_avg(win_rows, "rise_drop_dir_acc"),
        },
        "full_rows": full_rows,
        "window_rows": win_rows,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    assert sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA
    base_planner = band_cover.load_planner(CLEAN_CKPT)
    h1_planner = band_cover.load_planner(H1_CKPT)

    print("[Stage 4] Evaluating Control & Combined Candidates on motif_dev (6 full songs + 18 windows)...", flush=True)
    res_ctrl = eval_motif_dev_variant("control_modeE_legacy", base_planner, None, is_control=True)
    res_base_all = eval_motif_dev_variant("combined_v2_base_planner", base_planner, VEL_CKPT, is_control=False)
    res_h1_all = eval_motif_dev_variant("combined_v2_h1_planner", h1_planner, VEL_CKPT, is_control=False)

    # Verify solo exact match against control for both combined candidates
    for cand_res in (res_base_all, res_h1_all):
        solo_matches = 0
        for rc, rn in zip(res_ctrl["full_rows"], cand_res["full_rows"]):
            same = extract_role_events_simple(Path(rc["mid_path"]), "guitar_feature") == extract_role_events_simple(Path(rn["mid_path"]), "guitar_feature")
            rn["solo_exact_match_vs_control"] = same
            if same:
                solo_matches += 1
        cand_res["full_summary"]["solo_exact_vs_control"] = f"{solo_matches}/{len(res_ctrl['full_rows'])}"

    # Short 2-bar guitar answer regression check
    short_ans_check = check_short_guitar_answer_regression(base_planner, VEL_CKPT)

    print("\n=== MOTIF_DEV FULL SONGS (6 songs) ===", flush=True)
    for r in (res_ctrl, res_base_all, res_h1_all):
        print(f"  {r['name']:26s}: {json.dumps(r['full_summary'])}", flush=True)
    print("\n=== MOTIF_DEV 18 WINDOWS ===", flush=True)
    for r in (res_ctrl, res_base_all, res_h1_all):
        print(f"  {r['name']:26s}: {json.dumps(r['window_summary'])}", flush=True)
    print("\n=== SHORT 2-BAR GUITAR ANSWER REGRESSION ===", flush=True)
    print(json.dumps(short_ans_check), flush=True)

    # Lock candidate strictly on motif_dev (prefer base_planner unless H1 beats it meaningfully without groove regressions)
    base_mm_w = res_base_all["window_summary"]["root_and_major_minor"] or 0.0
    h1_mm_w = res_h1_all["window_summary"]["root_and_major_minor"] or 0.0
    base_corr_f = res_base_all["full_summary"]["total_backing_corr"] or 0.0
    h1_corr_f = res_h1_all["full_summary"]["total_backing_corr"] or 0.0
    use_h1 = (h1_mm_w >= base_mm_w + 0.02) and (h1_corr_f >= base_corr_f - 0.01)
    locked_name = "combined_v2_h1_planner" if use_h1 else "combined_v2_base_planner"
    locked_planner = h1_planner if use_h1 else base_planner
    locked_ckpt = H1_CKPT if use_h1 else CLEAN_CKPT
    print(f"\n[LOCKED CANDIDATE ON MOTIF_DEV]: {locked_name} (use_h1={use_h1})", flush=True)

    # =========================================================================
    # SINGLE FROZEN REGRESSION CHECK ON 48 SCREENED GROUPS (ZERO TUNING!)
    # =========================================================================
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}
    with (V2_OUT / "coverage_comparison_v1_vs_v2.csv").open(encoding="utf-8-sig", newline="") as f:
        eval_48 = [r["group_key"] for r in csv.DictReader(f) if r["v2_status"] == "evaluated"]
    prev_scores = json.loads(PREV_SCORES.read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    def has_all_backing_roles_variable_vel(ref_path: Path) -> bool:
        rm = MidiFile(ref_path)
        by_role = {"drums": [], "bass": [], "harmony": []}
        for tr in rm.tracks[1:]:
            prog = 0
            for m in tr:
                if m.type == "program_change":
                    prog = m.program
                elif m.type == "note_on" and m.velocity > 0:
                    if m.channel == 9:
                        by_role["drums"].append(m.velocity)
                    elif 32 <= prog <= 39:
                        by_role["bass"].append(m.velocity)
                    else:
                        by_role["harmony"].append(m.velocity)
        present = [vs for vs in by_role.values() if vs]
        return bool(present) and all(any(v > float(np.median(vs)) for v in vs) for vs in present)

    reg_dir = OUT / "frozen_48_regression_midis"
    reg_dir.mkdir(parents=True, exist_ok=True)
    reg48_rows = []
    var12_ctrl_acc, var12_cand_acc = [], []
    const36_ctrl_acc, const36_cand_acc = [], []

    for gk in eval_48:
        mrow = manifest[gk]
        safe = gk.replace(":", "_")
        src_path = PKG / mrow["midi_file"]
        win = win_by_group[gk]
        sb, bars = int(win["start_bar"]), int(win["bars"])
        raw = src_path.read_bytes()
        parts, ok = read_parts_for_window(raw, sb, bars)
        assert parts and ok == "ok"
        lead_key, _ = band_cover.select_lead_key_for_window(parts, None, sb, bars)
        all_lead = monophonic(parts[lead_key])
        s0 = (sb - 1) * 16
        win_lead = [(p - s0, pt, min(d, s0 + bars * 16 - p)) for p, pt, d in all_lead if s0 <= p < s0 + bars * 16]
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

        gdir = reg_dir / safe
        gdir.mkdir(parents=True, exist_ok=True)
        mid_cand = gdir / "cand_combined_v2.mid"
        band_cover.write_source_aware_cover(
            mid_cand, locked_planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", start_bar=sb, use_markers=False, full_song=False,
            add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
            harmony_color_mode="color_layer_v1", velocity_model_checkpoint=VEL_CKPT,
        )
        mid_ctrl_v2 = V2_OUT / "screened_8bar_midis" / safe / "A_modeE.mid"
        ref_v2 = V2_OUT / "screened_8bar_midis" / safe / "reference_restored.mid"
        g_tracks, _ = restore_reference(src_path, gdir / "ref_check.mid", sb, bars)
        case = {
            "id": gk, "bars": bars, "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(ref_v2), "lead_tracks": [], "riff_tracks": g_tracks},
            "rule_based": generated_spec(mid_ctrl_v2),
            "learned": generated_spec(mid_cand),
        }
        sc = score_case(gdir, case)["conditions"]
        sym_cand = symbolic_midi_check(mid_cand, src_path, lead_key, sb, bars)
        if has_all_backing_roles_variable_vel(ref_v2):
            if sc["rule_based"]["accent_f1"] is not None:
                var12_ctrl_acc.append(sc["rule_based"]["accent_f1"])
            if sc["learned"]["accent_f1"] is not None:
                var12_cand_acc.append(sc["learned"]["accent_f1"])
        else:
            if sc["rule_based"]["accent_f1"] is not None:
                const36_ctrl_acc.append(sc["rule_based"]["accent_f1"])
            if sc["learned"]["accent_f1"] is not None:
                const36_cand_acc.append(sc["learned"]["accent_f1"])

        reg48_rows.append({
            "id": gk, "partition": mrow["partition"], "artist": mrow["artist"], "title": mrow["title"],
            "conditions": {"reference": sc["reference"], "A_modeE": sc["rule_based"], "B_modeE2": sc["learned"]},
            "motif_check": {
                "A_lead_exact_match": True, "B_lead_exact_match": sym_cand["lead_exact_match"],
                "A_tempo_exact_match": True, "B_tempo_exact_match": sym_cand["tempo_map_exact_match"],
            },
        })

    reg48_summary = summarize_paired(reg48_rows)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "elapsed_s": elapsed,
        "locked_candidate": {
            "name": locked_name,
            "planner_checkpoint": str(locked_ckpt),
            "planner_sha256": sha256_file(locked_ckpt),
            "velocity_checkpoint": str(VEL_CKPT),
            "velocity_sha256": sha256_file(VEL_CKPT),
            "flags": {
                "arrangement_mode": "E",
                "solo_mode": "melodic_v2",
                "guitar_articulation": "articulated_v1",
                "section_energy_mode": "role_guided_v1",
                "harmony_color_mode": "color_layer_v1",
                "velocity_model_checkpoint": str(VEL_CKPT),
            },
        },
        "motif_dev_control": res_ctrl,
        "motif_dev_combined_base_planner": res_base_all,
        "motif_dev_combined_h1_planner": res_h1_all,
        "short_2bar_guitar_answer_regression": short_ans_check,
        "frozen_48_screened_regression": {
            "note": "Single frozen regression check ONLY after locking candidate on motif_dev. Reference chords are MIDI-inferred (historical). v2 final set remains CLOSED.",
            "n_groups": len(reg48_rows),
            "lead_exact": f"{sum(r['motif_check']['B_lead_exact_match'] for r in reg48_rows)}/{len(reg48_rows)}",
            "tempo_exact": f"{sum(r['motif_check']['B_tempo_exact_match'] for r in reg48_rows)}/{len(reg48_rows)}",
            "paired_summary": reg48_summary,
            "accent_f1_var_vel_12": {
                "n": len(var12_cand_acc),
                "control": round(float(np.mean(var12_ctrl_acc)), 4) if var12_ctrl_acc else None,
                "candidate": round(float(np.mean(var12_cand_acc)), 4) if var12_cand_acc else None,
            },
            "accent_f1_const_vel_36": {
                "n": len(const36_cand_acc),
                "control": round(float(np.mean(const36_ctrl_acc)), 4) if const36_ctrl_acc else None,
                "candidate": round(float(np.mean(const36_cand_acc)), 4) if const36_cand_acc else None,
            },
            "per_group": [
                {
                    "id": r["id"], "partition": r["partition"], "artist": r["artist"], "title": r["title"],
                    "lead_exact": r["motif_check"]["B_lead_exact_match"],
                    "tempo_exact": r["motif_check"]["B_tempo_exact_match"],
                    "ctrl": {m: fn(r["conditions"]["A_modeE"]) for m, fn in METRICS.items()},
                    "cand": {m: fn(r["conditions"]["B_modeE2"]) for m, fn in METRICS.items()},
                }
                for r in reg48_rows
            ],
        },
        "transition_75pct_status": "ölçülemedi (insan etiketli bölüm geçişi bulunmuyor; 12 aday geçişlik boş CSV değerlendirme etiketi değildir)",
        "v2_final_test_status": "KAPALI",
    }
    (OUT / "combined_candidate_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Per-song CSV for motif_dev
    with (OUT / "motif_dev_combined_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "song", "bars", "ctrl_root", "cand_root", "ctrl_mm", "cand_mm",
            "ctrl_corr", "cand_corr", "ctrl_accent_f1", "cand_accent_f1",
            "ctrl_gb_ov", "cand_gb_ov", "ctrl_bk_ov", "cand_bk_ov",
            "ctrl_busy_lead_g_dens", "cand_busy_lead_g_dens",
            "ctrl_busy_lead_rhy_vel", "cand_busy_lead_rhy_vel",
            "lead_exact", "tempo_exact", "solo_exact",
        ])
        locked_rows = res_h1_all["full_rows"] if use_h1 else res_base_all["full_rows"]
        for rc, rn in zip(res_ctrl["full_rows"], locked_rows):
            w.writerow([
                f"{rc['artist']} — {rc['title']}", rc["bars"],
                rc["root_accuracy"], rn["root_accuracy"],
                rc["root_and_major_minor"], rn["root_and_major_minor"],
                rc["total_backing_corr"], rn["total_backing_corr"],
                rc["accent_f1"], rn["accent_f1"],
                rc["guitar_bass_overlap"], rn["guitar_bass_overlap"],
                rc["bass_kick_overlap"], rn["bass_kick_overlap"],
                rc["lead_busy_guitar_density"], rn["lead_busy_guitar_density"],
                rc["busy_lead_rhy_vel"], rn["busy_lead_rhy_vel"],
                rn["lead_exact_match"], rn["tempo_exact_match"], rn["solo_exact_match_vs_control"],
            ])

    print("\n=== FROZEN 48 SCREENED GROUPS (Control Mode E -> Locked Combined v2) ===", flush=True)
    for m in METRICS:
        s = reg48_summary["metrics"][m]
        print(f"  {m:30s}: N={s['n_valid_pairs']:2d} | {s['A_modeE_mean']} -> {s['B_modeE2_mean']} (Δ {s['delta_B_minus_A']:+.4f}, {s['B_better_count']}W/{s['A_better_count']}L/{s['ties']}T)", flush=True)
    print(f"  accent_f1 (var-vel 12)        : {report['frozen_48_screened_regression']['accent_f1_var_vel_12']}", flush=True)
    print(f"  accent_f1 (const-vel 36)      : {report['frozen_48_screened_regression']['accent_f1_const_vel_36']}", flush=True)
    print(f"  lead_exact={report['frozen_48_screened_regression']['lead_exact']} tempo_exact={report['frozen_48_screened_regression']['tempo_exact']} elapsed={elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
