"""Stage 5: Normal Cover (`cover.mid`) Verification + Stage-by-Stage Survival Trace (T0 -> T1 -> T2 -> T3).

Compares frozen `V2b` (`band_planner_v2b_s202.pt`) vs DEV-selected Joint candidate `C_joint8_s202.pt`
(and checks `C_joint8_s101.pt` & `C_joint8_s42.pt` for seed consistency) under the EXACT same Mode E
settings (`melodic_v2 + tab_pick_v1 + role_guided_v3 + color_layer_v1 + role_velocity_v4_modular_s42.pt
+ --busy-lead-velocity-cap`) on:
  - `motif_dev` (6 independent full songs),
  - Original 40-bar synthetic metal song (`synth_full_metal_demo_40bar.mid`),
  - Short 2-bar answer & 0-gap synthetic solo tests.

Also traces step-by-step on `tubthumping` and `synth_40bar_demo`:
  T0: Raw `plan()` thresholded groove grid (before `arrange()`)
  T1: After `arrange()` (Mode A note events, before Mode E rules)
  T2: After `build_cohesive_mode_e()` (Mode E riff-cell / bass-kick lock / section energy)
  T3: Final `cover.mid` (after `tab_pick_v1`, `RoleVelocityNet`, `busy_lead_cap`, `melodic_v2` solo)
to prove with exact counts whether the model-level joint gain survives into `cover.mid` or gets erased by rules!
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np

from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import STEPS, monophonic
from songgen.cover.character import silent_slots, source_harmony
from songgen.cover.cohesive_band import build_cohesive_mode_e
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities
from run_section_energy_eval_v1 import MOTIF_DEV_6
from run_v3_symbolic_evaluation import symbolic_midi_check

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v1/stage5_cover_verify"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
JOINT_CKPTS = {
    "C_joint8_s202": ROOT / "outputs/arrangement_joint_groove_v1/checkpoints/C_joint8_s202.pt",
    "C_joint8_s101": ROOT / "outputs/arrangement_joint_groove_v1/checkpoints/C_joint8_s101.pt",
    "C_joint8_s42": ROOT / "outputs/arrangement_joint_groove_v1/checkpoints/C_joint8_s42.pt",
}
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"
SHORT_2BAR = ROOT / "outputs/arrangement_nightly_v2/stage4_riff_energy_solo_meter/solo_3case/short_2bar_answer_src.mid"
ZERO_GAP = ROOT / "outputs/arrangement_nightly_v2/stage4_riff_energy_solo_meter/solo_3case/zero_gap_src.mid"


def _step_sets_from_notes(notes_list) -> dict[str, set[int]]:
    bas = {n.step for n in notes_list if n.role == "bass"}
    rhy = {n.step for n in notes_list if n.role == "rhythm"}
    kck = {n.step for n in notes_list if n.role == "drums" and n.pitch in (0, 35, 36)}
    return {"bass": bas, "rhythm": rhy, "kick": kck}


def _lock_stats(s: dict[str, set[int]]) -> dict:
    gb = 2 * len(s["rhythm"] & s["bass"]) / max(1, len(s["rhythm"]) + len(s["bass"]))
    bk = 2 * len(s["bass"] & s["kick"]) / max(1, len(s["bass"]) + len(s["kick"]))
    all3 = len(s["rhythm"] & s["bass"] & s["kick"])
    return {
        "n_bass": len(s["bass"]),
        "n_rhythm": len(s["rhythm"]),
        "n_kick": len(s["kick"]),
        "n_gb": len(s["rhythm"] & s["bass"]),
        "n_bk": len(s["bass"] & s["kick"]),
        "n_all3": all3,
        "gb_lock_f1": round(gb, 4),
        "bk_lock_f1": round(bk, 4),
    }


def _sym_diff_counts(a: dict[str, set[int]], b: dict[str, set[int]]) -> dict:
    return {
        "diff_bass_steps": len(a["bass"] ^ b["bass"]),
        "diff_rhythm_steps": len(a["rhythm"] ^ b["rhythm"]),
        "diff_kick_steps": len(a["kick"] ^ b["kick"]),
        "total_bgk_step_diffs": len(a["bass"] ^ b["bass"]) + len(a["rhythm"] ^ b["rhythm"]) + len(a["kick"] ^ b["kick"]),
    }


def trace_stages_for_song(name: str, mp: Path, m_v2b, m_joint) -> dict:
    """Trace V2b vs C_joint8 through T0 (raw plan) -> T1 (arrange) -> T2 (Mode E) -> T3 (final cover.mid)."""
    raw = mp.read_bytes()
    parts = read_parts(raw)
    src_mid = MidiFile(file=BytesIO(raw))
    lk = band_cover.select_lead_key(parts, None)
    all_lead = monophonic(parts[lk])
    bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
    win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
    tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
    win_parts = sa.slice_parts(parts, 0, bars)
    slots = bars * 16 // STEPS
    chords = source_harmony(src_mid, win_parts, lk, slots, use_markers=True)
    counts = sa.bar_activity(win_parts, lk, bars)
    levels, flat = sa.activity_levels(counts, full_song=True)
    lead_bars = sa.lead_activity(win_lead, bars)
    rests = silent_slots(win_parts, slots)

    stages = {}
    for lbl, model in (("V2b", m_v2b), ("C_joint8_s202", m_joint)):
        harm, groove = band_cover.plan(model, win_lead, bars, "metal")
        thr = model.groove_thresholds
        # T0: raw thresholded plan() grid
        t0 = {"bass": set(), "rhythm": set(), "kick": set()}
        for sl in range(slots):
            for st in range(STEPS):
                pos = sl * STEPS + st
                if groove[sl, 0, st] >= thr[0]:
                    t0["bass"].add(pos)
                if groove[sl, 1, st] >= thr[1]:
                    t0["rhythm"].add(pos)
                if groove[sl, 2, st] >= thr[2]:
                    t0["kick"].add(pos)

        # T1: after arrange() (Mode A)
        role_events = band_cover.arrange(win_lead, harm, groove, "metal", thresholds=thr)
        a_notes = sa.to_notes(role_events)
        t1 = _step_sets_from_notes(a_notes)

        # T2: after build_cohesive_mode_e() (Mode E rules, role_guided_v3)
        e_notes, _ = build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
            rests=rests, full_song=True, counts=counts,
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
        )
        t2 = _step_sets_from_notes(e_notes)

        # T3: final cover.mid
        mid_p = OUT_DIR / "stage_trace" / f"{name}_{lbl}.mid"
        mid_p.parent.mkdir(parents=True, exist_ok=True)
        band_cover.write_source_aware_cover(
            mid_p, model, src_mid, parts, lk, win_lead, bars, tempo, "metal",
            mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
            preserve_source_lead=True, guitar_articulation="tab_pick_v1",
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
            velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
        )
        m_out = MidiFile(mid_p)
        tps = m_out.ticks_per_beat // 4
        t3 = {"bass": set(), "rhythm": set(), "kick": set()}
        for tr in m_out.tracks:
            nm = next((msg.name for msg in tr if msg.type == "track_name"), "")
            tk = 0
            for msg in tr:
                tk += msg.time
                if msg.type == "note_on" and msg.velocity > 0:
                    st = int(round(tk / tps))
                    if st < bars * 16:
                        if nm == "bass":
                            t3["bass"].add(st)
                        elif nm == "rhythm":
                            t3["rhythm"].add(st)
                        elif nm == "drums" and msg.note in (35, 36):
                            t3["kick"].add(st)
        stages[lbl] = {"T0_plan": t0, "T1_arrange": t1, "T2_modeE": t2, "T3_cover_mid": t3, "harm": list(harm)}

    out = {"song": name, "bars": bars, "harmony_identical": stages["V2b"]["harm"] == stages["C_joint8_s202"]["harm"]}
    for stg in ("T0_plan", "T1_arrange", "T2_modeE", "T3_cover_mid"):
        out[stg] = {
            "V2b": _lock_stats(stages["V2b"][stg]),
            "C_joint8_s202": _lock_stats(stages["C_joint8_s202"][stg]),
            "step_diffs_V2b_vs_C": _sym_diff_counts(stages["V2b"][stg], stages["C_joint8_s202"][stg]),
        }
    return out


def eval_cover_file(mid_p: Path, mp: Path, lk, win_lead, bars: int, src_counts, lead_bar_vels) -> dict:
    sym = symbolic_midi_check(mid_p, mp, lk, 1, bars)
    m = MidiFile(mid_p)
    tps = m.ticks_per_beat // 4
    lead_onsets_bar = np.zeros(bars, dtype=int)
    lead_occ = set()
    for p, _, d in win_lead:
        if d > 0:
            if (p // 16) < bars:
                lead_onsets_bar[p // 16] += 1
            for s in range(int(p), int(p + d)):
                lead_occ.add(s)

    rhy_st, bas_st, kck_st = set(), set(), set()
    rhy_att_bar = np.zeros(bars, dtype=float)
    back_bar = np.zeros(bars, dtype=float)
    busy_rhy_v, busy_lead_v = [], []
    solo_notes = 0
    for tr in m.tracks:
        nm = next((msg.name for msg in tr if msg.type == "track_name"), "")
        t_tk = 0
        for msg in tr:
            t_tk += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if nm == "guitar_feature":
                    solo_notes += 1
                st = int(round(t_tk / tps))
                b = st // 16
                if b >= bars:
                    continue
                if nm == "rhythm":
                    if st not in rhy_st:
                        rhy_st.add(st)
                        rhy_att_bar[b] += 1.0
                        back_bar[b] += 1.0
                        if lead_onsets_bar[b] >= 5:
                            busy_rhy_v.append(float(msg.velocity))
                            busy_lead_v.append(float(lead_bar_vels[b]))
                elif nm == "bass":
                    bas_st.add(st)
                    back_bar[b] += 1.0
                elif nm == "drums":
                    back_bar[b] += 1.0
                    if msg.note in (35, 36):
                        kck_st.add(st)

    corr = float(np.corrcoef(src_counts, back_bar)[0, 1]) if np.std(src_counts) > 1e-6 and np.std(back_bar) > 1e-6 else 0.0
    gb = 2 * len(rhy_st & bas_st) / max(1, len(rhy_st) + len(bas_st))
    bk = 2 * len(bas_st & kck_st) / max(1, len(bas_st) + len(kck_st))
    busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
    return {
        "lead_exact": bool(sym["lead_exact_match"]),
        "tempo_exact": bool(sym["tempo_map_exact_match"]),
        "overlaps": int(sym["same_pitch_overlaps_non_lead"]),
        "dangling": int(sym["dangling_unclosed_notes"]),
        "bar_activity_corr": round(corr, 4),
        "guitar_bass_lock": round(gb, 4),
        "bass_kick_lock": round(bk, 4),
        "n_rhythm_steps": len(rhy_st),
        "n_bass_steps": len(bas_st),
        "n_kick_steps": len(kck_st),
        "busy_lead_rhy_attacks": round(float(np.mean(rhy_att_bar[busy_bars])), 3) if busy_bars else None,
        "rhy_offbeat_lead_collisions": int(sum(1 for st in rhy_st if (st % 8 != 0) and (st in lead_occ))),
        "rhy_below_lead": (float(np.mean(busy_rhy_v)) < float(np.mean(busy_lead_v))) if busy_rhy_v else True,
        "solo_notes": int(solo_notes),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_v2b = band_cover.load_planner(V2B_CKPT)
    m_joints = {k: band_cover.load_planner(p) for k, p in JOINT_CKPTS.items()}

    items = [(e["tag"], Path(e["path"]), "motif_dev") for e in MOTIF_DEV_6 if Path(e["path"]).is_file()]
    items.append(("synth_40bar_demo", SYNTH_40, "synthetic"))

    models_eval = {"V2b": m_v2b, **m_joints}
    per_song = []
    for name, mp, kind in items:
        raw = mp.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lk = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lk])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
        win_parts = sa.slice_parts(parts, 0, bars)
        src_counts = sa.bar_activity(win_parts, lk, bars)
        lead_bar_vels = extract_lead_bar_velocities(src_mid, lk, 1, bars)

        row = {"song": name, "kind": kind, "bars": bars}
        for mlbl, model in models_eval.items():
            mid_p = OUT_DIR / "covers" / f"{name}_{mlbl}.mid"
            mid_p.parent.mkdir(parents=True, exist_ok=True)
            band_cover.write_source_aware_cover(
                mid_p, model, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
            )
            row[mlbl] = eval_cover_file(mid_p, mp, lk, win_lead, bars, src_counts, lead_bar_vels)
        per_song.append(row)

    md_rows = [r for r in per_song if r["kind"] == "motif_dev"]
    avg_md = {}
    for mlbl in models_eval:
        avg_md[mlbl] = {
            "bar_activity_corr": round(float(np.mean([r[mlbl]["bar_activity_corr"] for r in md_rows])), 4),
            "guitar_bass_lock": round(float(np.mean([r[mlbl]["guitar_bass_lock"] for r in md_rows])), 4),
            "bass_kick_lock": round(float(np.mean([r[mlbl]["bass_kick_lock"] for r in md_rows])), 4),
            "busy_lead_rhy_attacks": round(float(np.mean([r[mlbl]["busy_lead_rhy_attacks"] for r in md_rows if r[mlbl]["busy_lead_rhy_attacks"] is not None])), 4),
            "rhy_offbeat_lead_collisions": round(float(np.mean([r[mlbl]["rhy_offbeat_lead_collisions"] for r in md_rows])), 2),
            "rhy_below_lead": f"{sum(1 for r in md_rows if r[mlbl]['rhy_below_lead'])}/{len(md_rows)}",
            "all_lead_tempo_exact": all(r[mlbl]["lead_exact"] and r[mlbl]["tempo_exact"] for r in md_rows),
            "all_zero_overlaps_dangling": all(r[mlbl]["overlaps"] == 0 and r[mlbl]["dangling"] == 0 for r in md_rows),
        }
    print("[Stage 5 motif_dev avg]:", json.dumps(avg_md, indent=2), flush=True)
    print("[Stage 5 synth_40]:", json.dumps({k: per_song[-1][k] for k in ("V2b", "C_joint8_s202")}, indent=2), flush=True)

    # Short 2-bar guitar answer & 0-gap solo regression check (build synthetic MIDIs if not on disk)
    from mido import Message, MetaMessage, MidiTrack, bpm2tempo

    def _build_solo_probe_midi(out_p: Path, gap_bars: set[int], bars: int = 12) -> Path:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        m = MidiFile(type=1, ticks_per_beat=480)
        t0 = MidiTrack()
        t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(128), time=0))
        t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        m.tracks.append(t0)
        tl = MidiTrack()
        tl.append(Message("program_change", program=80, channel=0, time=0))
        prev = 0
        for b in range(bars):
            if b in gap_bars:
                continue
            for beat in (0, 1, 2, 3):
                tk = (b * 4 + beat) * 480
                tl.append(Message("note_on", note=64 + ((b + beat) % 5), velocity=96, channel=0, time=tk - prev))
                tl.append(Message("note_off", note=64 + ((b + beat) % 5), velocity=0, channel=0, time=360))
                prev = tk + 360
        m.tracks.append(tl)
        tb = MidiTrack()
        tb.append(Message("program_change", program=33, channel=1, time=0))
        prev = 0
        for b in range(bars):
            for beat in (0, 2):
                tk = (b * 4 + beat) * 480
                tb.append(Message("note_on", note=40, velocity=90, channel=1, time=tk - prev))
                tb.append(Message("note_off", note=40, velocity=0, channel=1, time=480))
                prev = tk + 480
        m.tracks.append(tb)
        m.save(out_p)
        return out_p

    p_2bar = _build_solo_probe_midi(OUT_DIR / "solo_checks" / "short_2bar_src.mid", {4, 5}, bars=12)
    p_0gap = _build_solo_probe_midi(OUT_DIR / "solo_checks" / "zero_gap_src.mid", set(), bars=12)

    solo_checks = {}
    for s_tag, s_path in (("short_2bar_answer", p_2bar), ("zero_gap_continuous", p_0gap)):
        if not s_path.is_file():
            continue
        raw = s_path.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lk = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lk])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
        win_parts = sa.slice_parts(parts, 0, bars)
        src_counts = sa.bar_activity(win_parts, lk, bars)
        lead_bar_vels = extract_lead_bar_velocities(src_mid, lk, 1, bars)
        sc_res = {}
        for mlbl, model in (("V2b", m_v2b), ("C_joint8_s202", m_joints["C_joint8_s202"])):
            mid_p = OUT_DIR / "solo_checks" / f"{s_tag}_{mlbl}.mid"
            mid_p.parent.mkdir(parents=True, exist_ok=True)
            meta = band_cover.write_source_aware_cover(
                mid_p, model, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
            )
            ev = eval_cover_file(mid_p, s_path, lk, win_lead, bars, src_counts, lead_bar_vels)
            sc_res[mlbl] = {
                "lead_exact": ev["lead_exact"], "tempo_exact": ev["tempo_exact"],
                "overlaps": ev["overlaps"], "dangling": ev["dangling"],
                "solo_notes": ev["solo_notes"], "solo_window": meta.get("solo_window"),
                "solo_kind": meta.get("solo_kind"),
            }
        solo_checks[s_tag] = sc_res
    print("[Stage 5 solo/short-answer checks]:", json.dumps(solo_checks, indent=2), flush=True)

    # Stage-by-stage trace on `tubthumping` and `synth_40bar_demo`!
    traces = {}
    tub_path = next((Path(e["path"]) for e in MOTIF_DEV_6 if e["tag"] == "tubthumping"), None)
    if tub_path and tub_path.is_file():
        traces["tubthumping"] = trace_stages_for_song("tubthumping", tub_path, m_v2b, m_joints["C_joint8_s202"])
    traces["synth_40bar_demo"] = trace_stages_for_song("synth_40bar_demo", SYNTH_40, m_v2b, m_joints["C_joint8_s202"])
    print("[Stage 5 Stage-by-Stage Trace]:", json.dumps(traces, indent=2), flush=True)

    rep = {
        "motif_dev_avg": avg_md,
        "per_song": per_song,
        "solo_and_short_answer_checks": solo_checks,
        "stage_survival_traces": traces,
    }
    p_out = OUT_DIR / "stage5_cover_verification_report.json"
    p_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {p_out}", flush=True)


if __name__ == "__main__":
    main()
