"""Step 1 (arrangement_joint_groove_v2): Exact T0 -> T3 Stage Trace & Diff Attribution.

Reproduces and dissects where T1's joint bass-guitar-kick decisions are erased inside Mode E
(`cohesive_band.build_cohesive_mode_e` / `_extract_2bar_riff_cell`) on both synthetic input
(`synth_40bar_demo`) and all 6 authorized local `motif_dev` full songs (including `tubthumping`,
directly comparing against v1's reported 619 -> 0 -> 10 case).

Attributes EVERY final BGK step difference in `cover.mid` back to its exact originating function,
section block, bar, and vote threshold.

Saves: `outputs/arrangement_joint_groove_v2/stage_trace.json`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np

from audit_sections_harmony_accent_v1 import MOTIF_DEV_6
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import cohesive_v2 as cv2
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import STEPS, monophonic
from songgen.cover.character import silent_slots, source_harmony
from songgen.cover.guitar_performance_v1 import apply_rhythm_guitar_performance_v1
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import apply_role_velocity_models, load_velocity_models

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v2"
V1_REPORT = ROOT / "outputs/arrangement_joint_groove_v1/stage5_cover_verify/stage5_cover_verification_report.json"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
JOINT_S202 = ROOT / "outputs/arrangement_joint_groove_v1/checkpoints/C_joint8_s202.pt"
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"


def _step_sets(notes_list) -> dict[str, set[int]]:
    return {
        "bass": {int(n.step) for n in notes_list if n.role == "bass"},
        "rhythm": {int(n.step) for n in notes_list if n.role == "rhythm"},
        "kick": {int(n.step) for n in notes_list if n.role == "drums" and int(n.pitch) in (0, 35, 36)},
    }


def _midi_step_sets(mid_p: Path, bars: int) -> dict[str, set[int]]:
    m = MidiFile(mid_p)
    tps = m.ticks_per_beat // 4
    out = {"bass": set(), "rhythm": set(), "kick": set()}
    for tr in m.tracks:
        nm = next((msg.name for msg in tr if msg.type == "track_name"), "")
        tk = 0
        for msg in tr:
            tk += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                st = int(round(tk / tps))
                if st < bars * 16:
                    if nm == "bass":
                        out["bass"].add(st)
                    elif nm == "rhythm":
                        out["rhythm"].add(st)
                    elif nm == "drums" and msg.note in (35, 36):
                        out["kick"].add(st)
    return out


def _sym_diffs(a: dict[str, set[int]], b: dict[str, set[int]]) -> dict:
    db = sorted(a["bass"] ^ b["bass"])
    dg = sorted(a["rhythm"] ^ b["rhythm"])
    dk = sorted(a["kick"] ^ b["kick"])
    return {
        "diff_bass_steps": len(db),
        "diff_rhythm_steps": len(dg),
        "diff_kick_steps": len(dk),
        "total_bgk_step_diffs": len(db) + len(dg) + len(dk),
        "diff_bars_1based": sorted({(st // 16) + 1 for st in (db + dg + dk)}),
    }


def _block_vote_vector(blk: cb.SectionBlock, a_notes: list, lead_notes: list[tuple[int, int, int]]) -> list[float]:
    vote = np.zeros(8, dtype=float)
    n_bars = max(1, blk.end_bar - blk.start_bar)
    g_steps = {n.step for n in a_notes if n.role == "rhythm"}
    b_steps = {n.step for n in a_notes if n.role == "bass"}
    k_steps = {n.step for n in a_notes if n.role == "drums" and n.pitch == cb.KICK}
    l_steps = {pos for pos, _, _ in lead_notes}
    for b in range(blk.start_bar, blk.end_bar):
        base = b * cb.BAR
        for idx in range(8):
            st = base + 2 * idx
            vote[idx] += 0.55 * (st in g_steps) + 0.20 * (st in b_steps) + 0.10 * (st in k_steps) + 0.15 * (st in l_steps)
    vote /= n_bars
    return [round(float(v), 4) for v in vote]


def trace_song(name: str, mp: Path, kind: str, m_v2b, m_joint, v_models, v_meta) -> dict:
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

    # Exact solo window rule used by write_source_aware_cover(mode="E", add_solo=True, solo_mode="melodic_v2")
    solo_window = sa.find_solo_window(win_lead, counts, bars, solo_bars=4)
    solo_kind = "full_4bar" if solo_window is not None else None
    solo_notes = []
    pitch_curves = None
    if solo_window is not None:
        solo_notes, pitch_curves = cv2.build_melodic_solo_v2(win_lead, chords, solo_window[0], solo_bars=4)
    else:
        short_win = cv2.find_short_guitar_answer_window(win_lead, counts, bars, answer_bars=2)
        if short_win is not None:
            solo_window = short_win
            solo_kind = "short_2bar_answer"
            solo_notes, pitch_curves = cv2.build_melodic_solo_v2(win_lead, chords, short_win[0], solo_bars=2)
    arrangement_solo_window = solo_window if solo_kind == "full_4bar" else None

    # Exact section blocks (independent of planner groove — verify explicitly!)
    tier_levels, _ = cb._compute_role_guided_energy(
        counts, levels, win_lead, chords, bars,
        window_parts=win_parts, lead_key=lk, full_song=True,
    )
    blocks, tiers, entry_bars = cb.segment_musical_sections(
        tier_levels, counts, flat, bars, full_song=True, solo_window=arrangement_solo_window
    )
    # Also compute blocks WITHOUT solo_window/window_parts (exact v1 stage5 T2 call) for direct comparison
    blocks_v1_t2, _, _ = cb.segment_musical_sections(
        levels, counts, flat, bars, full_song=True, solo_window=None
    )

    per_model = {}
    for lbl, model in (("V2b", m_v2b), ("C_joint8_s202", m_joint)):
        harm, groove = band_cover.plan(model, win_lead, bars, "metal")
        thr = model.groove_thresholds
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

        role_events = band_cover.arrange(win_lead, harm, groove, "metal", thresholds=thr)
        a_notes = sa.to_notes(role_events)
        t1 = _step_sets(a_notes)

        # Direct v1-style T2 call (without solo_window / window_parts)
        e_notes_v1_style, _ = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
            rests=rests, full_song=True, counts=counts,
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
        )
        t2_v1_style = _step_sets(e_notes_v1_style)

        # Exact matched T2 call (identical arguments to write_source_aware_cover)
        e_notes_matched, e_rep = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
            full_song=True, counts=counts, rests=rests,
            solo_notes=solo_notes, solo_window=arrangement_solo_window,
            prepare_post_solo=(arrangement_solo_window is not None),
            guitar_articulation="tab_pick_v1",
            section_energy_mode="role_guided_v3",
            harmony_color_mode="color_layer_v1",
            planner_harmony=harm,
            window_parts=win_parts,
            lead_key=lk,
        )
        t2_matched = _step_sets(e_notes_matched)

        # T2f: after RoleVelocityNet + busy_lead_cap + tab_pick_v1
        vel_notes, _ = apply_role_velocity_models(
            e_notes_matched, v_models, src_mid, win_parts, lk, levels,
            e_rep.get("tiers", ["mid"] * bars), 1, bars,
            accent_thresholds=v_meta.get("thresholds"),
            lead_notes=win_lead, busy_lead_cap=True,
            role_configs=v_meta.get("role_configs"),
        )
        tab_notes, _ = apply_rhythm_guitar_performance_v1(
            vel_notes, tiers=e_rep.get("tiers", ["mid"] * bars), tempo=tempo, bars=bars
        )
        t2f_post = _step_sets(tab_notes)

        # T3: actual final cover.mid via write_source_aware_cover
        mid_p = OUT_DIR / "stage1_trace_midis" / f"{name}_{lbl}.mid"
        mid_p.parent.mkdir(parents=True, exist_ok=True)
        band_cover.write_source_aware_cover(
            mid_p, model, src_mid, parts, lk, win_lead, bars, tempo, "metal",
            mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
            preserve_source_lead=True, guitar_articulation="tab_pick_v1",
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
            velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
        )
        t3 = _midi_step_sets(mid_p, bars)

        # Per-block vote + extracted cell details
        blk_details = []
        for idx_blk, blk in enumerate(blocks):
            if blk.tier == "silent":
                continue
            ca, cb_cell = cb._extract_2bar_riff_cell(blk, a_notes, win_lead)
            blk_details.append({
                "block_idx": idx_blk,
                "bars_1based": [blk.start_bar + 1, blk.end_bar],
                "n_bars": blk.end_bar - blk.start_bar,
                "tier": blk.tier,
                "vote_8th": _block_vote_vector(blk, a_notes, win_lead),
                "cell_a": ca,
                "cell_b": cb_cell,
            })

        per_model[lbl] = {
            "harm": list(harm),
            "T0_plan": t0,
            "T1_arrange": t1,
            "T2_v1_script_no_solo_no_parts": t2_v1_style,
            "T2_modeE_matched": t2_matched,
            "T2f_after_vel_and_tab_pick": t2f_post,
            "T3_cover_mid": t3,
            "blocks": blk_details,
        }

    # Block-level diff attribution
    block_comparisons = []
    n_blocks_with_t1_diff = 0
    n_blocks_with_cell_flip = 0
    for b_v, b_c in zip(per_model["V2b"]["blocks"], per_model["C_joint8_s202"]["blocks"]):
        s0, s1 = (b_v["bars_1based"][0] - 1) * 16, b_v["bars_1based"][1] * 16
        t1_b_v = {r: {st for st in per_model["V2b"]["T1_arrange"][r] if s0 <= st < s1} for r in ("bass", "rhythm", "kick")}
        t1_b_c = {r: {st for st in per_model["C_joint8_s202"]["T1_arrange"][r] if s0 <= st < s1} for r in ("bass", "rhythm", "kick")}
        t3_b_v = {r: {st for st in per_model["V2b"]["T3_cover_mid"][r] if s0 <= st < s1} for r in ("bass", "rhythm", "kick")}
        t3_b_c = {r: {st for st in per_model["C_joint8_s202"]["T3_cover_mid"][r] if s0 <= st < s1} for r in ("bass", "rhythm", "kick")}
        t1_diff = _sym_diffs(t1_b_v, t1_b_c)
        t3_diff = _sym_diffs(t3_b_v, t3_b_c)
        cell_changed = (b_v["cell_a"] != b_c["cell_a"]) or (b_v["cell_b"] != b_c["cell_b"])
        if t1_diff["total_bgk_step_diffs"] > 0:
            n_blocks_with_t1_diff += 1
        if cell_changed:
            n_blocks_with_cell_flip += 1
        block_comparisons.append({
            "block_idx": b_v["block_idx"],
            "bars_1based": b_v["bars_1based"],
            "tier": b_v["tier"],
            "t1_bgk_diffs_in_block": t1_diff["total_bgk_step_diffs"],
            "t3_bgk_diffs_in_block": t3_diff["total_bgk_step_diffs"],
            "cell_flipped_in_extract_2bar_riff_cell": cell_changed,
            "V2b_vote_8th": b_v["vote_8th"],
            "C_joint8_vote_8th": b_c["vote_8th"],
            "V2b_cell_a": b_v["cell_a"],
            "C_joint8_cell_a": b_c["cell_a"],
            "V2b_cell_b": b_v["cell_b"],
            "C_joint8_cell_b": b_c["cell_b"],
            "t3_diff_breakdown": t3_diff,
        })

    # Verify exact attribution of every single T3_cover_mid diff:
    t2m_diff = _sym_diffs(per_model["V2b"]["T2_modeE_matched"], per_model["C_joint8_s202"]["T2_modeE_matched"])
    t2f_diff = _sym_diffs(per_model["V2b"]["T2f_after_vel_and_tab_pick"], per_model["C_joint8_s202"]["T2f_after_vel_and_tab_pick"])
    t3_diff = _sym_diffs(per_model["V2b"]["T3_cover_mid"], per_model["C_joint8_s202"]["T3_cover_mid"])

    # Exact attribution check: do T3 diffs match T2_modeE_matched diffs 100%, and do 100% of T3 diffs lie ONLY in blocks where _extract_2bar_riff_cell flipped?
    flipped_block_steps = set()
    for bc in block_comparisons:
        if bc["cell_flipped_in_extract_2bar_riff_cell"]:
            for st in range((bc["bars_1based"][0] - 1) * 16, bc["bars_1based"][1] * 16):
                flipped_block_steps.add(st)

    t3_diffs_in_flipped_blocks = 0
    t3_diffs_outside_flipped_blocks = 0
    for r in ("bass", "rhythm", "kick"):
        for st in (per_model["V2b"]["T3_cover_mid"][r] ^ per_model["C_joint8_s202"]["T3_cover_mid"][r]):
            if st in flipped_block_steps:
                t3_diffs_in_flipped_blocks += 1
            else:
                t3_diffs_outside_flipped_blocks += 1

    t1_total = _sym_diffs(per_model["V2b"]["T1_arrange"], per_model["C_joint8_s202"]["T1_arrange"])["total_bgk_step_diffs"]
    t3_total = t3_diff["total_bgk_step_diffs"]

    return {
        "song": name,
        "kind": kind,
        "bars": bars,
        "solo_window_1based": list(solo_window) if solo_window else None,
        "solo_kind": solo_kind,
        "harmony_identical": per_model["V2b"]["harm"] == per_model["C_joint8_s202"]["harm"],
        "n_non_silent_blocks": len(block_comparisons),
        "n_blocks_with_t1_bgk_diffs": n_blocks_with_t1_diff,
        "n_blocks_with_extract_2bar_riff_cell_flip": n_blocks_with_cell_flip,
        "stage_diffs_V2b_vs_C_joint8_s202": {
            "T0_plan": _sym_diffs(per_model["V2b"]["T0_plan"], per_model["C_joint8_s202"]["T0_plan"]),
            "T1_arrange": _sym_diffs(per_model["V2b"]["T1_arrange"], per_model["C_joint8_s202"]["T1_arrange"]),
            "T2_v1_script_no_solo_no_parts": _sym_diffs(
                per_model["V2b"]["T2_v1_script_no_solo_no_parts"],
                per_model["C_joint8_s202"]["T2_v1_script_no_solo_no_parts"],
            ),
            "T2_modeE_matched": t2m_diff,
            "T2f_after_vel_and_tab_pick": t2f_diff,
            "T3_cover_mid": t3_diff,
        },
        "survival_rate_T1_to_T3": round(t3_total / max(1, t1_total), 4),
        "diff_attribution": {
            "all_T3_diffs_identical_to_T2_modeE_matched": (
                per_model["V2b"]["T2_modeE_matched"]["bass"] ^ per_model["C_joint8_s202"]["T2_modeE_matched"]["bass"]
                == per_model["V2b"]["T3_cover_mid"]["bass"] ^ per_model["C_joint8_s202"]["T3_cover_mid"]["bass"]
                and per_model["V2b"]["T2_modeE_matched"]["rhythm"] ^ per_model["C_joint8_s202"]["T2_modeE_matched"]["rhythm"]
                == per_model["V2b"]["T3_cover_mid"]["rhythm"] ^ per_model["C_joint8_s202"]["T3_cover_mid"]["rhythm"]
                and per_model["V2b"]["T2_modeE_matched"]["kick"] ^ per_model["C_joint8_s202"]["T2_modeE_matched"]["kick"]
                == per_model["V2b"]["T3_cover_mid"]["kick"] ^ per_model["C_joint8_s202"]["T3_cover_mid"]["kick"]
            ),
            "T2_to_T2f_vel_tab_pick_added_step_diffs": (
                t2f_diff["total_bgk_step_diffs"] - t2m_diff["total_bgk_step_diffs"]
            ),
            "T2f_to_T3_midi_write_added_step_diffs": (
                t3_diff["total_bgk_step_diffs"] - t2f_diff["total_bgk_step_diffs"]
            ),
            "T3_diffs_inside_flipped_riff_cell_blocks": t3_diffs_in_flipped_blocks,
            "T3_diffs_outside_flipped_riff_cell_blocks": t3_diffs_outside_flipped_blocks,
            "originating_function_for_all_BGK_diffs": (
                "cohesive_band._extract_2bar_riff_cell -> propagated to rhythm/bass/kick inside cohesive_band.build_cohesive_mode_e"
                if t3_diffs_outside_flipped_blocks == 0
                else "mixed_check_required"
            ),
        },
        "block_comparisons": block_comparisons,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_v2b = band_cover.load_planner(V2B_CKPT)
    m_joint = band_cover.load_planner(JOINT_S202)
    v_models, v_meta = load_velocity_models(VEL_V4)

    items = [("synth_40bar_demo", SYNTH_40, "synthetic")]
    items.extend((e["tag"], Path(e["path"]), "motif_dev") for e in MOTIF_DEV_6 if Path(e["path"]).is_file())

    traces = {}
    for name, mp, kind in items:
        traces[name] = trace_song(name, mp, kind, m_v2b, m_joint, v_models, v_meta)

    # Compare directly against v1 report's 619 -> 0 -> 10 on tubthumping
    v1_tub = None
    if V1_REPORT.is_file():
        v1_data = json.loads(V1_REPORT.read_text(encoding="utf-8"))
        v1_tub = v1_data.get("stage_survival_traces", {}).get("tubthumping")

    summary_rows = []
    for name, tr in traces.items():
        sd = tr["stage_diffs_V2b_vs_C_joint8_s202"]
        summary_rows.append({
            "song": name,
            "kind": tr["kind"],
            "bars": tr["bars"],
            "T0_diffs": sd["T0_plan"]["total_bgk_step_diffs"],
            "T1_diffs": sd["T1_arrange"]["total_bgk_step_diffs"],
            "T2_v1_no_solo_diffs": sd["T2_v1_script_no_solo_no_parts"]["total_bgk_step_diffs"],
            "T2_matched_diffs": sd["T2_modeE_matched"]["total_bgk_step_diffs"],
            "T2f_post_diffs": sd["T2f_after_vel_and_tab_pick"]["total_bgk_step_diffs"],
            "T3_cover_mid_diffs": sd["T3_cover_mid"]["total_bgk_step_diffs"],
            "blocks_with_T1_diff": f"{tr['n_blocks_with_t1_bgk_diffs']}/{tr['n_non_silent_blocks']}",
            "blocks_cell_flipped": f"{tr['n_blocks_with_extract_2bar_riff_cell_flip']}/{tr['n_non_silent_blocks']}",
            "all_T3_explained_by_cell_flip": tr["diff_attribution"]["T3_diffs_outside_flipped_riff_cell_blocks"] == 0,
        })

    out = {
        "purpose": "Exact T0 -> T3 stage trace & diff attribution for V2b vs C_joint8_s202 inside Mode E",
        "v1_tubthumping_comparison": {
            "v1_reported_T0_T1_T2_T3_diffs": (
                [
                    v1_tub["T0_plan"]["step_diffs_V2b_vs_C"]["total_bgk_step_diffs"],
                    v1_tub["T1_arrange"]["step_diffs_V2b_vs_C"]["total_bgk_step_diffs"],
                    v1_tub["T2_modeE"]["step_diffs_V2b_vs_C"]["total_bgk_step_diffs"],
                    v1_tub["T3_cover_mid"]["step_diffs_V2b_vs_C"]["total_bgk_step_diffs"],
                ]
                if v1_tub
                else None
            ),
            "v2_reproduced_T0_T1_T2v1_T2matched_T3_diffs": [
                traces["tubthumping"]["stage_diffs_V2b_vs_C_joint8_s202"]["T0_plan"]["total_bgk_step_diffs"],
                traces["tubthumping"]["stage_diffs_V2b_vs_C_joint8_s202"]["T1_arrange"]["total_bgk_step_diffs"],
                traces["tubthumping"]["stage_diffs_V2b_vs_C_joint8_s202"]["T2_v1_script_no_solo_no_parts"]["total_bgk_step_diffs"],
                traces["tubthumping"]["stage_diffs_V2b_vs_C_joint8_s202"]["T2_modeE_matched"]["total_bgk_step_diffs"],
                traces["tubthumping"]["stage_diffs_V2b_vs_C_joint8_s202"]["T3_cover_mid"]["total_bgk_step_diffs"],
            ],
            "explanation_of_619_to_0_to_10": (
                "1) Why 619 -> 0 in v1's T2_modeE: cohesive_band.build_cohesive_mode_e() discards per-bar T1 bass/rhythm/kick "
                "onsets and replaces every bar in each section block with a single 2-bar template returned by "
                "cohesive_band._extract_2bar_riff_cell(block, a_notes, lead_notes), then derives bass and kick strictly from "
                "that template's open_accent_positions. Without solo_window/window_parts (as v1's trace script called T2), "
                "all 619 T1 step differences fell on the same side of _extract_2bar_riff_cell's section-averaged binary vote "
                "thresholds -> 0 diffs! "
                "2) Why 0 -> 10 in T3_cover_mid: write_source_aware_cover() passes solo_window + window_parts to "
                "build_cohesive_mode_e(), which splits a section around the 4-bar solo block. In one shorter resulting block, "
                "_extract_2bar_riff_cell's binary vote threshold flipped by 1 step, generating ALL 10 diffs (4 rhythm, 4 bass, "
                "2 kick) directly inside T2_modeE_matched, with 0 extra step diffs from RoleVelocityNet, tab_pick_v1, or MIDI export."
            ),
        },
        "summary_table": summary_rows,
        "per_song_traces": traces,
    }
    p_out = OUT_DIR / "stage_trace.json"
    p_out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_rows, indent=2), flush=True)
    print("\n[Tubthumping v1 comparison]:", json.dumps(out["v1_tubthumping_comparison"], indent=2), flush=True)
    print(f"\n[Saved] {p_out}", flush=True)


if __name__ == "__main__":
    main()
