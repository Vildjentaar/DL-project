"""Arrangement Musicality v3 — Purely Symbolic Evaluation (ZERO WAV/MP3 rendering, ZERO new training).

1. Stage 1: Verify melodic_v2 solo symbolically vs v1 phrased solo on independent motif_dev songs
            (calm: Depeche Mode, energetic: Buddy Holly + Hall & Oates, plus short-gap / no-gap checks).
2. Stage 2: Generate 8-12 candidate transition CSV across independent motif_dev songs (blank human columns);
            record 75% target as 'ölçülemedi'.
3. Stage 3: Isolate RiffCellSelector effect across Variants A (rule E2), B (E2+selector all),
            and C (E2+selector phrase_endings only) on the exact same independent motif_dev songs.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

import diagnose_stage1_musicality as diag1
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import cohesive_v2 as cv2
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import parse_chord, track_pitch_events
from songgen.cover.performance import midi_tick_seconds
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs/arrangement_musicality_v3"
S1 = OUT / "stage1_solo_symbolic"
S3 = OUT / "stage3_riff_selector_ablation"

CLEAN_PLANNER = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
RIFF_SELECTOR = H / "outputs/arrangement_musicality_v2/stage3_training/riff_cell_selector.pt"

# Independent motif_dev songs (strictly excluding Tubthumping, Heart, 70 screened, v2 test, and 3 calibration songs)
MOTIF_DEV_SONGS = [
    {
        "tag": "depeche_mode",
        "character": "calm_sparser_120bpm",
        "composition_id": "starock:Depeche_Mode/People_Are_People.mid",
        "group_key_v2": "grp2:fd8b2aa21ddcca56",
        "path": P / r"data\data\Depeche_Mode\People_Are_People.mid",
    },
    {
        "tag": "buddy_holly",
        "character": "energetic_faster_127bpm",
        "composition_id": "starock:Buddy_Holly/Thatll_Be_The_Day.1.mid",
        "group_key_v2": "grp2:b58e2ba6ebb59789",
        "path": P / r"data\data\Buddy_Holly\Thatll_Be_The_Day.1.mid",
    },
    {
        "tag": "hall_oates",
        "character": "pop_rock_126bpm",
        "composition_id": "starock:Hall_and_Oates/Kiss_On_My_List.1.mid",
        "group_key_v2": "grp2:7a50dc0616fb816c",
        "path": P / r"data\data\Hall_and_Oates\Kiss_On_My_List.1.mid",
    },
]

NAMES = diag1.NAMES


def pitch_name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def symbolic_midi_check(gen_mid_path: Path, src_mid_path: Path, lead_key, start_bar: int, bars: int) -> dict:
    gen = MidiFile(gen_mid_path)
    src = MidiFile(src_mid_path)
    tpb = gen.ticks_per_beat
    max_tick = max(sum(m.time for m in tr) for tr in gen.tracks)
    limit = bars * 4 * src.ticks_per_beat
    offset = (start_bar - 1) * 4 * src.ticks_per_beat

    src_lead = sorted(
        (s_on - offset, min(s_off, offset + limit) - offset, p, v)
        for s_on, s_off, p, v in track_pitch_events(src, lead_key)
        if offset <= s_on < offset + limit and s_off > s_on
    )
    gen_lead_idx = next(i for i, t in enumerate(gen.tracks) if t.name == "lead")
    gen_lead = sorted(track_pitch_events(gen, (gen_lead_idx, sa.ALL_CHANNELS["lead"], lead_key[2], "lead")))

    def tempos(mf: MidiFile, off: int, lim: int):
        out, tk = [], 0
        init = 500000
        for msg in mf.merged_track:
            tk += msg.time
            if msg.type == "set_tempo":
                if tk <= off:
                    init = msg.tempo
                elif tk < off + lim:
                    out.append((tk - off, msg.tempo))
        return [(0, init)] + out if (not out or out[0][0] != 0) else out

    src_t = tempos(src, offset, limit)
    gen_t = tempos(gen, 0, limit)

    dangling, overlaps, overflow = 0, 0, 0
    final_pw = {}
    lead_bars, solo_bars = set(), set()
    for tr in gen.tracks[1:]:
        name = tr.name or "unnamed"
        tk = 0
        active = {}
        lpw = 0
        for m in tr:
            tk += m.time
            if m.type == "pitchwheel":
                lpw = m.pitch
            elif m.type == "note_on" and m.velocity > 0:
                b = int(tk // (4 * tpb)) + 1
                if name == "lead":
                    lead_bars.add(b)
                elif name == "guitar_feature":
                    solo_bars.add(b)
                if m.note in active and name != "lead":
                    overlaps += 1
                active[m.note] = tk
                if tk >= max_tick:
                    overflow += 1
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                active.pop(m.note, None)
        if name != "lead":
            dangling += len(active)
        final_pw[name] = lpw

    return {
        "lead_exact_match": src_lead == gen_lead,
        "tempo_map_exact_match": src_t == gen_t,
        "dangling_unclosed_notes": dangling,
        "same_pitch_overlaps_non_lead": overlaps,
        "overflow_notes": overflow,
        "solo_lead_overlap_bars": sorted(lead_bars & solo_bars),
        "final_pitchwheel_by_track": final_pw,
    }


def backing_tracks_identical(mid_a: Path, mid_b: Path) -> bool:
    ma, mb = MidiFile(mid_a), MidiFile(mid_b)
    ta = {t.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in t] for t in ma.tracks}
    tb = {t.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in t] for t in mb.tracks}
    return all(ta.get(r) == tb.get(r) for r in ("lead", "bass", "rhythm", "drums"))


def detailed_solo_metrics(mid_path: Path, solo_window: tuple[int, int], lead_notes: list[tuple[int, int, int]]) -> dict:
    s_bar, e_bar = solo_window  # 1-based [s_bar, e_bar)
    solo_bars_count = e_bar - s_bar
    start_step = (s_bar - 1) * 16
    end_step = (e_bar - 1) * 16
    _, _, grid = diag1.parse_bar_grid(mid_path)
    mf = MidiFile(mid_path)
    gf = next((t for t in mf.tracks if t.name == "guitar_feature"), None)
    pws = [m.pitch for m in gf if m.type == "pitchwheel"] if gf else []

    solo_ev = []
    for b in range(s_bar, e_bar):
        for st, dur, p, v in sorted(grid["guitar_feature"].get(b, [])):
            solo_ev.append(((b - 1) * 16 + st, dur, p, v))

    if not solo_ev:
        return {"note_count": 0}

    occupied = set()
    for st, dur, _, _ in solo_ev:
        for s in range(st, min(end_step, st + dur)):
            occupied.add(s)
    total_steps = solo_bars_count * 16
    rest_steps = total_steps - len(occupied)
    last_end_step = max(st + dur for st, dur, _, _ in solo_ev)
    clearance_steps = end_step - last_end_step
    pitches = [p for _, _, p, _ in solo_ev]

    # Preceding source motif (last 4 notes before solo start)
    prec = [n for n in sorted(lead_notes) if max(0, start_step - 160) <= n[0] < start_step][-4:]
    prec_desc = [f"b{n[0]//16+1}.s{n[0]%16}:{pitch_name(n[1])}(d={n[2]})" for n in prec]
    call_ev = [e for e in solo_ev if e[0] < start_step + 16]
    call_desc = [f"s{e[0]%16}:{pitch_name(e[2])}(d={e[1]})" for e in call_ev]
    # Check interval contour transfer between preceding motif and Bar 1 Call
    prec_ivs = [prec[i + 1][1] - prec[i][1] for i in range(len(prec) - 1)]
    call_ivs = [call_ev[i + 1][2] - call_ev[i][2] for i in range(len(call_ev) - 1)]

    return {
        "solo_bars_one_based_inclusive": [s_bar, e_bar - 1],
        "note_count": len(solo_ev),
        "rest_steps_out_of_total": f"{rest_steps}/{total_steps}",
        "rest_ratio": round(rest_steps / total_steps, 3),
        "register_midi": [min(pitches), max(pitches)],
        "register_names": [pitch_name(min(pitches)), pitch_name(max(pitches))],
        "pitchwheel_events": len(pws),
        "pitchwheel_ends_at_zero": (pws[-1] == 0) if pws else True,
        "clearance_before_band_reentry_16ths": clearance_steps,
        "clearance_before_band_reentry_beats": round(clearance_steps / 4.0, 2),
        "preceding_source_motif": prec_desc,
        "preceding_intervals": prec_ivs,
        "solo_bar1_call": call_desc,
        "solo_bar1_call_intervals": call_ivs,
    }


def compute_variant_metrics(mid_path: Path, meta: dict, lead_notes: list[tuple[int, int, int]]) -> dict:
    d = diag1.analyze_song(mid_path.stem, mid_path, [])
    _, total_bars, grid = diag1.parse_bar_grid(mid_path)

    # Core first-half 2-bar return Jaccard
    first_half = {}
    for b in range(1, total_bars + 1):
        g_ev = grid["rhythm"].get(b, [])
        first_half[b] = {st for st, _, _, _ in g_ev if st < 8}
    core_j = [
        len(first_half[b] & first_half[b + 2]) / len(first_half[b] | first_half[b + 2])
        for b in range(1, total_bars - 1)
        if first_half[b] and first_half[b + 2]
    ]

    # Guitar density on bars where lead is busy (>=3 lead notes in bar)
    lead_on = Counter(pos // 16 + 1 for pos, _, _ in lead_notes)
    busy_bars = [b for b, cnt in lead_on.items() if cnt >= 3 and b <= total_bars]
    g_busy_attacks = [len({st for st, _, _, _ in grid["rhythm"].get(b, [])}) for b in busy_bars]
    g_busy_notes = [len(grid["rhythm"].get(b, [])) for b in busy_bars]

    edits = meta.get("edits", {})
    secs = edits.get("sections", [])
    distinct_cells = len({s.get("cell_name") for s in secs if s.get("cell_name")})
    ending_counts = {k: v for k, v in edits.items() if k.startswith("ending_")}
    distinct_endings = sum(1 for v in ending_counts.values() if v > 0)
    interventions = edits.get("selector_interventions", [])

    return {
        "guitar_bass_jaccard": d["mean_guitar_bass_step_jaccard"],
        "bass_kick_ratio": d["mean_bass_on_kick_ratio"],
        "core_first_half_2bar_jaccard": round(float(np.mean(core_j)), 3) if core_j else 0.0,
        "distinct_riff_cells": distinct_cells,
        "distinct_phrase_endings": distinct_endings,
        "ending_counts": ending_counts,
        "busy_lead_bars_count": len(busy_bars),
        "mean_guitar_attacks_over_busy_lead": round(float(np.mean(g_busy_attacks)), 3) if g_busy_attacks else 0.0,
        "mean_guitar_notes_over_busy_lead": round(float(np.mean(g_busy_notes)), 3) if g_busy_notes else 0.0,
        "selector_intervened_bars": [x["bar"] for x in interventions],
        "selector_changed_bars": [x["bar"] for x in interventions if x["changed_from_rule"]],
        "selector_changed_count": sum(1 for x in interventions if x["changed_from_rule"]),
        "selector_total_eligible": len(interventions),
    }


def main() -> int:
    S1.mkdir(parents=True, exist_ok=True)
    S3.mkdir(parents=True, exist_ok=True)

    planner = band_cover.load_planner(CLEAN_PLANNER)
    stage1_report: dict = {"two_independent_full_solo_songs": {}, "no_4bar_gap_and_short_answer_checks": {}}
    stage2_rows: list[dict] = []
    stage3_report: dict = {"per_song": {}, "summary_means": {}}

    # =========================================================================
    # STAGE 1 & STAGE 3 ON INDEPENDENT motif_dev SONGS (PURELY SYMBOLIC!)
    # =========================================================================
    for song in MOTIF_DEV_SONGS:
        tag = song["tag"]
        src_path = song["path"]
        raw = src_path.read_bytes()
        parts = read_parts(raw)
        lead_key = band_cover.select_lead_key(parts, None)
        lead_notes = monophonic(parts[lead_key])
        bars = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
        src_mid = MidiFile(src_path)
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)

        # --- Stage 1: Solo v1 (phrased) vs melodic_v2 on identical Mode E2 backing ---
        if tag in ("depeche_mode", "buddy_holly"):
            p_v1 = S1 / f"{tag}_modeE2_solo_v1.mid"
            p_v2 = S1 / f"{tag}_modeE2_solo_v2.mid"
            m_v1 = band_cover.write_source_aware_cover(
                p_v1, planner, src_mid, parts, lead_key, lead_notes, bars, tempo, "metal",
                mode="E2", full_song=True, add_solo=True, solo_mode="phrased", preserve_source_lead=True,
            )
            m_v2 = band_cover.write_source_aware_cover(
                p_v2, planner, src_mid, parts, lead_key, lead_notes, bars, tempo, "metal",
                mode="E2", full_song=True, add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            )
            backing_same = backing_tracks_identical(p_v1, p_v2)
            sym_v2 = symbolic_midi_check(p_v2, src_path, lead_key, 1, bars)
            assert backing_same, f"{tag}: backing changed between v1 and v2 solo!"
            assert sym_v2["lead_exact_match"] and sym_v2["tempo_map_exact_match"]
            assert sym_v2["dangling_unclosed_notes"] == 0 and sym_v2["same_pitch_overlaps_non_lead"] == 0
            assert not sym_v2["solo_lead_overlap_bars"]
            stage1_report["two_independent_full_solo_songs"][tag] = {
                "composition_id": song["composition_id"],
                "group_key_v2": song["group_key_v2"],
                "character": song["character"],
                "bars": bars,
                "tempo_bpm": tempo,
                "backing_and_lead_identical_v1_vs_v2": backing_same,
                "symbolic_verification_v2": sym_v2,
                "solo_v1_phrased": detailed_solo_metrics(p_v1, tuple(m_v1["solo_window_one_based"]), lead_notes),
                "solo_v2_melodic_v2": detailed_solo_metrics(p_v2, tuple(m_v2["solo_window_one_based"]), lead_notes),
            }
            print(f"[Stage1] {tag}: backing_same={backing_same}, v2_solo={stage1_report['two_independent_full_solo_songs'][tag]['solo_v2_melodic_v2']}")

        # --- Stage 3: Variant A (rule E2), B (E2+selector all), C (E2+selector phrase_endings) ---
        var_results = {}
        for v_name, sel_ckpt, sel_scope in [
            ("A_rule_E2", None, "all"),
            ("B_E2_selector_all", RIFF_SELECTOR, "all"),
            ("C_E2_selector_phrase_endings", RIFF_SELECTOR, "phrase_endings"),
        ]:
            out_mid = S3 / f"{tag}_{v_name}.mid"
            meta = band_cover.write_source_aware_cover(
                out_mid, planner, src_mid, parts, lead_key, lead_notes, bars, tempo, "metal",
                mode="E2", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, riff_selector_checkpoint=sel_ckpt, riff_selector_scope=sel_scope,
            )
            sym = symbolic_midi_check(out_mid, src_path, lead_key, 1, bars)
            assert sym["lead_exact_match"] and sym["tempo_map_exact_match"]
            assert sym["dangling_unclosed_notes"] == 0 and sym["same_pitch_overlaps_non_lead"] == 0
            assert not sym["solo_lead_overlap_bars"]
            vm = compute_variant_metrics(out_mid, meta, lead_notes)
            vm["symbolic_ok"] = True
            var_results[v_name] = vm

            # Stage 2: collect candidate transition bars from Variant A (3-4 per song -> 10-12 total)
            if v_name == "A_rule_E2":
                sec_map = midi_tick_seconds(MidiFile(out_mid))
                tpb = MidiFile(out_mid).ticks_per_beat
                secs = meta["edits"]["sections"]
                # Pick up to 4 clear section boundaries (excluding bar 1)
                picked = 0
                for idx in range(1, len(secs)):
                    prev_s, cur_s = secs[idx - 1], secs[idx]
                    b1 = cur_s["bars_one_based"][0]
                    if b1 <= 2 or picked >= 4:
                        continue
                    tick = min(len(sec_map) - 1, (b1 - 1) * 4 * tpb)
                    t_s = round(float(sec_map[tick]), 2)
                    reason = f"multicue_section_change:{prev_s['tier']}->{cur_s['tier']} (prev_block={prev_s['bars_one_based']}, cur_block={cur_s['bars_one_based']})"
                    stage2_rows.append({
                        "composition_id": song["composition_id"],
                        "group_key_v2": song["group_key_v2"],
                        "bar_one_based": b1,
                        "timestamp_s": t_s,
                        "auto_candidate_reason": reason,
                        "human_is_transition": "",
                        "expected_energy_direction": "",
                        "human_rationale": "",
                    })
                    picked += 1

        stage3_report["per_song"][tag] = {
            "composition_id": song["composition_id"],
            "group_key_v2": song["group_key_v2"],
            "variants": var_results,
            "delta_C_minus_A": {
                "guitar_bass_jaccard": round(var_results["C_E2_selector_phrase_endings"]["guitar_bass_jaccard"] - var_results["A_rule_E2"]["guitar_bass_jaccard"], 4),
                "bass_kick_ratio": round(var_results["C_E2_selector_phrase_endings"]["bass_kick_ratio"] - var_results["A_rule_E2"]["bass_kick_ratio"], 4),
                "core_first_half_2bar_jaccard": round(var_results["C_E2_selector_phrase_endings"]["core_first_half_2bar_jaccard"] - var_results["A_rule_E2"]["core_first_half_2bar_jaccard"], 4),
                "distinct_phrase_endings": var_results["C_E2_selector_phrase_endings"]["distinct_phrase_endings"] - var_results["A_rule_E2"]["distinct_phrase_endings"],
                "mean_guitar_attacks_over_busy_lead": round(var_results["C_E2_selector_phrase_endings"]["mean_guitar_attacks_over_busy_lead"] - var_results["A_rule_E2"]["mean_guitar_attacks_over_busy_lead"], 4),
            },
            "delta_B_minus_A": {
                "guitar_bass_jaccard": round(var_results["B_E2_selector_all"]["guitar_bass_jaccard"] - var_results["A_rule_E2"]["guitar_bass_jaccard"], 4),
                "bass_kick_ratio": round(var_results["B_E2_selector_all"]["bass_kick_ratio"] - var_results["A_rule_E2"]["bass_kick_ratio"], 4),
                "distinct_riff_cells": var_results["B_E2_selector_all"]["distinct_riff_cells"] - var_results["A_rule_E2"]["distinct_riff_cells"],
            },
        }
        print(f"[Stage3] {tag}: A_gb={var_results['A_rule_E2']['guitar_bass_jaccard']} B_gb={var_results['B_E2_selector_all']['guitar_bass_jaccard']} C_gb={var_results['C_E2_selector_phrase_endings']['guitar_bass_jaccard']} | C_changed={var_results['C_E2_selector_phrase_endings']['selector_changed_bars']} | C_endings={var_results['C_E2_selector_phrase_endings']['ending_counts']}")

    # --- Stage 1 Third Example: (a) Real motif_dev excerpt without >=4-bar gap (Hall & Oates Bars 4-27) + (b) Synthetic 2-bar internal gap short-answer check ---
    ho = MOTIF_DEV_SONGS[2]
    ho_raw = ho["path"].read_bytes()
    ho_parts = read_parts(ho_raw)
    ho_lk = band_cover.select_lead_key(ho_parts, None)
    ho_all = monophonic(ho_parts[ho_lk])
    ho_src = MidiFile(ho["path"])
    ho_bpm = next((round(tempo2bpm(m.tempo)) for m in ho_src.merged_track if m.type == "set_tempo"), 126)
    ex_start, ex_bars = 4, 24
    lo_s, hi_s = (ex_start - 1) * 16, (ex_start - 1 + ex_bars) * 16
    ex_lead = [(p - lo_s, pitch, min(d, hi_s - p)) for p, pitch, d in ho_all if lo_s <= p < hi_s]
    p_nogap = S1 / "hall_oates_bars4_27_no_4bar_gap_melodic_v2.mid"
    m_nogap = band_cover.write_source_aware_cover(
        p_nogap, planner, ho_src, ho_parts, ho_lk, ex_lead, ex_bars, ho_bpm, "metal",
        mode="E2", start_bar=ex_start, full_song=True, add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
    )
    sym_nogap = symbolic_midi_check(p_nogap, ho["path"], ho_lk, ex_start, ex_bars)
    stage1_report["no_4bar_gap_and_short_answer_checks"]["hall_oates_bars4_27_continuous_lead"] = {
        "composition_id": ho["composition_id"],
        "excerpt_bars": [ex_start, ex_start + ex_bars - 1],
        "solo_window_one_based": m_nogap["solo_window_one_based"],
        "solo_notes": m_nogap["solo_notes"],
        "forced_solo_over_lead": m_nogap["solo_notes"] > 0,
        "symbolic_verification": sym_nogap,
    }

    # Short 2-bar internal gap check (clearly labeled synthetic_2bar_gap_control)
    counts_syn = np.full(16, 20.0)
    lead_syn = [(b * 16 + off, 67 + (off // 4), 2) for b in range(16) if b not in (8, 9) for off in (0, 4, 8)]
    chords_syn = [parse_chord("D:M" if (s // 2) % 2 == 0 else "G:M") for s in range(32)]
    w4_syn = sa.find_solo_window(lead_syn, counts_syn, 16, solo_bars=4)
    w2_syn = cv2.find_short_guitar_answer_window(lead_syn, counts_syn, 16, answer_bars=2)
    ans_notes, ans_curves = cv2.build_melodic_solo_v2(lead_syn, chords_syn, w2_syn[0], solo_bars=2)
    p_syn = S1 / "synthetic_2bar_internal_gap_short_answer.mid"
    cb.write_articulated_notes_midi(p_syn, ans_notes, 120, bars=16, pitch_curves=ans_curves)
    stage1_report["no_4bar_gap_and_short_answer_checks"]["synthetic_2bar_internal_gap_control"] = {
        "label": "synthetic_control_not_motif_dev",
        "w4_found": w4_syn,
        "w2_found": list(w2_syn),
        "short_answer_metrics": detailed_solo_metrics(p_syn, w2_syn, lead_syn),
    }

    # --- Stage 3 Summary Means ---
    for v_name in ("A_rule_E2", "B_E2_selector_all", "C_E2_selector_phrase_endings"):
        vals = [stage3_report["per_song"][t]["variants"][v_name] for t in stage3_report["per_song"]]
        stage3_report["summary_means"][v_name] = {
            "mean_guitar_bass_jaccard": round(float(np.mean([x["guitar_bass_jaccard"] for x in vals])), 4),
            "mean_bass_kick_ratio": round(float(np.mean([x["bass_kick_ratio"] for x in vals])), 4),
            "mean_core_first_half_2bar_jaccard": round(float(np.mean([x["core_first_half_2bar_jaccard"] for x in vals])), 4),
            "mean_distinct_riff_cells": round(float(np.mean([x["distinct_riff_cells"] for x in vals])), 2),
            "mean_distinct_phrase_endings": round(float(np.mean([x["distinct_phrase_endings"] for x in vals])), 2),
            "mean_guitar_attacks_over_busy_lead": round(float(np.mean([x["mean_guitar_attacks_over_busy_lead"] for x in vals])), 3),
        }

    # Write Stage 1 JSON, Stage 2 CSV, Stage 3 JSON
    (S1 / "stage1_solo_symbolic_report.json").write_text(json.dumps(stage1_report, indent=2) + "\n", encoding="utf-8")
    csv_path = OUT / "transition_annotation_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "composition_id", "group_key_v2", "bar_one_based", "timestamp_s",
                "auto_candidate_reason", "human_is_transition", "expected_energy_direction", "human_rationale",
            ],
        )
        writer.writeheader()
        writer.writerows(stage2_rows)
    (S3 / "stage3_riff_selector_ablation.json").write_text(json.dumps(stage3_report, indent=2) + "\n", encoding="utf-8")

    print(f"[Stage2] Wrote {len(stage2_rows)} candidate transitions to {csv_path}")
    print("[Stage3] Summary means:", json.dumps(stage3_report["summary_means"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
