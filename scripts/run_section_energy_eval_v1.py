"""Section Energy v1 Evaluation:
1. Evaluates Control (Mode E + melodic_v2, section_energy_mode='legacy') vs
   Candidate (Mode E + melodic_v2, section_energy_mode='role_guided_v1')
   strictly on 6 independent motif_dev full songs AND 18 8-bar windows from those same songs.
   Guitar articulation stays fixed ('legacy'); clean planner fixed (SHA-256 ac2f52b3...).
2. After freezing the candidate on motif_dev (ZERO tuning on screened groups), runs a single
   regression check on the 48 evaluated screened groups (v2 final set remains CLOSED).
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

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
from run_v3_symbolic_evaluation import symbolic_midi_check
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import track_pitch_events
from songgen.cover.pilot_data import read_parts, read_parts_for_window

V2_OUT = H / "outputs/arrangement_integration_eval_v2"
OUT = H / "outputs/arrangement_quality_v1/sections"
MID_DEV_DIR = OUT / "motif_dev_midis"
MID_48_DIR = OUT / "screened_48_regression_midis"


def safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or float(np.std(a)) <= 1e-9 or float(np.std(b)) <= 1e-9:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def symbolic_arrangement_metrics(src_parts: dict, src_lead_key, gen_mid_path: Path, start_bar: int, bars: int) -> dict:
    """Compute rise/drop direction, role activity correlations, bass/kick/guitar locks, lead-busy guitar density, and accent F1."""
    gen_mid = MidiFile(gen_mid_path)
    gen_parts = read_parts(gen_mid_path.read_bytes())
    src_win = sa.slice_parts(src_parts, start_bar - 1, bars)
    src_ra = per_role_bar_activity(src_win, src_lead_key, bars)

    gen_lead_key = next((k for k in gen_parts if k[3] == "lead"), None)
    gen_ra = per_role_bar_activity(gen_parts, gen_lead_key, bars)

    # 1. Per-role activity correlations (gen role vs src role, and gen total vs src total)
    corrs = {
        "total_backing": safe_corr(src_ra["total_backing"], gen_ra["total_backing"]),
        "drums": safe_corr(src_ra["drums"], gen_ra["drums"]),
        "bass": safe_corr(src_ra["bass"], gen_ra["bass"]),
        "harmony": safe_corr(src_ra["harmony"], gen_ra["harmony"]),
        "gen_drums_vs_src_total": safe_corr(src_ra["total_backing"], gen_ra["drums"]),
        "gen_harmony_vs_src_total": safe_corr(src_ra["total_backing"], gen_ra["harmony"]),
    }

    # 2. Rise & drop direction alignment on verified source rises/drops (>=25% change on active bars)
    sb = src_ra["total_backing"]
    gb = gen_ra["total_backing"]
    rise_hits, rise_tot, rise_deltas = 0, 0, []
    drop_hits, drop_tot, drop_deltas = 0, 0, []
    for b in range(1, bars):
        if sb[b - 1] <= 0 or sb[b] <= 0:
            continue
        if sb[b] >= 1.25 * sb[b - 1]:
            rise_tot += 1
            d = float(gb[b] - gb[b - 1])
            rise_deltas.append(d)
            if d > 0:
                rise_hits += 1
        elif sb[b] <= 0.75 * sb[b - 1]:
            drop_tot += 1
            d = float(gb[b] - gb[b - 1])
            drop_deltas.append(d)
            if d < 0:
                drop_hits += 1
    tot_rd = rise_tot + drop_tot
    rd_acc = round((rise_hits + drop_hits) / tot_rd, 4) if tot_rd else None

    # 3. Guitar-bass & bass-kick step overlap (lock metrics)
    g_steps = {st for k, ns in gen_parts.items() if k[3] == "rhythm" for st, _, _ in ns if 0 <= st < bars * 16}
    b_steps = {st for k, ns in gen_parts.items() if k[3] == "bass" for st, _, _ in ns if 0 <= st < bars * 16}
    k_steps = {st for k, ns in gen_parts.items() if k[1] == 9 for st, p, _ in ns if p in (35, 36) and 0 <= st < bars * 16}
    gb_ov = round(len(b_steps & g_steps) / len(b_steps), 4) if b_steps else None
    bk_ov = round(len(k_steps & b_steps) / len(k_steps), 4) if k_steps else None

    # 4. Guitar attack density over busy lead bars (src lead_onsets >= 5) vs quiet lead bars
    busy_lead_bars = [b for b in range(bars) if src_ra["lead"][b] >= 5]
    quiet_lead_bars = [b for b in range(bars) if src_ra["lead"][b] == 0 and sb[b] > 0]
    lead_busy_g_dens = round(float(np.mean([gen_ra["harmony"][b] for b in busy_lead_bars])), 2) if busy_lead_bars else None
    lead_quiet_g_dens = round(float(np.mean([gen_ra["harmony"][b] for b in quiet_lead_bars])), 2) if quiet_lead_bars else None

    return {
        "role_activity_corr": corrs,
        "rise_drop": {
            "n_rises": rise_tot, "rise_hits": rise_hits, "mean_gen_delta_on_rises": round(float(np.mean(rise_deltas)), 2) if rise_deltas else None,
            "n_drops": drop_tot, "drop_hits": drop_hits, "mean_gen_delta_on_drops": round(float(np.mean(drop_deltas)), 2) if drop_deltas else None,
            "direction_acc": rd_acc,
        },
        "guitar_bass_overlap": gb_ov,
        "bass_kick_overlap": bk_ov,
        "lead_busy_guitar_density": lead_busy_g_dens,
        "lead_quiet_guitar_density": lead_quiet_g_dens,
    }


def extract_role_events_simple(mid_path: Path, role_name: str) -> list:
    mid = MidiFile(mid_path)
    for tr in mid.tracks[1:]:
        if tr.name == role_name:
            tk, active, evs = 0, defaultdict(list), []
            for m in tr:
                tk += m.time
                if m.type == "note_on" and m.velocity > 0:
                    active[(m.channel, m.note)].append((tk, m.velocity))
                elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                    st = active.get((m.channel, m.note))
                    if st:
                        t0, vel = st.pop(0)
                        evs.append((t0, tk - t0, m.note, vel))
            return sorted(evs)
    return []


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    MID_DEV_DIR.mkdir(parents=True, exist_ok=True)
    MID_48_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA
    planner = band_cover.load_planner(CLEAN_CKPT)

    # =========================================================================
    # PART A1: 6 Independent motif_dev FULL SONGS (Control legacy vs Candidate role_guided_v1)
    # =========================================================================
    full_rows = []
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

        sdir = MID_DEV_DIR / f"full_{tag}"
        sdir.mkdir(parents=True, exist_ok=True)
        mid_ctrl = sdir / "control_legacy.mid"
        mid_cand = sdir / "candidate_role_guided_v1.mid"
        ref_mid = sdir / "reference_restored.mid"

        meta_ctrl = band_cover.write_source_aware_cover(
            mid_ctrl, planner, src_mid, parts, lead_key, all_lead, bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="legacy", section_energy_mode="legacy",
        )
        meta_cand = band_cover.write_source_aware_cover(
            mid_cand, planner, src_mid, parts, lead_key, all_lead, bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="legacy", section_energy_mode="role_guided_v1",
        )
        g_tracks, _ = restore_reference(src_path, ref_mid, 1, bars)
        case = {
            "id": tag, "bars": bars, "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": g_tracks},
            "rule_based": generated_spec(mid_ctrl),
            "learned": generated_spec(mid_cand),
        }
        sc = score_case(sdir, case)["conditions"]
        m_ctrl = symbolic_arrangement_metrics(parts, lead_key, mid_ctrl, 1, bars)
        m_cand = symbolic_arrangement_metrics(parts, lead_key, mid_cand, 1, bars)
        sym_ctrl = symbolic_midi_check(mid_ctrl, src_path, lead_key, 1, bars)
        sym_cand = symbolic_midi_check(mid_cand, src_path, lead_key, 1, bars)
        solo_same = extract_role_events_simple(mid_ctrl, "guitar_feature") == extract_role_events_simple(mid_cand, "guitar_feature")

        full_rows.append({
            "tag": tag, "artist": song["artist"], "title": song["title"], "bars": bars,
            "lead_exact_match": sym_cand["lead_exact_match"],
            "tempo_exact_match": sym_cand["tempo_map_exact_match"],
            "solo_exact_match": solo_same,
            "ctrl_tiers": dict(Counter(meta_ctrl["tiers"])),
            "cand_tiers": dict(Counter(meta_cand["tiers"])),
            "role_energy_info": meta_cand["edits"].get("section_energy", {}),
            "ctrl_metrics": {**m_ctrl, "accent_f1": round(sc["rule_based"]["accent_f1"], 4) if sc["rule_based"]["accent_f1"] is not None else None,
                             "bar_activity_corr_scorer": round(sc["rule_based"]["bar_activity_correlation"], 4) if sc["rule_based"]["bar_activity_correlation"] is not None else None},
            "cand_metrics": {**m_cand, "accent_f1": round(sc["learned"]["accent_f1"], 4) if sc["learned"]["accent_f1"] is not None else None,
                             "bar_activity_corr_scorer": round(sc["learned"]["bar_activity_correlation"], 4) if sc["learned"]["bar_activity_correlation"] is not None else None},
        })

    # =========================================================================
    # PART A2: 18 8-bar windows drawn from those exact 6 motif_dev songs (3 per song)
    # =========================================================================
    win_rows = []
    for song in MOTIF_DEV_6:
        tag = song["tag"]
        src_path = song["path"]
        raw = src_path.read_bytes()
        parts = read_parts(raw)
        bars_total = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

        for sb in (1, max(9, bars_total // 3), max(17, (2 * bars_total) // 3)):
            if sb + 7 > bars_total:
                continue
            lead_key, _ = band_cover.select_lead_key_for_window(parts, None, sb, 8)
            all_lead = monophonic(parts[lead_key])
            s0 = (sb - 1) * 16
            win_lead = [(p - s0, pt, min(d, s0 + 128 - p)) for p, pt, d in all_lead if s0 <= p < s0 + 128]
            if not win_lead:
                continue
            wdir = MID_DEV_DIR / f"win_{tag}_b{sb}_{sb+7}"
            wdir.mkdir(parents=True, exist_ok=True)
            mid_ctrl = wdir / "control_legacy.mid"
            mid_cand = wdir / "candidate_role_guided_v1.mid"
            ref_mid = wdir / "reference_restored.mid"
            band_cover.write_source_aware_cover(
                mid_ctrl, planner, src_mid, parts, lead_key, win_lead, 8, tempo, "metal",
                mode="E", start_bar=sb, use_markers=False, full_song=False,
                add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                guitar_articulation="legacy", section_energy_mode="legacy",
            )
            band_cover.write_source_aware_cover(
                mid_cand, planner, src_mid, parts, lead_key, win_lead, 8, tempo, "metal",
                mode="E", start_bar=sb, use_markers=False, full_song=False,
                add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                guitar_articulation="legacy", section_energy_mode="role_guided_v1",
            )
            g_tracks, _ = restore_reference(src_path, ref_mid, sb, 8)
            case = {
                "id": f"{tag}_b{sb}", "bars": 8, "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": g_tracks},
                "rule_based": generated_spec(mid_ctrl),
                "learned": generated_spec(mid_cand),
            }
            sc = score_case(wdir, case)["conditions"]
            m_ctrl = symbolic_arrangement_metrics(parts, lead_key, mid_ctrl, sb, 8)
            m_cand = symbolic_arrangement_metrics(parts, lead_key, mid_cand, sb, 8)
            win_rows.append({
                "id": f"{tag}_b{sb}_{sb+7}", "tag": tag, "start_bar": sb,
                "ctrl_bar_act_corr": sc["rule_based"]["bar_activity_correlation"],
                "cand_bar_act_corr": sc["learned"]["bar_activity_correlation"],
                "ctrl_accent_f1": sc["rule_based"]["accent_f1"],
                "cand_accent_f1": sc["learned"]["accent_f1"],
                "ctrl_root_acc": sc["rule_based"]["root_accuracy"],
                "cand_root_acc": sc["learned"]["root_accuracy"],
                "ctrl_mm_acc": sc["rule_based"]["root_and_major_minor_accuracy"],
                "cand_mm_acc": sc["learned"]["root_and_major_minor_accuracy"],
                "ctrl_gb_ov": m_ctrl["guitar_bass_overlap"],
                "cand_gb_ov": m_cand["guitar_bass_overlap"],
                "ctrl_bk_ov": m_ctrl["bass_kick_overlap"],
                "cand_bk_ov": m_cand["bass_kick_overlap"],
                "ctrl_lead_busy_g": m_ctrl["lead_busy_guitar_density"],
                "cand_lead_busy_g": m_cand["lead_busy_guitar_density"],
                "ctrl_rd_acc": m_ctrl["rise_drop"]["direction_acc"],
                "cand_rd_acc": m_cand["rise_drop"]["direction_acc"],
            })

    # =========================================================================
    # PART B: Single frozen regression check on the 48 evaluated screened groups
    #         (candidate ALREADY frozen above — ZERO tuning on 48 groups!)
    # =========================================================================
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}
    with (V2_OUT / "coverage_comparison_v1_vs_v2.csv").open(encoding="utf-8-sig", newline="") as f:
        eval_48 = [r["group_key"] for r in csv.DictReader(f) if r["v2_status"] == "evaluated"]
    prev_scores = json.loads(PREV_SCORES.read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    reg48_rows = []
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

        gdir = MID_48_DIR / safe
        gdir.mkdir(parents=True, exist_ok=True)
        mid_cand = gdir / "cand_role_guided_v1.mid"
        band_cover.write_source_aware_cover(
            mid_cand, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", start_bar=sb, use_markers=False, full_song=False,
            add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="legacy", section_energy_mode="role_guided_v1",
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
        reg48_rows.append({
            "id": gk, "partition": mrow["partition"], "artist": mrow["artist"], "title": mrow["title"],
            "conditions": {"reference": sc["reference"], "A_modeE": sc["rule_based"], "B_modeE2": sc["learned"]},
            "motif_check": {
                "A_lead_exact_match": True, "B_lead_exact_match": sym_cand["lead_exact_match"],
                "A_tempo_exact_match": True, "B_tempo_exact_match": sym_cand["tempo_map_exact_match"],
            },
        })

    reg48_summary = summarize_paired(reg48_rows)
    elapsed = round(time.perf_counter() - t_start, 2)

    # Summarize motif_dev full & window averages
    def mean_nonnull(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 4) if v else None

    full_summary = {
        "n_songs": len(full_rows),
        "lead_exact": f"{sum(r['lead_exact_match'] for r in full_rows)}/{len(full_rows)}",
        "tempo_exact": f"{sum(r['tempo_exact_match'] for r in full_rows)}/{len(full_rows)}",
        "solo_exact": f"{sum(r['solo_exact_match'] for r in full_rows)}/{len(full_rows)}",
        "total_backing_corr_ctrl": mean_nonnull([r["ctrl_metrics"]["role_activity_corr"]["total_backing"] for r in full_rows]),
        "total_backing_corr_cand": mean_nonnull([r["cand_metrics"]["role_activity_corr"]["total_backing"] for r in full_rows]),
        "drums_corr_ctrl": mean_nonnull([r["ctrl_metrics"]["role_activity_corr"]["drums"] for r in full_rows]),
        "drums_corr_cand": mean_nonnull([r["cand_metrics"]["role_activity_corr"]["drums"] for r in full_rows]),
        "harmony_corr_ctrl": mean_nonnull([r["ctrl_metrics"]["role_activity_corr"]["harmony"] for r in full_rows]),
        "harmony_corr_cand": mean_nonnull([r["cand_metrics"]["role_activity_corr"]["harmony"] for r in full_rows]),
        "rise_drop_dir_acc_ctrl": mean_nonnull([r["ctrl_metrics"]["rise_drop"]["direction_acc"] for r in full_rows]),
        "rise_drop_dir_acc_cand": mean_nonnull([r["cand_metrics"]["rise_drop"]["direction_acc"] for r in full_rows]),
        "guitar_bass_overlap_ctrl": mean_nonnull([r["ctrl_metrics"]["guitar_bass_overlap"] for r in full_rows]),
        "guitar_bass_overlap_cand": mean_nonnull([r["cand_metrics"]["guitar_bass_overlap"] for r in full_rows]),
        "bass_kick_overlap_ctrl": mean_nonnull([r["ctrl_metrics"]["bass_kick_overlap"] for r in full_rows]),
        "bass_kick_overlap_cand": mean_nonnull([r["cand_metrics"]["bass_kick_overlap"] for r in full_rows]),
        "lead_busy_guitar_dens_ctrl": mean_nonnull([r["ctrl_metrics"]["lead_busy_guitar_density"] for r in full_rows]),
        "lead_busy_guitar_dens_cand": mean_nonnull([r["cand_metrics"]["lead_busy_guitar_density"] for r in full_rows]),
        "accent_f1_ctrl": mean_nonnull([r["ctrl_metrics"]["accent_f1"] for r in full_rows]),
        "accent_f1_cand": mean_nonnull([r["cand_metrics"]["accent_f1"] for r in full_rows]),
    }
    win_summary = {
        "n_windows": len(win_rows),
        "bar_act_corr_ctrl": mean_nonnull([r["ctrl_bar_act_corr"] for r in win_rows]),
        "bar_act_corr_cand": mean_nonnull([r["cand_bar_act_corr"] for r in win_rows]),
        "accent_f1_ctrl": mean_nonnull([r["ctrl_accent_f1"] for r in win_rows]),
        "accent_f1_cand": mean_nonnull([r["cand_accent_f1"] for r in win_rows]),
        "root_acc_ctrl": mean_nonnull([r["ctrl_root_acc"] for r in win_rows]),
        "root_acc_cand": mean_nonnull([r["cand_root_acc"] for r in win_rows]),
        "mm_acc_ctrl": mean_nonnull([r["ctrl_mm_acc"] for r in win_rows]),
        "mm_acc_cand": mean_nonnull([r["cand_mm_acc"] for r in win_rows]),
        "rise_drop_dir_acc_ctrl": mean_nonnull([r["ctrl_rd_acc"] for r in win_rows]),
        "rise_drop_dir_acc_cand": mean_nonnull([r["cand_rd_acc"] for r in win_rows]),
        "gb_ov_ctrl": mean_nonnull([r["ctrl_gb_ov"] for r in win_rows]),
        "gb_ov_cand": mean_nonnull([r["cand_gb_ov"] for r in win_rows]),
        "bk_ov_ctrl": mean_nonnull([r["ctrl_bk_ov"] for r in win_rows]),
        "bk_ov_cand": mean_nonnull([r["cand_bk_ov"] for r in win_rows]),
        "lead_busy_g_ctrl": mean_nonnull([r["ctrl_lead_busy_g"] for r in win_rows]),
        "lead_busy_g_cand": mean_nonnull([r["cand_lead_busy_g"] for r in win_rows]),
    }

    out_payload = {
        "elapsed_s": elapsed,
        "motif_dev_full_summary": full_summary,
        "motif_dev_full_songs": full_rows,
        "motif_dev_windows_summary": win_summary,
        "motif_dev_windows": win_rows,
        "frozen_48_screened_regression_summary": reg48_summary,
    }
    (OUT / "section_energy_eval_v1.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Save per-song CSV for motif_dev full songs
    with (OUT / "motif_dev_full_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "artist", "title", "bars", "tot_corr_ctrl", "tot_corr_cand", "drums_corr_ctrl", "drums_corr_cand",
                    "harm_corr_ctrl", "harm_corr_cand", "rd_acc_ctrl", "rd_acc_cand", "gb_ov_ctrl", "gb_ov_cand",
                    "bk_ov_ctrl", "bk_ov_cand", "lead_busy_g_ctrl", "lead_busy_g_cand", "accent_f1_ctrl", "accent_f1_cand",
                    "lead_exact", "tempo_exact", "solo_exact"])
        for r in full_rows:
            cm, nm = r["ctrl_metrics"], r["cand_metrics"]
            w.writerow([
                r["tag"], r["artist"], r["title"], r["bars"],
                cm["role_activity_corr"]["total_backing"], nm["role_activity_corr"]["total_backing"],
                cm["role_activity_corr"]["drums"], nm["role_activity_corr"]["drums"],
                cm["role_activity_corr"]["harmony"], nm["role_activity_corr"]["harmony"],
                cm["rise_drop"]["direction_acc"], nm["rise_drop"]["direction_acc"],
                cm["guitar_bass_overlap"], nm["guitar_bass_overlap"],
                cm["bass_kick_overlap"], nm["bass_kick_overlap"],
                cm["lead_busy_guitar_density"], nm["lead_busy_guitar_density"],
                cm["accent_f1"], nm["accent_f1"],
                r["lead_exact_match"], r["tempo_exact_match"], r["solo_exact_match"],
            ])

    print(f"=== SECTION ENERGY V1 DONE in {elapsed}s ===")
    print("\n--- MOTIF_DEV 6 FULL SONGS ---")
    for r in full_rows:
        cm, nm = r["ctrl_metrics"], r["cand_metrics"]
        print(
            f"  {r['tag']:12s} | tot_corr={cm['role_activity_corr']['total_backing']}->{nm['role_activity_corr']['total_backing']} "
            f"rd_acc={cm['rise_drop']['direction_acc']}->{nm['rise_drop']['direction_acc']} "
            f"gb={cm['guitar_bass_overlap']}->{nm['guitar_bass_overlap']} bk={cm['bass_kick_overlap']}->{nm['bass_kick_overlap']} "
            f"lead_g={cm['lead_busy_guitar_density']}->{nm['lead_busy_guitar_density']} acc={cm['accent_f1']}->{nm['accent_f1']} "
            f"tiers={r['ctrl_tiers']}->{r['cand_tiers']}"
        )
    print("Full Summary:", json.dumps(full_summary, indent=2))
    print("\n--- MOTIF_DEV 18 WINDOWS ---")
    print("Win Summary:", json.dumps(win_summary, indent=2))
    print("\n--- FROZEN 48-GROUP SCREENED REGRESSION CHECK (A=legacy vs B=role_guided_v1) ---")
    print(json.dumps(reg48_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
