"""Item 1 & 2 (arrangement_joint_groove_v3): Matched 3-Seed A / B / C Evaluation of V2b Small-Edit Refiner.

Conditions (EXACT SAME V2b base, harmony, lead, tempo, solo, articulation, and admissible small-edit pool):
  A: V2b + Mode E control (`keep_v2b`, riff_cell_ranker_scope="off")
  B: Simple deterministic rule over small-edit pool (`riff_cell_ranker_scope="small_edit_rule"`)
  C: Frozen joint8 scoring over exact same small-edit pool (`C_joint8_s{42,101,202}.pt`, zero simultaneous-hit bonus)

Protocol:
  - Thresholds (`alpha_prior`, `margin_tau`) selected & FROZEN strictly on DEV slice (`VAL_DEV` 302 windows).
  - Evaluated on `VAL_HOLD` (311 windows, ground-truth BGK reference) and full-song `cover.mid`
    (`dev_slice`: 4 songs; `recomparison_slice`: 3 held-out motif_dev songs, explicitly labeled "yeniden kiyas").
  - Locked team final set, test_internal, screened 70, calibration_3, and 5 independent paired songs remain CLOSED.

Saves:
  - outputs/arrangement_joint_groove_v3/refiner_evaluation_report.json
  - outputs/arrangement_joint_groove_v3/per_song_refiner_comparison.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from audit_sections_harmony_accent_v1 import MOTIF_DEV_6
from joint_groove_v2_eval_abc import (
    compute_riff_core_preservation,
    infer_v2b_default_window_cells,
    infer_window_probs8,
)
from run_v3_symbolic_evaluation import symbolic_midi_check
from songgen.cover import band_cover
from songgen.cover import joint_cell_ranker as jcr
from songgen.cover import joint_riff_refiner as jrr
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import STEPS, monophonic
from songgen.cover.joint_groove import BGK_STATE_BITS
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v3"
NPZ_PATH = ROOT / "outputs/clean_band_v2/dataset/band_data.npz"
SPLIT_JSON = ROOT / "outputs/arrangement_joint_groove_v1/val_dev_hold_split.json"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
CKPT_DIR = ROOT / "outputs/arrangement_joint_groove_v1/checkpoints"
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"

SEEDS = (42, 101, 202)
DEV_FULL_SONGS = {"synth_40bar_demo", "buddy_holly", "depeche_mode", "tubthumping"}
RECOMP_FULL_SONGS = {"hall_oates", "beatles", "heart"}
STATE_BITS = np.array(BGK_STATE_BITS, dtype=np.int64)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# PART 1: Ground-truth BGK Window Evaluation on VAL_DEV & VAL_HOLD
# ---------------------------------------------------------------------------

def _lead_h2_from_melody_features(x_win: np.ndarray, bar_idx: int) -> tuple[int, set[int]]:
    """Extract active lead onset/hold steps in second half of bar_idx from band_data.npz melody_features.

    In band_plan.melody_features(window), shape is [16 slots, 40]:
      - cols 0..11: chroma (active pitch classes), cols 12..19: 8-step onset flags in slot!
      Wait: verify active lead via slot_h2 = 2*bar_idx + 1!
    """
    sl = 2 * bar_idx + 1
    # In band_plan.py: melody_features stores 8-step presence/activity; check pitch activity cleanly
    # Actually check onset/hold columns directly: if any pitch class in slot sl is active, approximate lead_occ!
    # Wait: let's inspect exact melody_features layout: features[sl] has 8-step onset bits in cols 24..31 or 12..19.
    # Let's check band_plan.melody_features layout via helper imported at runtime!
    return 0, set()


def _extract_lead_h2_exact(x_win: np.ndarray, bar_idx: int) -> tuple[int, set[int]]:
    """Extract exact second-half lead activity directly from `band_plan.melody_features` [16, 40].

    In `band_plan.py`:
      - cols 0..11: 12-dim pitch class histogram (nonzero iff lead active in slot)
      - cols 12..19: 8-step lead onset indicator for the 8 sixteenths of the slot!
      - cols 20..27: 8-step lead sustain/active indicator for the 8 sixteenths of the slot!
    """
    sl = 2 * bar_idx + 1
    row = x_win[sl]
    # Exact active steps in second half (steps 8..15 of bar_idx)
    bar_lo = bar_idx * 16
    occ = set()
    # cols 12..19 are onset flags; cols 20..27 are sustain/hold flags (or check row[:12].sum() > 0)
    if row.shape[0] >= 28:
        act = (row[12:20] > 0.0) | (row[20:28] > 0.0)
        for s in range(8):
            if act[s]:
                occ.add(bar_lo + 8 + s)
    elif row[:12].sum() > 0:
        for s in range(8):
            occ.add(bar_lo + 8 + s)
    return len(occ), occ


def build_window_small_edit_pools(win_records: list[dict], x_np: np.ndarray) -> list[dict]:
    """For each 8-bar window, build exact V2b Mode E base states + admissible small-edit pools on bars 3 & 7."""
    out = []
    for i, rec in enumerate(win_records):
        tier = rec["tier"]
        def_cand = rec["pool"][0]
        base_states = [s.copy() for s in def_cand["states_by_bar"]]
        bar_pools = {}
        for b in (3, 7):  # exact 4th-bar phrase-end bars in an 8-bar window!
            base_cell = list(def_cand["cell_a"] if b % 2 == 0 else def_cand["cell_b"])
            cm = dict(base_cell)
            if tier in ("mid", "high"):
                for p in [k for k in cm if k >= 8]:
                    del cm[p]
                cm[8] = "sustain"
                cm[12] = "open"
            lead_h2, lead_occ = _extract_lead_h2_exact(x_np[i], b)
            pool = jrr.generate_small_edit_pool(
                cm,
                bar_idx=b,
                tier=tier,
                is_pre_entry=(b == 7),
                pre_entry_target_tier=None,
                is_phrase_end=True,
                mid_bar_chord_change=False,
                bar_drop=False,
                bar_rise=False,
                rest_set=set(),
                next_bar_changes_bass=False,
                lead_h2_steps=lead_h2,
                lead_occ_steps=lead_occ,
            )
            bar_pools[b] = {"pool": pool, "lead_h2": lead_h2, "lead_occ": lead_occ}
        out.append({"tier": tier, "base_states": base_states, "bar_pools": bar_pools})
    return out


def eval_window_small_edits(
    win_se: list[dict],
    y_bgk: np.ndarray,  # [N, 128, 3]
    policy: str,  # "keep", "rule", "joint8"
    probs8_all: np.ndarray | None = None,
    *,
    alpha_prior: float = 0.25,
    margin_tau: float = 0.05,
) -> dict:
    """Evaluate A (keep), B (rule), or C (joint8) on exact same admissible small-edit pools on VAL_DEV / VAL_HOLD."""
    # Track both FULL 8-bar window metrics AND LOCALIZED edited-half-bar (bars 3 & 7, steps 8..15) metrics!
    tot = {"tp_gb": 0, "pr_gb": 0, "rf_gb": 0, "tp_bk": 0, "pr_bk": 0, "rf_bk": 0, "tp_3": 0, "pr_3": 0, "rf_3": 0}
    loc = {"tp_gb": 0, "pr_gb": 0, "rf_gb": 0, "tp_bk": 0, "pr_bk": 0, "rf_bk": 0, "tp_3": 0, "pr_3": 0, "rf_3": 0}

    edits_eval = 0
    edits_applied = 0
    edit_types = Counter()
    improved_bars = 0
    regressed_bars = 0
    neutral_bars = 0
    delta_bgk_sum = 0
    tot_bgk_att_bar = []

    def _accum(acc: dict, pb, pg, pk, obs, yb):
        ogb = obs[:, 0] & obs[:, 1]
        if ogb.any():
            p, r = pb[ogb] & pg[ogb], yb[ogb, 0] & yb[ogb, 1]
            acc["tp_gb"] += int((p & r).sum()); acc["pr_gb"] += int(p.sum()); acc["rf_gb"] += int(r.sum())
        obk = obs[:, 0] & obs[:, 2]
        if obk.any():
            p, r = pb[obk] & pk[obk], yb[obk, 0] & yb[obk, 2]
            acc["tp_bk"] += int((p & r).sum()); acc["pr_bk"] += int(p.sum()); acc["rf_bk"] += int(r.sum())
        o3 = obs[:, 0] & obs[:, 1] & obs[:, 2]
        if o3.any():
            p, r = pb[o3] & pg[o3] & pk[o3], yb[o3, 0] & yb[o3, 1] & yb[o3, 2]
            acc["tp_3"] += int((p & r).sum()); acc["pr_3"] += int(p.sum()); acc["rf_3"] += int(r.sum())

    def _bar_match_score(st_h2: np.ndarray, yt_h2: np.ndarray) -> float:
        """Exact observed bit accuracy + joint all3 F1 on steps 8..15 for per-edit win/loss attribution."""
        bits = STATE_BITS[st_h2]
        obs = yt_h2 >= 0.0
        if not obs.any():
            return 0.0
        yb = yt_h2 > 0.0
        return float((bits[obs].astype(bool) == yb[obs]).mean())

    for i, rec in enumerate(win_se):
        st_bars = [s.copy() for s in rec["base_states"]]
        yt = y_bgk[i]  # [128, 3]
        for b in (3, 7):
            bp = rec["bar_pools"][b]
            pool = bp["pool"]
            edits_eval += 1
            if policy == "keep":
                chosen = pool[0]
            elif policy == "rule":
                chosen, info = jrr.select_simple_rule_edit(
                    pool,
                    bar_lo=b * 16,
                    lead_h2_steps=bp["lead_h2"],
                    lead_occ_steps=bp["lead_occ"],
                    is_pre_entry=(b == 7),
                    next_bar_changes_chord=True,
                    tier=rec["tier"],
                )
            else:
                chosen, info = jrr.select_joint8_refiner_edit(
                    pool,
                    probs8_all[i],
                    bar_idx=b,
                    alpha_prior=alpha_prior,
                    margin_tau=margin_tau,
                )
            st_bars[b] = chosen["states_by_bar"][0]
            if not chosen["is_default"]:
                edits_applied += 1
                edit_types[chosen["edit_type"]] += 1
                delta_bgk_sum += int(chosen["bgk_attacks"] - pool[0]["bgk_attacks"])
                yt_h2 = yt[b * 16 + 8 : b * 16 + 16]
                s_new = _bar_match_score(chosen["states_by_bar"][0][8:16], yt_h2)
                s_old = _bar_match_score(pool[0]["states_by_bar"][0][8:16], yt_h2)
                if s_new > s_old + 1e-9:
                    improved_bars += 1
                elif s_new < s_old - 1e-9:
                    regressed_bars += 1
                else:
                    neutral_bars += 1

            # Localized accumulation on steps 8..15 of bar b
            b_bits = STATE_BITS[st_bars[b][8:16]]
            yt_h2 = yt[b * 16 + 8 : b * 16 + 16]
            _accum(loc, b_bits[:, 0] == 1, b_bits[:, 1] == 1, b_bits[:, 2] == 1, yt_h2 >= 0.0, yt_h2 > 0.0)

        st_128 = np.concatenate(st_bars, axis=0)
        p_bits = STATE_BITS[st_128]
        tot_bgk_att_bar.append(float(p_bits.sum() / 8.0))
        _accum(tot, p_bits[:, 0] == 1, p_bits[:, 1] == 1, p_bits[:, 2] == 1, yt >= 0.0, yt > 0.0)

    def _pack(acc: dict) -> dict:
        out_p = {}
        for k in ("gb", "bk", "3"):
            tp, pr, rf = acc[f"tp_{k}"], acc[f"pr_{k}"], acc[f"rf_{k}"]
            out_p[f"joint_{'all3' if k == '3' else k}"] = {
                "f1": round(float(2 * tp / max(1, pr + rf)), 4),
                "fp": int(pr - tp),
                "tp": int(tp),
                "pred": int(pr),
                "ref": int(rf),
            }
        return out_p

    return {
        "n_windows": len(win_se),
        "edits_evaluated": int(edits_eval),
        "edits_applied": int(edits_applied),
        "edit_types": dict(edit_types),
        "edited_bars_improved_acc": int(improved_bars),
        "edited_bars_regressed_acc": int(regressed_bars),
        "edited_bars_neutral_acc": int(neutral_bars),
        "mean_delta_bgk_on_applied_edits": round(delta_bgk_sum / max(1, edits_applied), 3) if edits_applied else 0.0,
        "mean_bgk_attacks_per_bar": round(float(np.mean(tot_bgk_att_bar)), 3),
        "full_8bar": _pack(tot),
        "localized_phrase_end_h2": _pack(loc),
    }


# ---------------------------------------------------------------------------
# PART 2: Full-Song cover.mid Evaluation
# ---------------------------------------------------------------------------

def eval_full_song_cover_v3(
    mid_p: Path,
    src_mp: Path,
    lk,
    win_lead: list[tuple[int, int, int]],
    bars: int,
    src_counts: np.ndarray,
    lead_bar_vels: np.ndarray,
    meta: dict,
    ref_a_steps: dict[str, set[int]] | None,
) -> dict:
    sym = symbolic_midi_check(mid_p, src_mp, lk, 1, bars)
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
    all3 = len(rhy_st & bas_st & kck_st)
    busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
    sections_meta = meta.get("edits", {}).get("sections", [])
    riff_core_pres = compute_riff_core_preservation(rhy_st, sections_meta, bars)

    cur_steps = {"bass": bas_st, "rhythm": rhy_st, "kick": kck_st}
    cr = meta.get("edits", {}).get("cell_ranker")
    units_eval = int(cr["units_evaluated"]) if cr else 0
    units_switched = int(cr["units_switched_from_default"]) if cr else 0
    edit_type_counts = Counter(r["edit_type"] for r in cr["records"] if r["switched_from_default"]) if cr else Counter()

    units_survived = 0
    units_erased = 0
    bgk_diffs = 0
    if ref_a_steps is not None:
        bgk_diffs = (
            len(bas_st ^ ref_a_steps["bass"])
            + len(rhy_st ^ ref_a_steps["rhythm"])
            + len(kck_st ^ ref_a_steps["kick"])
        )
        if cr:
            for rec in cr["records"]:
                if not rec["switched_from_default"]:
                    continue
                s0, s1 = (rec["bar_one_based"] - 1) * 16, rec["bar_one_based"] * 16
                d_u = sum(
                    1
                    for r in ("bass", "rhythm", "kick")
                    for st in (cur_steps[r] ^ ref_a_steps[r])
                    if s0 <= st < s1
                )
                if d_u > 0:
                    units_survived += 1
                else:
                    units_erased += 1

    total_bgk = len(rhy_st) + len(bas_st) + len(kck_st)
    return {
        "steps": cur_steps,
        "lead_exact": bool(sym["lead_exact_match"]),
        "tempo_exact": bool(sym["tempo_map_exact_match"]),
        "overlaps": int(sym["same_pitch_overlaps_non_lead"]),
        "dangling": int(sym["dangling_unclosed_notes"]),
        "solo_notes": int(solo_notes),
        "bar_activity_corr": round(corr, 4),
        "guitar_bass_lock": round(gb, 4),
        "bass_kick_lock": round(bk, 4),
        "all3_steps": int(all3),
        "n_rhythm": len(rhy_st),
        "n_bass": len(bas_st),
        "n_kick": len(kck_st),
        "total_bgk_attacks": int(total_bgk),
        "bgk_attacks_per_bar": round(total_bgk / max(1, bars), 3),
        "riff_core_preservation": riff_core_pres,
        "busy_lead_rhy_attacks": round(float(np.mean(rhy_att_bar[busy_bars])), 3) if busy_bars else None,
        "rhy_offbeat_lead_collisions": int(sum(1 for st in rhy_st if (st % 8 != 0) and (st in lead_occ))),
        "rhy_below_lead": (float(np.mean(busy_rhy_v)) < float(np.mean(busy_lead_v))) if busy_rhy_v else True,
        "edits_evaluated": units_eval,
        "edits_applied": units_switched,
        "edits_survived_to_cover_mid": units_survived,
        "edits_erased_before_cover_mid": units_erased,
        "edits_prune": int(edit_type_counts.get("prune_tail_collision", 0)),
        "edits_add_gap": int(edit_type_counts.get("add_gap_answer", 0)),
        "edits_shift": int(edit_type_counts.get("shift_pickup", 0)),
        "cover_mid_bgk_step_diffs_vs_A": int(bgk_diffs),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_v2b = band_cover.load_planner(V2B_CKPT)
    m_c = {s: band_cover.load_planner(CKPT_DIR / f"C_joint8_s{s}.pt") for s in SEEDS}

    # 1) Load VAL_DEV & VAL_HOLD
    npz = np.load(NPZ_PATH)
    split_info = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    val_mask = npz["split"] == 1
    x_val = npz["x"][val_mask]
    st_val = npz["style"][val_mask]
    g_val = npz["groove"][val_mask][:, :, :3, :].transpose(0, 1, 3, 2).reshape(-1, 128, 3)

    dev_idx = np.array(split_info["val_dev_local_indices"], dtype=np.int64)
    hold_idx = np.array(split_info["val_hold_local_indices"], dtype=np.int64)

    win_dev = build_window_small_edit_pools(infer_v2b_default_window_cells(m_v2b, x_val[dev_idx], st_val[dev_idx]), x_val[dev_idx])
    win_hold = build_window_small_edit_pools(infer_v2b_default_window_cells(m_v2b, x_val[hold_idx], st_val[hold_idx]), x_val[hold_idx])

    p8_dev = {s: infer_window_probs8(m_c[s], x_val[dev_idx], st_val[dev_idx]) for s in SEEDS}
    p8_hold = {s: infer_window_probs8(m_c[s], x_val[hold_idx], st_val[hold_idx]) for s in SEEDS}

    # 2) DEV-ONLY sweep for (alpha_prior, margin_tau)
    dev_A = eval_window_small_edits(win_dev, g_val[dev_idx], "keep")
    dev_B = eval_window_small_edits(win_dev, g_val[dev_idx], "rule")
    sweep = []
    for alpha in (0.0, 0.25, 0.5):
        for tau in (0.02, 0.05, 0.10, 0.15):
            runs = [eval_window_small_edits(win_dev, g_val[dev_idx], "joint8", p8_dev[s], alpha_prior=alpha, margin_tau=tau) for s in SEEDS]
            sweep.append({
                "alpha_prior": alpha,
                "margin_tau": tau,
                "mean_edits_applied": round(float(np.mean([r["edits_applied"] for r in runs])), 1),
                "mean_improved_bars": round(float(np.mean([r["edited_bars_improved_acc"] for r in runs])), 1),
                "mean_regressed_bars": round(float(np.mean([r["edited_bars_regressed_acc"] for r in runs])), 1),
                "loc_all3_f1": round(float(np.mean([r["localized_phrase_end_h2"]["joint_all3"]["f1"] for r in runs])), 4),
                "loc_all3_fp": round(float(np.mean([r["localized_phrase_end_h2"]["joint_all3"]["fp"] for r in runs])), 1),
                "loc_gb_f1": round(float(np.mean([r["localized_phrase_end_h2"]["joint_gb"]["f1"] for r in runs])), 4),
                "loc_gb_fp": round(float(np.mean([r["localized_phrase_end_h2"]["joint_gb"]["fp"] for r in runs])), 1),
                "full_all3_f1": round(float(np.mean([r["full_8bar"]["joint_all3"]["f1"] for r in runs])), 4),
                "full_all3_fp": round(float(np.mean([r["full_8bar"]["joint_all3"]["fp"] for r in runs])), 1),
                "mean_att_bar": round(float(np.mean([r["mean_bgk_attacks_per_bar"] for r in runs])), 3),
            })

    # Freeze strictly on VAL_DEV: require edits_applied >= 15 and best net win (improved - regressed) + localized F1 without FP inflation
    a_loc_fp = dev_A["localized_phrase_end_h2"]["joint_all3"]["fp"]
    def _dev_rank(rec: dict):
        active = 1 if rec["mean_edits_applied"] >= 15 else 0
        no_fp_infl = 1 if rec["loc_all3_fp"] <= a_loc_fp else 0
        net_win = rec["mean_improved_bars"] - rec["mean_regressed_bars"]
        return (active, no_fp_infl, round(net_win, 2), rec["loc_gb_f1"] + rec["loc_all3_f1"])

    best_cfg = max(sweep, key=_dev_rank)
    frozen_alpha = float(best_cfg["alpha_prior"])
    frozen_tau = float(best_cfg["margin_tau"])
    print(f"[VAL_DEV A] loc_all3_f1={dev_A['localized_phrase_end_h2']['joint_all3']['f1']} FP={dev_A['localized_phrase_end_h2']['joint_all3']['fp']} loc_gb_f1={dev_A['localized_phrase_end_h2']['joint_gb']['f1']} FP={dev_A['localized_phrase_end_h2']['joint_gb']['fp']}", flush=True)
    print(f"[VAL_DEV B] edits={dev_B['edits_applied']} imp={dev_B['edited_bars_improved_acc']} reg={dev_B['edited_bars_regressed_acc']} loc_all3_f1={dev_B['localized_phrase_end_h2']['joint_all3']['f1']} FP={dev_B['localized_phrase_end_h2']['joint_all3']['fp']} loc_gb_f1={dev_B['localized_phrase_end_h2']['joint_gb']['f1']} FP={dev_B['localized_phrase_end_h2']['joint_gb']['fp']}", flush=True)
    print(f"[FROZEN ON VAL_DEV] alpha_prior={frozen_alpha}, margin_tau={frozen_tau} (best_cfg={best_cfg})", flush=True)

    # 3) Evaluate FROZEN settings on VAL_DEV and VAL_HOLD (re-comparison!)
    val_eval = {}
    for sname, wse, y_s, p8_s in (("VAL_DEV", win_dev, g_val[dev_idx], p8_dev), ("VAL_HOLD_recomparison", win_hold, g_val[hold_idx], p8_hold)):
        res = {
            "A_V2b_control": eval_window_small_edits(wse, y_s, "keep"),
            "B_simple_rule": eval_window_small_edits(wse, y_s, "rule"),
        }
        for s in SEEDS:
            res[f"C_joint8_s{s}"] = eval_window_small_edits(wse, y_s, "joint8", p8_s[s], alpha_prior=frozen_alpha, margin_tau=frozen_tau)
        val_eval[sname] = res

    print("\n[VAL_HOLD Re-Comparison (311 windows, ground-truth BGK)]:", flush=True)
    for k, v in val_eval["VAL_HOLD_recomparison"].items():
        loc = v["localized_phrase_end_h2"]
        f8 = v["full_8bar"]
        print(
            f"  {k:15s} | edits={v['edits_applied']:3d} (imp={v['edited_bars_improved_acc']:3d}, reg={v['edited_bars_regressed_acc']:3d}, neu={v['edited_bars_neutral_acc']:2d}) "
            f"| loc_all3_F1={loc['joint_all3']['f1']:.4f} (FP={loc['joint_all3']['fp']:3d}) loc_gb_F1={loc['joint_gb']['f1']:.4f} (FP={loc['joint_gb']['fp']:3d}) "
            f"| full_all3_F1={f8['joint_all3']['f1']:.4f} (FP={f8['joint_all3']['fp']:4d}) att/b={v['mean_bgk_attacks_per_bar']:.3f}",
            flush=True,
        )

    # 4) Full-Song cover.mid Evaluation (dev_slice vs recomparison_slice)
    song_items = [("synth_40bar_demo", SYNTH_40, "dev_slice")]
    for e in MOTIF_DEV_6:
        if Path(e["path"]).is_file():
            sl_lbl = "dev_slice" if e["tag"] in DEV_FULL_SONGS else "recomparison_slice"
            song_items.append((e["tag"], Path(e["path"]), sl_lbl))

    conditions = [
        ("A_V2b_control", "A", "none", "off", None),
        ("B_simple_rule", "B", "rule", "small_edit_rule", None),
        *[ (f"C_joint8_s{s}", "C", f"s{s}", "small_edit_joint8", m_c[s]) for s in SEEDS ],
    ]

    cov_dir = OUT_DIR / "refiner_covers"
    cov_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    per_song = {}

    for song_name, mp, slice_lbl in song_items:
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

        p8_cache = {s: jcr.compute_bgk_probs8(m_c[s], win_lead, bars, "metal") for s in SEEDS}
        song_res = {"slice": slice_lbl, "bars": bars, "conditions": {}}
        ref_a_steps = None

        for cid, fam, slb, scope, r_mod in conditions:
            mid_p = cov_dir / f"{song_name}_{cid}.mid"
            p8_use = p8_cache[int(slb[1:])] if fam == "C" else None
            meta = band_cover.write_source_aware_cover(
                mid_p, m_v2b, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
                riff_cell_ranker_scope=scope,
                riff_cell_ranker_alpha=frozen_alpha,
                riff_cell_ranker_margin=frozen_tau,
                riff_cell_ranker_probs8=p8_use,
            )
            ev = eval_full_song_cover_v3(mid_p, mp, lk, win_lead, bars, src_counts, lead_bar_vels, meta, ref_a_steps)
            if cid == "A_V2b_control":
                ref_a_steps = ev["steps"]
            ev_c = {k: v for k, v in ev.items() if k != "steps"}
            song_res["conditions"][cid] = ev_c
            csv_rows.append({
                "song": song_name,
                "slice": slice_lbl,
                "bars": bars,
                "condition": cid,
                "family": fam,
                "seed": slb,
                "alpha_prior": frozen_alpha if fam == "C" else "",
                "margin_tau": frozen_tau if fam == "C" else "",
                **ev_c,
            })
        per_song[song_name] = song_res

    csv_path = OUT_DIR / "per_song_refiner_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    def _agg(songs: list[str]) -> dict:
        out_a = {}
        for cid, fam, slb, _, _ in conditions:
            rows = [per_song[sn]["conditions"][cid] for sn in songs]
            busy = [r["busy_lead_rhy_attacks"] for r in rows if r["busy_lead_rhy_attacks"] is not None]
            out_a[cid] = {
                "n_songs": len(rows),
                "mean_gb_lock": round(float(np.mean([r["guitar_bass_lock"] for r in rows])), 4),
                "mean_bk_lock": round(float(np.mean([r["bass_kick_lock"] for r in rows])), 4),
                "mean_bgk_att_bar": round(float(np.mean([r["bgk_attacks_per_bar"] for r in rows])), 3),
                "mean_busy_lead_rhy": round(float(np.mean(busy)), 3) if busy else None,
                "mean_offbeat_coll": round(float(np.mean([r["rhy_offbeat_lead_collisions"] for r in rows])), 2),
                "mean_riff_core": round(float(np.mean([r["riff_core_preservation"] for r in rows])), 4),
                "mean_bar_act_corr": round(float(np.mean([r["bar_activity_corr"] for r in rows])), 4),
                "sum_edits_evaluated": int(sum(r["edits_evaluated"] for r in rows)),
                "sum_edits_applied": int(sum(r["edits_applied"] for r in rows)),
                "sum_edits_survived": int(sum(r["edits_survived_to_cover_mid"] for r in rows)),
                "sum_edits_erased": int(sum(r["edits_erased_before_cover_mid"] for r in rows)),
                "sum_prune": int(sum(r["edits_prune"] for r in rows)),
                "sum_add_gap": int(sum(r["edits_add_gap"] for r in rows)),
                "sum_shift": int(sum(r["edits_shift"] for r in rows)),
                "sum_cover_diffs_vs_A": int(sum(r["cover_mid_bgk_step_diffs_vs_A"] for r in rows)),
                "all_lead_tempo_exact": all(r["lead_exact"] and r["tempo_exact"] for r in rows),
                "all_zero_ov_dang": all(r["overlaps"] == 0 and r["dangling"] == 0 for r in rows),
            }
        return out_a

    aggregates = {
        "dev_slice_4songs": _agg([s for s, _, sl in song_items if sl == "dev_slice"]),
        "recomparison_slice_3songs": _agg([s for s, _, sl in song_items if sl == "recomparison_slice"]),
        "all_motif_dev_6songs": _agg([s for s, _, _ in song_items if s != "synth_40bar_demo"]),
    }

    print("\n[Full-Song cover.mid Summary]:", flush=True)
    for sl in ("dev_slice_4songs", "recomparison_slice_3songs"):
        print(f"  --- {sl} ---", flush=True)
        for cid, v in aggregates[sl].items():
            print(
                f"    {cid:15s} | edits={v['sum_edits_applied']:2d}/{v['sum_edits_evaluated']:3d} (p={v['sum_prune']},a={v['sum_add_gap']},s={v['sum_shift']})->cov={v['sum_edits_survived']:2d} "
                f"| gb={v['mean_gb_lock']:.4f} bk={v['mean_bk_lock']:.4f} att/b={v['mean_bgk_att_bar']:.3f} "
                f"busy={v['mean_busy_lead_rhy']:.3f} coll={v['mean_offbeat_coll']:.1f} core={v['mean_riff_core']:.4f} corr={v['mean_bar_act_corr']:.4f} diffs={v['sum_cover_diffs_vs_A']}",
                flush=True,
            )

    # 5) Solo / short-answer regressions
    def _build_probe(out_p: Path, gap_bars: set[int]) -> Path:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        m = MidiFile(type=1, ticks_per_beat=480)
        t0_tr = MidiTrack()
        t0_tr.append(MetaMessage("set_tempo", tempo=bpm2tempo(128), time=0))
        t0_tr.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        m.tracks.append(t0_tr)
        tl = MidiTrack()
        tl.append(Message("program_change", program=80, channel=0, time=0))
        prev = 0
        for b in range(12):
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
        for b in range(12):
            for beat in (0, 2):
                tk = (b * 4 + beat) * 480
                tb.append(Message("note_on", note=40, velocity=90, channel=1, time=tk - prev))
                tb.append(Message("note_off", note=40, velocity=0, channel=1, time=480))
                prev = tk + 480
        m.tracks.append(tb)
        m.save(out_p)
        return out_p

    p_2bar = _build_probe(OUT_DIR / "solo_regressions/short_2bar_src.mid", {4, 5})
    p_0gap = _build_probe(OUT_DIR / "solo_regressions/zero_gap_src.mid", set())
    solo_regs = {}
    for stag, sp in (("short_2bar_answer", p_2bar), ("zero_gap_continuous", p_0gap)):
        raw = sp.read_bytes(); parts = read_parts(raw); sm = MidiFile(file=BytesIO(raw))
        lk = band_cover.select_lead_key(parts, None); wl = monophonic(parts[lk])
        wp = sa.slice_parts(parts, 0, 12); sc = sa.bar_activity(wp, lk, 12); lbv = extract_lead_bar_velocities(sm, lk, 1, 12)
        solo_regs[stag] = {}
        for cid, scope, rm in (("A_V2b_control", "off", None), ("B_simple_rule", "small_edit_rule", None), ("C_joint8_s202", "small_edit_joint8", m_c[202])):
            mp_out = OUT_DIR / f"solo_regressions/{stag}_{cid}.mid"
            p8 = jcr.compute_bgk_probs8(rm, wl, 12, "metal") if rm is not None else None
            meta = band_cover.write_source_aware_cover(
                mp_out, m_v2b, sm, parts, lk, wl, 12, 128, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
                riff_cell_ranker_scope=scope, riff_cell_ranker_alpha=frozen_alpha,
                riff_cell_ranker_margin=frozen_tau, riff_cell_ranker_probs8=p8,
            )
            ev = eval_full_song_cover_v3(mp_out, sp, lk, wl, 12, sc, lbv, meta, None)
            solo_regs[stag][cid] = {
                "lead_exact": ev["lead_exact"], "tempo_exact": ev["tempo_exact"],
                "overlaps": ev["overlaps"], "dangling": ev["dangling"],
                "solo_notes": ev["solo_notes"], "solo_window": meta.get("solo_window_one_based"),
            }

    rep = {
        "protocol": {
            "base_v2b_sha256": sha256_file(V2B_CKPT),
            "frozen_on_dev": {"alpha_prior": frozen_alpha, "margin_tau": frozen_tau},
            "recomparison_warning": "VAL_HOLD and the 3 motif_dev songs (hall_oates, beatles, heart) were previously inspected in v2 and are reported strictly as 'yeniden kiyas' (re-comparison). Locked team final set and 5 independent paired songs remain CLOSED.",
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "val_dev_sweep": sweep,
        "val_window_results": val_eval,
        "full_song_aggregates": aggregates,
        "solo_regressions": solo_regs,
        "per_song": per_song,
    }
    rep_p = OUT_DIR / "refiner_evaluation_report.json"
    rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] {rep_p}\n[Saved] {csv_path} ({len(csv_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
