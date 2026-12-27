"""Steps 2, 3 & 4 (arrangement_joint_groove_v2): Matched 3-Seed A / B / C Mode E Riff-Cell Ranker Evaluation.

Compares under IDENTICAL candidate cell pool, V2b harmony, lead, tempo, solo (melodic_v2),
articulation (tab_pick_v1), section energy (role_guided_v3), harmony color (color_layer_v1),
and velocity (role_velocity_v4_modular_s42.pt + busy_lead_velocity_cap):
  A. V2b + current Mode E selection (riff_cell_ranker_scope="off")
  B. V2b + matched independent 3-role cell ranking (B_indep3_s{42,101,202}.pt, plus V2b_raw_indep diagnostic)
  C. V2b + frozen joint8 cell ranking (C_joint8_s{42,101,202}.pt)
Plus separate ablation:
  B_trans / C_trans: ranking applied ONLY to transitions and phrase endings (riff_cell_ranker_scope="transitions_only").

Strict DEV -> FREEZE -> COMPARISON protocol:
  - DEV selection slice: VAL_DEV (302 windows from clean_band_v2 val) + 4 full-song dev tracks
    (synth_40bar_demo, buddy_holly, depeche_mode, tubthumping) -> chooses alpha_prior & margin_tau,
    measuring note-density bias explicitly, then FREEZES settings.
  - Comparison slice: VAL_HOLD (311 windows) + 3 held-out motif_dev full songs (hall_oates, beatles, heart).
  - Locked team final set, test_internal, screened 70, calibration_3, and 5 independent paired songs remain CLOSED.

Saves:
  - outputs/arrangement_joint_groove_v2/abc_evaluation_report.json
  - outputs/arrangement_joint_groove_v2/per_song_comparison.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from audit_sections_harmony_accent_v1 import MOTIF_DEV_6
from run_v3_symbolic_evaluation import symbolic_midi_check
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import joint_cell_ranker as jcr
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import STEPS, STYLES, monophonic
from songgen.cover.character import silent_slots, source_harmony
from songgen.cover.joint_groove import BGK_STATE_BITS, BandPlannerV2Joint
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v2"
NPZ_PATH = ROOT / "outputs/clean_band_v2/dataset/band_data.npz"
SPLIT_JSON = ROOT / "outputs/arrangement_joint_groove_v1/val_dev_hold_split.json"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
CKPT_DIR = ROOT / "outputs/arrangement_joint_groove_v1/checkpoints"
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"

SEEDS = (42, 101, 202)
DEV_FULL_SONGS = {"synth_40bar_demo", "buddy_holly", "depeche_mode", "tubthumping"}
COMP_FULL_SONGS = {"hall_oates", "beatles", "heart"}
STATE_BITS = np.array(BGK_STATE_BITS, dtype=np.int64)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# PART 1: Ground-truth reference 8-bar window evaluation (VAL_DEV & VAL_HOLD)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def infer_window_probs8(model, x_np: np.ndarray, style_np: np.ndarray) -> np.ndarray:
    """Compute [N, 128, 8] BGK state probabilities on band_data.npz windows (CPU/CUDA fast batch)."""
    x = torch.from_numpy(x_np)
    st = torch.from_numpy(style_np.astype(np.int64))
    out = []
    bs = 128
    for i in range(0, len(x), bs):
        xb = x[i : i + bs]
        sb = st[i : i + bs]
        if isinstance(model, BandPlannerV2Joint):
            _, _, h_log = model.forward_all(xb, sb)
            if model.head_type == "joint8":
                p8 = F.softmax(h_log.float(), dim=2).permute(0, 1, 3, 2).reshape(len(xb), 128, 8).cpu().numpy()
            else:
                p3 = torch.sigmoid(h_log.float()).permute(0, 1, 3, 2).reshape(len(xb), 128, 3).cpu().numpy()
                p8 = jcr.indep_probs3_to_probs8(p3)
        else:
            _, r_log = model(xb, sb)
            p3 = torch.sigmoid(r_log[:, :, :3, :].float()).permute(0, 1, 3, 2).reshape(len(xb), 128, 3).cpu().numpy()
            p8 = jcr.indep_probs3_to_probs8(p3)
        out.append(p8)
    arr = np.concatenate(out, axis=0)
    arr = np.clip(arr, 1e-6, 1.0)
    arr /= arr.sum(axis=-1, keepdims=True)
    return arr


@torch.inference_mode()
def infer_v2b_default_window_cells(m_v2b, x_np: np.ndarray, style_np: np.ndarray) -> list[dict]:
    """For each 8-bar window, extract V2b's exact Mode E default cell + candidate pool & simulated BGK states."""
    thr = np.asarray(m_v2b.groove_thresholds, dtype=np.float32)
    x = torch.from_numpy(x_np)
    st = torch.from_numpy(style_np.astype(np.int64))
    g_list = []
    for i in range(0, len(x), 128):
        _, r_log = m_v2b(x[i : i + 128], st[i : i + 128])
        g_list.append(torch.sigmoid(r_log).cpu().numpy())
    groove_all = np.concatenate(g_list, axis=0)  # [N, 16, 5, 8]

    win_records = []
    for idx in range(len(x_np)):
        # Match metal/rock style cleanly: style==1 (metal) -> "high", else "mid"
        tier = "high" if int(style_np[idx]) == STYLES["metal"] else "mid"
        blk = cb.SectionBlock(0, 8, tier, 0.85 if tier == "high" else 0.55)
        g_win = groove_all[idx]  # [16, 5, 8]
        # Build lightweight Mode A a_notes for _extract_2bar_riff_cell (exact vote inputs!)
        a_notes = []
        for sl in range(16):
            for s in range(8):
                step = sl * 8 + s
                if g_win[sl, 0, s] >= thr[0]:
                    a_notes.append(sa.Note("bass", step, 36, 2, 90))
                if g_win[sl, 1, s] >= thr[1]:
                    a_notes.append(sa.Note("rhythm", step, 48, 2, 90))
                if g_win[sl, 2, s] >= thr[2]:
                    a_notes.append(sa.Note("drums", step, cb.KICK, 0, 100))
        # Lead onset steps from melody_features (feature 25..32 or onset channel: check non-zero pitch active)
        # melody_features has shape [16, feat]; we don't need lead pitches, just onset steps if available.
        # In band_plan.melody_features, exact lead_notes aren't stored; passing [] keeps A/B/C 100% matched!
        def_a, def_b = cb._extract_2bar_riff_cell(blk, a_notes, [])
        pool = jcr.generate_section_cell_pool(tier, def_a, def_b)

        # Pre-simulate exact Mode E 8-bar BGK state sequences for every candidate in the pool!
        sim_pool = []
        for cand in pool:
            st_bars = []
            for b in range(8):
                is_phrase_end = (b % 4 == 3)
                base_cell = list(cand["cell_a"] if b % 2 == 0 else cand["cell_b"])
                cm = dict(base_cell)
                if is_phrase_end and tier in ("mid", "high"):
                    for p in [k for k in cm if k >= 8]:
                        del cm[p]
                    cm[8] = "sustain"
                    cm[12] = "open"
                st_arr, _ = jcr.simulate_bar_bgk_states(
                    cm, bar_idx=b, tier=tier,
                    is_final_bar=False, is_pre_entry=False, pre_entry_target_tier=None,
                    mid_bar_chord_change=False, bar_drop=False, bar_rise=False,
                    rest_set=set(), next_bar_changes_bass=False, is_phrase_end=is_phrase_end,
                )
                st_bars.append(st_arr)
            sim_pool.append({**cand, "states_by_bar": st_bars})
        win_records.append({"tier": tier, "pool": sim_pool})
    return win_records


def eval_window_ranker_on_split(
    win_records: list[dict],
    y_bgk: np.ndarray,  # [N, 128, 3] in {-1, 0, 1}
    probs8_all: np.ndarray | None,  # [N, 128, 8] or None for Condition A (Mode E default)
    *,
    alpha_prior: float = 0.0,
    margin_tau: float = 0.0,
) -> dict:
    """Score Mode E candidate cells on 8-bar windows and compare ACTUAL emitted BGK against ground-truth labels."""
    tp_gb = pred_gb = ref_gb = 0
    tp_bk = pred_bk = ref_bk = 0
    tp_all3 = pred_all3 = ref_all3 = 0
    tp_role = np.zeros(3, dtype=np.int64)
    pred_role = np.zeros(3, dtype=np.int64)
    ref_role = np.zeros(3, dtype=np.int64)
    switched = 0
    effective_diff = 0
    density_corrs = []
    delta_attacks = []
    tot_bgk_att_per_bar = []
    tot_gb_lock_f1 = []
    tot_bk_lock_f1 = []

    bar_indices = list(range(8))
    for i, rec in enumerate(win_records):
        pool = rec["pool"]
        if probs8_all is None:
            chosen = pool[0]
            info = None
        else:
            p8 = probs8_all[i]
            scored = []
            for cand in pool:
                m = jcr.score_bar_sequence(bar_indices, cand["states_by_bar"], p8, alpha_prior=alpha_prior)
                scored.append({**cand, "metrics": m})
            chosen, info = jcr.select_best_candidate(scored, margin_tau=margin_tau)
            if info["switched_from_default"]:
                switched += 1
                if info["effective_bgk_step_diffs_vs_default"] > 0:
                    effective_diff += 1
            if info["density_bias_corr"] is not None:
                density_corrs.append(info["density_bias_corr"])
            delta_attacks.append(info["delta_bgk_attacks_per_bar"])

        # Predicted [128, 3] binary BGK attacks from chosen Mode E cell
        st_128 = np.concatenate(chosen["states_by_bar"], axis=0)  # [128]
        pred_bits = STATE_BITS[st_128]  # [128, 3]
        tot_bgk_att_per_bar.append(float(pred_bits.sum() / 8.0))

        # Internal plan lock (predicted)
        pb, pg, pk = pred_bits[:, 0] == 1, pred_bits[:, 1] == 1, pred_bits[:, 2] == 1
        tot_gb_lock_f1.append(float(2 * (pb & pg).sum() / max(1, pb.sum() + pg.sum())))
        tot_bk_lock_f1.append(float(2 * (pb & pk).sum() / max(1, pb.sum() + pk.sum())))

        # Compare strictly on OBSERVED ground-truth roles!
        yt = y_bgk[i]  # [128, 3]
        obs = yt >= 0.0
        yb = yt > 0.0

        for r in range(3):
            om = obs[:, r]
            tp_role[r] += int((pred_bits[om, r].astype(bool) & yb[om, r]).sum())
            pred_role[r] += int(pred_bits[om, r].sum())
            ref_role[r] += int(yb[om, r].sum())

        # Bass + Guitar observed
        obs_gb = obs[:, 0] & obs[:, 1]
        p_gb_m = pb[obs_gb] & pg[obs_gb]
        r_gb_m = yb[obs_gb, 0] & yb[obs_gb, 1]
        tp_gb += int((p_gb_m & r_gb_m).sum())
        pred_gb += int(p_gb_m.sum())
        ref_gb += int(r_gb_m.sum())

        # Bass + Kick observed (and all 3 observed)
        obs_bk = obs[:, 0] & obs[:, 2]
        if obs_bk.any():
            p_bk_m = pb[obs_bk] & pk[obs_bk]
            r_bk_m = yb[obs_bk, 0] & yb[obs_bk, 2]
            tp_bk += int((p_bk_m & r_bk_m).sum())
            pred_bk += int(p_bk_m.sum())
            ref_bk += int(r_bk_m.sum())

        obs_3 = obs[:, 0] & obs[:, 1] & obs[:, 2]
        if obs_3.any():
            p_3_m = pb[obs_3] & pg[obs_3] & pk[obs_3]
            r_3_m = yb[obs_3, 0] & yb[obs_3, 1] & yb[obs_3, 2]
            tp_all3 += int((p_3_m & r_3_m).sum())
            pred_all3 += int(p_3_m.sum())
            ref_all3 += int(r_3_m.sum())

    def _f1_fp(tp: int, pr: int, rf: int) -> dict:
        fp = pr - tp
        prec = tp / max(1, pr)
        rec = tp / max(1, rf)
        f1 = 2 * tp / max(1, pr + rf)
        return {
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "tp": int(tp),
            "fp_false_joint": int(fp),
            "predicted": int(pr),
            "reference": int(rf),
        }

    role_f1 = [round(float(2 * tp_role[r] / max(1, pred_role[r] + ref_role[r])), 4) for r in range(3)]
    return {
        "n_windows": len(win_records),
        "switched_windows": int(switched),
        "effective_diff_windows": int(effective_diff),
        "mean_density_bias_corr": round(float(np.mean(density_corrs)), 4) if density_corrs else None,
        "mean_delta_bgk_attacks_per_bar": round(float(np.mean(delta_attacks)), 4) if delta_attacks else 0.0,
        "mean_bgk_attacks_per_bar": round(float(np.mean(tot_bgk_att_per_bar)), 3),
        "internal_gb_lock_f1": round(float(np.mean(tot_gb_lock_f1)), 4),
        "internal_bk_lock_f1": round(float(np.mean(tot_bk_lock_f1)), 4),
        "ref_role_f1": {"bass": role_f1[0], "guitar": role_f1[1], "kick": role_f1[2], "macro_bgk": round(float(np.mean(role_f1)), 4)},
        "ref_joint_gb": _f1_fp(tp_gb, pred_gb, ref_gb),
        "ref_joint_bk": _f1_fp(tp_bk, pred_bk, ref_bk),
        "ref_joint_all3": _f1_fp(tp_all3, pred_all3, ref_all3),
    }


# ---------------------------------------------------------------------------
# PART 2: Full-song cover.mid evaluation (intermediate plan + final cover.mid)
# ---------------------------------------------------------------------------

def _midi_bgk_steps(mid_p: Path, bars: int) -> dict[str, set[int]]:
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


def compute_riff_core_preservation(rhy_steps: set[int], sections_meta: list[dict], bars: int) -> float:
    """Fraction of bars (excluding final bar & 1-bar blocks) whose first-half rhythm attack steps (0..7)
    match their section's Bar-A core first-half steps."""
    total = 0
    matched = 0
    for sec in sections_meta:
        b0, b1 = sec["bars_one_based"][0] - 1, sec["bars_one_based"][1]
        if b1 - b0 < 2:
            continue
        core_h1 = {int(p) for p, _ in sec["bar_a_cell"] if int(p) < 8}
        for b in range(b0, b1):
            if b == bars - 1:
                continue
            bar_h1 = {st - b * 16 for st in rhy_steps if b * 16 <= st < b * 16 + 8}
            if not bar_h1:
                continue
            total += 1
            if bar_h1 == core_h1:
                matched += 1
    return round(float(matched / max(1, total)), 4)


def eval_full_song_cover(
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
    # Intermediate cell_ranker stats + exact survival into cover.mid vs Condition A!
    cr = meta.get("edits", {}).get("cell_ranker")
    units_eval = int(cr["units_evaluated"]) if cr else 0
    units_switched = int(cr["units_switched_from_default"]) if cr else 0
    units_eff_plan = int(cr["units_effective_nonzero_diff"]) if cr else 0
    units_erased_plan = int(cr["units_erased_by_bar_rules"]) if cr else 0
    density_bias = cr.get("mean_density_bias_corr") if cr else None

    units_survived_cover = 0
    units_erased_cover = 0
    bgk_step_diffs_vs_a = 0
    if ref_a_steps is not None:
        bgk_step_diffs_vs_a = (
            len(bas_st ^ ref_a_steps["bass"])
            + len(rhy_st ^ ref_a_steps["rhythm"])
            + len(kck_st ^ ref_a_steps["kick"])
        )
        if cr:
            for rec in cr["records"]:
                if not rec["switched_from_default"]:
                    continue
                if "bars_one_based" in rec:
                    s0, s1 = (rec["bars_one_based"][0] - 1) * 16, rec["bars_one_based"][1] * 16
                else:
                    s0, s1 = (rec["bar_one_based"] - 1) * 16, rec["bar_one_based"] * 16
                diff_in_unit = sum(
                    1
                    for r in ("bass", "rhythm", "kick")
                    for st in (cur_steps[r] ^ ref_a_steps[r])
                    if s0 <= st < s1
                )
                if diff_in_unit > 0:
                    units_survived_cover += 1
                else:
                    units_erased_cover += 1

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
        "ranker_units_evaluated": units_eval,
        "ranker_units_switched": units_switched,
        "ranker_units_effective_in_plan": units_eff_plan,
        "ranker_units_erased_in_plan": units_erased_plan,
        "ranker_units_survived_to_cover_mid": units_survived_cover,
        "ranker_units_erased_before_cover_mid": units_erased_cover,
        "ranker_density_bias_corr": density_bias,
        "cover_mid_bgk_step_diffs_vs_A": int(bgk_step_diffs_vs_a),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Load] Loading V2b + 3-seed B_indep3 + 3-seed C_joint8 checkpoints...", flush=True)
    m_v2b = band_cover.load_planner(V2B_CKPT)
    m_b = {s: band_cover.load_planner(CKPT_DIR / f"B_indep3_s{s}.pt") for s in SEEDS}
    m_c = {s: band_cover.load_planner(CKPT_DIR / f"C_joint8_s{s}.pt") for s in SEEDS}

    ckpt_hashes = {
        "V2b": sha256_file(V2B_CKPT),
        **{f"B_indep3_s{s}": sha256_file(CKPT_DIR / f"B_indep3_s{s}.pt") for s in SEEDS},
        **{f"C_joint8_s{s}": sha256_file(CKPT_DIR / f"C_joint8_s{s}.pt") for s in SEEDS},
        "RoleVelocityNet_v4": sha256_file(VEL_V4),
    }

    # ------------------------------------------------------------------
    # STEP A: Load VAL_DEV (302) and VAL_HOLD (311) for ground-truth BGK
    # ------------------------------------------------------------------
    print("[Data] Loading clean_band_v2 val windows (VAL_DEV=302, VAL_HOLD=311)...", flush=True)
    npz = np.load(NPZ_PATH)
    split_info = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    val_mask = npz["split"] == 1
    x_val = npz["x"][val_mask]
    st_val = npz["style"][val_mask]
    g_val = npz["groove"][val_mask][:, :, :3, :].transpose(0, 1, 3, 2).reshape(-1, 128, 3)  # [613, 128, 3]

    dev_idx = np.array(split_info["val_dev_local_indices"], dtype=np.int64)
    hold_idx = np.array(split_info["val_hold_local_indices"], dtype=np.int64)

    win_recs_dev = infer_v2b_default_window_cells(m_v2b, x_val[dev_idx], st_val[dev_idx])
    win_recs_hold = infer_v2b_default_window_cells(m_v2b, x_val[hold_idx], st_val[hold_idx])

    p8_dev = {
        "V2b_raw": infer_window_probs8(m_v2b, x_val[dev_idx], st_val[dev_idx]),
        **{f"B_s{s}": infer_window_probs8(m_b[s], x_val[dev_idx], st_val[dev_idx]) for s in SEEDS},
        **{f"C_s{s}": infer_window_probs8(m_c[s], x_val[dev_idx], st_val[dev_idx]) for s in SEEDS},
    }
    p8_hold = {
        "V2b_raw": infer_window_probs8(m_v2b, x_val[hold_idx], st_val[hold_idx]),
        **{f"B_s{s}": infer_window_probs8(m_b[s], x_val[hold_idx], st_val[hold_idx]) for s in SEEDS},
        **{f"C_s{s}": infer_window_probs8(m_c[s], x_val[hold_idx], st_val[hold_idx]) for s in SEEDS},
    }

    # ------------------------------------------------------------------
    # STEP B: DEV-ONLY calibration of alpha_prior & density-bias audit!
    # ------------------------------------------------------------------
    print("[DEV Selection] Auditing alpha_prior in {0.0, 0.25, 0.5, 0.75, 1.0} on VAL_DEV (302 windows)...", flush=True)
    dev_alpha_sweep = {}
    val_dev_A = eval_window_ranker_on_split(win_recs_dev, g_val[dev_idx], None)
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        # Evaluate mean over 3 seeds on VAL_DEV for C_joint8 and B_indep3
        c_runs = [eval_window_ranker_on_split(win_recs_dev, g_val[dev_idx], p8_dev[f"C_s{s}"], alpha_prior=alpha) for s in SEEDS]
        b_runs = [eval_window_ranker_on_split(win_recs_dev, g_val[dev_idx], p8_dev[f"B_s{s}"], alpha_prior=alpha) for s in SEEDS]
        dev_alpha_sweep[str(alpha)] = {
            "alpha_prior": alpha,
            "C_3seed_mean_ref_all3_f1": round(float(np.mean([r["ref_joint_all3"]["f1"] for r in c_runs])), 4),
            "C_3seed_mean_ref_gb_f1": round(float(np.mean([r["ref_joint_gb"]["f1"] for r in c_runs])), 4),
            "C_3seed_mean_ref_bk_f1": round(float(np.mean([r["ref_joint_bk"]["f1"] for r in c_runs])), 4),
            "C_3seed_mean_fp_all3": round(float(np.mean([r["ref_joint_all3"]["fp_false_joint"] for r in c_runs])), 1),
            "C_3seed_mean_bgk_att_bar": round(float(np.mean([r["mean_bgk_attacks_per_bar"] for r in c_runs])), 3),
            "C_3seed_mean_density_bias_corr": round(float(np.mean([r["mean_density_bias_corr"] for r in c_runs])), 4),
            "C_3seed_mean_switched": round(float(np.mean([r["switched_windows"] for r in c_runs])), 1),
            "B_3seed_mean_ref_all3_f1": round(float(np.mean([r["ref_joint_all3"]["f1"] for r in b_runs])), 4),
            "B_3seed_mean_fp_all3": round(float(np.mean([r["ref_joint_all3"]["fp_false_joint"] for r in b_runs])), 1),
            "B_3seed_mean_density_bias_corr": round(float(np.mean([r["mean_density_bias_corr"] for r in b_runs])), 4),
            "B_3seed_mean_bgk_att_bar": round(float(np.mean([r["mean_bgk_attacks_per_bar"] for r in b_runs])), 3),
        }
    print("[VAL_DEV A baseline]:", json.dumps({
        "ref_all3_f1": val_dev_A["ref_joint_all3"]["f1"],
        "fp_all3": val_dev_A["ref_joint_all3"]["fp_false_joint"],
        "ref_gb_f1": val_dev_A["ref_joint_gb"]["f1"],
        "ref_bk_f1": val_dev_A["ref_joint_bk"]["f1"],
        "bgk_att_bar": val_dev_A["mean_bgk_attacks_per_bar"],
    }), flush=True)
    print("[VAL_DEV alpha sweep]:", json.dumps(dev_alpha_sweep, indent=2), flush=True)

    # Select alpha strictly on VAL_DEV: require low |density_bias_corr| (< 0.45) and best composite (all3_f1 + gb_f1 + bk_f1) / 3
    def _dev_obj(rec: dict) -> tuple[int, float]:
        low_bias = 1 if abs(rec["C_3seed_mean_density_bias_corr"]) <= 0.45 else 0
        comp = (rec["C_3seed_mean_ref_all3_f1"] + rec["C_3seed_mean_ref_gb_f1"] + rec["C_3seed_mean_ref_bk_f1"]) / 3.0
        return (low_bias, comp)

    frozen_alpha = float(max(dev_alpha_sweep.values(), key=_dev_obj)["alpha_prior"])
    frozen_margin = 0.0
    print(f"[FROZEN ON VAL_DEV] alpha_prior={frozen_alpha}, margin_tau={frozen_margin}", flush=True)

    # Evaluate FROZEN alpha on BOTH VAL_DEV and VAL_HOLD for A, B (all 3 seeds + V2b_raw), C (all 3 seeds)
    val_results = {}
    for split_name, w_recs, y_sub, p8_map in (
        ("VAL_DEV", win_recs_dev, g_val[dev_idx], p8_dev),
        ("VAL_HOLD", win_recs_hold, g_val[hold_idx], p8_hold),
    ):
        res_s = {"A_V2b_modeE": eval_window_ranker_on_split(w_recs, y_sub, None)}
        res_s["B_V2b_raw_indep"] = eval_window_ranker_on_split(w_recs, y_sub, p8_map["V2b_raw"], alpha_prior=frozen_alpha, margin_tau=frozen_margin)
        for s in SEEDS:
            res_s[f"B_indep3_s{s}"] = eval_window_ranker_on_split(w_recs, y_sub, p8_map[f"B_s{s}"], alpha_prior=frozen_alpha, margin_tau=frozen_margin)
        for s in SEEDS:
            res_s[f"C_joint8_s{s}"] = eval_window_ranker_on_split(w_recs, y_sub, p8_map[f"C_s{s}"], alpha_prior=frozen_alpha, margin_tau=frozen_margin)
        val_results[split_name] = res_s

    print("\n[VAL_HOLD Frozen Comparison (311 windows, ground-truth BGK)]:", flush=True)
    for k, v in val_results["VAL_HOLD"].items():
        print(
            f"  {k:16s} | all3_F1={v['ref_joint_all3']['f1']:.4f} (FP={v['ref_joint_all3']['fp_false_joint']:4d}) "
            f"| gb_F1={v['ref_joint_gb']['f1']:.4f} (FP={v['ref_joint_gb']['fp_false_joint']:5d}) "
            f"| bk_F1={v['ref_joint_bk']['f1']:.4f} (FP={v['ref_joint_bk']['fp_false_joint']:4d}) "
            f"| att/bar={v['mean_bgk_attacks_per_bar']:.2f} | bias_r={str(v['mean_density_bias_corr']):>7s} | sw={v['switched_windows']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STEP C: Full-Song Matched 3-Seed Evaluation on cover.mid!
    # ------------------------------------------------------------------
    print("\n[Full-Song Cover Eval] Running matched A, B_sec (3 seeds), C_sec (3 seeds), B_trans (3 seeds), C_trans (3 seeds)...", flush=True)
    song_items = [("synth_40bar_demo", SYNTH_40, "dev_slice")]
    for e in MOTIF_DEV_6:
        if Path(e["path"]).is_file():
            sl_lbl = "dev_slice" if e["tag"] in DEV_FULL_SONGS else "comparison_slice"
            song_items.append((e["tag"], Path(e["path"]), sl_lbl))

    # Build condition list (matched pool, exact same V2b base!)
    conditions = [
        ("A_V2b_modeE", "A", "none", "off", None),
        ("B_v2b_raw_sec", "B_raw", "s202_base", "section_cells", m_v2b),
        *[ (f"B_indep3_sec_s{s}", "B_sec", f"s{s}", "section_cells", m_b[s]) for s in SEEDS ],
        *[ (f"C_joint8_sec_s{s}", "C_sec", f"s{s}", "section_cells", m_c[s]) for s in SEEDS ],
        *[ (f"B_indep3_trans_s{s}", "B_trans", f"s{s}", "transitions_only", m_b[s]) for s in SEEDS ],
        *[ (f"C_joint8_trans_s{s}", "C_trans", f"s{s}", "transitions_only", m_c[s]) for s in SEEDS ],
    ]

    csv_rows = []
    full_song_report: dict[str, dict] = {}
    cov_dir = OUT_DIR / "covers"
    cov_dir.mkdir(parents=True, exist_ok=True)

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

        # Precompute probs8 once per ranker model for this song (shared between sec & trans!)
        p8_cache: dict[int, np.ndarray] = {}
        for _, _, _, scope, r_model in conditions:
            if scope != "off" and id(r_model) not in p8_cache:
                p8_cache[id(r_model)] = jcr.compute_bgk_probs8(r_model, win_lead, bars, "metal")

        song_res = {"slice": slice_lbl, "bars": bars, "conditions": {}}
        ref_a_steps = None
        for cond_id, family, seed_lbl, scope, r_model in conditions:
            mid_p = cov_dir / f"{song_name}_{cond_id}.mid"
            meta = band_cover.write_source_aware_cover(
                mid_p, m_v2b, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
                riff_cell_ranker_scope=scope,
                riff_cell_ranker_alpha=frozen_alpha,
                riff_cell_ranker_margin=frozen_margin,
                riff_cell_ranker_probs8=(p8_cache[id(r_model)] if scope != "off" else None),
            )
            ev = eval_full_song_cover(mid_p, mp, lk, win_lead, bars, src_counts, lead_bar_vels, meta, ref_a_steps)
            if cond_id == "A_V2b_modeE":
                ref_a_steps = ev["steps"]
            ev_clean = {k: v for k, v in ev.items() if k != "steps"}
            song_res["conditions"][cond_id] = ev_clean
            csv_rows.append({
                "song": song_name,
                "slice": slice_lbl,
                "bars": bars,
                "condition": cond_id,
                "family": family,
                "seed": seed_lbl,
                "scope": scope,
                "alpha_prior": frozen_alpha if scope != "off" else "",
                **ev_clean,
            })
        full_song_report[song_name] = song_res
        a_m = song_res["conditions"]["A_V2b_modeE"]
        c202 = song_res["conditions"]["C_joint8_sec_s202"]
        b202 = song_res["conditions"]["B_indep3_sec_s202"]
        print(
            f"  [{slice_lbl:16s}] {song_name:16s} ({bars:3d}b) | "
            f"A(gb={a_m['guitar_bass_lock']:.3f}, bk={a_m['bass_kick_lock']:.3f}, att/b={a_m['bgk_attacks_per_bar']:.2f}, corr={a_m['bar_activity_corr']:.3f}) | "
            f"B202(sw={b202['ranker_units_switched']}/{b202['ranker_units_evaluated']}->cov={b202['ranker_units_survived_to_cover_mid']}, diffs={b202['cover_mid_bgk_step_diffs_vs_A']}, gb={b202['guitar_bass_lock']:.3f}, bk={b202['bass_kick_lock']:.3f}) | "
            f"C202(sw={c202['ranker_units_switched']}/{c202['ranker_units_evaluated']}->cov={c202['ranker_units_survived_to_cover_mid']}, diffs={c202['cover_mid_bgk_step_diffs_vs_A']}, gb={c202['guitar_bass_lock']:.3f}, bk={c202['bass_kick_lock']:.3f})",
            flush=True,
        )

    # Save per_song_comparison.csv
    csv_path = OUT_DIR / "per_song_comparison.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Aggregate by slice (dev_slice, comparison_slice, all_motif_dev_6) for each condition
    def _agg(slice_songs: list[str]) -> dict:
        out_a = {}
        for cond_id, family, seed_lbl, scope, _ in conditions:
            rows = [full_song_report[sn]["conditions"][cond_id] for sn in slice_songs]
            corrs_bias = [r["ranker_density_bias_corr"] for r in rows if r["ranker_density_bias_corr"] is not None]
            busy_vals = [r["busy_lead_rhy_attacks"] for r in rows if r["busy_lead_rhy_attacks"] is not None]
            out_a[cond_id] = {
                "family": family,
                "seed": seed_lbl,
                "scope": scope,
                "n_songs": len(rows),
                "mean_gb_lock": round(float(np.mean([r["guitar_bass_lock"] for r in rows])), 4),
                "mean_bk_lock": round(float(np.mean([r["bass_kick_lock"] for r in rows])), 4),
                "mean_bgk_attacks_per_bar": round(float(np.mean([r["bgk_attacks_per_bar"] for r in rows])), 3),
                "mean_total_bgk_attacks": round(float(np.mean([r["total_bgk_attacks"] for r in rows])), 1),
                "mean_riff_core_preservation": round(float(np.mean([r["riff_core_preservation"] for r in rows])), 4),
                "mean_busy_lead_rhy_attacks": round(float(np.mean(busy_vals)), 3) if busy_vals else None,
                "mean_rhy_offbeat_collisions": round(float(np.mean([r["rhy_offbeat_lead_collisions"] for r in rows])), 2),
                "mean_bar_activity_corr": round(float(np.mean([r["bar_activity_corr"] for r in rows])), 4),
                "mean_density_bias_corr": round(float(np.mean(corrs_bias)), 4) if corrs_bias else None,
                "sum_units_evaluated": int(sum(r["ranker_units_evaluated"] for r in rows)),
                "sum_units_switched": int(sum(r["ranker_units_switched"] for r in rows)),
                "sum_units_survived_to_cover_mid": int(sum(r["ranker_units_survived_to_cover_mid"] for r in rows)),
                "sum_units_erased_before_cover_mid": int(sum(r["ranker_units_erased_before_cover_mid"] for r in rows)),
                "sum_cover_mid_bgk_step_diffs_vs_A": int(sum(r["cover_mid_bgk_step_diffs_vs_A"] for r in rows)),
                "all_lead_tempo_exact": all(r["lead_exact"] and r["tempo_exact"] for r in rows),
                "all_zero_overlaps_dangling": all(r["overlaps"] == 0 and r["dangling"] == 0 for r in rows),
                "rhy_below_lead_pass": f"{sum(1 for r in rows if r['rhy_below_lead'])}/{len(rows)}",
            }
        return out_a

    aggregates = {
        "dev_slice_4songs": _agg([s for s, _, sl in song_items if sl == "dev_slice"]),
        "comparison_slice_3songs": _agg([s for s, _, sl in song_items if sl == "comparison_slice"]),
        "all_motif_dev_6songs": _agg([s for s, _, _ in song_items if s != "synth_40bar_demo"]),
    }

    # ------------------------------------------------------------------
    # STEP D: Lead / Tempo / Solo / Short-2bar-Answer / Zero-Gap Regressions
    # ------------------------------------------------------------------
    def _build_solo_probe(out_p: Path, gap_bars: set[int], bars: int = 12) -> Path:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        m = MidiFile(type=1, ticks_per_beat=480)
        t0_tr = MidiTrack()
        t0_tr.append(MetaMessage("set_tempo", tempo=bpm2tempo(128), time=0))
        t0_tr.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        m.tracks.append(t0_tr)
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

    p_2bar = _build_solo_probe(OUT_DIR / "solo_regressions" / "short_2bar_src.mid", {4, 5}, bars=12)
    p_0gap = _build_solo_probe(OUT_DIR / "solo_regressions" / "zero_gap_src.mid", set(), bars=12)
    solo_regs = {}
    for s_tag, s_path in (("short_2bar_answer", p_2bar), ("zero_gap_continuous", p_0gap)):
        raw = s_path.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lk = band_cover.select_lead_key(parts, None)
        win_lead = monophonic(parts[lk])
        bars = 12
        tempo = 128
        win_parts = sa.slice_parts(parts, 0, bars)
        src_counts = sa.bar_activity(win_parts, lk, bars)
        lead_bar_vels = extract_lead_bar_velocities(src_mid, lk, 1, bars)
        solo_regs[s_tag] = {}
        for cid, scope, r_mod in (
            ("A_V2b_modeE", "off", None),
            ("B_indep3_sec_s202", "section_cells", m_b[202]),
            ("C_joint8_sec_s202", "section_cells", m_c[202]),
            ("C_joint8_trans_s202", "transitions_only", m_c[202]),
        ):
            mp_out = OUT_DIR / "solo_regressions" / f"{s_tag}_{cid}.mid"
            p8 = jcr.compute_bgk_probs8(r_mod, win_lead, bars, "metal") if scope != "off" else None
            meta = band_cover.write_source_aware_cover(
                mp_out, m_v2b, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
                riff_cell_ranker_scope=scope, riff_cell_ranker_alpha=frozen_alpha,
                riff_cell_ranker_margin=frozen_margin, riff_cell_ranker_probs8=p8,
            )
            ev = eval_full_song_cover(mp_out, s_path, lk, win_lead, bars, src_counts, lead_bar_vels, meta, None)
            solo_regs[s_tag][cid] = {
                "lead_exact": ev["lead_exact"], "tempo_exact": ev["tempo_exact"],
                "overlaps": ev["overlaps"], "dangling": ev["dangling"],
                "solo_notes": ev["solo_notes"], "solo_window": meta.get("solo_window_one_based"),
            }

    report = {
        "protocol": {
            "base_planner": str(V2B_CKPT),
            "checkpoint_hashes": ckpt_hashes,
            "seeds": list(SEEDS),
            "dev_selection_slice": ["VAL_DEV (302 windows)", *sorted(DEV_FULL_SONGS)],
            "comparison_slice": ["VAL_HOLD (311 windows)", *sorted(COMP_FULL_SONGS)],
            "closed_sets_untouched": ["team_final_set", "test_internal", "screened_population_70", "calibration_3", "paired_5_independent"],
            "frozen_ranker_settings": {"alpha_prior": frozen_alpha, "margin_tau": frozen_margin},
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "val_dev_alpha_sweep": dev_alpha_sweep,
        "val_window_ground_truth_results": val_results,
        "full_song_aggregates": aggregates,
        "solo_and_short_answer_regressions": solo_regs,
        "per_song_details": full_song_report,
    }
    rep_path = OUT_DIR / "abc_evaluation_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n[Comparison Slice (3 held-out motif_dev songs) Summary]:", flush=True)
    for cid in ("A_V2b_modeE", "B_indep3_sec_s42", "B_indep3_sec_s101", "B_indep3_sec_s202",
                "C_joint8_sec_s42", "C_joint8_sec_s101", "C_joint8_sec_s202",
                "B_indep3_trans_s202", "C_joint8_trans_s202"):
        a = aggregates["comparison_slice_3songs"][cid]
        print(
            f"  {cid:22s} | gb={a['mean_gb_lock']:.4f} bk={a['mean_bk_lock']:.4f} att/b={a['mean_bgk_attacks_per_bar']:.2f} "
            f"core={a['mean_riff_core_preservation']:.4f} busy={a['mean_busy_lead_rhy_attacks']:.2f} "
            f"coll={a['mean_rhy_offbeat_collisions']:.1f} corr={a['mean_bar_activity_corr']:.4f} "
            f"bias={str(a['mean_density_bias_corr']):>7s} sw={a['sum_units_switched']}/{a['sum_units_evaluated']}->cov={a['sum_units_survived_to_cover_mid']} (erased={a['sum_units_erased_before_cover_mid']})",
            flush=True,
        )
    print(f"\n[Saved] {rep_path}\n[Saved] {csv_path} ({len(csv_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
