"""Stage 1: Data & Measurement Verification for Joint Bass-Guitar-Kick Groove Modeling.

Verifies:
1. Exact alignment between `clean_band_v2/dataset/band_data.npz` and `windows.json`.
2. Role indices from `band_plan.observed_plan` & `band_train.metrics`:
   0=bass, 1=guitar, 2=kick, 3=snare, 4=hi_hat.
3. Strict separation of unobserved (< 0, i.e., -1.0) vs observed silent (0.0) vs observed attack (1.0)
   for every role, verifying drumless windows never set kick=0.
4. Canonical 8-class `(bass, guitar, kick)` bit order:
     state = 4 * bass + 2 * guitar + 1 * kick
     000(0), 001(1), 010(2), 011(3), 100(4), 101(5), 110(6), 111(7)
   Measures class distribution overall, by style (rock/metal), and by metric position
   (downbeat, beat3, backbeat, eighth_offbeat, sixteenth_offbeat), plus train-only class weights.
5. Deterministic group-disjoint VAL_DEV / VAL_HOLD split inside existing `val` (613 windows),
   grouping by connected components of (group_key_v2, canonical_artist, md5).
   Explicitly records that VAL_HOLD is derived from prior validation (NOT a new independent test set)
   and locks pre-registered promotion criteria before any training.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from songgen.cover.band_plan import STYLES

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
DATA_DIR = ROOT / "outputs/clean_band_v2/dataset"
NPZ_PATH = DATA_DIR / "band_data.npz"
WIN_PATH = DATA_DIR / "windows.json"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v1"

ROLE_NAMES = ("bass", "guitar", "kick", "snare", "hi_hat")
BIT_ORDER = "bit2=bass (idx 0), bit1=guitar (idx 1), bit0=kick (idx 2) -> state = 4*bass + 2*guitar + 1*kick"
STATE_LABELS = ("000", "001", "010", "011", "100", "101", "110", "111")
STATE_MEANINGS = {
    "000": "all 3 observed & silent",
    "001": "kick only",
    "010": "guitar only",
    "011": "guitar + kick",
    "100": "bass only",
    "101": "bass + kick",
    "110": "bass + guitar",
    "111": "bass + guitar + kick (all 3)",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def metric_bucket_16(step_in_bar: np.ndarray) -> np.ndarray:
    """Map step_in_bar (0..15) -> 0:downbeat(0), 1:beat3(8), 2:backbeat(4,12), 3:eighth_off(2,6,10,14), 4:sixteenth_off(odd)."""
    out = np.full_like(step_in_bar, 4)
    out[step_in_bar % 2 == 0] = 3
    out[(step_in_bar == 4) | (step_in_bar == 12)] = 2
    out[step_in_bar == 8] = 1
    out[step_in_bar == 0] = 0
    return out


METRIC_NAMES = ("downbeat_0", "beat3_8", "backbeat_4_12", "eighth_off_2_6_10_14", "sixteenth_off_odd")


def analyze_bgk_split(groove: np.ndarray, style: np.ndarray) -> dict:
    """groove: [N, 16, 5, 8], style: [N]. Returns complete observation & 8-state stats."""
    N = groove.shape[0]
    # Reshape to [N, 128, 5]
    g = groove.transpose(0, 1, 3, 2).reshape(N, 128, 5)
    role_stats = {}
    for r_idx, r_nm in enumerate(ROLE_NAMES):
        v = g[..., r_idx]
        unobs = int((v < 0).sum())
        silent = int((v == 0).sum())
        hit = int((v > 0).sum())
        role_stats[r_nm] = {
            "unobserved_steps": unobs,
            "observed_silent_steps": silent,
            "observed_attack_steps": hit,
            "observed_attack_rate": round(hit / max(1, silent + hit), 4),
            "windows_unobserved": int((v < 0).all(axis=1).sum()),
        }

    # BGK observation pattern per step
    bgk = g[..., :3]  # [N, 128, 3]: (bass, guitar, kick)
    obs = bgk >= 0    # [N, 128, 3]
    n_obs = obs.sum(axis=-1)  # [N, 128] in {0,1,2,3}
    obs_pattern_counts = Counter()
    for pat_b in (0, 1):
        for pat_g in (0, 1):
            for pat_k in (0, 1):
                m = (obs[..., 0] == bool(pat_b)) & (obs[..., 1] == bool(pat_g)) & (obs[..., 2] == bool(pat_k))
                c = int(m.sum())
                if c > 0:
                    obs_pattern_counts[f"obs_B{pat_b}G{pat_g}K{pat_k}"] = c

    full_mask = (n_obs == 3)
    b_hit = (bgk[..., 0] > 0).astype(np.int64)
    g_hit = (bgk[..., 1] > 0).astype(np.int64)
    k_hit = (bgk[..., 2] > 0).astype(np.int64)
    states = 4 * b_hit + 2 * g_hit + 1 * k_hit  # [N, 128]

    def _dist(mask: np.ndarray) -> dict:
        s = states[mask]
        tot = int(len(s))
        cnts = [int((s == c).sum()) for c in range(8)]
        rates = [round(c / max(1, tot), 5) for c in cnts]
        return {
            "total_steps": tot,
            "counts": {STATE_LABELS[c]: cnts[c] for c in range(8)},
            "rates": {STATE_LABELS[c]: rates[c] for c in range(8)},
        }

    overall_8 = _dist(full_mask)
    by_style = {}
    for st_name, st_id in STYLES.items():
        sm = full_mask & (style[:, None] == st_id)
        if int(sm.sum()) > 0:
            by_style[st_name] = _dist(sm)

    step_in_bar = np.tile(np.arange(128) % 16, (N, 1))
    mb = metric_bucket_16(step_in_bar)
    by_metric = {}
    for m_id, m_nm in enumerate(METRIC_NAMES):
        mm = full_mask & (mb == m_id)
        if int(mm.sum()) > 0:
            by_metric[m_nm] = _dist(mm)

    # Also compute pairwise correlation stats on fully observed steps
    fb = b_hit[full_mask]
    fg = g_hit[full_mask]
    fk = k_hit[full_mask]
    p_b, p_g, p_k = float(fb.mean()), float(fg.mean()), float(fk.mean())
    p_bg_obs = float(((fb == 1) & (fg == 1)).mean())
    p_bk_obs = float(((fb == 1) & (fk == 1)).mean())
    p_bgk_obs = float(((fb == 1) & (fg == 1) & (fk == 1)).mean())

    return {
        "n_windows": N,
        "total_steps": N * 128,
        "role_observation": role_stats,
        "bgk_observation_patterns": dict(obs_pattern_counts),
        "fully_observed_steps": int(full_mask.sum()),
        "partially_observed_steps": int(((n_obs == 1) | (n_obs == 2)).sum()),
        "unobserved_all3_steps": int((n_obs == 0).sum()),
        "state8_overall": overall_8,
        "state8_by_style": by_style,
        "state8_by_metric": by_metric,
        "independence_gap_check": {
            "p_bass": round(p_b, 4),
            "p_guitar": round(p_g, 4),
            "p_kick": round(p_k, 4),
            "p_guitar_bass_actual": round(p_bg_obs, 4),
            "p_guitar_bass_if_indep": round(p_b * p_g, 4),
            "p_bass_kick_actual": round(p_bk_obs, 4),
            "p_bass_kick_if_indep": round(p_b * p_k, 4),
            "p_all3_actual": round(p_bgk_obs, 4),
            "p_all3_if_indep": round(p_b * p_g * p_k, 4),
        },
    }


def build_val_dev_hold_split(windows: list[dict], split_arr: np.ndarray) -> dict:
    """Deterministically split existing `val` (split==1, 613 windows) into group-disjoint VAL_DEV & VAL_HOLD.

    Uses connected components over (group_key_v2, canonical_artist, artist_group, md5) so NO song,
    alternate arrangement, or artist appears in both VAL_DEV and VAL_HOLD!
    """
    val_global_idxs = [i for i in range(len(windows)) if int(split_arr[i]) == 1]

    # Union-Find over val_global_idxs
    parent = {i: i for i in val_global_idxs}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    key_owner: dict[str, int] = {}
    for i in val_global_idxs:
        w = windows[i]
        keys = [f"md5:{w['md5']}"]
        if w.get("group_key_v2"):
            keys.append(f"g2:{w['group_key_v2']}")
        if w.get("canonical_artist"):
            keys.append(f"ca:{w['canonical_artist']}")
        if w.get("artist_group"):
            keys.append(f"ag:{w['artist_group']}")
        for k in keys:
            if k in key_owner:
                union(i, key_owner[k])
            else:
                key_owner[k] = i

    comps: dict[int, list[int]] = defaultdict(list)
    for i in val_global_idxs:
        comps[find(i)].append(i)

    # Sort components deterministically by hash of their smallest md5, then balance ~50/50 by window count
    comp_items = []
    for cid, idxs in comps.items():
        rep_key = min(windows[i]["md5"] for i in idxs)
        h_ord = hashlib.sha256(f"joint_groove_v1_val_split:{rep_key}".encode()).hexdigest()
        comp_items.append((h_ord, cid, idxs))
    comp_items.sort(key=lambda t: t[0])

    dev_global, hold_global = [], []
    dev_comps, hold_comps = [], []
    for _, cid, idxs in comp_items:
        if len(dev_global) <= len(hold_global):
            dev_global.extend(idxs)
            dev_comps.append(cid)
        else:
            hold_global.extend(idxs)
            hold_comps.append(cid)

    dev_global.sort()
    hold_global.sort()
    val_pos_map = {g_i: pos for pos, g_i in enumerate(val_global_idxs)}
    dev_local = [val_pos_map[i] for i in dev_global]
    hold_local = [val_pos_map[i] for i in hold_global]

    # Strict zero-overlap assertions
    def _sets(idxs):
        return (
            {windows[i]["md5"] for i in idxs},
            {windows[i].get("group_key_v2", "") for i in idxs} - {""},
            {windows[i].get("canonical_artist", "") for i in idxs} - {""},
            {windows[i].get("artist_group", "") for i in idxs} - {""},
        )

    d_md5, d_g2, d_ca, d_ag = _sets(dev_global)
    h_md5, h_g2, h_ca, h_ag = _sets(hold_global)
    assert len(d_md5 & h_md5) == 0
    assert len(d_g2 & h_g2) == 0
    assert len(d_ca & h_ca) == 0
    assert len(d_ag & h_ag) == 0
    assert len(dev_local) + len(hold_local) == len(val_global_idxs)

    return {
        "warning": "VAL_DEV and VAL_HOLD are group-disjoint subdivisions of the ALREADY-USED clean_band_v2 validation split (613 windows). VAL_HOLD is NOT a new independent held-out test set.",
        "total_val_windows": len(val_global_idxs),
        "val_dev_windows": len(dev_local),
        "val_hold_windows": len(hold_local),
        "val_dev_components": len(dev_comps),
        "val_hold_components": len(hold_comps),
        "val_dev_unique_groups": len(d_g2),
        "val_hold_unique_groups": len(h_g2),
        "val_dev_unique_songs_md5": len(d_md5),
        "val_hold_unique_songs_md5": len(h_md5),
        "zero_overlap_verified": {
            "md5": 0, "group_key_v2": 0, "canonical_artist": 0, "artist_group": 0,
        },
        "val_dev_local_indices": dev_local,
        "val_hold_local_indices": hold_local,
        "val_dev_global_indices": dev_global,
        "val_hold_global_indices": hold_global,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    windows = json.loads(WIN_PATH.read_text(encoding="utf-8"))
    with np.load(NPZ_PATH) as ds:
        x = ds["x"]
        chord = ds["chord"]
        groove = ds["groove"]
        split = ds["split"]
        style = ds["style"]

    assert len(windows) == len(split) == len(x) == len(groove) == len(style)
    assert groove.shape[1:] == (16, 5, 8), f"Unexpected groove shape: {groove.shape}"
    # Verify split & drums_observed alignment window-by-window!
    split_mismatches = sum(1 for i, w in enumerate(windows) if int(w["split"]) != int(split[i]))
    style_mismatches = sum(1 for i, w in enumerate(windows) if STYLES[w["style"]] != int(style[i]))
    drum_obs_mismatches = 0
    for i, w in enumerate(windows):
        has_kick = bool((groove[i, :, 2, :] >= 0).any())
        if bool(w["drums_observed"]) != has_kick:
            drum_obs_mismatches += 1
    assert split_mismatches == 0 and style_mismatches == 0 and drum_obs_mismatches == 0, (
        f"Alignment mismatch: split={split_mismatches}, style={style_mismatches}, drums_obs={drum_obs_mismatches}"
    )

    # Unique values in groove tensor (confirm strictly {-1.0, 0.0, 1.0}!)
    uniq_vals = sorted(float(v) for v in np.unique(groove))
    assert uniq_vals == [-1.0, 0.0, 1.0], f"Unexpected groove label values: {uniq_vals}"

    # Labeled train (same `--labeled-only` protocol as clean_band_v2 & V2b) + full val
    train_labeled_mask = (split == 0) & (style != STYLES["unknown"])
    train_all_mask = (split == 0)
    val_mask = (split == 1)

    train_labeled_stats = analyze_bgk_split(groove[train_labeled_mask], style[train_labeled_mask])
    train_all_stats = analyze_bgk_split(groove[train_all_mask], style[train_all_mask])
    val_stats = analyze_bgk_split(groove[val_mask], style[val_mask])

    # Build VAL_DEV / VAL_HOLD grouped split
    val_split_obj = build_val_dev_hold_split(windows, split)
    val_g = groove[val_mask]
    val_st = style[val_mask]
    val_dev_stats = analyze_bgk_split(val_g[val_split_obj["val_dev_local_indices"]], val_st[val_split_obj["val_dev_local_indices"]])
    val_hold_stats = analyze_bgk_split(val_g[val_split_obj["val_hold_local_indices"]], val_st[val_split_obj["val_hold_local_indices"]])

    # Compute train-only mild inverse-sqrt class weights for the 8 states (from train_labeled fully-observed steps ONLY!)
    cnts_tr = np.array([train_labeled_stats["state8_overall"]["counts"][s] for s in STATE_LABELS], dtype=np.float64)
    freq_tr = cnts_tr / cnts_tr.sum()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(freq_tr, 1e-6))
    inv_sqrt = inv_sqrt / inv_sqrt.mean()
    # Mildly clipped [0.5, 2.5] to prevent rare-class false-positive explosion (001/011/101)
    mild_weights = np.clip(inv_sqrt, 0.5, 2.5)
    mild_weights = mild_weights / mild_weights.mean()

    promotion_criteria = {
        "locked_before_training": True,
        "selection_split": "VAL_DEV (grouped subdivision of existing val; test_internal, 48 screened, POP909/RWC-Pop, team final CLOSED)",
        "verification_split": "VAL_HOLD (grouped subdivision of existing val; explicitly NOT reported as a new independent test set)",
        "criteria": [
            "1. Frozen harmony exactness: max_abs_diff(chord_logits_new, chord_logits_V2b) == 0.0 (and exact C12 groove invariance < 5e-4).",
            "2. Across >= 2 of 3 seeds (42, 101, 202) on VAL_HOLD: beats BOTH Frozen V2b AND matched-budget retrained Independent Head (B) on joint attack metrics (at least +0.005 on guitar_bass_F1 OR bass_kick_F1, with neither pair regressing > 0.002).",
            "3. No meaningful regression on overall 5-role individual attack F1 (delta >= -0.002) or any individual role F1 (delta >= -0.005).",
            "4. Gain must NOT come merely from inflating predicted attack counts (must improve precision or reduce false-positive simultaneous hits rather than blowing up predicted counts).",
            "5. Downstream cover.mid verification (Mode E on motif_dev + synthetic 40-bar): exact lead/tempo, 0 overlaps/dangling, and joint-attack gain must survive into cover.mid without being erased by arrangement rules (otherwise keep V2b as default).",
        ],
    }

    audit = {
        "dataset_paths": {
            "band_data_npz": str(NPZ_PATH),
            "band_data_sha256": sha256_file(NPZ_PATH),
            "windows_json": str(WIN_PATH),
            "windows_json_sha256": sha256_file(WIN_PATH),
            "base_v2b_checkpoint": str(V2B_CKPT),
            "base_v2b_sha256": sha256_file(V2B_CKPT),
        },
        "alignment_verified": {
            "n_total_windows": len(windows),
            "groove_shape": list(groove.shape),
            "unique_groove_values": uniq_vals,
            "role_indices": {str(i): nm for i, nm in enumerate(ROLE_NAMES)},
            "split_mismatches": split_mismatches,
            "style_mismatches": style_mismatches,
            "drums_observed_vs_kick_mismatches": drum_obs_mismatches,
            "test_internal_touched": False,
        },
        "bit_order_specification": {
            "formula": BIT_ORDER,
            "states": STATE_MEANINGS,
        },
        "train_labeled_6259": train_labeled_stats,
        "train_all_6481": train_all_stats,
        "val_all_613": val_stats,
        "val_dev": val_dev_stats,
        "val_hold": val_hold_stats,
        "train_only_class_weights_mild_inv_sqrt": {
            STATE_LABELS[i]: round(float(mild_weights[i]), 4) for i in range(8)
        },
        "promotion_criteria": promotion_criteria,
    }

    (OUT_DIR / "stage1_data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "val_dev_hold_split.json").write_text(json.dumps(val_split_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== STAGE 1 DATA AUDIT ===", flush=True)
    print(f"Alignment OK: {len(windows)} windows, groove={groove.shape}, unique={uniq_vals}, mismatches=0", flush=True)
    print(f"Train labeled ({train_labeled_stats['n_windows']} win): full_obs={train_labeled_stats['fully_observed_steps']}, partial={train_labeled_stats['partially_observed_steps']}, unobs0={train_labeled_stats['unobserved_all3_steps']}", flush=True)
    print(f"  Train obs patterns: {train_labeled_stats['bgk_observation_patterns']}", flush=True)
    print(f"  Train 8-state rates: {train_labeled_stats['state8_overall']['rates']}", flush=True)
    print(f"  Train indep gap: {train_labeled_stats['independence_gap_check']}", flush=True)
    print(f"  Train mild inv-sqrt weights: {audit['train_only_class_weights_mild_inv_sqrt']}", flush=True)
    print(f"VAL split: DEV={val_split_obj['val_dev_windows']} win ({val_split_obj['val_dev_components']} comps, {val_split_obj['val_dev_unique_songs_md5']} songs) | HOLD={val_split_obj['val_hold_windows']} win ({val_split_obj['val_hold_components']} comps, {val_split_obj['val_hold_unique_songs_md5']} songs)", flush=True)
    print(f"  VAL_DEV  8-state rates: {val_dev_stats['state8_overall']['rates']}", flush=True)
    print(f"  VAL_HOLD 8-state rates: {val_hold_stats['state8_overall']['rates']}", flush=True)


if __name__ == "__main__":
    main()
