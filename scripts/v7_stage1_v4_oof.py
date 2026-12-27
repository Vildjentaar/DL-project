"""Stage 1 (lead_harmony_v7): Build 100% leak-free PURE-V4 3-fold composition-group-disjoint OOF cache on POP909 train.

STRICT RULES:
- Uses ONLY POP909 train (698 songs, 687 unique composition groups) and val (86 songs: 43 VAL_DEV / 43 VAL_HOLD).
- 86 POP909 TEST songs are NEVER loaded or touched!
- Uses the EXACT locked V4 architecture & training recipe (`train_equiv_reg_ema`: EquivariantLeadHarmonyNet,
  wide_fine 156d, d_root=64, 2-BiGRU, 1-Attn, dropout=0.32, slot_mask_p=0.10, EMA 0.985, C12 aug ONLY on fold-train).
- Does NOT reuse V6's V4+V5B OOF cache!
- Saves:
    outputs/arrangement_lead_harmony_v7/v4_oof_3fold_train.pt
    outputs/arrangement_lead_harmony_v7/v4_oof_fold_manifest.csv
    outputs/arrangement_lead_harmony_v7/stage1_v4_oof_report.json
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from v4_stage2_experiments import eval_val_detailed
import v4_stage3_multiseed_and_slices as v4_s3
from v4_stage3_multiseed_and_slices import DIRB_CFG, train_equiv_reg_ema
from v5_stage1_protocol_and_calibration_audit import (
    EXPECTED_V4_SHA,
    OUT as V5_OUT,
    V4_CKPT,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import V5_CACHE_PT
from v5_stage3_solution_b_and_multiseed import make_train_group_folds, normalize_logp
from v6_stage1_top3_and_sparse_subtypes import compute_slot_activity_subtypes

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V7_OUT = H / "outputs/arrangement_lead_harmony_v7"
OOF_V4_PT = V7_OUT / "v4_oof_3fold_train.pt"
FOLD_MANIFEST_CSV = V7_OUT / "v4_oof_fold_manifest.csv"


def main() -> int:
    t0 = time.perf_counter()
    V7_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7 Stage 1] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    v4_sha = sha256_file(V4_CKPT)
    assert v4_sha == EXPECTED_V4_SHA, f"V4 SHA mismatch: {v4_sha}"

    # Load ONLY train and val; NEVER touch test!
    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs = cache["train"]
    val_songs = cache["val"]
    del cache

    assert len(train_songs) == 698 and len(val_songs) == 86
    tr_grps = {s["group_id"] for s in train_songs}
    va_grps = {s["group_id"] for s in val_songs}
    assert len(tr_grps & va_grps) == 0, "Train/val group overlap!"

    inner = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    assert len(inner["val_dev_piece_ids"]) == 43 and len(inner["val_hold_piece_ids"]) == 43
    assert len(set(inner["val_dev_piece_ids"]) & set(inner["val_hold_piece_ids"])) == 0

    # Redirect fold checkpoint dir strictly under V7 so V4 outputs remain 100% untouched!
    v4_s3.CKPT_DIR = V7_OUT / "oof_fold_ckpts"
    v4_s3.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    folds = make_train_group_folds(train_songs, n_folds=3, seed=42)
    oof_logp: list[np.ndarray | None] = [None] * len(train_songs)
    oof_pchg: list[np.ndarray | None] = [None] * len(train_songs)
    oof_locked: list[np.ndarray | None] = [None] * len(train_songs)
    fold_of_song = [-1] * len(train_songs)
    fold_reports = []

    for fi, val_idx in enumerate(folds):
        vs = set(val_idx)
        f_tr = [train_songs[i] for i in range(len(train_songs)) if i not in vs]
        f_va = [train_songs[i] for i in val_idx]
        g_tr = {s["group_id"] for s in f_tr}
        g_va = {s["group_id"] for s in f_va}
        assert len(g_tr & g_va) == 0, f"Fold {fi} group leakage!"

        fm, frec = train_equiv_reg_ema(
            f"V7_V4_OOF_fold{fi}",
            f_tr,
            f_va,
            device,
            seed=42 + fi,
            d_root=64,
            num_attn_layers=1,
            dropout=0.32,
            weight_decay=3e-2,
            slot_mask_p=0.10,
            ema_decay=0.985,
            epochs=40,
            batch_size=16,
            lr=1.2e-3,
            change_loss_w=0.30,
            patience=10,
        )
        lgs, pcs = raw_logits_and_pchg(fm, f_va, "wide_fine", device)
        lps = normalize_logp(lgs)
        lcks = [boundary_guided_rerank(lp, pc, **DIRB_CFG) for lp, pc in zip(lps, pcs)]
        ev_dirb = eval_val_detailed(f_va, [chord24_to_36(x) for x in lcks], pcs)

        # Silent-bar accuracy on this OOF fold
        sil_corr = sil_tot = 0
        for s, lk in zip(f_va, lcks):
            st = compute_slot_activity_subtypes(s)
            m = st["sparse_empty_full_bar"] & (s["majmin"] >= 0)
            p36 = chord24_to_36(lk)
            sil_corr += int(((p36 == s["majmin"]) & m).sum())
            sil_tot += int(m.sum())

        for idx_s, lp, pc, lk in zip(val_idx, lps, pcs, lcks):
            oof_logp[idx_s] = lp.astype(np.float32)
            oof_pchg[idx_s] = pc.astype(np.float32)
            oof_locked[idx_s] = lk.astype(np.int64)
            fold_of_song[idx_s] = fi

        finfo = {
            "fold": fi,
            "seed": 42 + fi,
            "n_train_songs": len(f_tr),
            "n_train_groups": len(g_tr),
            "n_oof_songs": len(f_va),
            "n_oof_groups": len(g_va),
            "best_epoch": frec["best_epoch"],
            "used_ema": frec["used_ema"],
            "ckpt_path": frec["checkpoint"],
            "ckpt_sha256": frec["checkpoint_sha256"],
            "elapsed_s": frec["elapsed_s"],
            "peak_vram_mb": frec["peak_vram_mb"],
            "oof_mm_macro_dirb": ev_dirb["mm_macro"],
            "oof_exact_chg_f1": ev_dirb["exact_chg_f1"],
            "oof_silent_correct": sil_corr,
            "oof_silent_slots": sil_tot,
            "oof_silent_acc": round(sil_corr / max(1, sil_tot), 4),
        }
        fold_reports.append(finfo)
        print(
            f"[V7 V4-OOF Fold {fi}] ep={finfo['best_epoch']:2d} | mm(+B)={finfo['oof_mm_macro_dirb']:.4f} "
            f"chgF1={finfo['oof_exact_chg_f1']:.4f} | silent={sil_corr}/{sil_tot} ({finfo['oof_silent_acc']:.4f}) | "
            f"{finfo['elapsed_s']}s {finfo['peak_vram_mb']}MB",
            flush=True,
        )

    assert all(x is not None for x in oof_logp)
    oof_logp_f = [x for x in oof_logp if x is not None]
    oof_pchg_f = [x for x in oof_pchg if x is not None]
    oof_locked_f = [x for x in oof_locked if x is not None]

    # Full 698-song OOF summary + manifest CSV
    ev_all = eval_val_detailed(train_songs, [chord24_to_36(x) for x in oof_locked_f], oof_pchg_f)
    sil_corr_all = sil_tot_all = sil_in_top3_all = 0
    sil_chg_tot = sil_hold_tot = 0

    with FOLD_MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "train_idx", "piece_id", "group_id", "fold", "n_slots", "n_valid_mm",
            "n_silent_full_bar_valid", "n_silent_gold_in_top3", "oof_mm_acc", "oof_silent_acc",
        ])
        for i, (s, lp, lk) in enumerate(zip(train_songs, oof_logp_f, oof_locked_f)):
            st = compute_slot_activity_subtypes(s)
            mm = s["majmin"]
            mmm = mm >= 0
            sm = st["sparse_empty_full_bar"] & mmm
            p36 = chord24_to_36(lk)
            t24 = np.where(mmm, (mm // 3) * 2 + (mm % 3), -1)
            top3 = np.argsort(-lp, axis=-1, kind="stable")[:, :3]
            in_t3 = np.any(top3 == t24[:, None], axis=-1) & sm

            sc = int(((p36 == mm) & sm).sum())
            st_n = int(sm.sum())
            t3_n = int(in_t3.sum())
            sil_corr_all += sc
            sil_tot_all += st_n
            sil_in_top3_all += t3_n

            # Count gold silent_change vs silent_hold
            for sl in np.flatnonzero(sm):
                if sl > 0 and mm[sl - 1] >= 0:
                    if mm[sl] != mm[sl - 1]:
                        sil_chg_tot += 1
                    else:
                        sil_hold_tot += 1

            mm_acc = float((p36[mmm] == mm[mmm]).mean()) if mmm.any() else 0.0
            sil_acc = float(sc / st_n) if st_n > 0 else float("nan")
            w.writerow([
                i, s["piece_id"], s["group_id"], fold_of_song[i], s["n_slots"], int(mmm.sum()),
                st_n, t3_n, round(mm_acc, 4), "" if st_n == 0 else round(sil_acc, 4),
            ])

    # Also cache locked V4 inference on VAL (86 songs) for exact reuse in Stage 2
    m_v4, b_v4 = load_v4_checkpoint(V4_CKPT)
    m_v4 = m_v4.to(device)
    val_lgs, val_pcs = raw_logits_and_pchg(m_v4, val_songs, b_v4["feature_mode"], device)
    val_lps = [x.astype(np.float32) for x in normalize_logp(val_lgs)]
    val_pcs_f = [x.astype(np.float32) for x in val_pcs]
    val_lcks = [boundary_guided_rerank(lp, pc, **DIRB_CFG).astype(np.int64) for lp, pc in zip(val_lps, val_pcs_f)]

    meta = {
        "stage": "V7_stage1_pure_v4_3fold_oof",
        "v4_ckpt_sha256": v4_sha,
        "test_untouched": True,
        "provenance": "Pure V4 EquivariantLeadHarmonyNet (wide_fine 156d, d_root=64, 2-BiGRU, 1-Attn, slot_mask_p=0.10, EMA 0.985) trained strictly 3-fold group-disjoint on POP909 train (698 songs). V6 V4+V5B OOF cache was NOT used.",
        "n_folds": 3,
        "fold_seed": 42,
        "group_disjoint_verified": True,
        "folds": fold_reports,
        "train_oof_summary": {
            "n_songs": len(train_songs),
            "mm_macro_dirb": ev_all["mm_macro"],
            "mm_micro_dirb": ev_all["mm_micro"],
            "exact_chg_f1": ev_all["exact_chg_f1"],
            "false_alarms": ev_all["false_alarms"],
            "missed_changes": ev_all["missed_changes"],
            "silent_full_bar_valid_slots": sil_tot_all,
            "silent_full_bar_v4_oof_correct": sil_corr_all,
            "silent_full_bar_v4_oof_acc": round(sil_corr_all / max(1, sil_tot_all), 4),
            "silent_full_bar_gold_in_top3": sil_in_top3_all,
            "silent_full_bar_top3_rate": round(sil_in_top3_all / max(1, sil_tot_all), 4),
            "silent_change_slots": sil_chg_tot,
            "silent_hold_slots": sil_hold_tot,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    torch.save(
        {
            "meta": meta,
            "fold_of_song": fold_of_song,
            "train_piece_ids": [s["piece_id"] for s in train_songs],
            "train_oof_logp": oof_logp_f,
            "train_oof_pchg": oof_pchg_f,
            "train_oof_locked": oof_locked_f,
            "val_piece_ids": [s["piece_id"] for s in val_songs],
            "val_v4_logp": val_lps,
            "val_v4_pchg": val_pcs_f,
            "val_v4_locked": val_lcks,
        },
        OOF_V4_PT,
    )
    (V7_OUT / "stage1_v4_oof_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    status_md = f"""# Arrangement Lead-Only Harmony V7 — STATUS

- **Durum:** Aşama 1 tamamlandı (saf V4 3-fold beste-grubu-ayrık OOF önbelleği üretildi, `TEST` kapalı).
- **Kilit kontroller:** `lead_harmony_v4.pt` (`{v4_sha[:16]}...`) değişmedi; V6 `V4+V5B` önbelleği KULLANILMADI.
- **Saf V4 3-Fold OOF (`698` train, `{sil_tot_all}` tam sessiz geçerli slot):**
  - Genel `mm_macro (+B) = {ev_all['mm_macro']:.4f}`, `exact_chgF1 = {ev_all['exact_chg_f1']:.4f}`
  - Tam sessiz slot `top-1 = {sil_corr_all}/{sil_tot_all} ({sil_corr_all / max(1, sil_tot_all):.4f})`, `gold in top-3 = {sil_in_top3_all}/{sil_tot_all} ({sil_in_top3_all / max(1, sil_tot_all):.4f})`
  - Sessiz slot dağılımı: `silent_change = {sil_chg_tot}`, `silent_hold = {sil_hold_tot}`
  - Süre: `{meta['total_elapsed_s']}s`.
- **Sonraki adım:** Aşama 2 — Tam sessiz ölçü top-3 sıralayıcı eğitimi (`rank_only` vs `rank_plus_change_aux`, `VAL_DEV` seçimi, çoklu seed, `VAL_HOLD` kıyası).
"""
    (V7_OUT / "STATUS.md").write_text(status_md, encoding="utf-8")
    print(f"[V7 Stage 1] Saved {OOF_V4_PT} ({meta['total_elapsed_s']}s) | silent top1={sil_corr_all}/{sil_tot_all}, top3={sil_in_top3_all}/{sil_tot_all}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
