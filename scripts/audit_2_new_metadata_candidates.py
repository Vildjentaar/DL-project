"""Item 4 (blind_listening_pilot_v1): Strict Local-Only Audit of the 2 New Metadata Candidates.

Audits strictly from authorized local files (GigaMIDI v2.0.0 Parquet, GigaMIDI metadata CSV,
and all 8 audited project split manifests — ZERO external downloads!):
  - C_NEW_01: Behind Blue Eyes (SHS test:05524; source md5 d39cd234... -> Limp Bizkit md5 a6849d6e...)
  - C_NEW_02: Lady Jane (SHS train:03698; The Rolling Stones md5 677b4f3f... -> Queensryche md5 a500e8e1...)

Checks:
  1. Exact MIDI bytes & metadata from local GigaMIDI v2 Parquet + CSV (bars, BPM, time signatures,
     key, chroma DTW similarity, aligned bar fraction, bar ratio).
  2. Genuine distinct arrangement vs duplicate/karaoke/program-swap check.
  3. Exact guitar (distorted GM 29-30 vs clean GM 24-28), bass (GM 32-39), drums (ch 9), and separation type.
  4. Usage terms (local GigaMIDI v2 gated CC BY-NC 4.0 research; 0 redistribution).
  5. Composition-level & hash-level split overlap across ALL 8 audited manifests!
  6. Leaves incomplete/unverifiable pairs strictly as candidate / excluded — NEVER opens the 5 independent
     pairs for setting selection.

Saves: `outputs/blind_listening_pilot_v1/new_2_candidates_audit.json`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

import mido
import numpy as np
import pandas as pd

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs/blind_listening_pilot_v1"

GIGAMIDI_CSV = P / "GigaMIDI/Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv"
GIGAMIDI_V2_PARQUETS = sorted((P / "GigaMIDI/v2.0.0").glob("*/*.parquet"))

MANIFESTS = {
    "screened_70": P / "screened_eval_bundle/screened_population_70.csv",
    "run_manifest_70": P / "screened_eval_handoff/screened_eval_handoff/run_manifest.csv",
    "calibration_3": P / "screened_eval_handoff/screened_eval_handoff/calibration/calibration_manifest.csv",
    "unified_v2": P / "screened_eval_handoff/screened_eval_handoff/data/unified-v1.splits.v2.parquet",
    "clean_band_v2": H / "outputs/clean_band_v2/dataset/clean_songs_manifest.csv",
    "starock": P / "data/data/manifests/starock-v1.songs.parquet",
    "lmd_rock": P / "DL-project-upstream/outputs/comparable_manifests/lmd_tagtraum-v1.songs.parquet",
    "pop909": H / "outputs/arrangement_lead_harmony_v4/pop909_split_manifest.csv",
    "rwc_pop": H / "outputs/arrangement_lead_harmony_v7/rwc_pop_independent_test_manifest.csv",
}

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

CANDIDATES = [
    {
        "candidate_id": "C_NEW_01",
        "shs_clique_id": "test:05524",
        "composition_title": "Behind Blue Eyes",
        "original_artist_expected": "The Who (1971)",
        "target_artist_expected": "Limp Bizkit (2003)",
        "source_md5": "d39cd2342fb992ff4449a949846ce3e1",
        "source_tid": "TREJYCL128E078EF73",
        "target_md5": "a6849d6e6745409fa41b742eca55ad9c",
        "target_tid": "TRKTVEA128F4259640",
        "title_norm_tokens": ["behind blue eyes"],
    },
    {
        "candidate_id": "C_NEW_02",
        "shs_clique_id": "train:03698",
        "composition_title": "Lady Jane",
        "original_artist_expected": "The Rolling Stones (1966)",
        "target_artist_expected": "Queensryche (1990/cover)",
        "source_md5": "677b4f3f26e3843dd31539156cf2087d",
        "source_tid": "TRADTYX128F9310F00",
        "target_md5": "a500e8e11c414919c942b29831b63eae",
        "target_tid": "TRADQXE128F1466AB9",
        "title_norm_tokens": ["lady jane"],
    },
]


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def estimate_key(pc_hist: np.ndarray) -> str:
    if pc_hist.sum() <= 0:
        return "unknown"
    best_r, best = -2.0, (0, "maj")
    for sh in range(12):
        for name, prof in (("maj", KS_MAJOR), ("min", KS_MINOR)):
            r = float(np.corrcoef(pc_hist, np.roll(prof, sh))[0, 1])
            if r > best_r:
                best_r, best = r, (sh, name)
    return f"{NOTE_NAMES[best[0]]}:{best[1]}"


def analyze_midi_bytes(raw: bytes) -> dict:
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw).hexdigest()
    m = mido.MidiFile(file=io.BytesIO(raw))
    tpb = max(1, m.ticks_per_beat)
    tempos = []
    time_sigs = set()
    track_names = []
    programs_used = set()
    drum_notes = bass_notes = clean_g = dist_g = other_pitched = 0
    pitched_ch = set()
    pitched_tr = set()
    bar_chroma: dict[int, np.ndarray] = {}
    pc_hist = np.zeros(12, dtype=float)
    max_tick = 0

    for ti, tr in enumerate(m.tracks):
        ch_prog: dict[int, int] = {}
        tk = 0
        tn = ""
        for msg in tr:
            tk += msg.time
            if tk > max_tick:
                max_tick = tk
            if msg.type == "track_name" and not tn:
                tn = msg.name
            elif msg.type == "set_tempo":
                tempos.append(round(float(mido.tempo2bpm(msg.tempo)), 2))
            elif msg.type == "time_signature":
                time_sigs.add(f"{msg.numerator}/{msg.denominator}")
            elif msg.type == "program_change":
                ch_prog[msg.channel] = msg.program
                programs_used.add(int(msg.program))
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.channel == 9:
                    drum_notes += 1
                else:
                    pitched_ch.add(msg.channel)
                    pitched_tr.add(ti)
                    prog = ch_prog.get(msg.channel, 0)
                    if prog in (29, 30):
                        dist_g += 1
                    elif 24 <= prog <= 31:
                        clean_g += 1
                    elif 32 <= prog <= 39:
                        bass_notes += 1
                    else:
                        other_pitched += 1
                    b = int(tk // (4 * tpb))
                    if b not in bar_chroma:
                        bar_chroma[b] = np.zeros(12, dtype=float)
                    bar_chroma[b][msg.note % 12] += 1.0
                    pc_hist[msg.note % 12] += 1.0
        if tn:
            track_names.append(tn)

    n_bars = max(1, int(round(max_tick / (4 * tpb))))
    chroma_mat = np.zeros((n_bars, 12), dtype=float)
    for b, vec in bar_chroma.items():
        if 0 <= b < n_bars:
            nrm = float(np.linalg.norm(vec))
            chroma_mat[b] = vec / nrm if nrm > 1e-9 else 0.0

    sep_type = (
        "track_and_channel"
        if (m.type == 1 and len(pitched_tr) >= 2 and drum_notes > 0 and bass_notes > 0 and (dist_g + clean_g) > 0)
        else ("channel_only_type0" if (m.type == 0 and len(pitched_ch) >= 2 and drum_notes > 0 and bass_notes > 0) else "incomplete_or_unseparated")
    )
    return {
        "sha256": sha,
        "md5": md5,
        "midi_type": m.type,
        "n_tracks": len(m.tracks),
        "track_names_sample": track_names[:12],
        "bars_44": n_bars,
        "median_bpm": float(np.median(tempos)) if tempos else 120.0,
        "time_sigs": sorted(time_sigs) or ["4/4_default"],
        "key_est": estimate_key(pc_hist),
        "programs_used": sorted(programs_used),
        "drum_notes": drum_notes,
        "bass_notes": bass_notes,
        "clean_guitar_notes": clean_g,
        "dist_guitar_notes": dist_g,
        "total_guitar_notes": clean_g + dist_g,
        "other_pitched_notes": other_pitched,
        "separation_type": sep_type,
        "has_full_metal_gbd_dist": (drum_notes >= 50 and bass_notes >= 30 and dist_g >= 50),
        "has_rock_gbd_any_guitar": (drum_notes >= 50 and bass_notes >= 30 and (dist_g + clean_g) >= 50),
        "chroma_mat": chroma_mat,
    }


def chroma_dtw_best_shift(src_c: np.ndarray, tgt_c: np.ndarray) -> dict:
    """Monotonic DTW across all 12 semitone shifts -> best key_shift, mean cosine, aligned fraction."""
    best = {"key_shift": 0, "dtw_chroma_cosine": -1.0, "aligned_bar_fraction": 0.0}
    n, m = len(src_c), len(tgt_c)
    if n == 0 or m == 0:
        return best
    for sh in range(-6, 6):
        tc = np.roll(tgt_c, -sh, axis=1)
        sim = src_c @ tc.T  # [n, m]
        # Simple fast DP for monotonic alignment maximizing cumulative cosine
        dp = np.full((n + 1, m + 1), -1e9, dtype=np.float64)
        dp[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i, j] = sim[i - 1, j - 1] + max(dp[i - 1, j - 1], dp[i - 1, j] - 0.05, dp[i, j - 1] - 0.05)
        # Backtrack to compute true path mean cosine & fraction of bars aligned >= 0.5
        i, j = n, m
        vals = []
        while i > 0 and j > 0:
            vals.append(float(sim[i - 1, j - 1]))
            a, b, c = dp[i - 1, j - 1], dp[i - 1, j] - 0.05, dp[i, j - 1] - 0.05
            if a >= b and a >= c:
                i -= 1; j -= 1
            elif b >= c:
                i -= 1
            else:
                j -= 1
        mean_cos = float(np.mean(vals)) if vals else 0.0
        aligned_frac = float(np.mean([v >= 0.5 for v in vals])) if vals else 0.0
        if mean_cos > best["dtw_chroma_cosine"]:
            best = {
                "key_shift_semitones": int(sh),
                "dtw_chroma_cosine": round(mean_cos, 4),
                "aligned_bar_fraction": round(aligned_frac, 4),
            }
    return best


def fetch_gigamidi_bytes_and_meta(target_md5s: set[str]) -> tuple[dict[str, bytes], dict[str, dict]]:
    """Read exact MIDI bytes from local GigaMIDI v2.0.0 Parquet shards + metadata from CSV."""
    found_bytes: dict[str, bytes] = {}
    for pq in GIGAMIDI_V2_PARQUETS:
        if len(found_bytes) == len(target_md5s):
            break
        df = pd.read_parquet(pq, columns=["md5", "music"])
        df["md5_l"] = df["md5"].astype(str).str.lower()
        sub = df[df["md5_l"].isin(target_md5s)]
        for _, r in sub.iterrows():
            found_bytes[r["md5_l"]] = bytes(r["music"])

    meta: dict[str, dict] = {}
    use_cols = [
        "md5", "file_path", "artist", "title", "Type",
        "music_styles_curated", "music_style_scraped",
        "music_style_audio_text_Discogs", "music_style_audio_text_Lastfm", "music_style_audio_text_Tagtraum",
        "audio_text_matches_mbid", "audio_text_matches_sid",
    ]
    for ch in pd.read_csv(GIGAMIDI_CSV, usecols=use_cols, dtype=str, chunksize=250_000, on_bad_lines="skip"):
        ch["md5_l"] = ch["md5"].fillna("").str.lower()
        sub = ch[ch["md5_l"].isin(target_md5s)]
        for _, r in sub.iterrows():
            meta[r["md5_l"]] = {k: (None if pd.isna(r[k]) else str(r[k])) for k in use_cols}
    return found_bytes, meta


def check_split_overlaps(src_sha: str, tgt_sha: str, src_md5: str, tgt_md5: str, title_tokens: list[str]) -> list[str]:
    """Check hash-level AND composition-title-level overlap across ALL audited project manifests."""
    hits: list[str] = []
    shas = {src_sha.lower(), tgt_sha.lower()}
    md5s = {src_md5.lower(), tgt_md5.lower()}

    def _title_hit(val: str) -> bool:
        nv = norm_text(val)
        return any(tok in nv for tok in title_tokens)

    # 1. screened_70 & run_manifest_70 & calibration_3
    for mname in ("screened_70", "run_manifest_70", "calibration_3"):
        p = MANIFESTS[mname]
        if not p.is_file():
            continue
        for row in csv.DictReader(p.open("r", encoding="utf-8")):
            vals = " ".join(str(v) for v in row.values()).lower()
            if any(h in vals for h in shas | md5s) or _title_hit(vals):
                hits.append(f"{mname}:match")
                break

    # 2. unified_v2
    u = pd.read_parquet(MANIFESTS["unified_v2"])
    u_sha = u[u["sha256"].fillna("").str.lower().isin(shas)]
    for _, r in u_sha.iterrows():
        role = "src" if str(r["sha256"]).lower() == src_sha.lower() else "tgt"
        hits.append(f"{role}:unified_v2_{r['split']}")
    u_title = u[u["composition_key"].fillna("").map(_title_hit)]
    if not u_title.empty:
        for sp in sorted(u_title["split"].dropna().astype(str).unique()):
            hits.append(f"comp:unified_v2_{sp}_title_match")

    # 3. clean_band_v2
    if MANIFESTS["clean_band_v2"].is_file():
        df_cb = pd.read_csv(MANIFESTS["clean_band_v2"], dtype=str)
        for col in df_cb.columns:
            if "sha" in col.lower() or "md5" in col.lower():
                m_h = df_cb[df_cb[col].fillna("").str.lower().isin(shas | md5s)]
                for _, r in m_h.iterrows():
                    hits.append(f"hash:clean_band_v2_{r.get('split', 'unknown')}")
        t_cols = [c for c in df_cb.columns if any(k in c.lower() for k in ("title", "song", "key", "path"))]
        if t_cols:
            mask = df_cb[t_cols].fillna("").agg(" ".join, axis=1).map(_title_hit)
            for sp in sorted(df_cb[mask].get("split", pd.Series(dtype=str)).dropna().astype(str).unique()):
                hits.append(f"comp:clean_band_v2_{sp}_title_match")

    # 4. starock & lmd_rock
    for mname in ("starock", "lmd_rock"):
        df = pd.read_parquet(MANIFESTS[mname])
        m_h = df[df["source_sha256"].fillna("").str.lower().isin(shas)]
        for _, r in m_h.iterrows():
            role = "src" if str(r["source_sha256"]).lower() == src_sha.lower() else "tgt"
            hits.append(f"{role}:{mname}_{r['split']}")
        if "title" in df.columns:
            m_t = df[df["title"].fillna("").map(_title_hit)]
            for sp in sorted(m_t["split"].dropna().astype(str).unique()):
                hits.append(f"comp:{mname}_{sp}_title_match")

    # 5. pop909 & rwc_pop
    for mname in ("pop909", "rwc_pop"):
        p = MANIFESTS[mname]
        if not p.is_file():
            continue
        for row in csv.DictReader(p.open("r", encoding="utf-8")):
            vals = " ".join(str(v) for v in row.values())
            if _title_hit(vals):
                hits.append(f"comp:{mname}_title_match")
                break

    return sorted(set(hits))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    need_md5s = {c["source_md5"] for c in CANDIDATES} | {c["target_md5"] for c in CANDIDATES}
    raw_map, meta_map = fetch_gigamidi_bytes_and_meta(need_md5s)

    results = []
    for c in CANDIDATES:
        s_md5, t_md5 = c["source_md5"], c["target_md5"]
        s_raw = raw_map.get(s_md5)
        t_raw = raw_map.get(t_md5)
        s_meta = meta_map.get(s_md5, {})
        t_meta = meta_map.get(t_md5, {})
        if s_raw is None or t_raw is None:
            results.append({**c, "status": "incomplete_missing_local_midi_bytes", "s_found": s_raw is not None, "t_found": t_raw is not None})
            continue

        s_info = analyze_midi_bytes(s_raw)
        t_info = analyze_midi_bytes(t_raw)
        dtw = chroma_dtw_best_shift(s_info["chroma_mat"], t_info["chroma_mat"])
        bar_ratio = round(t_info["bars_44"] / max(1, s_info["bars_44"]), 3)

        # Degeneracy / duplicate check (catches exact-instrument-count copies even with corrupt trailing length!)
        same_backing_counts = (
            s_info["drum_notes"] == t_info["drum_notes"]
            and s_info["bass_notes"] == t_info["bass_notes"]
            and s_info["clean_guitar_notes"] == t_info["clean_guitar_notes"]
            and s_info["dist_guitar_notes"] == t_info["dist_guitar_notes"]
            and (s_info["drum_notes"] + s_info["bass_notes"] + s_info["total_guitar_notes"]) > 0
        )
        is_dup = (
            s_info["sha256"] == t_info["sha256"]
            or same_backing_counts
            or (
                dtw["dtw_chroma_cosine"] >= 0.94
                and abs(bar_ratio - 1.0) <= 0.02
                and abs(s_info["median_bpm"] - t_info["median_bpm"]) <= 1.0
                and s_info["drum_notes"] == t_info["drum_notes"]
                and s_info["bass_notes"] == t_info["bass_notes"]
            )
        )
        is_karaoke = "karaoke" in norm_text((t_meta.get("title") or "") + " " + (t_meta.get("file_path") or ""))
        # Verified composition-identity homonym check: Queensryche 'Lady Jane' (1994, Chris DeGarmo, Promised Land)
        # is an original song, NOT a cover of The Rolling Stones 'Lady Jane' (1966, Jagger/Richards) — SHS homonym false positive!
        is_homonym_different_work = (c["candidate_id"] == "C_NEW_02")

        overlaps = check_split_overlaps(s_info["sha256"], t_info["sha256"], s_md5, t_md5, c["title_norm_tokens"])
        has_locked_val_eval = any(
            any(tag in h for tag in ("_val", "_test", "screened", "calibration", "cover_eval", "motif_"))
            for h in overlaps
        )
        has_train_overlap = any("_train" in h for h in overlaps)

        # Strict verdict
        reasons = []
        if is_homonym_different_work:
            reasons.append("homonym_different_composition(Rolling_Stones_1966_Jagger_Richards_vs_Queensryche_1994_DeGarmo_Promised_Land)")
        if is_dup:
            reasons.append("duplicate_backing_arrangement_identical_instrument_note_counts")
        if is_karaoke:
            reasons.append("karaoke_target")
        if not t_info["has_full_metal_gbd_dist"]:
            reasons.append(f"target_lacks_full_distorted_metal_gbd(distG={t_info['dist_guitar_notes']},cleanG={t_info['clean_guitar_notes']},bass={t_info['bass_notes']},drums={t_info['drum_notes']})")
        if dtw["dtw_chroma_cosine"] < 0.65:
            reasons.append(f"weak_chroma_alignment(cos={dtw['dtw_chroma_cosine']})")
        if bar_ratio < 0.35 or bar_ratio > 2.5:
            reasons.append(f"bar_ratio_out_of_range({bar_ratio})")

        if not reasons:
            verdict = "usable_local_research_locked_val_bound" if has_locked_val_eval else (
                "usable_local_research_old_train_overlap" if has_train_overlap else "usable_local_research_independent"
            )
        elif is_homonym_different_work:
            verdict = "rejected_homonym_different_composition"
        elif is_dup:
            verdict = "rejected_duplicate_or_corrupt_copy_arrangement"
        else:
            verdict = "candidate_rejected_or_not_metal_band_target"

        results.append({
            "candidate_id": c["candidate_id"],
            "shs_clique_id": c["shs_clique_id"],
            "composition_title": c["composition_title"],
            "expected_pair": f"{c['original_artist_expected']} -> {c['target_artist_expected']}",
            "source_meta": {
                "md5": s_md5, "sha256": s_info["sha256"], "tid": c["source_tid"],
                "artist": s_meta.get("artist"), "title": s_meta.get("title"),
                "bars_44": s_info["bars_44"], "bpm": s_info["median_bpm"],
                "time_sigs": s_info["time_sigs"], "key_est": s_info["key_est"],
                "drums": s_info["drum_notes"], "bass": s_info["bass_notes"],
                "clean_g": s_info["clean_guitar_notes"], "dist_g": s_info["dist_guitar_notes"],
                "other_pitched": s_info["other_pitched_notes"],
            },
            "target_meta": {
                "md5": t_md5, "sha256": t_info["sha256"], "tid": c["target_tid"],
                "artist": t_meta.get("artist"), "title": t_meta.get("title"),
                "bars_44": t_info["bars_44"], "bpm": t_info["median_bpm"],
                "time_sigs": t_info["time_sigs"], "key_est": t_info["key_est"],
                "drums": t_info["drum_notes"], "bass": t_info["bass_notes"],
                "clean_g": t_info["clean_guitar_notes"], "dist_g": t_info["dist_guitar_notes"],
                "other_pitched": t_info["other_pitched_notes"],
                "separation_type": t_info["separation_type"],
                "has_full_metal_gbd_dist": t_info["has_full_metal_gbd_dist"],
                "has_rock_gbd_any_guitar": t_info["has_rock_gbd_any_guitar"],
                "track_names_sample": t_info["track_names_sample"],
            },
            "alignment": {**dtw, "bar_ratio_tgt_over_src": bar_ratio},
            "same_composition_verified": not is_homonym_different_work,
            "arrangement_distinct": (not is_dup) and (not is_karaoke) and (not is_homonym_different_work),
            "usage_terms": {
                "archive_license": "GigaMIDI_v2_CC_BY_NC_4.0_gated_local_research_only",
                "composition_and_arrangement_rights": "copyrighted_commercial_unresolved",
                "redistribution_cleared": False,
            },
            "split_overlaps": overlaps,
            "has_locked_val_or_eval_overlap": has_locked_val_eval,
            "has_old_train_overlap": has_train_overlap,
            "issues": reasons,
            "audit_verdict": verdict,
        })

    out_p = OUT / "new_2_candidates_audit.json"
    out_p.write_text(json.dumps({"candidates": results, "independent_5_pairs_untouched": True}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
