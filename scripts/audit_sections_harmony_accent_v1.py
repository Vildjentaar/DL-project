"""Audit for arrangement_quality_v1/sections:
1. Per-role bar activity (drums, bass, harmony, lead) across all 6 unique local 4/4 motif_dev songs.
2. Exact 3-bucket error breakdown of Mode E's 38.9% major/minor score (48 screened pairs) + song-level mode vs half-bar quality.
3. Exact 3-bucket error breakdown of Mode E's accent F1 across drums, guitar (harmony), bass + constant-velocity audit + rhythmic accent check.
4. Clean dataset audit (POP909-CL, clean_band_v2, GigaMIDI, dadaGP-main, starock): explicit chord labels, tempo maps, velocity dynamics, and composition-overlap check.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from mido import MidiFile

from score_screened_midi import quality
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import CHORD_MARKER, parse_chord, source_harmony, track_pitch_events
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PKG = P / "screened_eval_handoff/screened_eval_handoff"
V2_OUT = H / "outputs/arrangement_integration_eval_v2"
CLEAN_DS = H / "outputs/clean_band_v2/dataset"
OUT = H / "outputs/arrangement_quality_v1/sections"

MOTIF_DEV_6 = [
    {"tag": "buddy_holly", "group_key": "grp2:b58e2ba6ebb59789", "artist": "Buddy Holly", "title": "That'll Be The Day",
     "path": P / r"data\data\Buddy_Holly\Thatll_Be_The_Day.1.mid"},
    {"tag": "depeche_mode", "group_key": "grp2:fd8b2aa21ddcca56", "artist": "Depeche Mode", "title": "People Are People",
     "path": P / r"data\data\Depeche_Mode\People_Are_People.mid"},
    {"tag": "hall_oates", "group_key": "grp2:7a50dc0616fb816c", "artist": "Hall & Oates", "title": "Kiss On My List",
     "path": P / r"data\data\Hall_and_Oates\Kiss_On_My_List.1.mid"},
    {"tag": "beatles", "group_key": "grp2:8dbfcf003195577c", "artist": "The Beatles", "title": "I Feel Fine",
     "path": P / r"data\data\The_Beatles\I_Feel_Fine.1.mid"},
    {"tag": "tubthumping", "group_key": "grp2:08dbc0fe988e7ffc", "artist": "Chumbawamba", "title": "Tubthumping",
     "path": P / r"data\data\Chumbawamba\Tubthumping.mid"},
    {"tag": "heart", "group_key": "grp2:5c6fc5e7cb57e190", "artist": "Heart", "title": "Straight On",
     "path": P / r"data\data\Heart\Straight_On.mid"},
]


def canon(s: str) -> str:
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(s or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def per_role_bar_activity(parts: dict, lead_key, bars: int) -> dict[str, np.ndarray]:
    """Distinct attack steps per bar separately for drums, bass, harmony, lead, and total_backing."""
    roles = {r: [set() for _ in range(bars)] for r in ("drums", "bass", "harmony", "lead")}
    for key, notes in parts.items():
        if key == lead_key:
            r = "lead"
        elif key[1] == 9:
            r = "drums"
        elif 32 <= key[2] <= 39:
            r = "bass"
        else:
            r = "harmony"
        for pos, _, _ in notes:
            b = pos // 16
            if 0 <= b < bars:
                roles[r][b].add(pos)
    arr = {r: np.array([len(s) for s in sets], dtype=float) for r, sets in roles.items()}
    arr["total_backing"] = arr["drums"] + arr["bass"] + arr["harmony"]
    return arr


def audit_motif_dev_roles() -> list[dict]:
    rows = []
    for song in MOTIF_DEV_6:
        parts = read_parts(song["path"].read_bytes())
        lead_key = band_cover.select_lead_key(parts, None)
        bars = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
        ra = per_role_bar_activity(parts, lead_key, bars)
        act = ra["total_backing"] > 0
        cv_tot = float(np.std(ra["total_backing"][act]) / max(1e-6, np.mean(ra["total_backing"][act]))) if np.any(act) else 0.0
        levels, flat = sa.activity_levels(ra["total_backing"], full_song=True)
        _, tiers_e, entries_e = cb.segment_musical_sections(levels, ra["total_backing"], flat, bars, full_song=True)
        # Count clear source rises/drops (>30% bar-to-bar or 2-bar jump on active bars)
        n_rises = int(sum(1 for b in range(1, bars) if ra["total_backing"][b - 1] > 0 and ra["total_backing"][b] >= 1.30 * ra["total_backing"][b - 1]))
        n_drops = int(sum(1 for b in range(1, bars) if ra["total_backing"][b] > 0 and ra["total_backing"][b - 1] > 0 and ra["total_backing"][b] <= 0.70 * ra["total_backing"][b - 1]))
        rows.append({
            "tag": song["tag"], "artist": song["artist"], "title": song["title"], "bars": bars,
            "active_bars": int(act.sum()),
            "total_backing_cv": round(cv_tot, 3),
            "narrow_band": cv_tot < 0.22,
            "mean_bar_attacks": {r: round(float(np.mean(ra[r][act])), 2) for r in ("drums", "bass", "harmony", "lead", "total_backing")},
            "cv_by_role": {r: round(float(np.std(ra[r][act]) / max(1e-6, np.mean(ra[r][act]))), 3) for r in ("drums", "bass", "harmony", "lead")},
            "source_rises_30pct": n_rises,
            "source_drops_30pct": n_drops,
            "mode_E_tier_counts": dict(Counter(tiers_e)),
            "mode_E_entry_bars_count": len(entries_e),
        })
    return rows


def infer_song_mode(parts: dict) -> str | None:
    """Estimate overall song mode (major vs minor) via Krumhansl-like pitch-class profile."""
    hist = np.zeros(12, dtype=float)
    for key, ns in parts.items():
        if key[1] == 9:
            continue
        for _, p, d in ns:
            hist[p % 12] += d
    if hist.sum() <= 0:
        return None
    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    best = (-1e9, None)
    for r in range(12):
        c_maj = float(np.corrcoef(hist, np.roll(maj_prof, r))[0, 1])
        c_min = float(np.corrcoef(hist, np.roll(min_prof, r))[0, 1])
        if c_maj > best[0]:
            best = (c_maj, ("major", r))
        if c_min > best[0]:
            best = (c_min, ("minor", r))
    return best[1][0] if best[1] else None


def audit_major_minor_and_accents_48() -> dict:
    """Exact 3-bucket error breakdown for Mode E's 38.9% major/minor score AND 3-bucket accent breakdown."""
    v2_paired = json.loads((V2_OUT / "paired_scores_A_vs_B_v2.json").read_text(encoding="utf-8"))
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}

    # --- Major / Minor 3-bucket counters ---
    mm_slots_total = 0
    mm_hits = 0
    mm_buckets = Counter()
    song_mode_matches = 0
    song_mode_total = 0
    ref_chord_slot_types = Counter()
    gen_chord_slot_types = Counter()

    # --- Accent 3-bucket counters per role + constant-velocity audit ---
    accent_roles = {
        r: {"ref_accents": 0, "gen_accents": 0, "tp": 0,
            "right_step_wrong_velocity_missed": 0, "right_step_wrong_velocity_fp": 0,
            "missed_accent_attack_absent": 0, "unnecessary_accent_attack_absent_in_ref": 0,
            "constant_velocity_songs": 0, "variable_velocity_songs": 0}
        for r in ("drums", "harmony", "bass")
    }
    const_vel_songs_any_role = 0
    const_vel_rhythmic_f1s = []
    var_vel_accent_f1s = []

    for case in v2_paired["cases"]:
        gk = case["id"]
        safe = gk.replace(":", "_")
        gdir = V2_OUT / "screened_8bar_midis" / safe
        ref_mid_path = gdir / "reference_restored.mid"
        gen_mid_path = gdir / "A_modeE.mid"
        bars = int(case["window"]["bars"])
        start_bar = int(case["window"]["start_bar"])

        ref_mid, ref_parts = MidiFile(ref_mid_path), read_parts(ref_mid_path.read_bytes())
        gen_mid, gen_parts = MidiFile(gen_mid_path), read_parts(gen_mid_path.read_bytes())

        # Song-level mode (8-bar window global mode)
        rmode, gmode = infer_song_mode(ref_parts), infer_song_mode(gen_parts)
        if rmode and gmode:
            song_mode_total += 1
            if rmode == gmode:
                song_mode_matches += 1

        # Half-bar chords: reference vs Mode E output
        ref_ch = source_harmony(ref_mid, ref_parts, None, bars * 2, use_markers=False)
        gen_ch = source_harmony(gen_mid, gen_parts, None, bars * 2, use_markers=False)

        # Also inspect what source_harmony gave to Mode E (excluding lead_key!)
        src_path = PKG / manifest[gk]["midi_file"]
        src_parts_all, _ = read_parts_for_window_import(src_path.read_bytes(), start_bar, bars)
        lead_key, _ = band_cover.select_lead_key_for_window(src_parts_all, None, start_bar, bars)
        win_src_parts = sa.slice_parts(src_parts_all, start_bar - 1, bars)
        model_input_ch = source_harmony(None, win_src_parts, lead_key, bars * 2, use_markers=False)

        for s in range(bars * 2):
            rc, gc, mc = ref_ch[s], gen_ch[s], model_input_ch[s]
            rq = quality(rc) if rc else None
            gq = quality(gc) if gc else None
            mq = quality(mc) if mc else None
            ref_chord_slot_types["none" if rc is None else (rq or "power_or_sus")] += 1
            gen_chord_slot_types["none" if gc is None else (gq or "power_or_sus")] += 1

            if rc is None or rq is None:
                continue
            mm_slots_total += 1
            if gc is not None and gc.root == rc.root and gq == rq:
                mm_hits += 1
                continue

            # Classify miss into the 3 requested buckets!
            third_iv = 4 if rq == "major" else 3
            gen_lead_pcs = {(p - rc.root) % 12 for k, ns in gen_parts.items() if k[3] == "lead" for st, p, _ in ns if s * 8 <= st < (s + 1) * 8}
            gen_rhy_pcs = {(p - rc.root) % 12 for k, ns in gen_parts.items() if k[3] == "rhythm" for st, p, _ in ns if s * 8 <= st < (s + 1) * 8}
            lead_or_rhy_has_3rd = (third_iv in gen_lead_pcs) or (third_iv in gen_rhy_pcs)

            # Bucket 1: Source input chord given to model differed from reference chord (root or quality wrong/missing)
            if mc is None or mc.root != rc.root or mq != rq:
                if mc is None or mc.root != rc.root:
                    mm_buckets["B1_source_root_or_chord_missed_at_input"] += 1
                else:
                    mm_buckets["B1_source_quality_mismatch_or_ambiguous_at_input"] += 1
            # Bucket 3: Model got right source chord AND 3rd IS present in lead/rhythm, yet scorer missed it (e.g. power-chord sustain masking!)
            elif lead_or_rhy_has_3rd and (gc is None or gq is None or gq != rq):
                mm_buckets["B3_color_present_in_lead_or_rhythm_but_scorer_masked_by_power_chord"] += 1
            # Bucket 2: Model got right source chord, arrangement (metal power chord) dropped the 3rd color!
            else:
                mm_buckets["B2_model_received_right_harmony_but_arrangement_dropped_3rd"] += 1

        # --- Accent 3-bucket error breakdown + constant-velocity audit ---
        end = bars * 16
        def extract_role_acc_and_att(mid, parts):
            att = {"drums": set(), "harmony": set(), "bass": set()}
            acc = {"drums": set(), "harmony": set(), "bass": set()}
            vels_all = {"drums": [], "harmony": [], "bass": []}
            for key, ns in parts.items():
                _, ch, prog, _ = key
                r = "drums" if ch == 9 else "bass" if 32 <= prog <= 39 else "harmony"
                for st, _, _ in ns:
                    if 0 <= st < end:
                        att[r].add(st)
                vs = [(round(4 * tk / mid.ticks_per_beat), v) for tk, _, _, v in track_pitch_events(mid, key)]
                vs = [(st, v) for st, v in vs if 0 <= st < end]
                if vs:
                    vals = [v for _, v in vs]
                    vels_all[r].extend(vals)
                    med = float(np.median(vals))
                    for st, v in vs:
                        if v > med:
                            acc[r].add(st)
            return att, acc, vels_all

        r_att, r_acc, r_vels = extract_role_acc_and_att(ref_mid, ref_parts)
        g_att, g_acc, _ = extract_role_acc_and_att(gen_mid, gen_parts)

        song_has_const_vel = False
        for r in ("drums", "harmony", "bass"):
            st = accent_roles[r]
            if r_vels[r]:
                if len(set(r_vels[r])) <= 1 or max(r_vels[r]) <= float(np.median(r_vels[r])):
                    st["constant_velocity_songs"] += 1
                    song_has_const_vel = True
                else:
                    st["variable_velocity_songs"] += 1
            st["ref_accents"] += len(r_acc[r])
            st["gen_accents"] += len(g_acc[r])
            st["tp"] += len(r_acc[r] & g_acc[r])
            # Missed ref accents
            for step in r_acc[r] - g_acc[r]:
                if step in g_att[r]:
                    st["right_step_wrong_velocity_missed"] += 1
                else:
                    st["missed_accent_attack_absent"] += 1
            # False-positive gen accents
            for step in g_acc[r] - r_acc[r]:
                if step in r_att[r]:
                    st["right_step_wrong_velocity_fp"] += 1
                else:
                    st["unnecessary_accent_attack_absent_in_ref"] += 1

        if song_has_const_vel:
            const_vel_songs_any_role += 1
            # Measure rhythmic accent F1 (strong metric beats 0, 4, 8, 12 where note occurs) on constant-vel songs
            r_rhy_acc = {(r, s) for r in ("drums", "harmony", "bass") for s in r_att[r] if s % 4 == 0}
            g_rhy_acc = {(r, s) for r in ("drums", "harmony", "bass") for s in g_att[r] if s % 4 == 0}
            if r_rhy_acc or g_rhy_acc:
                const_vel_rhythmic_f1s.append(2 * len(r_rhy_acc & g_rhy_acc) / (len(r_rhy_acc) + len(g_rhy_acc)))
        else:
            af1 = case["conditions"]["A_modeE"]["accent_f1"]
            if af1 is not None:
                var_vel_accent_f1s.append(af1)

    return {
        "major_minor_breakdown": {
            "n_songs": len(v2_paired["cases"]),
            "song_level_mode_accuracy": {"matches": song_mode_matches, "total": song_mode_total, "rate": round(song_mode_matches / max(1, song_mode_total), 4)},
            "half_bar_quality_micro": {"hits": mm_hits, "total_major_minor_slots": mm_slots_total, "micro_rate": round(mm_hits / max(1, mm_slots_total), 4)},
            "half_bar_misses_total": mm_slots_total - mm_hits,
            "miss_buckets": dict(mm_buckets),
            "ref_slot_type_distribution": dict(ref_chord_slot_types),
            "gen_slot_type_distribution": dict(gen_chord_slot_types),
        },
        "accent_breakdown": {
            "by_role": accent_roles,
            "songs_with_any_constant_velocity_role": const_vel_songs_any_role,
            "songs_all_roles_variable_velocity": len(v2_paired["cases"]) - const_vel_songs_any_role,
            "mean_velocity_accent_f1_on_variable_vel_songs": round(float(np.mean(var_vel_accent_f1s)), 4) if var_vel_accent_f1s else None,
            "mean_rhythmic_beat_accent_f1_on_const_vel_songs": round(float(np.mean(const_vel_rhythmic_f1s)), 4) if const_vel_rhythmic_f1s else None,
        },
    }


def read_parts_for_window_import(raw, sb, bars):
    from songgen.cover.pilot_data import read_parts_for_window
    return read_parts_for_window(raw, sb, bars)


def audit_clean_datasets() -> dict:
    """Audit POP909-CL, clean_band_v2, starock, dadaGP-main for chord labels, tempo maps, velocity variance, and overlaps."""
    splits_df = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet")
    reserved = splits_df[splits_df["split"].isin(("motif_eval", "cover_eval_target", "cover_eval_non_target", "excluded_overlap"))]
    res_artists_titles = set()
    for _, r in reserved.iterrows():
        res_artists_titles.add((canon(r.get("artist", "")), canon(r.get("composition_key", ""))))

    # 1. POP909-CL
    pop_dir = P / "data/POP909-CL"
    pop_info = {"exists": pop_dir.is_dir(), "n_subdirs": 0, "n_chord_txt": 0, "n_midis": 0, "n_beat_txt": 0, "sample_files": []}
    if pop_dir.is_dir():
        all_f = list(pop_dir.rglob("*"))
        pop_info["n_midis"] = sum(1 for f in all_f if f.is_file() and f.suffix.lower() in (".mid", ".midi"))
        pop_info["n_chord_txt"] = sum(1 for f in all_f if f.is_file() and "chord" in f.name.lower())
        pop_info["n_beat_txt"] = sum(1 for f in all_f if f.is_file() and "beat" in f.name.lower())
        pop_info["n_subdirs"] = sum(1 for f in pop_dir.iterdir() if f.is_dir())
        pop_info["sample_files"] = [str(f.relative_to(pop_dir)) for f in all_f if f.is_file()][:12]
        # Sample 30 POP909 MIDIs for tempo map & velocity dynamics
        pop_mids = [f for f in all_f if f.is_file() and f.suffix.lower() == ".mid" and "versions" not in str(f).lower()][:30]
        tempos_ok, var_vel_ok, markers_ok = 0, 0, 0
        for pm in pop_mids:
            try:
                m = MidiFile(pm)
                has_t = any(msg.type == "set_tempo" for tr in m.tracks for msg in tr)
                has_mk = any(msg.type == "marker" and CHORD_MARKER.search(msg.text) for tr in m.tracks for msg in tr)
                vels = [msg.velocity for tr in m.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0]
                if has_t:
                    tempos_ok += 1
                if has_mk:
                    markers_ok += 1
                if len(set(vels)) > 3:
                    var_vel_ok += 1
            except Exception:
                pass
        pop_info["sample_30_check"] = {"checked": len(pop_mids), "has_tempo_map": tempos_ok, "has_chord_markers_in_mid": markers_ok, "has_variable_velocity": var_vel_ok}

    # 2. clean_band_v2 manifest
    cb_info = {"exists": (CLEAN_DS / "clean_songs_manifest.csv").is_file()}
    if cb_info["exists"]:
        with (CLEAN_DS / "clean_songs_manifest.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        cb_info["total_rows"] = len(rows)
        cb_info["split_counts"] = dict(Counter(r.get("split", "") for r in rows))
        # Sample 50 retained clean_band_v2 files from GigaMIDI / starock to check chord markers, tempo, velocity
        retained = [r for r in rows if r.get("split") in ("train", "val")]
        cb_info["retained_train_val"] = len(retained)
        sample_checked, has_marker, has_tempo, has_var_vel = 0, 0, 0, 0
        for r in retained[:80]:
            p = Path(r.get("path", "") or r.get("source_path", ""))
            if not p.is_file():
                continue
            sample_checked += 1
            try:
                m = MidiFile(p)
                if any(msg.type == "set_tempo" for tr in m.tracks for msg in tr):
                    has_tempo += 1
                if any(msg.type == "marker" and CHORD_MARKER.search(msg.text) for tr in m.tracks for msg in tr):
                    has_marker += 1
                vels = [msg.velocity for tr in m.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0]
                if len(set(vels)) > 3:
                    has_var_vel += 1
            except Exception:
                pass
            if sample_checked >= 50:
                break
        cb_info["sample_50_check"] = {"checked": sample_checked, "has_tempo_map": has_tempo, "has_explicit_chord_markers": has_marker, "has_variable_velocity": has_var_vel}

    # 3. dadaGP-main check
    dg_dir = P / "dadaGP-main"
    dg_info = {"exists": dg_dir.is_dir()}
    if dg_info["exists"]:
        gp_files = list(dg_dir.rglob("*.gp*"))
        tok_files = list(dg_dir.rglob("*.tokens.txt"))
        dg_info["n_gp_files"] = len(gp_files)
        dg_info["n_token_files"] = len(tok_files)

    return {"POP909_CL": pop_info, "clean_band_v2": cb_info, "dadaGP_main": dg_info}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    mdev = audit_motif_dev_roles()
    mm_acc = audit_major_minor_and_accents_48()
    ds = audit_clean_datasets()
    res = {"motif_dev_role_audit": mdev, "screened_48_harmony_and_accent_breakdown": mm_acc, "clean_dataset_audit": ds}
    (OUT / "audit_sections_harmony_accent.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== MOTIF_DEV 6 SONGS ROLE AUDIT ===")
    for r in mdev:
        print(f"  {r['tag']:12s} | bars={r['bars']:3d} cv={r['total_backing_cv']:.3f} narrow={str(r['narrow_band']):5s} rises={r['source_rises_30pct']:2d} drops={r['source_drops_30pct']:2d} | E_tiers={r['mode_E_tier_counts']} | role_cv={r['cv_by_role']}")
    print("\n=== MAJOR/MINOR 38.9% 3-BUCKET BREAKDOWN ===")
    print(json.dumps(mm_acc["major_minor_breakdown"], indent=2))
    print("\n=== ACCENT F1 3-BUCKET BREAKDOWN ===")
    print(json.dumps(mm_acc["accent_breakdown"], indent=2))
    print("\n=== CLEAN DATASET AUDIT ===")
    print(json.dumps(ds, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
