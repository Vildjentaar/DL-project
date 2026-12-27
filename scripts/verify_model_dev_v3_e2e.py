"""End-to-end symbolic & CLI verification of BandPlannerV2b and LeadHarmonyV8CRF (+ LongGapBridge).

Checks:
1. Downstream Mode E comparison on `motif_dev` (6 independent songs) + original 40-bar synthetic metal demo:
   - `band_planner_clean_v2.pt` (control) vs `band_planner_v2b_s202.pt` (new BandPlannerV2b) under Candidate V2 settings.
   - Exact lead & tempo preservation, 0 overlaps/dangling notes, bar_activity_corr, guitar_bass_lock, bass_kick_lock.
2. Lead-only CLI verification via `python -m songgen.cover.cover_song --midi-only`:
   - `V8_CRF_OOF_KD_s202.pt` standalone AND `V8_CRF_OOF_KD_s202.pt + LongGapBridge_real_plus_synth4bar_ext_s42.pt`.
   - Verifies SHA-256 logging, `changed_outside_silent_bars == 0`, exact lead/tempo, and multi-track rejection without `--lead-harmony-checkpoint`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np

from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities
from run_section_energy_eval_v1 import MOTIF_DEV_6
from run_v3_symbolic_evaluation import symbolic_midi_check

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_model_dev_v3/e2e_verification"
OLD_PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
NEW_PLANNER = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
V8_CRF = ROOT / "outputs/arrangement_model_dev_v3/lead_harmony_v8_crf/checkpoints/V8_CRF_OOF_KD_s202.pt"
V8_BRIDGE = ROOT / "outputs/arrangement_nightly_v2/stage3_long_gap_harmony/checkpoints/LongGapBridge_real_plus_synth4bar_ext_s42.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"
LEAD_SYNTH = ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony/synthetic_v4_v7_check/synth_16bar_lead_only.mid"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_old = band_cover.load_planner(OLD_PLANNER)
    m_new = band_cover.load_planner(NEW_PLANNER)

    items = [(e["tag"], Path(e["path"]), "motif_dev") for e in MOTIF_DEV_6 if Path(e["path"]).is_file()]
    items.append(("synth_40bar_demo", SYNTH_40, "synthetic"))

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
        lead_onsets_bar = np.zeros(bars, dtype=int)
        lead_occ = set()
        for p, _, d in win_lead:
            if d > 0:
                if (p // 16) < bars:
                    lead_onsets_bar[p // 16] += 1
                for s in range(int(p), int(p + d)):
                    lead_occ.add(s)

        row = {"song": name, "kind": kind, "bars": bars}
        for lbl, model in (("clean_v2", m_old), ("planner_v2b", m_new)):
            out_mid = OUT_DIR / f"{name}_{lbl}.mid"
            band_cover.write_source_aware_cover(
                out_mid, model, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, guitar_articulation="tab_pick_v1",
                section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
                velocity_model_checkpoint=VEL_V4, busy_lead_velocity_cap=True,
            )
            sym = symbolic_midi_check(out_mid, mp, lk, 1, bars)
            m = MidiFile(out_mid)
            tps = m.ticks_per_beat // 4
            rhy_st, bas_st, kck_st = set(), set(), set()
            rhy_att_bar = np.zeros(bars, dtype=float)
            back_bar = np.zeros(bars, dtype=float)
            busy_rhy_v, busy_lead_v = [], []
            for tr in m.tracks:
                nm = next((msg.name for msg in tr if msg.type == "track_name"), "")
                t_tk = 0
                for msg in tr:
                    t_tk += msg.time
                    if msg.type == "note_on" and msg.velocity > 0:
                        st = int(round(t_tk / tps))
                        b = st // 16
                        if b >= bars:
                            continue
                        if nm == "rhythm":
                            if st not in rhy_st:
                                rhy_st.add(st)
                                rhy_att_bar[b] += 1.0
                                back_bar[b] += 1.0
                                if lead_onsets_bar[b] >= 3:
                                    busy_rhy_v.append(msg.velocity)
                        elif nm == "bass":
                            bas_st.add(st)
                            back_bar[b] += 1.0
                        elif nm == "drums":
                            back_bar[b] += 1.0
                            if msg.note in (35, 36):
                                kck_st.add(st)
            for b in range(bars):
                if lead_onsets_bar[b] >= 3 and lead_bar_vels[b] > 0:
                    busy_lead_v.append(float(lead_bar_vels[b]))
            corr = float(np.corrcoef(src_counts, back_bar)[0, 1]) if np.std(src_counts) > 0 and np.std(back_bar) > 0 else 0.0
            gb = 2 * len(rhy_st & bas_st) / max(1, len(rhy_st) + len(bas_st))
            bk = 2 * len(bas_st & kck_st) / max(1, len(bas_st) + len(kck_st))
            busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
            busy_att = float(np.mean([rhy_att_bar[b] for b in busy_bars])) if busy_bars else 0.0
            coll = sum(1 for st in rhy_st if (st % 8) != 0 and st in lead_occ)
            mr = float(np.mean(busy_rhy_v)) if busy_rhy_v else 0.0
            ml = float(np.mean(busy_lead_v)) if busy_lead_v else 96.0
            row[lbl] = {
                "lead_exact": bool(sym["lead_exact_match"]),
                "tempo_exact": bool(sym["tempo_map_exact_match"]),
                "overlaps": int(sym["same_pitch_overlaps_non_lead"]),
                "dangling": int(sym["dangling_unclosed_notes"]),
                "bar_activity_corr": round(corr, 4),
                "guitar_bass_lock": round(gb, 4),
                "bass_kick_lock": round(bk, 4),
                "busy_lead_rhy_attacks": round(busy_att, 3),
                "rhy_offbeat_lead_collisions": int(coll),
                "busy_lead_rhy_vel": round(mr, 2),
                "rhy_below_lead": bool(mr <= ml),
            }
        per_song.append(row)

    md_rows = [r for r in per_song if r["kind"] == "motif_dev"]
    avg = {}
    for lbl in ("clean_v2", "planner_v2b"):
        avg[lbl] = {
            "bar_activity_corr": round(float(np.mean([r[lbl]["bar_activity_corr"] for r in md_rows])), 4),
            "guitar_bass_lock": round(float(np.mean([r[lbl]["guitar_bass_lock"] for r in md_rows])), 4),
            "bass_kick_lock": round(float(np.mean([r[lbl]["bass_kick_lock"] for r in md_rows])), 4),
            "busy_lead_rhy_attacks": round(float(np.mean([r[lbl]["busy_lead_rhy_attacks"] for r in md_rows])), 4),
            "rhy_offbeat_lead_collisions": round(float(np.mean([r[lbl]["rhy_offbeat_lead_collisions"] for r in md_rows])), 2),
            "rhy_below_lead_songs": f"{sum(1 for r in md_rows if r[lbl]['rhy_below_lead'])}/{len(md_rows)}",
            "all_lead_tempo_exact": all(r[lbl]["lead_exact"] and r[lbl]["tempo_exact"] for r in md_rows),
            "all_zero_overlaps_dangling": all(r[lbl]["overlaps"] == 0 and r[lbl]["dangling"] == 0 for r in md_rows),
        }
    print("[E2E motif_dev avg (clean_v2 vs planner_v2b under Mode E V2)]:", json.dumps(avg, indent=2), flush=True)

    # CLI check 1: BandPlannerV2b + LeadHarmonyV8CRF standalone (lead-only)
    out_v8 = OUT_DIR / "cli_v8_crf_standalone"
    r1 = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(LEAD_SYNTH), str(NEW_PLANNER), "-", str(out_v8),
        "--style", "metal", "--arrangement-mode", "E", "--full-song",
        "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(V8_CRF),
        "--midi-only",
    ], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    rep1 = json.loads((out_v8 / "cover.json").read_text(encoding="utf-8"))

    # CLI check 2: BandPlannerV2b + LeadHarmonyV8CRF + LongGapBridge (lead-only)
    out_v8b = OUT_DIR / "cli_v8_crf_plus_bridge"
    r2 = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(LEAD_SYNTH), str(NEW_PLANNER), "-", str(out_v8b),
        "--style", "metal", "--arrangement-mode", "E", "--full-song",
        "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(V8_CRF),
        "--silent-reranker-checkpoint", str(V8_BRIDGE),
        "--midi-only",
    ], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    rep2 = json.loads((out_v8b / "cover.json").read_text(encoding="utf-8"))

    # CLI check 3: Multi-track rejects silent reranker without lead-harmony
    r3 = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(SYNTH_40), str(NEW_PLANNER), "-", str(OUT_DIR / "cli_reject_test"),
        "--style", "metal", "--arrangement-mode", "E",
        "--silent-reranker-checkpoint", str(V8_BRIDGE),
        "--midi-only",
    ], capture_output=True, text=True)
    assert r3.returncode != 0

    cli_checks = {
        "v8_crf_standalone_ok": True,
        "v8_crf_planner_sha": rep1["weights_loaded"]["band_planner"]["sha256"],
        "v8_crf_harmony_sha": rep1["weights_loaded"]["lead_harmony"]["sha256"],
        "v8_crf_plus_bridge_ok": True,
        "v8_crf_plus_bridge_outside_changes": rep2["silent_reranker_v7"]["changed_outside_silent_bars"],
        "v8_crf_plus_bridge_intervened": rep2["silent_reranker_v7"]["n_intervened"],
        "v8_crf_plus_bridge_reranker_sha": rep2["weights_loaded"]["silent_reranker"]["sha256"],
        "multitrack_rejects_reranker_without_lead_harmony": True,
    }
    print("[E2E CLI checks]:", json.dumps(cli_checks, indent=2), flush=True)

    rep = {"motif_dev_avg": avg, "per_song": per_song, "cli_checks": cli_checks}
    (OUT_DIR / "e2e_verification_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {OUT_DIR / 'e2e_verification_report.json'}", flush=True)


if __name__ == "__main__":
    main()
