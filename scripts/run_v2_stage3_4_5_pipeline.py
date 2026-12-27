"""v2 Stages 3b, 4 & 5:
- Stage 3b: Compare Mode E vs Mode E2 (rule) vs Mode E2 + RiffCellSelector (learned) on identical dev songs.
- Stage 4: Run Heart isolated solo comparison (Mode E2 + phrased v1 vs Mode E2 + melodic_v2, byte-identical backing!)
           including Bar 75 post-solo band entry.
- Stage 5: Full symbolic + audio QC, build exact 3 final equal-loudness A/B clips under outputs/arrangement_musicality_v2/ab_listening/.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile

import diagnose_stage1_musicality as diag1
from run_stage2_riff_and_band_lock import make_ab_clip
from run_stage4_verify_timbre_warriors import symbolic_and_audio_check
from run_v2_stage2_rule_compare import run_ps1, summarize_cover
from songgen.cover.performance import midi_tick_seconds

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V2 = H / "outputs/arrangement_musicality_v2"
S2 = V2 / "stage2_rule_e2"
S3 = V2 / "stage3_training"
S4 = V2 / "stage4_solo_v2"
AB = V2 / "ab_listening"

CKPT_SELECTOR = S3 / "riff_cell_selector.pt"

HEART_MID = P / r"data\data\Heart\Straight_On.mid"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
HALL_MID = P / r"data\data\Hall_and_Oates\Kiss_On_My_List.1.mid"
DEPECHE_MID = P / r"data\data\Depeche_Mode\People_Are_People.mid"
WARRIORS_MP3 = P / "1_Imagine_Dragons_-_Warriors_Official-1466_(mp3.pm).mp3"


def verify_identical_backing(mid_a: Path, mid_b: Path) -> dict:
    ma, mb = MidiFile(mid_a), MidiFile(mid_b)
    ta = {tr.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in tr] for tr in ma.tracks}
    tb = {tr.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in tr] for tr in mb.tracks}
    same = {r: ta.get(r) == tb.get(r) for r in ("lead", "bass", "rhythm", "drums")}
    return {
        "all_backing_and_lead_identical": all(same.values()),
        "per_track_identical": same,
        "solo_notes_a": sum(1 for m in next(t for t in ma.tracks if t.name == "guitar_feature") if m.type == "note_on" and m.velocity > 0),
        "solo_notes_b": sum(1 for m in next(t for t in mb.tracks if t.name == "guitar_feature") if m.type == "note_on" and m.velocity > 0),
        "pitchwheel_a": sum(1 for m in next(t for t in ma.tracks if t.name == "guitar_feature") if m.type == "pitchwheel"),
        "pitchwheel_b": sum(1 for m in next(t for t in mb.tracks if t.name == "guitar_feature") if m.type == "pitchwheel"),
    }


def inspect_solo_bars(mid_path: Path, b0: int, b1: int) -> list[dict]:
    _, _, grid = diag1.parse_bar_grid(mid_path)
    NAMES = diag1.NAMES
    return [
        {
            "bar": b,
            "events": [f"s{st}:{NAMES[p%12]}{p//12-1}(d={dur},v={v})" for st, dur, p, v in sorted(grid["guitar_feature"].get(b, []))],
        }
        for b in range(b0, b1 + 1)
    ]


def main() -> int:
    S4.mkdir(parents=True, exist_ok=True)
    AB.mkdir(parents=True, exist_ok=True)
    report: dict = {"stage3_learned_vs_rule_vs_modeE": {}, "stage4_heart_solo": {}, "stage5_verification": {}}

    # --- 1. Stage 3b: Run Mode E2 + RiffCellSelector on independent motif_dev + Heart + Tubthumping + Warriors ---
    for tag, mp, lt, is_mp3 in [
        ("depeche_mode", DEPECHE_MID, -1, False),
        ("hall_oates", HALL_MID, -1, False),
        ("heart", HEART_MID, 5, False),
        ("tubthumping", TUB_MID, 6, False),
        ("warriors_mp3", WARRIORS_MP3, -1, True),
    ]:
        out_dir = S3 / f"{tag}_modeE2_learned"
        print(f"[Stage3b] Running {tag} Mode E2 + RiffCellSelector ...")
        run_ps1(
            mp, out_dir,
            mode="E2", solo_mode="phrased", chord_mode="bass_only",
            add_solo=True, lead_track=lt, selector_ckpt=CKPT_SELECTOR,
        )
        s2_data = json.loads((S2 / "stage2_rule_comparison.json").read_text(encoding="utf-8"))["comparisons"][tag]
        learned_sum = summarize_cover(out_dir)
        report["stage3_learned_vs_rule_vs_modeE"][tag] = {
            "modeE": s2_data["modeE"],
            "modeE2_rule": s2_data["modeE2"],
            "modeE2_learned": learned_sum,
            "learned_distinct_cells": len({c for _, _, c in learned_sum["sections"] if c}),
            "rule_distinct_cells": len({c for _, _, c in s2_data["modeE2"]["sections"] if c}),
        }
        print(
            f"  {tag}: rule_cells={report['stage3_learned_vs_rule_vs_modeE'][tag]['rule_distinct_cells']} "
            f"learned_cells={report['stage3_learned_vs_rule_vs_modeE'][tag]['learned_distinct_cells']} "
            f"rule_gb={s2_data['modeE2']['gb_jaccard']} learned_gb={learned_sum['gb_jaccard']} "
            f"rule_bk={s2_data['modeE2']['bass_kick']} learned_bk={learned_sum['bass_kick']}"
        )

    # --- 2. Stage 4: Heart Solo v1 (phrased) vs v2 (melodic_v2) on IDENTICAL Mode E2 backing! ---
    print("[Stage4] Running Heart Mode E2 + melodic_v2 solo ...")
    heart_v1_solo_dir = S2 / "heart_modeE2"  # already Mode E2 + solo_mode=phrased
    heart_v2_solo_dir = S4 / "heart_modeE2_melodic_v2_solo"
    run_ps1(HEART_MID, heart_v2_solo_dir, mode="E2", solo_mode="melodic_v2", add_solo=True, lead_track=5)

    backing_iso = verify_identical_backing(heart_v1_solo_dir / "cover.mid", heart_v2_solo_dir / "cover.mid")
    assert backing_iso["all_backing_and_lead_identical"], f"Backing differed in Heart solo A/B: {backing_iso}"
    report["stage4_heart_solo"] = {
        "backing_isolation": backing_iso,
        "solo_v1_phrased_bars71_74": inspect_solo_bars(heart_v1_solo_dir / "cover.mid", 71, 74),
        "solo_v2_melodic_bars71_74": inspect_solo_bars(heart_v2_solo_dir / "cover.mid", 71, 74),
    }
    print("  Heart solo isolation:", backing_iso)
    print("  Heart solo v2 events:", report["stage4_heart_solo"]["solo_v2_melodic_bars71_74"])

    # --- 3. Stage 5: Symbolic & Audio QC on ALL final candidates ---
    print("[Stage5] Running full symbolic & audio QC ...")
    qc_targets = [
        ("warriors_modeE2_rule", S2 / "warriors_modeE2_bass_only", None, None),
        ("warriors_modeE2_learned", S3 / "warriors_mp3_modeE2_learned", None, None),
        ("heart_modeE2_melodic_v2", heart_v2_solo_dir, HEART_MID, 5),
        ("tubthumping_modeE2_rule", S2 / "tubthumping_modeE2", TUB_MID, 6),
        ("depeche_mode_modeE2_learned", S3 / "depeche_mode_modeE2_learned", DEPECHE_MID, None),
        ("depeche_mode_modeE2_rule", S2 / "depeche_mode_modeE2", DEPECHE_MID, None),
        ("hall_oates_modeE2_learned", S3 / "hall_oates_modeE2_learned", HALL_MID, None),
    ]
    for name, d, sm, lt in qc_targets:
        qc = symbolic_and_audio_check(d / "cover.mid", d / "cover.wav", sm, lt)
        cj = json.loads((d / "cover.json").read_text(encoding="utf-8"))
        qc["vocal_backing_balance"] = (cj.get("audio") or {}).get("vocal_backing_balance")
        qc["chord_mode"] = (cj.get("source_analysis") or {}).get("chord_mode")
        report["stage5_verification"][name] = qc
        assert qc["dangling_unclosed_notes"] == 0, f"{name}: dangling notes!"
        assert qc["same_pitch_overlaps_non_lead"] == 0, f"{name}: overlaps!"
        assert qc["clipped_samples"] == 0, f"{name}: clipped!"
        assert not qc["solo_lead_overlap_bars"], f"{name}: solo overlapped lead!"
        assert all(v == 0 for v in qc["final_pitchwheel_by_track"].values()), f"{name}: pitchwheel not reset!"
        if qc["lead_exact_match"] is not None:
            assert qc["lead_exact_match"], f"{name}: lead mismatch!"
            assert qc["tempo_map_exact_match"], f"{name}: tempo mismatch!"

    # --- 4. Build Exact 3 Final Equal-Loudness A/B Clips ---
    # A/B 1: Warriors 0:46-1:08, Mode E -> Mode E2 (rule; or check if learned differs on Warriors)
    ab1 = make_ab_clip(
        H / "outputs/arrangement_musicality_v1/stage4_verify/warriors_mp3_modeE_bass_only/cover.wav",
        S2 / "warriors_modeE2_bass_only/cover.wav",
        "modeE_bass_only",
        "modeE2_new_band_bass_only",
        46.0,
        68.0,
        AB / "ab1_warriors_0m46_1m08_modeE_vs_modeE2",
    )
    ab1["what_to_listen_for"] = (
        "Warriors gercek MP3 0:46-1:08 (ayni beat haritasi, chord_mode=bass_only, vokal miksi ve ses bankasi): "
        "ilk surum Mode E (0.0-22.0 s) -> ikinci surum Mode E2 (23.5-45.5 s). "
        "Vokal doluyken gitar cevabinin kisalip vokale yer acmasini, sicak/dusuk register ritim gitarini, "
        "bas-kick-riff kilitlenmesini ve 0:58-1:08 arasindaki bolum gecisini dinleyin."
    )

    # A/B 2: Heart Bars 70-78, old v1 phrased solo -> new v2 motif-adapted solo (IDENTICAL Mode E2 backing + Bar 75 band entry!)
    h_mid = MidiFile(heart_v2_solo_dir / "cover.mid")
    h_sec = midi_tick_seconds(h_mid)
    h_tpb = h_mid.ticks_per_beat
    ab2 = make_ab_clip(
        heart_v1_solo_dir / "cover.wav",
        heart_v2_solo_dir / "cover.wav",
        "old_v1_solo_same_modeE2_backing",
        "new_v2_motif_solo_same_modeE2_backing",
        float(h_sec[(70 - 1) * 4 * h_tpb]),
        float(h_sec[78 * 4 * h_tpb]),
        AB / "ab2_heart_solo_old_vs_new_with_band_entry",
    )
    ab2["what_to_listen_for"] = (
        "Heart - Straight On olcu 70-78 (eslik izleri iki tarafta bayt duzeyinde bire bir ayni, Olcu 75 grup girisi dahil): "
        "ilk surum v1 solo (0.0-18.78 s) -> ikinci surum v2 motif-uyarli solo (20.28-39.06 s). "
        "Kaynak vokal motifinin ritmik/melodik kimligini, cumleler arasi nefesi, secmeli bend/slide/vibrato'yu "
        "ve Olcu 74->75 grup donusunun hazirlanisini dinleyin."
    )

    # A/B 3: Independent motif_dev song (Depeche Mode - People Are People) around section drop & lift transition (Bars 68-78)!
    # Use learned candidate (Mode E2 + RiffCellSelector) since it beat val baselines (+8.1/+9.8 pts) and passed all QC!
    dm_mid = MidiFile(S3 / "depeche_mode_modeE2_learned/cover.mid")
    dm_sec = midi_tick_seconds(dm_mid)
    dm_tpb = dm_mid.ticks_per_beat
    t0_dm = float(dm_sec[(68 - 1) * 4 * dm_tpb])
    t1_dm = float(dm_sec[min(len(dm_sec) - 1, 79 * 4 * dm_tpb)])
    ab3 = make_ab_clip(
        S2 / "depeche_mode_modeE/cover.wav",
        S3 / "depeche_mode_modeE2_learned/cover.wav",
        "modeE_baseline",
        "modeE2_learned_riff_selector",
        t0_dm,
        t1_dm,
        AB / "ab3_depeche_mode_motif_dev_transition_modeE_vs_modeE2_learned",
    )
    ab3["what_to_listen_for"] = (
        "Bagimsiz motif_dev parcasi Depeche Mode - People Are People olcu 68-78 (ayni kaynak, tempo, lead ve ses bankasi): "
        "ilk surum Mode E (0.0-21.9 s) bu kesitte duz tek high blogunda kalirken, "
        "ikinci surum Mode E2 + RiffCellSelector (23.4-45.3 s) olcu 70-74'te mid bloguna inip olcu 75'te fill+crash ile "
        "yeniden high nakarata kalkiyor; secilen riff hucresi degisimini ve gecisi dinleyin."
    )

    report["final_ab_clips"] = {
        "1_warriors_modeE_vs_modeE2": ab1,
        "2_heart_solo_v1_vs_v2": ab2,
        "3_depeche_mode_transition_modeE_vs_modeE2_learned": ab3,
    }
    (AB / "ab_manifest.json").write_text(json.dumps(report["final_ab_clips"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (V2 / "v2_full_pipeline_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in report["final_ab_clips"].items():
        print(f"OK {k}: {v['timeline'][0]['start_s']}-{v['timeline'][0]['end_s']}s vs {v['timeline'][2]['start_s']}-{v['timeline'][2]['end_s']}s | LUFS={v['matched_lufs']} | peak={v['peak_dbfs']}dBFS | clip={v['clipped_samples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
