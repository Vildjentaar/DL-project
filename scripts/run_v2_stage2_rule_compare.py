"""v2 Stage 2: Compare Mode E vs rule-based Mode E2 (identical source, checkpoint, tempo, chord mode, solo setting, soundfonts, mix)
on Heart, Tubthumping, 2 independent motif_dev songs (Hall & Oates, Depeche Mode), and Warriors real MP3."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from mido import MidiFile

import diagnose_stage1_musicality as diag1
from run_stage2_riff_and_band_lock import make_ab_clip
from songgen.cover.performance import midi_tick_seconds

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PS1 = H / "scripts" / "Cover-Sarki.ps1"
CACHE = H / "outputs/full_song_demo/mp3_demo/_cache"
OUT = H / "outputs/arrangement_musicality_v2/stage2_rule_e2"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

HEART_MID = P / r"data\data\Heart\Straight_On.mid"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
HALL_MID = P / r"data\data\Hall_and_Oates\Kiss_On_My_List.1.mid"
DEPECHE_MID = P / r"data\data\Depeche_Mode\People_Are_People.mid"
WARRIORS_MP3 = P / "1_Imagine_Dragons_-_Warriors_Official-1466_(mp3.pm).mp3"


def run_ps1(inp: Path, out_dir: Path, *, mode: str, solo_mode: str = "phrased", chord_mode: str = "bass_only",
            add_solo: bool = True, lead_track: int = -1, midi_only: bool = False, selector_ckpt: Path | None = None) -> float:
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File", str(PS1),
        "-InputPath", str(inp),
        "-Style", "metal",
        "-CleanD",
        "-ArrangementMode", mode,
        "-SoloMode", solo_mode,
        "-ChordMode", chord_mode,
        "-CacheDir", str(CACHE),
        "-Out", str(out_dir),
    ]
    if add_solo:
        cmd.append("-AddSolo")
    if lead_track >= 0:
        cmd += ["-LeadTrack", str(lead_track)]
    if midi_only:
        cmd.append("-MidiOnly")
    if selector_ckpt is not None:
        cmd += ["-RiffSelectorCheckpoint", str(selector_ckpt)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"PS1 failed ({out_dir}):\n{res.stdout}\n{res.stderr}")
    cj = json.loads((out_dir / "cover.json").read_text(encoding="utf-8"))
    assert cj["weights_loaded"]["band_planner"]["sha256"] == EXPECTED_CLEAN_SHA
    assert not cj.get("character_groove_loaded", False)
    assert not cj.get("arrangement_density_loaded", False)
    return dt


def summarize_cover(out_dir: Path) -> dict:
    cj = json.loads((out_dir / "cover.json").read_text(encoding="utf-8"))
    edits = cj.get("edits", {})
    secs = edits.get("sections", [])
    tiers = [s["tier"] for s in secs]
    d = diag1.analyze_song(out_dir.name, out_dir / "cover.mid", [])
    return {
        "bars": cj["bars"],
        "mode": cj["arrangement_mode"],
        "sections_count": len(secs),
        "sections": [(s["bars_one_based"], s["tier"], s.get("cell_name")) for s in secs],
        "tier_counts": {t: tiers.count(t) for t in sorted(set(tiers))},
        "entry_bars": edits.get("entry_bars_one_based"),
        "crashes": len(d["crash_bars"]),
        "fills": len(d["fill_bars"]),
        "lead_busy_shortened": edits.get("lead_busy_answers_shortened", 0),
        "guitar_dur_hist": d["guitar_dur_16th_histogram"],
        "gb_jaccard": d["mean_guitar_bass_step_jaccard"],
        "bass_kick": d["mean_bass_on_kick_ratio"],
        "multicue_info": edits.get("multicue_section_info"),
        "vocal_backing_balance": (cj.get("audio") or {}).get("vocal_backing_balance"),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"comparisons": {}}

    # 1. Heart - Straight On: Mode E (existing v1) vs Mode E2 (same phrased solo, identical render)
    print("[v2-Stage2] Heart Mode E2 ...")
    run_ps1(HEART_MID, OUT / "heart_modeE2", mode="E2", solo_mode="phrased", add_solo=True, lead_track=5)
    report["comparisons"]["heart"] = {
        "modeE": summarize_cover(H / "outputs/arrangement_musicality_v1/stage3_solo/heart_modeE_phrased_solo"),
        "modeE2": summarize_cover(OUT / "heart_modeE2"),
    }

    # 2. Tubthumping: Mode E vs Mode E2 (regression check)
    print("[v2-Stage2] Tubthumping Mode E2 ...")
    run_ps1(TUB_MID, OUT / "tubthumping_modeE2", mode="E2", solo_mode="phrased", add_solo=True, lead_track=6)
    report["comparisons"]["tubthumping"] = {
        "modeE": summarize_cover(H / "outputs/arrangement_musicality_v1/stage3_solo/tubthumping_modeE_phrased_solo"),
        "modeE2": summarize_cover(OUT / "tubthumping_modeE2"),
    }

    # 3. Independent motif_dev songs: Hall & Oates and Depeche Mode (Mode E vs Mode E2)
    for tag, mp in [("hall_oates", HALL_MID), ("depeche_mode", DEPECHE_MID)]:
        print(f"[v2-Stage2] {tag} Mode E and Mode E2 ...")
        run_ps1(mp, OUT / f"{tag}_modeE", mode="E", solo_mode="phrased", add_solo=True)
        run_ps1(mp, OUT / f"{tag}_modeE2", mode="E2", solo_mode="phrased", add_solo=True)
        report["comparisons"][tag] = {
            "modeE": summarize_cover(OUT / f"{tag}_modeE"),
            "modeE2": summarize_cover(OUT / f"{tag}_modeE2"),
        }

    # 4. Warriors real MP3 (bass_only, timing_v2): Mode E (existing v1) vs Mode E2
    print("[v2-Stage2] Warriors real MP3 Mode E2 (bass_only) ...")
    run_ps1(WARRIORS_MP3, OUT / "warriors_modeE2_bass_only", mode="E2", solo_mode="phrased", chord_mode="bass_only", add_solo=True)
    report["comparisons"]["warriors_mp3"] = {
        "modeE": summarize_cover(H / "outputs/arrangement_musicality_v1/stage4_verify/warriors_mp3_modeE_bass_only"),
        "modeE2": summarize_cover(OUT / "warriors_modeE2_bass_only"),
    }

    # 5. Stage 2 standalone A/B clip: Warriors 0:46-1:08 Mode E -> Mode E2 (identical chord_mode=bass_only, timing_v2, vocal mix, soundfonts!)
    ab_warriors = make_ab_clip(
        H / "outputs/arrangement_musicality_v1/stage4_verify/warriors_mp3_modeE_bass_only/cover.wav",
        OUT / "warriors_modeE2_bass_only/cover.wav",
        "modeE_bass_only",
        "modeE2_rule_bass_only",
        46.0,
        68.0,
        OUT / "stage2_ab_warriors_0m46_1m08_modeE_vs_modeE2",
    )
    report["stage2_ab_warriors"] = ab_warriors

    out_json = OUT / "stage2_rule_comparison.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for k, v in report["comparisons"].items():
        print(f"=== {k} ===")
        for m in ("modeE", "modeE2"):
            s = v[m]
            print(f"  {m:6s}: secs={s['sections_count']} tiers={s['tier_counts']} crashes={s['crashes']} fills={s['fills']} lead_short={s['lead_busy_shortened']} gb={s['gb_jaccard']} bk={s['bass_kick']}")
            print(f"          blocks={s['sections'][:8]}")
    print("Warriors A/B:", ab_warriors["mp3"], ab_warriors["matched_lufs"], ab_warriors["peak_dbfs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
