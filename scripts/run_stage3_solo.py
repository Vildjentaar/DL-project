"""Stage 3: Generate Mode E with legacy solo vs phrased solo on Heart (and Tubthumping), verify identical accompaniment in Heart solo A/B, and render equal-loudness A/B including post-solo band entry."""

from __future__ import annotations

import json
from pathlib import Path

from mido import MidiFile

import diagnose_stage1_musicality as diag1
from run_stage2_riff_and_band_lock import make_ab_clip, run_cover_ps1
from songgen.cover.performance import midi_tick_seconds

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs" / "arrangement_musicality_v1" / "stage3_solo"

HEART_MID = P / r"data\data\Heart\Straight_On.mid"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"


def verify_identical_accompaniment(mid_a: Path, mid_b: Path) -> dict:
    ma, mb = MidiFile(mid_a), MidiFile(mid_b)
    tracks_a = {tr.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in tr] for tr in ma.tracks}
    tracks_b = {tr.name: [(m.type, m.time, getattr(m, "note", None), getattr(m, "velocity", None), getattr(m, "tempo", None)) for m in tr] for tr in mb.tracks}
    same = {}
    for role in ("lead", "bass", "rhythm", "drums"):
        same[role] = tracks_a.get(role) == tracks_b.get(role)
    return {
        "all_backing_and_lead_identical": all(same.values()),
        "per_track_identical": same,
        "solo_messages_a": len(tracks_a.get("guitar_feature", [])),
        "solo_messages_b": len(tracks_b.get("guitar_feature", [])),
        "pitchwheel_events_a": sum(1 for m in MidiFile(mid_a).tracks[-1] if m.type == "pitchwheel"),
        "pitchwheel_events_b": sum(1 for m in MidiFile(mid_b).tracks[-1] if m.type == "pitchwheel"),
    }


def inspect_solo_events(mid_path: Path, bar_start: int, bar_end: int) -> list[dict]:
    tpb, _, grid = diag1.parse_bar_grid(mid_path)
    NAMES = diag1.NAMES
    rows = []
    for b in range(bar_start, bar_end + 1):
        evs = sorted(grid["guitar_feature"].get(b, []))
        rows.append({
            "bar": b,
            "note_count": len(evs),
            "events": [f"s{st}:{NAMES[p%12]}{p//12-1}(d={dur},v={v})" for st, dur, p, v in evs],
            "guitar_backing": diag1.step_mask_str({st for st, _, _, _ in grid["rhythm"].get(b, [])}, "G"),
            "bass_backing": diag1.step_mask_str({st for st, _, _, _ in grid["bass"].get(b, [])}, "B"),
        })
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Re-run Heart Mode E with legacy solo (so it includes the updated solo_exit_pickups on Bar 74 Beat 4!)
    heart_leg_dir = OUT / "heart_modeE_legacy_solo"
    print("[Stage3] Running Heart Mode E + legacy solo (fixed backing control) ...")
    dt1 = run_cover_ps1(HEART_MID, heart_leg_dir, mode="E", solo_mode="legacy", add_solo=True, lead_track=5)
    print(f"  done in {dt1:.1f}s")

    # 2. Run Heart Mode E with phrased solo (ONLY solo track changes!)
    heart_phr_dir = OUT / "heart_modeE_phrased_solo"
    print("[Stage3] Running Heart Mode E + phrased solo ...")
    dt2 = run_cover_ps1(HEART_MID, heart_phr_dir, mode="E", solo_mode="phrased", add_solo=True, lead_track=5)
    print(f"  done in {dt2:.1f}s")

    # 3. Also run Tubthumping full MIDI Mode E + phrased solo for complete full-song delivery
    tub_phr_dir = OUT / "tubthumping_modeE_phrased_solo"
    print("[Stage3] Running Tubthumping full MIDI Mode E + phrased solo ...")
    dt3 = run_cover_ps1(TUB_MID, tub_phr_dir, mode="E", solo_mode="phrased", add_solo=True, lead_track=6)
    print(f"  done in {dt3:.1f}s")

    # 4. Verify 100% identical backing tracks between Heart legacy-solo and phrased-solo
    backing_check = verify_identical_accompaniment(heart_leg_dir / "cover.mid", heart_phr_dir / "cover.mid")
    assert backing_check["all_backing_and_lead_identical"], f"Backing differed: {backing_check}"

    # 5. Build isolated Heart Solo A/B (Bars 70-78: pre-solo fill Bar 70 -> Solo Bars 71-74 -> Post-solo Crash & Band Entry Bars 75-78!)
    h_mid = MidiFile(heart_phr_dir / "cover.mid")
    sec_map = midi_tick_seconds(h_mid)
    tpb = h_mid.ticks_per_beat
    t0 = float(sec_map[(70 - 1) * 4 * tpb])
    t1 = float(sec_map[78 * 4 * tpb])
    ab_heart_solo = make_ab_clip(
        heart_leg_dir / "cover.wav",
        heart_phr_dir / "cover.wav",
        "old_solo_same_modeE_backing",
        "new_phrased_solo_same_modeE_backing",
        t0,
        t1,
        OUT / "stage3_ab_heart_solo_bars70_78_old_vs_phrased",
    )

    report = {
        "heart_backing_isolation_check": backing_check,
        "heart_old_solo_bars70_76": inspect_solo_events(heart_leg_dir / "cover.mid", 70, 76),
        "heart_new_solo_bars70_76": inspect_solo_events(heart_phr_dir / "cover.mid", 70, 76),
        "tubthumping_new_solo_bars54_60": inspect_solo_events(tub_phr_dir / "cover.mid", 54, 60),
        "ab_heart_solo": ab_heart_solo,
    }
    out_json = OUT / "stage3_solo_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("Backing identical:", backing_check)
    print("--- Heart OLD solo (Bars 71-75) ---")
    for r in report["heart_old_solo_bars70_76"]:
        print(" ", r)
    print("--- Heart NEW phrased solo (Bars 71-75) ---")
    for r in report["heart_new_solo_bars70_76"]:
        print(" ", r)
    print("--- Tubthumping NEW phrased solo (Bars 55-59) ---")
    for r in report["tubthumping_new_solo_bars54_60"]:
        print(" ", r)
    print("Heart Solo A/B:", ab_heart_solo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
