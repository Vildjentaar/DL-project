"""Stage 1: Inspect bar-and-track timelines of frozen clean_D covers (Tubthumping & Heart) to pinpoint sources of randomness and stiffness."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mido import MidiFile

H = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT = H / "outputs" / "arrangement_musicality_v1" / "stage1_diagnosis"

TUB_MIDI_FULL = H / "outputs/full_song_demo/midi_demo/clean_D_full/clean_D_full.mid"
TUB_MP3_BASS_ONLY = H / "outputs/release_candidate_local/stage2_runs/tubthumping_auto_bass_only/cover.mid"
HEART_MIDI_FULL = H / "outputs/release_candidate_local/full_midi_second_song/clean_D_full/clean_D_full.mid"

# GM drum map reverse for readable timelines
GM_KICK = {35, 36}
GM_SNARE = {38, 40}
GM_CRASH = {49, 57}
GM_HAT_RIDE = {42, 44, 46, 51, 53, 59}
GM_TOMS = {41, 43, 45, 47, 48, 50}
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def parse_bar_grid(mid_path: Path) -> tuple[int, int, dict[str, dict[int, list[tuple[int, int, int, int]]]]]:
    """Return (tpb, total_bars, {track_name: {bar_1based: [(step_in_bar, dur_steps, pitch, vel), ...]}})."""
    mid = MidiFile(mid_path)
    tpb = mid.ticks_per_beat
    step_ticks = tpb / 4.0
    max_tick = max(sum(m.time for m in tr) for tr in mid.tracks)
    total_bars = int(round(max_tick / (4 * tpb)))
    grid: dict[str, dict[int, list[tuple[int, int, int, int]]]] = defaultdict(lambda: defaultdict(list))

    for tr in mid.tracks[1:]:
        name = tr.name or "unnamed"
        tick = 0
        active: dict[int, tuple[int, int]] = {}
        for m in tr:
            tick += m.time
            if m.type == "note_on" and m.velocity > 0:
                if m.note in active:
                    st, vel = active.pop(m.note)
                    s_idx = int(round(st / step_ticks))
                    d_steps = max(1, int(round((tick - st) / step_ticks)))
                    grid[name][s_idx // 16 + 1].append((s_idx % 16, d_steps, m.note, vel))
                active[m.note] = (tick, m.velocity)
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                if m.note in active:
                    st, vel = active.pop(m.note)
                    s_idx = int(round(st / step_ticks))
                    d_steps = max(1, int(round((tick - st) / step_ticks)))
                    grid[name][s_idx // 16 + 1].append((s_idx % 16, d_steps, m.note, vel))
        for p, (st, vel) in active.items():
            s_idx = int(round(st / step_ticks))
            d_steps = max(1, int(round((max_tick - st) / step_ticks)))
            grid[name][s_idx // 16 + 1].append((s_idx % 16, d_steps, p, vel))
    return tpb, total_bars, grid


def step_mask_str(steps: set[int], char: str = "x") -> str:
    return "".join(char if i in steps else "." for i in range(16))


def analyze_song(label: str, mid_path: Path, windows: list[tuple[str, int, int]]) -> dict:
    tpb, total_bars, grid = parse_bar_grid(mid_path)
    rhythm_patterns = []
    bass_patterns = []
    kick_patterns = []
    snare_patterns = []
    hat_patterns = []

    # Whole-song structural metrics
    guitar_dur_hist = Counter()
    bass_dur_hist = Counter()
    solo_dur_hist = Counter()
    guitar_step15_pickups = 0
    guitar_step6_14_colour_pings = 0
    bass_step7_15_approaches = 0
    guitar_bass_jaccard = []
    bass_kick_coincidence = []
    adjacent_bar_rhythm_jaccard = []
    crash_bars = []
    fill_bars = []
    single_track_rhythm = [tr.name for tr in MidiFile(mid_path).tracks[1:]]
    pitchwheel_count = sum(1 for tr in MidiFile(mid_path).tracks for m in tr if m.type == "pitchwheel")

    prev_g_steps = None
    for b in range(1, total_bars + 1):
        g_ev = grid["rhythm"].get(b, [])
        b_ev = grid["bass"].get(b, [])
        d_ev = grid["drums"].get(b, [])
        s_ev = grid["guitar_feature"].get(b, [])

        g_by_step = defaultdict(list)
        for st, dur, p, v in g_ev:
            g_by_step[st].append((p, dur, v))
            guitar_dur_hist[dur] += 1
        for st, notes_at in g_by_step.items():
            if st in (7, 15) and all(d == 1 for _, d, _ in notes_at) and len(notes_at) == 1:
                guitar_step15_pickups += 1
            if st in (6, 14) and all(d == 1 for _, d, _ in notes_at) and len(notes_at) == 1 and notes_at[0][0] >= 52:
                guitar_step6_14_colour_pings += 1

        for st, dur, p, v in b_ev:
            bass_dur_hist[dur] += 1
            if st in (7, 15) and dur == 1:
                bass_step7_15_approaches += 1

        for st, dur, p, v in s_ev:
            solo_dur_hist[dur] += 1

        g_steps = set(g_by_step.keys())
        b_steps = {st for st, _, _, _ in b_ev}
        k_steps = {st for st, _, p, _ in d_ev if p in GM_KICK}
        sn_steps = {st for st, _, p, _ in d_ev if p in GM_SNARE}
        ht_steps = {st for st, _, p, _ in d_ev if p in GM_HAT_RIDE}
        tom_steps = {st for st, _, p, _ in d_ev if p in GM_TOMS}
        if any(p in GM_CRASH for _, _, p, _ in d_ev):
            crash_bars.append(b)
        if tom_steps or len({s for s in sn_steps if s >= 12}) >= 2:
            fill_bars.append(b)

        if g_steps or b_steps:
            union_gb = len(g_steps | b_steps)
            if union_gb:
                guitar_bass_jaccard.append(len(g_steps & b_steps) / union_gb)
        if b_steps or k_steps:
            if b_steps:
                bass_kick_coincidence.append(len(b_steps & k_steps) / len(b_steps))
        if prev_g_steps is not None and g_steps and prev_g_steps:
            adjacent_bar_rhythm_jaccard.append(len(g_steps & prev_g_steps) / len(g_steps | prev_g_steps))
        prev_g_steps = g_steps if g_steps else None

        rhythm_patterns.append(step_mask_str(g_steps, "G"))
        bass_patterns.append(step_mask_str(b_steps, "B"))
        kick_patterns.append(step_mask_str(k_steps, "K"))
        snare_patterns.append(step_mask_str(sn_steps, "S"))
        hat_patterns.append(step_mask_str(ht_steps, "H"))

    section_timelines = {}
    for w_name, b_start, b_end in windows:
        rows = []
        distinct_g_masks = set()
        distinct_hat_masks = set()
        for b in range(b_start, min(total_bars, b_end) + 1):
            l_steps = {st for st, _, _, _ in grid["lead"].get(b, [])}
            g_ev = grid["rhythm"].get(b, [])
            b_ev = grid["bass"].get(b, [])
            d_ev = grid["drums"].get(b, [])
            s_ev = grid["guitar_feature"].get(b, [])
            g_by_step = defaultdict(list)
            for st, dur, p, v in g_ev:
                g_by_step[st].append((p, dur, v))
            low_pitches = sorted({min(ps for ps, _, _ in ns) for ns in g_by_step.values()})
            roots = [f"{NAMES[p % 12]}{p // 12 - 1}" for p in low_pitches]
            g_durs = sorted({d for _, d, _, _ in g_ev})
            g_mask = step_mask_str(set(g_by_step.keys()), "G")
            h_mask = hat_patterns[b - 1]
            distinct_g_masks.add(g_mask)
            distinct_hat_masks.add(h_mask)
            solo_detail = [
                f"s{st}:{NAMES[p%12]}{p//12-1}(d={dur},v={v})" for st, dur, p, v in sorted(s_ev)
            ]
            # Detailed guitar events showing single-note pings/pickups vs full chords
            single_pings = [
                f"s{st}:{NAMES[ns[0][0]%12]}{ns[0][0]//12-1}(d={ns[0][1]})"
                for st, ns in sorted(g_by_step.items()) if len(ns) == 1
            ]
            rows.append({
                "bar": b,
                "lead_grid": step_mask_str(l_steps, "L"),
                "guitar_grid": g_mask,
                "bass_grid": bass_patterns[b - 1],
                "kick_grid": kick_patterns[b - 1],
                "snare_grid": snare_patterns[b - 1],
                "hat_grid": h_mask,
                "guitar_low_roots": roots,
                "guitar_durs_16th": g_durs,
                "guitar_single_note_pings": single_pings,
                "solo_events": solo_detail,
            })
        section_timelines[w_name] = {
            "bars": [b_start, b_end],
            "distinct_guitar_rhythm_masks_in_window": len(distinct_g_masks),
            "distinct_hat_masks_in_window": len(distinct_hat_masks),
            "timeline": rows,
        }

    active_g_masks = [m for m in rhythm_patterns if "G" in m]
    return {
        "label": label,
        "midi_path": str(mid_path),
        "tracks": single_track_rhythm,
        "total_bars": total_bars,
        "pitchwheel_events_total": pitchwheel_count,
        "unique_guitar_bar_rhythms_across_active_bars": f"{len(set(active_g_masks))}/{len(active_g_masks)}",
        "mean_adjacent_bar_guitar_rhythm_jaccard": round(float(np.mean(adjacent_bar_rhythm_jaccard)), 3) if adjacent_bar_rhythm_jaccard else 0.0,
        "mean_guitar_bass_step_jaccard": round(float(np.mean(guitar_bass_jaccard)), 3) if guitar_bass_jaccard else 0.0,
        "mean_bass_on_kick_ratio": round(float(np.mean(bass_kick_coincidence)), 3) if bass_kick_coincidence else 0.0,
        "guitar_dur_16th_histogram": dict(sorted(guitar_dur_hist.items())),
        "bass_dur_16th_histogram": dict(sorted(bass_dur_hist.items())),
        "solo_dur_16th_histogram": dict(sorted(solo_dur_hist.items())),
        "guitar_step7_15_16th_pickups": guitar_step15_pickups,
        "guitar_step6_14_high_colour_16th_pings": guitar_step6_14_colour_pings,
        "bass_step7_15_16th_approaches": bass_step7_15_approaches,
        "crash_bars": crash_bars,
        "fill_bars": fill_bars,
        "sections": section_timelines,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tub_midi = analyze_song(
        "Tubthumping_clean_D_full_MIDI",
        TUB_MIDI_FULL,
        [
            ("lift_and_chorus_bars5_13", 5, 13),
            ("verse_bars14_21", 14, 21),
            ("quiet_and_break_bars34_41", 34, 41),
        ],
    )
    tub_mp3 = analyze_song(
        "Tubthumping_MP3_auto_bass_only_clean_D",
        TUB_MP3_BASS_ONLY,
        [
            ("lift_and_chorus_bars5_13", 5, 13),
            ("verse_bars14_21", 14, 21),
            ("prechorus_chorus_bars35_42", 35, 42),
        ],
    )
    heart_midi = analyze_song(
        "Heart_Straight_On_clean_D_full_MIDI",
        HEART_MIDI_FULL,
        [
            ("pre_solo_bars67_70", 67, 70),
            ("solo_bars71_74", 71, 74),
            ("post_solo_band_entry_bars75_82", 75, 82),
            ("verse_chorus_sample_bars15_24", 15, 24),
        ],
    )
    report = {
        "tubthumping_midi_clean_D": tub_midi,
        "tubthumping_mp3_bass_only_clean_D": tub_mp3,
        "heart_midi_clean_D": heart_midi,
    }
    out_path = OUT / "stage1_timeline_diagnosis.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for key, d in report.items():
        print(f"=== {key} ===")
        for k in (
            "tracks", "total_bars", "pitchwheel_events_total",
            "unique_guitar_bar_rhythms_across_active_bars",
            "mean_adjacent_bar_guitar_rhythm_jaccard",
            "mean_guitar_bass_step_jaccard",
            "mean_bass_on_kick_ratio",
            "guitar_dur_16th_histogram",
            "guitar_step7_15_16th_pickups",
            "guitar_step6_14_high_colour_16th_pings",
            "bass_step7_15_16th_approaches",
            "solo_dur_16th_histogram",
        ):
            print(f"  {k}: {d[k]}")
        for sname, sec in d["sections"].items():
            print(f"  -- {sname} (distinct G masks={sec['distinct_guitar_rhythm_masks_in_window']}, H masks={sec['distinct_hat_masks_in_window']}) --")
            for r in sec["timeline"]:
                extra = f" pings={r['guitar_single_note_pings']}" if r["guitar_single_note_pings"] else ""
                if r["solo_events"]:
                    extra += f" solo={r['solo_events']}"
                print(
                    f"    Bar {r['bar']:3d}: L={r['lead_grid']} | G={r['guitar_grid']} d={r['guitar_durs_16th']} "
                    f"| B={r['bass_grid']} | K={r['kick_grid']} | S={r['snare_grid']} | H={r['hat_grid']}{extra}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
