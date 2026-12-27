"""Stage 4: Symbolic & audio verification, 2-part riff analysis, single timbre experiment on identical Mode E MIDI, and Warriors real-MP3 functional smoke test."""

from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import Message, MetaMessage, MidiFile, MidiTrack

import diagnose_stage1_musicality as diag1
import render_listening_pack as rl
from run_stage2_riff_and_band_lock import make_ab_clip, run_cover_ps1, wav_to_mp3
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.character import track_pitch_events
from songgen.cover.performance import midi_tick_seconds, render_mix
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
AUDIT_DEPS = P / "DL-project-upstream" / "outputs" / "audit_deps"

RC_OUT = H / "outputs" / "arrangement_musicality_v1"
S2_DIR = RC_OUT / "stage2_riff_lock"
S3_DIR = RC_OUT / "stage3_solo"
OUT = RC_OUT / "stage4_verify"

SYNTH = M / r"listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
FONT = AUDIT_DEPS / r"pretty_midi\TimGM6mb.sf2"
DIST_BANK = M / r"audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2"
CLEAN_BANK = M / r"audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2"
DRUM_BANK = M / r"audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2"
MUTE_BANK = M / r"guitar_techs\palm_mutes.npz"
LEAD_BANK = M / r"guitar_techs\lead_vibrato_di.npz"

TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
HEART_MID = P / r"data\data\Heart\Straight_On.mid"
WARRIORS_MP3 = P / "1_Imagine_Dragons_-_Warriors_Official-1466_(mp3.pm).mp3"

OLD_TUB_MID = H / "outputs/full_song_demo/midi_demo/clean_D_full/clean_D_full.mid"
OLD_TUB_MP3_MID = H / "outputs/release_candidate_local/stage2_runs/tubthumping_auto_bass_only/cover.mid"
OLD_HEART_MID = H / "outputs/release_candidate_local/full_midi_second_song/clean_D_full/clean_D_full.mid"


def symbolic_and_audio_check(gen_mid_path: Path, gen_wav_path: Path, src_mid_path: Path | None, lead_track: int | None) -> dict:
    gen = MidiFile(gen_mid_path)
    tpb = gen.ticks_per_beat
    max_tick = max(sum(m.time for m in tr) for tr in gen.tracks)
    total_bars = int(round(max_tick / (4 * tpb)))

    dangling_notes = 0
    same_pitch_overlaps = 0
    past_end_notes = 0
    final_pitchwheel_by_track: dict[str, int] = {}

    lead_bars_active = set()
    solo_bars_active = set()

    for tr in gen.tracks[1:]:
        name = tr.name or "unnamed"
        tick = 0
        active: dict[int, int] = {}
        last_pw = 0
        for m in tr:
            tick += m.time
            if m.type == "pitchwheel":
                last_pw = m.pitch
            elif m.type == "note_on" and m.velocity > 0:
                b = int(tick // (4 * tpb)) + 1
                if name == "lead":
                    lead_bars_active.add(b)
                elif name == "guitar_feature":
                    solo_bars_active.add(b)
                if m.note in active:
                    if name != "lead":
                        same_pitch_overlaps += 1
                active[m.note] = tick
                if tick >= max_tick:
                    past_end_notes += 1
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                active.pop(m.note, None)
        if name != "lead":
            dangling_notes += len(active)
        final_pitchwheel_by_track[name] = last_pw

    lead_match = None
    tempo_match = None
    if src_mid_path is not None and lead_track is not None:
        src_mid = MidiFile(src_mid_path)
        parts = read_parts(src_mid_path.read_bytes())
        lk = band_cover.select_lead_key(parts, lead_track)
        limit = total_bars * 4 * src_mid.ticks_per_beat
        src_lead = sorted(
            (s_on, min(s_off, limit), p, v)
            for s_on, s_off, p, v in track_pitch_events(src_mid, lk)
            if 0 <= s_on < limit and s_off > s_on
        )
        gen_lead_idx = next(i for i, t in enumerate(gen.tracks) if t.name == "lead")
        gen_lead = sorted(track_pitch_events(gen, (gen_lead_idx, sa.ALL_CHANNELS["lead"], lk[2], "lead")))
        lead_match = src_lead == gen_lead

        def tempos(mf: MidiFile):
            out, tk = [], 0
            for msg in mf.merged_track:
                tk += msg.time
                if msg.type == "set_tempo" and tk < limit:
                    out.append((tk, msg.tempo))
            return out

        tempo_match = tempos(src_mid) == tempos(gen)

    x, sr = sf.read(gen_wav_path, dtype="float64", always_2d=True)
    peak = float(np.max(np.abs(x)))
    clipped = int(np.sum(np.abs(x) >= 0.999))
    return {
        "bars": total_bars,
        "lead_exact_match": lead_match,
        "tempo_map_exact_match": tempo_match,
        "dangling_unclosed_notes": dangling_notes,
        "same_pitch_overlaps_non_lead": same_pitch_overlaps,
        "past_end_notes": past_end_notes,
        "final_pitchwheel_by_track": final_pitchwheel_by_track,
        "solo_bars_one_based": sorted(solo_bars_active),
        "solo_lead_overlap_bars": sorted(solo_bars_active & lead_bars_active),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
        "integrated_lufs": round(rl.lufs(x), 2),
        "duration_s": round(len(x) / sr, 2),
    }


def riff_identity_and_variation_metrics(mid_path: Path, example_bars_1based: tuple[int, int]) -> dict:
    """Separately measure (1) core rhythmic identity retention across 2-bar returns and (2) answer/ending variation."""
    tpb, total_bars, grid = diag1.parse_bar_grid(mid_path)
    NAMES = diag1.NAMES

    first_half_masks = {}
    second_half_Signature = {}
    for b in range(1, total_bars + 1):
        g_ev = grid["rhythm"].get(b, [])
        b_ev = grid["bass"].get(b, [])
        g_steps = {st for st, _, _, _ in g_ev}
        first_half_masks[b] = {s for s in g_steps if s < 8}
        # Signature of second half includes steps + max dur at each step + bass tail steps
        g_tail = tuple(sorted((st, max(d for s2, d, _, _ in g_ev if s2 == st)) for st in g_steps if st >= 8))
        b_tail = tuple(sorted(st for st, _, _, _ in b_ev if st >= 8))
        second_half_Signature[b] = (g_tail, b_tail)

    # Compare bar b vs bar b+2 within active spans (where both bars have >=2 guitar attacks)
    core_jaccards = []
    odd_even_answer_varied = []
    phrase4_varied = []
    for b in range(1, total_bars - 1):
        m1, m3 = first_half_masks.get(b, set()), first_half_masks.get(b + 2, set())
        if len(m1) >= 1 and len(m3) >= 1:
            core_jaccards.append(len(m1 & m3) / len(m1 | m3))
        if b % 2 == 1 and first_half_masks.get(b) and first_half_masks.get(b + 1):
            # Does Bar B (b+1) keep Bar A's core while varying the second-half answer?
            odd_even_answer_varied.append(second_half_Signature[b] != second_half_Signature[b + 1])
        if b % 4 == 1 and b + 3 <= total_bars and first_half_masks.get(b) and first_half_masks.get(b + 3):
            phrase4_varied.append(second_half_Signature[b] != second_half_Signature[b + 3])

    # Concrete 2-bar event example
    b0, b1 = example_bars_1based
    example = []
    for b in range(b0, b1 + 1):
        g_by_st = defaultdict(list)
        for st, dur, p, v in grid["rhythm"].get(b, []):
            g_by_st[st].append((p, dur, v))
        g_desc = [
            f"s{st}:{'mute' if len(ns)<=2 and max(d for _,d,_ in ns)<=1 else 'open/sus'}({len(ns)}n,d={max(d for _,d,_ in ns)},v={max(v for _,_,v in ns)})"
            for st, ns in sorted(g_by_st.items())
        ]
        b_desc = [f"s{st}:{NAMES[p%12]}{p//12-1}(d={dur})" for st, dur, p, _ in sorted(grid["bass"].get(b, []))]
        k_steps = sorted({st for st, _, p, _ in grid["drums"].get(b, []) if p in diag1.GM_KICK})
        sn_steps = sorted({st for st, _, p, _ in grid["drums"].get(b, []) if p in diag1.GM_SNARE})
        example.append({
            "bar": b,
            "guitar_grid": diag1.step_mask_str(set(g_by_st.keys()), "G"),
            "guitar_events": g_desc,
            "bass_events": b_desc,
            "kick_steps": k_steps,
            "snare_steps": sn_steps,
        })

    return {
        "core_first_half_2bar_return_jaccard": round(float(np.mean(core_jaccards)), 3) if core_jaccards else 0.0,
        "barA_to_barB_second_half_variation_rate": round(float(np.mean(odd_even_answer_varied)), 3) if odd_even_answer_varied else 0.0,
        "phrase_bar1_to_bar4_turnaround_variation_rate": round(float(np.mean(phrase4_varied)), 3) if phrase4_varied else 0.0,
        "two_bar_event_example": example,
    }


def split_same_midi_for_timbre_render(src_mode_e_mid: Path, dst_mid: Path) -> dict:
    """Keep 100% identical musical events (pitch, step, duration, velocity) while routing muted vs open guitar
    into stereo L/R tracks (`guitar_open_L/R`, `guitar_muted_L/R`) so `render_mix` can apply `palm_mutes.npz`."""
    mid = MidiFile(src_mode_e_mid)
    tpb = mid.ticks_per_beat
    max_tick = max(sum(m.time for m in tr) for tr in mid.tracks)
    r_idx, r_tr = next((i, t) for i, t in enumerate(mid.tracks) if t.name == "rhythm")

    # Parse exact note intervals on rhythm track
    notes = []
    tick = 0
    active: dict[int, tuple[int, int]] = {}
    for m in r_tr:
        tick += m.time
        if m.type == "note_on" and m.velocity > 0:
            active[m.note] = (tick, m.velocity)
        elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
            if m.note in active:
                st, vel = active.pop(m.note)
                notes.append((st, tick, m.note, vel))

    # Group simultaneous chord notes (within 20 ticks physical strum window)
    notes.sort(key=lambda x: (x[0], x[2]))
    groups: list[list[tuple[int, int, int, int]]] = []
    for n in notes:
        if groups and abs(n[0] - groups[-1][0][0]) <= max(15, tpb // 20):
            groups[-1].append(n)
        else:
            groups.append([n])

    open_l, open_r, mute_l, mute_r = [], [], [], []
    detune_delay = max(2, int(round(tpb * 0.014)))  # ~8 ms stereo double-track offset on R channel
    for g in groups:
        max_dur = max(e - s for s, e, _, _ in g)
        # Muted hits in Mode E are <= 2-note dyads with gated duration (< 0.42 beat)
        is_mute = (len(g) <= 2) and (max_dur <= int(tpb * 0.42))
        for s, e, p, v in g:
            if is_mute:
                mute_l.append((s, e, p, v))
                mute_r.append((min(max_tick - 2, s + detune_delay), min(max_tick, e + detune_delay), p, max(36, v - 4)))
            else:
                open_l.append((s, e, p, v))
                open_r.append((min(max_tick - 2, s + detune_delay), min(max_tick, e + detune_delay), p, max(40, v - 5)))

    def build_lane(name: str, ch: int, prog: int, pan: int, evs: list[tuple[int, int, int, int]]) -> MidiTrack:
        tr = MidiTrack()
        tr.name = name
        tr.append(Message("program_change", channel=ch, program=prog, time=0))
        tr.append(Message("control_change", channel=ch, control=10, value=pan, time=0))
        tl = []
        next_st: dict[int, int] = {}
        for s, e, p, v in reversed(sorted(evs, key=lambda x: (x[0], x[2]))):
            end_c = min(e, next_st.get(p, max_tick), max_tick)
            if end_c > s:
                tl.append((s, 2, Message("note_on", channel=ch, note=p, velocity=v)))
                tl.append((end_c, 0, Message("note_off", channel=ch, note=p, velocity=0)))
                next_st[p] = s
        clk = 0
        for tk, _, msg in sorted(tl, key=lambda x: (x[0], x[1])):
            tr.append(msg.copy(time=max(0, tk - clk)))
            clk = max(clk, tk)
        tr.append(MetaMessage("end_of_track", time=max(0, max_tick - clk)))
        return tr

    out = MidiFile(ticks_per_beat=tpb)
    for idx, tr in enumerate(mid.tracks):
        if idx == r_idx:
            continue
        out.tracks.append(tr)
    for lname, ch, prg, pan, evs in [
        ("guitar_open_L", 1, 30, 30, open_l),
        ("guitar_open_R", 4, 30, 98, open_r),
        ("guitar_muted_L", 5, 28, 32, mute_l),
        ("guitar_muted_R", 6, 28, 96, mute_r),
    ]:
        if evs:
            out.tracks.append(build_lane(lname, ch, prg, pan, evs))
    dst_mid.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst_mid)

    orig_set = {(round(s / (tpb / 4)), p) for s, _, p, _ in notes}
    left_set = {(round(s / (tpb / 4)), p) for s, _, p, _ in open_l + mute_l}
    return {
        "identical_note_step_pitch_set": orig_set == left_set,
        "original_rhythm_notes": len(notes),
        "open_notes_per_side": len(open_l),
        "muted_notes_per_side": len(mute_l),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    tub_e_dir = S3_DIR / "tubthumping_modeE_phrased_solo"
    heart_e_dir = S3_DIR / "heart_modeE_phrased_solo"
    tub_mp3_e_dir = S2_DIR / "tubthumping_mp3_bass_only_modeE"

    # 1. Symbolic & Audio Verification
    print("[Stage4] Running symbolic & audio verification ...")
    sym_checks = {
        "tubthumping_full_midi_modeE_phrased": symbolic_and_audio_check(tub_e_dir / "cover.mid", tub_e_dir / "cover.wav", TUB_MID, 6),
        "heart_full_midi_modeE_phrased": symbolic_and_audio_check(heart_e_dir / "cover.mid", heart_e_dir / "cover.wav", HEART_MID, 5),
        "tubthumping_mp3_bass_only_modeE": symbolic_and_audio_check(tub_mp3_e_dir / "cover.mid", tub_mp3_e_dir / "cover.wav", None, None),
    }
    for k, v in sym_checks.items():
        print(f"  {k}: {v}")
        assert v["dangling_unclosed_notes"] == 0, f"{k}: dangling notes!"
        assert v["same_pitch_overlaps_non_lead"] == 0, f"{k}: overlaps!"
        assert v["clipped_samples"] == 0, f"{k}: clipped!"
        assert not v["solo_lead_overlap_bars"], f"{k}: solo overlapped lead!"
        if v["lead_exact_match"] is not None:
            assert v["lead_exact_match"], f"{k}: lead mismatch!"
            assert v["tempo_map_exact_match"], f"{k}: tempo mismatch!"

    # 2. Separate Riff Identity vs Answer/Turnaround Variation Analysis
    print("[Stage4] Running riff identity vs variation analysis ...")
    riff_report = {
        "tubthumping_mp3_old_cleanD": riff_identity_and_variation_metrics(OLD_TUB_MP3_MID, (8, 9)),
        "tubthumping_mp3_new_modeE": riff_identity_and_variation_metrics(tub_mp3_e_dir / "cover.mid", (8, 9)),
        "tubthumping_midi_old_cleanD": riff_identity_and_variation_metrics(OLD_TUB_MID, (8, 9)),
        "tubthumping_midi_new_modeE": riff_identity_and_variation_metrics(tub_e_dir / "cover.mid", (8, 9)),
        "heart_midi_old_cleanD": riff_identity_and_variation_metrics(OLD_HEART_MID, (67, 68)),
        "heart_midi_new_modeE": riff_identity_and_variation_metrics(heart_e_dir / "cover.mid", (67, 68)),
    }

    # 3. Single Timbre Experiment on Identical New Mode E MIDI (Tubthumping)
    print("[Stage4] Running single timbre experiment on identical Tubthumping Mode E MIDI ...")
    timbre_dir = OUT / "timbre_tubthumping_recorded_mutes_and_stereo"
    timbre_mid = timbre_dir / "cover_same_notes_stereo_lanes.mid"
    split_check = split_same_midi_for_timbre_render(tub_e_dir / "cover.mid", timbre_mid)
    assert split_check["identical_note_step_pitch_set"], f"Timbre MIDI altered notes: {split_check}"
    banks = {"guitar": DIST_BANK, "clean": CLEAN_BANK, "drums": DRUM_BANK}
    timbre_render = render_mix(
        timbre_mid, timbre_dir, SYNTH, FONT, style="metal", banks=banks,
        mute_bank=MUTE_BANK, lead_bank=LEAD_BANK,
    )
    wav_to_mp3(timbre_dir / "cover.wav", timbre_dir / "cover.mp3")
    tub_mid_obj = MidiFile(tub_e_dir / "cover.mid")
    sec_map = midi_tick_seconds(tub_mid_obj)
    tpb = tub_mid_obj.ticks_per_beat
    ab_timbre = make_ab_clip(
        tub_e_dir / "cover.wav",
        timbre_dir / "cover.wav",
        "modeE_standard_sf2_render",
        "modeE_same_midi_stereo_plus_recorded_palm_mutes",
        float(sec_map[4 * 4 * tpb]),
        float(sec_map[16 * 4 * tpb]),
        OUT / "stage4_ab_timbre_tubthumping_bars5_16_sf2_vs_recorded_mutes",
    )

    # 4. End-to-End Functional Check on Warriors Real MP3 (Mode E + bass_only + timing_v2)
    print("[Stage4] Running Warriors real-MP3 functional smoke check (Mode E + bass_only + timing_v2) ...")
    warriors_dir = OUT / "warriors_mp3_modeE_bass_only"
    dt_w = run_cover_ps1(WARRIORS_MP3, warriors_dir, mode="E", chord_mode="bass_only", solo_mode="phrased", add_solo=True)
    w_json = json.loads((warriors_dir / "cover.json").read_text(encoding="utf-8"))
    w_sa = w_json["source_analysis"]
    w_td = w_sa.get("timing_diagnostics") or {}
    w_sym = symbolic_and_audio_check(warriors_dir / "cover.mid", warriors_dir / "cover.wav", None, None)
    warriors_check = {
        "elapsed_s": round(dt_w, 2),
        "arrangement_mode": w_json["arrangement_mode"],
        "chord_mode": w_sa.get("chord_mode"),
        "bars": w_json["bars"],
        "median_bpm": w_sa.get("median_bpm"),
        "first_downbeat_seconds": w_sa.get("first_downbeat_seconds"),
        "leading_pickup_detected": w_td.get("leading_pickup_detected"),
        "vocal_backing_balance": (w_json.get("audio") or {}).get("vocal_backing_balance"),
        "lead_audio_preserved": w_sa.get("lead_audio_preserved"),
        "solo_window_one_based": w_json.get("solo_window_one_based"),
        "weights_loaded_sha256": {k: v.get("sha256") for k, v in w_json["weights_loaded"].items() if v},
        "cache_hit": w_sa.get("cache_hit"),
        "playable_mp3": (warriors_dir / "cover.mp3").is_file() and sf.info(warriors_dir / "cover.mp3").frames > 0,
        "symbolic_and_audio_qc": w_sym,
    }
    print("  Warriors check:", warriors_check)

    full_report = {
        "symbolic_and_audio_verification": sym_checks,
        "riff_identity_vs_variation": riff_report,
        "timbre_experiment_same_midi": {
            "midi_split_verification": split_check,
            "render_meta": timbre_render,
            "ab_clip": ab_timbre,
        },
        "warriors_real_mp3_functional_smoke_check": warriors_check,
    }
    out_json = OUT / "stage4_verification_report.json"
    out_json.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage4] Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
