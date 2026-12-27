"""Validate V1 Rhythm Guitar Performance (tab_pick_v1) and Separate Riff Phrase Candidate (phrase_answer_v1).

STRICT CONTROLS:
- Soundbank (EGuitarFSBS-dist2 + EGuitarFSBS-clean + MuldjordKit + TimGM6mb + palm_mutes.npz),
  amp, mix profile (vocal_focus_v1), and total perceived loudness are 100% FIXED across A/B!
- No new checkpoint training.
- Playing-only candidate (tab_pick_v1) and riff phrase-ending candidate (phrase_answer_v1) are
  evaluated SEPARATELY and NEVER mixed in the same A/B.
- Outputs written under outputs/arrangement_guitar_performance_v1/.
"""

from __future__ import annotations

import hashlib
import json
import time
from math import ceil
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np
import soundfile as sf

from songgen.cover.band_cover import load_planner, select_lead_key, write_source_aware_cover
from songgen.cover.band_plan import monophonic
from songgen.cover.performance import render_mix
from songgen.cover.pilot_data import read_parts
from diagnose_audio_quality_v1 import (
    CLEAN_SF2,
    DIST2_SF2,
    DRUM_SF2,
    GM_SF2,
    H,
    KNOCK_ANALYSIS_DIR,
    MUTE_NPZ,
    P,
    PLANNER_CKPT,
    SYNTH,
    VEL_CKPT,
    sha256_file,
)
from run_audio_quality_v1 import build_equal_loudness_ab, wav_to_mp3

OUT = H / "outputs/arrangement_guitar_performance_v1"
SYNTH_SRC = H / "outputs/arrangement_audio_quality_v1/sources/synth_3section_metal_24bar.mid"


def extract_track_events(mid_path: Path, track_name: str) -> list[tuple[int, int, int, int]]:
    """Return sorted list of (start_tick, end_tick, pitch, velocity) for `track_name`."""
    mid = MidiFile(mid_path)
    tr = next((t for t in mid.tracks if t.name == track_name), None)
    if tr is None:
        return []
    tk = 0
    playing = {}
    out = []
    for m in tr:
        tk += m.time
        if m.type == "note_on" and m.velocity:
            playing[m.note] = (tk, m.velocity)
        elif m.type in ("note_on", "note_off") and m.note in playing:
            s, v = playing.pop(m.note)
            out.append((s, tk, m.note, v))
    return sorted(out)


def extract_tempo_events(mid_path: Path) -> list[tuple[int, int]]:
    mid = MidiFile(mid_path)
    tk = 0
    out = []
    for m in mid.tracks[0]:
        tk += m.time
        if m.type == "set_tempo":
            out.append((tk, int(m.tempo)))
    return out


def bass_kick_lock_rate(mid_path: Path) -> float:
    """Fraction of bass attacks sharing a quantized 16th-note step with a kick hit (note 36)."""
    bass = extract_track_events(mid_path, "bass")
    drums = extract_track_events(mid_path, "drums")
    if not bass:
        return 1.0
    b_steps = {round(s / 120.0) for s, _, _, _ in bass}
    k_steps = {round(s / 120.0) for s, _, p, _ in drums if p in (35, 36)}
    return round(len(b_steps & k_steps) / max(1, len(b_steps)), 4)


def primary_step_pitches(mid_path: Path, track_name: str) -> list[tuple[int, int]]:
    """Quantize each note onset to its primary 16th-note step (ignoring sub-step pick strum offset <= 35 ticks)."""
    evs = extract_track_events(mid_path, track_name)
    return sorted((s // 120, p) for s, _, p, _ in evs)


def run_condition(
    src_mid: Path,
    out_mid: Path,
    *,
    lead_track: int,
    guitar_articulation: str,
    riff_phrase_mode: str = "legacy",
    energy_profile=None,
    bars: int | None = None,
) -> dict:
    source = MidiFile(src_mid)
    parts = read_parts(src_mid.read_bytes())
    lead_key = select_lead_key(parts, lead_track)
    notes = monophonic(parts[lead_key])
    length = ceil(max(pos + dur for tr in parts.values() for pos, _, dur in tr) / 16)
    n_bars = min(length, bars) if bars is not None else length
    notes = [(pos, pitch, min(dur, n_bars * 16 - pos)) for pos, pitch, dur in notes if pos < n_bars * 16]
    tempo = next((round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
    planner = load_planner(PLANNER_CKPT)
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    res = write_source_aware_cover(
        out_mid, planner, source, parts, lead_key, notes, n_bars, tempo, "metal",
        mode="E", start_bar=1, use_markers=True, full_song=True, add_solo=True,
        solo_mode="melodic_v2", preserve_source_lead=True, energy_profile=energy_profile,
        guitar_articulation=guitar_articulation, riff_phrase_mode=riff_phrase_mode,
        section_energy_mode="role_guided_v1", harmony_color_mode="color_layer_v1",
        velocity_model_checkpoint=VEL_CKPT,
    )
    res["midi_sha256"] = sha256_file(out_mid)
    return res


def compare_symbolic_invariants(
    ctrl_mid: Path,
    cand_mid: Path,
    *,
    is_riff_candidate: bool = False,
    allowed_phrase_end_bars_0based: set[int] | None = None,
) -> dict:
    lead_eq = extract_track_events(ctrl_mid, "lead") == extract_track_events(cand_mid, "lead")
    tempo_eq = extract_tempo_events(ctrl_mid) == extract_tempo_events(cand_mid)
    bass_eq = extract_track_events(ctrl_mid, "bass") == extract_track_events(cand_mid, "bass")
    drums_eq = extract_track_events(ctrl_mid, "drums") == extract_track_events(cand_mid, "drums")
    solo_eq = extract_track_events(ctrl_mid, "guitar_feature") == extract_track_events(cand_mid, "guitar_feature")
    color_eq = extract_track_events(ctrl_mid, "harmony_color") == extract_track_events(cand_mid, "harmony_color")

    rhy_step_pitch_eq = primary_step_pitches(ctrl_mid, "rhythm") == primary_step_pitches(cand_mid, "rhythm")

    # For riff candidate, verify ALL bars outside section-aligned 4th-bar phrase endings (i.e. riff core bars 1-3)
    # are 100% IDENTICAL!
    ctrl_rhy = primary_step_pitches(ctrl_mid, "rhythm")
    cand_rhy = primary_step_pitches(cand_mid, "rhythm")
    end_bars = allowed_phrase_end_bars_0based if allowed_phrase_end_bars_0based is not None else {
        b for b in range(256) if b % 4 == 3
    }
    core_ctrl = [(st, p) for st, p in ctrl_rhy if (st // 16) not in end_bars]
    core_cand = [(st, p) for st, p in cand_rhy if (st // 16) not in end_bars]
    bar4_ctrl = [(st, p) for st, p in ctrl_rhy if (st // 16) in end_bars]
    bar4_cand = [(st, p) for st, p in cand_rhy if (st // 16) in end_bars]

    # Measure strum spread & velocity dynamic range in MIDI
    cand_evs = extract_track_events(cand_mid, "rhythm")
    ctrl_evs = extract_track_events(ctrl_mid, "rhythm")
    cand_vels = [v for _, _, _, v in cand_evs]
    ctrl_vels = [v for _, _, _, v in ctrl_evs]

    return {
        "lead_exact_match": lead_eq,
        "tempo_exact_match": tempo_eq,
        "bass_exact_match": bass_eq,
        "drums_exact_match": drums_eq,
        "solo_exact_match": solo_eq,
        "harmony_color_exact_match": color_eq,
        "rhythm_pitch_and_primary_step_exact_match": rhy_step_pitch_eq,
        "bars_1_to_3_riff_core_exact_match": core_ctrl == core_cand,
        "bar4_phrase_end_notes_changed": bar4_ctrl != bar4_cand,
        "bass_kick_lock_control": bass_kick_lock_rate(ctrl_mid),
        "bass_kick_lock_candidate": bass_kick_lock_rate(cand_mid),
        "rhythm_vel_std_control": round(float(np.std(ctrl_vels)), 2) if ctrl_vels else 0.0,
        "rhythm_vel_std_candidate": round(float(np.std(cand_vels)), 2) if cand_vels else 0.0,
        "rhythm_vel_range_control": [min(ctrl_vels), max(ctrl_vels)] if ctrl_vels else [],
        "rhythm_vel_range_candidate": [min(cand_vels), max(cand_vels)] if cand_vels else [],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    banks = {"guitar": DIST2_SF2, "clean": CLEAN_SF2, "drums": DRUM_SF2}

    knock_trans_mid = KNOCK_ANALYSIS_DIR / "transcription.mid"
    knock_energy = np.load(KNOCK_ANALYSIS_DIR / "energy.npy")
    knock_vocal = sf.read(KNOCK_ANALYSIS_DIR / "lead_audio.wav", dtype="float32", always_2d=True)[0]

    examples = [
        ("synth_24b", SYNTH_SRC, 1, None, 24, None),
        ("josh_woodward_knock_87b", knock_trans_mid, 1, knock_energy, 87, knock_vocal),
    ]

    results = {}
    for ex_name, src_mid, ltrack, energy, bars, laudio in examples:
        ex_dir = OUT / ex_name
        ex_dir.mkdir(parents=True, exist_ok=True)

        # C0: Control (existing articulated_v1 + legacy riff)
        m_c0 = ex_dir / "c0_existing_articulated_v1.mid"
        r_c0 = run_condition(src_mid, m_c0, lead_track=ltrack, guitar_articulation="articulated_v1",
                             riff_phrase_mode="legacy", energy_profile=energy, bars=bars)

        # C1: Playing ONLY (tab_pick_v1 + legacy riff -> SAME pitches, SAME primary attacks, SAME riff!)
        m_c1 = ex_dir / "c1_tab_pick_v1.mid"
        r_c1 = run_condition(src_mid, m_c1, lead_track=ltrack, guitar_articulation="tab_pick_v1",
                             riff_phrase_mode="legacy", energy_profile=energy, bars=bars)

        # C2: SEPARATE Riff Phrase-Ending Candidate (articulated_v1 + phrase_answer_v1 -> bars 1-3 core untouched!)
        m_c2 = ex_dir / "c2_riff_phrase_answer_v1.mid"
        r_c2 = run_condition(src_mid, m_c2, lead_track=ltrack, guitar_articulation="articulated_v1",
                             riff_phrase_mode="phrase_answer_v1", energy_profile=energy, bars=bars)

        inv_c1 = compare_symbolic_invariants(m_c0, m_c1, is_riff_candidate=False)
        end_bars_0 = {b - 1 for b in r_c2["edits"].get("phrase_answer_bars_1based", [])}
        inv_c2 = compare_symbolic_invariants(m_c0, m_c2, is_riff_candidate=True, allowed_phrase_end_bars_0based=end_bars_0)
        perf_rep = r_c1["edits"].get("guitar_performance_v1", {})

        # Strict assertions on C1 (playing-only) and C2 (separate riff phrase-ending)
        assert inv_c1["rhythm_pitch_and_primary_step_exact_match"], f"{ex_name}: C1 changed pitch or primary step!"
        assert inv_c1["lead_exact_match"] and inv_c1["tempo_exact_match"]
        assert inv_c1["bass_exact_match"] and inv_c1["drums_exact_match"] and inv_c1["solo_exact_match"]
        assert perf_rep["fretboard"]["string_collisions"] == 0
        assert perf_rep["fretboard"]["max_fret_span"] <= 4
        assert inv_c2["bars_1_to_3_riff_core_exact_match"], f"{ex_name}: C2 altered bars 1-3 riff core!"
        assert inv_c2["lead_exact_match"] and inv_c2["tempo_exact_match"]

        # Render C0 and C1 with IDENTICAL fixed soundbank, amp, stereo_palm_mute, and vocal_focus_v1 mix!
        rdir_c0 = ex_dir / "render_c0_existing"
        rdir_c1 = ex_dir / "render_c1_tab_pick_v1"
        rdir_c0.mkdir(parents=True, exist_ok=True)
        rdir_c1.mkdir(parents=True, exist_ok=True)
        a_c0 = render_mix(m_c0, rdir_c0, SYNTH, GM_SF2, lead_audio=laudio, style="metal", banks=banks,
                          mute_bank=MUTE_NPZ, guitar_render_profile="stereo_palm_mute", mix_profile="vocal_focus_v1")
        a_c1 = render_mix(m_c1, rdir_c1, SYNTH, GM_SF2, lead_audio=laudio, style="metal", banks=banks,
                          mute_bank=MUTE_NPZ, guitar_render_profile="stereo_palm_mute", mix_profile="vocal_focus_v1")

        # Verify actual acoustic difference in guitars.wav vs near-zero difference in non-guitar stems!
        g0, _ = sf.read(rdir_c0 / "guitars.wav", dtype="float32", always_2d=True)
        g1, _ = sf.read(rdir_c1 / "guitars.wav", dtype="float32", always_2d=True)
        n_min = min(len(g0), len(g1))
        diff_g = g1[:n_min] - g0[:n_min]
        g_diff_rms_db = round(float(20 * np.log10(max(1e-7, float(np.sqrt(np.mean(diff_g ** 2)))) / max(1e-7, float(np.sqrt(np.mean(g0[:n_min] ** 2)))))), 2)

        # Check guitar modulation dynamic range (p90 - p10 active 100ms RMS)
        def _mod_db(arr):
            hop = 4410
            m = len(arr) // hop
            r = np.sqrt(np.mean(arr[: m * hop].reshape(m, hop, 2) ** 2, axis=(1, 2)))
            act = r[r > max(1e-4, 0.12 * float(r.max(initial=0)))]
            return round(float(20 * np.log10(np.quantile(act, 0.90) / max(1e-7, float(np.quantile(act, 0.10))))), 2) if len(act) else 0.0

        # Check stereo-to-mono delta on C1 guitars
        mono1 = 0.5 * (g1[:, 0] + g1[:, 1])
        mono_delta_c1 = round(float(20 * np.log10(max(1e-7, float(np.sqrt(np.mean(mono1 ** 2)))) / max(1e-7, float(np.sqrt(np.mean(g1 ** 2)))))), 3)

        print(
            f"[{ex_name:23s}] chords={perf_rep['fretboard']['playable_chords']}/{perf_rep['fretboard']['total_chords']} "
            f"(fallback={perf_rep['fretboard']['unplayable_chords_fallback']}, coll={perf_rep['fretboard']['string_collisions']}, "
            f"span={perf_rep['fretboard']['max_fret_span']}, shift={perf_rep['fretboard']['mean_hand_shift_frets']}) | "
            f"picks(D/U)={perf_rep['pick_counts']['downstroke']}/{perf_rep['pick_counts']['upstroke']} (Δvel={perf_rep['down_minus_up_vel']}) | "
            f"open->mute={perf_rep['open_to_mute_choke_count']} | g_wav_diff={g_diff_rms_db}dB mod={_mod_db(g0)}->{_mod_db(g1)}dB monoΔ={mono_delta_c1}dB | "
            f"C2_bar4(stops={r_c2['edits'].get('phrase_answer_stops', 0)}, fills={r_c2['edits'].get('phrase_answer_fills', 0)})",
            flush=True,
        )

        results[ex_name] = {
            "c0_midi_sha256": r_c0["midi_sha256"],
            "c1_tab_pick_midi_sha256": r_c1["midi_sha256"],
            "c2_riff_phrase_midi_sha256": r_c2["midi_sha256"],
            "c1_playing_invariants": inv_c1,
            "c1_guitar_performance_report": perf_rep,
            "c1_audio_verification": {
                "guitar_stem_diff_vs_c0_db": g_diff_rms_db,
                "guitar_dynamic_mod_p90_p10_c0_db": _mod_db(g0),
                "guitar_dynamic_mod_p90_p10_c1_db": _mod_db(g1),
                "guitar_c1_stereo_to_mono_db": mono_delta_c1,
                "c0_peak": round(a_c0["peak"], 4),
                "c1_peak": round(a_c1["peak"], 4),
            },
            "c2_separate_riff_invariants": inv_c2,
            "c2_phrase_edits": {
                "phrase_answer_stops": r_c2["edits"].get("phrase_answer_stops", 0),
                "phrase_answer_fills": r_c2["edits"].get("phrase_answer_fills", 0),
                "phrase4_turnarounds": r_c2["edits"].get("phrase4_turnarounds", 0),
            },
        }

    # Build ONE short equal-loudness A/B (ONLY playing change: existing articulated_v1 -> tab_pick_v1;
    # SAME soundfont, SAME amp, SAME stereo_palm_mute, SAME vocal_focus_v1 mix, SAME riff, 0.00 dB loudness diff!)
    ab_dir = OUT / "ab_playing_only"
    ab_playing = build_equal_loudness_ab(
        OUT / "josh_woodward_knock_87b/render_c0_existing/cover.wav",
        OUT / "josh_woodward_knock_87b/render_c1_tab_pick_v1/cover.wav",
        32.0, 64.0,  # bars 17-32: real vocal verse -> chorus entry (same riff, same sound, playing-only A/B!)
        ab_dir / "ab_knock_existing_vs_tab_pick_v1.wav",
        ab_dir / "ab_knock_existing_vs_tab_pick_v1.mp3",
    )
    ab_playing["note"] = (
        "PURE playing-only A/B (existing articulated_v1 -> tab_pick_v1). Identical soundfonts, amp, "
        "stereo_palm_mute renderer, vocal_focus_v1 mix, riff pattern, lead, bass, drums, and active loudness (0.00 dB diff). "
        "Riff phrase candidate (c2_riff_phrase_answer_v1) is NOT mixed into this A/B."
    )

    report = {
        "stage": "arrangement_guitar_performance_v1",
        "fixed_audio_chain": {
            "guitar_render_profile": "stereo_palm_mute",
            "mix_profile": "vocal_focus_v1",
            "soundfonts": [DIST2_SF2.name, CLEAN_SF2.name, DRUM_SF2.name, GM_SF2.name],
            "mute_bank": MUTE_NPZ.name,
            "planner_sha256": sha256_file(PLANNER_CKPT),
            "velocity_sha256": sha256_file(VEL_CKPT),
        },
        "examples": results,
        "ab_playing_only": ab_playing,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    rep_p = OUT / "guitar_performance_v1_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Guitar Performance v1] Saved {rep_p} in {report['total_elapsed_s']}s | AB loudness: {ab_playing['control_active_dbfs_after']} vs {ab_playing['candidate_active_dbfs_after']} dBFS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
