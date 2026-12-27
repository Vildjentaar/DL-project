"""Stage 5 (arrangement_nightly_v1): Combined Candidate vs Control, Full Regression Suite,
1 Full-Song WAV/MP3 Demo (authorized CC-BY Knock), and 2 Equal-Loudness Short A/B Clips.

Strictly separates symbolic metrics from audio metrics; NEVER infers listening preference from numbers.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile, tempo2bpm

from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    active_rms_dbfs,
    apply_metal_amp_cab,
    export_metal_gtx_from_cover,
    mix_metal_gtx_into_cover,
    render_metal_gtx_sfz_di,
    wav_to_mp3,
)
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT = ROOT / "outputs/arrangement_nightly_v1/stage5_delivery"
OUT.mkdir(parents=True, exist_ok=True)

PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
VEL_V2 = ROOT / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"
VEL_V3 = ROOT / "outputs/arrangement_nightly_v1/stage3b_accent/role_velocity_v3_noleak_s42.pt"
V4_CKPT = ROOT / "outputs/arrangement_lead_harmony_v4/lead_harmony_v4.pt"
V7_CKPT = ROOT / "outputs/arrangement_lead_harmony_v7/checkpoints/V7_rank_plus_change_aux_s42.pt"

SYNTH_24 = ROOT / "outputs/arrangement_audio_quality_v1/sources/synth_3section_metal_24bar.mid"
SHORT_SYNTH = ROOT / "outputs/arrangement_nightly_v1/stage4_riff_energy_solo/synth_short_answer_8bar.mid"
LEAD_SYNTH = ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony/synthetic_v4_v7_check/synth_16bar_lead_only.mid"
KNOCK_MP3 = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\cover_audio_pilot\inputs\Josh_Woodward_Knock.mp3")
CACHE_DIR = ROOT / "outputs/full_song_demo/mp3_demo/_cache"

PITCH_MODEL = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\basic_pitch.onnx")
SEP_MODEL = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\955717e8-8726e21a.th")
FS_EXE = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe")
GM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-upstream\outputs\audit_deps\pretty_midi\TimGM6mb.sf2")
DRUM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2")
GTR_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2")
CLN_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2")
SFZ_PROG = ROOT / DEFAULT_METAL_GTX_SFZ


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cli(args: list[str]) -> None:
    r = subprocess.run([sys.executable, "-m", "songgen.cover.cover_song", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"CLI failed ({r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")


def make_equal_loudness_ab(
    wav_a: Path,
    wav_b: Path,
    out_wav: Path,
    out_mp3: Path,
    *,
    start_s: float,
    dur_s: float,
    gap_s: float = 1.2,
    target_dbfs: float = -15.0,
    label_a: str,
    label_b: str,
) -> dict:
    a, sr_a = sf.read(wav_a, dtype="float64", always_2d=True)
    b, sr_b = sf.read(wav_b, dtype="float64", always_2d=True)
    assert sr_a == sr_b == 44100
    s0 = int(round(start_s * sr_a))
    s1 = int(round((start_s + dur_s) * sr_a))
    seg_a = a[s0:s1].copy()
    seg_b = b[s0:s1].copy()
    n = min(len(seg_a), len(seg_b))
    seg_a, seg_b = seg_a[:n], seg_b[:n]

    # Short 20ms fade in/out to avoid click at slice edges
    fade = np.linspace(0.0, 1.0, int(0.02 * sr_a))[:, None]
    for seg in (seg_a, seg_b):
        seg[: len(fade)] *= fade
        seg[-len(fade) :] *= fade[::-1]

    rms_a = active_rms_dbfs(seg_a, sr_a)
    rms_b = active_rms_dbfs(seg_b, sr_a)
    ga = target_dbfs - rms_a
    gb = target_dbfs - rms_b
    seg_a *= 10.0 ** (ga / 20.0)
    seg_b *= 10.0 ** (gb / 20.0)

    # Shared headroom guard if either segment peaks > 0.94
    pk = max(float(np.max(np.abs(seg_a))), float(np.max(np.abs(seg_b))))
    extra = 0.0
    if pk > 0.94:
        sc = 0.94 / pk
        seg_a *= sc
        seg_b *= sc
        extra = float(20.0 * np.log10(sc))
        ga += extra
        gb += extra

    gap = np.zeros((int(round(gap_s * sr_a)), 2), dtype=np.float64)
    ab = np.vstack([seg_a, gap, seg_b]).astype(np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, ab, sr_a, subtype="PCM_24")
    wav_to_mp3(out_wav, out_mp3)

    dur_wav = sf.info(out_wav).duration
    # Verify MP3 openability via imageio_ffmpeg / soundfile (soundfile reads mp3 on libsndfile >=1.2)
    mp3_dur = sf.info(out_mp3).duration
    return {
        "wav_path": str(out_wav.resolve()),
        "mp3_path": str(out_mp3.resolve()),
        "excerpt_source_s": [start_s, start_s + n / sr_a],
        "timeline_s": {
            label_a: [0.0, round(n / sr_a, 3)],
            "gap": [round(n / sr_a, 3), round(n / sr_a + gap_s, 3)],
            label_b: [round(n / sr_a + gap_s, 3), round(2 * n / sr_a + gap_s, 3)],
        },
        "gain_db": {label_a: round(ga, 3), label_b: round(gb, 3)},
        "active_dbfs_after": {
            label_a: round(active_rms_dbfs(seg_a, sr_a), 2),
            label_b: round(active_rms_dbfs(seg_b, sr_a), 2),
        },
        "loudness_diff_db": round(abs(active_rms_dbfs(seg_a, sr_a) - active_rms_dbfs(seg_b, sr_a)), 3),
        "peak_linear": round(float(np.max(np.abs(ab))), 4),
        "clipped_samples": int(np.sum(np.abs(ab) >= 0.999)),
        "wav_duration_s": round(dur_wav, 3),
        "mp3_duration_s": round(mp3_dur, 3),
        "duration_diff_s": round(abs(dur_wav - mp3_dur), 3),
    }


def eval_motif_dev_combined() -> dict:
    """Symbolic evaluation of existing Control vs Nightly Combined Candidate on motif_dev 6 full songs."""
    from run_section_energy_eval_v1 import MOTIF_DEV_6
    from run_v3_symbolic_evaluation import symbolic_midi_check

    planner = band_cover.load_planner(PLANNER)
    rows = []
    for entry in MOTIF_DEV_6:
        mp = Path(entry["path"])
        raw = mp.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lead_key = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lead_key])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
        win_parts = sa.slice_parts(parts, 0, bars)
        src_counts = sa.bar_activity(win_parts, lead_key, bars)
        lead_bar_vels = extract_lead_bar_velocities(src_mid, lead_key, 1, bars)
        lead_onsets_bar = np.zeros(bars, dtype=int)
        for p, _, d in win_lead:
            if d > 0 and (p // 16) < bars:
                lead_onsets_bar[p // 16] += 1

        pair = {}
        for tag, cfg in [
            ("control", dict(guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
                             velocity_model_checkpoint=VEL_V2, busy_lead_velocity_cap=False)),
            ("combined_cand", dict(guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v2",
                                   velocity_model_checkpoint=VEL_V3, busy_lead_velocity_cap=True)),
        ]:
            mdir = OUT / "motif_dev_symbolic" / entry["tag"]
            mdir.mkdir(parents=True, exist_ok=True)
            mid_p = mdir / f"{tag}.mid"
            rep = band_cover.write_source_aware_cover(
                mid_p, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True,
                harmony_color_mode="color_layer_v1", **cfg,
            )
            sym = symbolic_midi_check(mid_p, mp, lead_key, 1, bars)
            # Extract rhythm/bass/kick steps & busy-lead rhythm velocity directly from generated MIDI
            m = MidiFile(mid_p)
            tpb = m.ticks_per_beat
            tps = tpb // 4
            rhy_st, bas_st, kck_st = set(), set(), set()
            rhy_att_bar = np.zeros(bars, dtype=float)
            back_bar = np.zeros(bars, dtype=float)
            busy_rhy_vels = []
            busy_lead_vels = []
            for tr in m.tracks:
                if tr.name not in ("rhythm", "bass", "drums"):
                    continue
                tk = 0
                for ev in tr:
                    tk += ev.time
                    if ev.type == "note_on" and ev.velocity > 0:
                        st = tk // tps
                        b = st // 16
                        if 0 <= b < bars:
                            back_bar[b] += 1.0
                            if tr.name == "rhythm":
                                if st not in rhy_st:
                                    rhy_att_bar[b] += 1.0
                                rhy_st.add(st)
                                if lead_onsets_bar[b] >= 5:
                                    busy_rhy_vels.append(float(ev.velocity))
                                    busy_lead_vels.append(float(lead_bar_vels[b]))
                            elif tr.name == "bass":
                                bas_st.add(st)
                            elif tr.name == "drums" and ev.note in (35, 36):
                                kck_st.add(st)
            act_corr = float(np.corrcoef(src_counts, back_bar)[0, 1]) if np.std(src_counts) > 1e-6 and np.std(back_bar) > 1e-6 else 0.0
            gb = 2 * len(rhy_st & bas_st) / max(1, len(rhy_st) + len(bas_st))
            bk = 2 * len(bas_st & kck_st) / max(1, len(bas_st) + len(kck_st))
            busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
            pair[tag] = {
                "lead_exact_match": sym["lead_exact_match"],
                "tempo_exact_match": sym["tempo_map_exact_match"],
                "overlaps": sym["same_pitch_overlaps_non_lead"],
                "dangling": sym["dangling_unclosed_notes"],
                "bar_activity_corr": round(act_corr, 4),
                "guitar_bass_lock": round(gb, 4),
                "bass_kick_lock": round(bk, 4),
                "busy_lead_rhy_attacks_per_bar": round(float(np.mean(rhy_att_bar[busy_bars])), 3) if busy_bars else None,
                "busy_lead_rhy_vel": round(float(np.mean(busy_rhy_vels)), 2) if busy_rhy_vels else None,
                "lead_vel": round(float(np.mean(busy_lead_vels)), 2) if busy_lead_vels else None,
                "rhy_below_lead": (float(np.mean(busy_rhy_vels)) < float(np.mean(busy_lead_vels))) if busy_rhy_vels else True,
            }
        rows.append({"song": entry.get("label") or entry["tag"], "bars": bars, **pair})

    def _mean(tag, key):
        vals = [r[tag][key] for r in rows if r[tag].get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "n_songs": len(rows),
        "all_lead_tempo_exact": all(r[t]["lead_exact_match"] and r[t]["tempo_exact_match"] for r in rows for t in ("control", "combined_cand")),
        "all_zero_overlaps_dangling": all(r[t]["overlaps"] == 0 and r[t]["dangling"] == 0 for r in rows for t in ("control", "combined_cand")),
        "control_rhy_below_lead_count": sum(1 for r in rows if r["control"]["rhy_below_lead"]),
        "combined_cand_rhy_below_lead_count": sum(1 for r in rows if r["combined_cand"]["rhy_below_lead"]),
        "avg": {
            t: {k: _mean(t, k) for k in ("bar_activity_corr", "guitar_bass_lock", "bass_kick_lock",
                                         "busy_lead_rhy_attacks_per_bar", "busy_lead_rhy_vel")}
            for t in ("control", "combined_cand")
        },
        "per_song": rows,
    }


def main() -> None:
    print("[Stage 5] 1. Running symbolic Control vs Combined Candidate on motif_dev (6 full songs)...")
    motif_sym = eval_motif_dev_combined()
    print("  motif_dev avg:", json.dumps(motif_sym["avg"], indent=2))
    print(f"  lead/tempo exact={motif_sym['all_lead_tempo_exact']} | rhy<lead: ctrl={motif_sym['control_rhy_below_lead_count']}/6 -> cand={motif_sym['combined_cand_rhy_below_lead_count']}/6")

    # 2. Authorized Full-Song CC-BY Knock: Control vs Combined Candidate (+ Metal GTX)
    print("[Stage 5] 2. Rendering Control & Combined Candidate on authorized CC-BY Josh_Woodward_Knock (86 bars)...")
    ctrl_knock_dir = OUT / "knock_control"
    cand_knock_dir = OUT / "knock_combined_cand"
    common_knock = [
        str(KNOCK_MP3), str(PLANNER), "-",
    ]
    shared_audio = [
        "--style", "metal", "--arrangement-mode", "E", "--chord-mode", "bass_only",
        "--solo-mode", "melodic_v2", "--full-song", "--add-solo",
        "--harmony-color-mode", "color_layer_v1",
        "--cache-dir", str(CACHE_DIR),
        "--pitch-model", str(PITCH_MODEL), "--separator-model", str(SEP_MODEL),
        "--synth", str(FS_EXE), "--soundfont", str(GM_SF),
        "--guitar-bank", str(GTR_SF), "--clean-bank", str(CLN_SF), "--drum-bank", str(DRUM_SF),
        "--mix-profile", "vocal_focus_v1", "--mp3",
    ]
    run_cli([
        *common_knock, str(ctrl_knock_dir), *shared_audio,
        "--guitar-articulation", "articulated_v1",
        "--section-energy-mode", "role_guided_v1",
        "--velocity-model-checkpoint", str(VEL_V2),
    ])
    run_cli([
        *common_knock, str(cand_knock_dir), *shared_audio,
        "--guitar-articulation", "tab_pick_v1",
        "--section-energy-mode", "role_guided_v2",
        "--velocity-model-checkpoint", str(VEL_V3),
        "--busy-lead-velocity-cap",
        "--export-metal-gtx",
    ])
    # Run modular Metal GTX SFZ DI -> amp/cab -> mix/MP3 for Combined Candidate full-song demo
    di_k = cand_knock_dir / "metal_gtx_rhythm_di.wav"
    amp_k = cand_knock_dir / "metal_gtx_rhythm_amp.wav"
    demo_wav = OUT / "demo_knock_combined_metal_gtx.wav"
    demo_mp3 = OUT / "demo_knock_combined_metal_gtx.mp3"
    di_k_stats = render_metal_gtx_sfz_di(cand_knock_dir / "cover_metal_gtx_rhythm.mid", SFZ_PROG, di_k, stereo_double=True)
    amp_k_stats = apply_metal_amp_cab(di_k, amp_k)
    mix_k_stats = mix_metal_gtx_into_cover(
        cand_knock_dir, amp_k, demo_wav, output_mp3=demo_mp3, mix_profile="vocal_focus_v1", has_real_vocal=True
    )
    cand_knock_rep = json.loads((cand_knock_dir / "cover.json").read_text(encoding="utf-8"))
    ctrl_knock_rep = json.loads((ctrl_knock_dir / "cover.json").read_text(encoding="utf-8"))

    # A/B 1: Knock bars 17-32 (32.0 - 64.0s): Existing Control (SoundFont) vs Combined Candidate (Metal GTX)
    ab1 = make_equal_loudness_ab(
        ctrl_knock_dir / "cover.wav",
        demo_wav,
        OUT / "ab1_knock_ctrl_vs_cand_metal_gtx.wav",
        OUT / "ab1_knock_ctrl_vs_cand_metal_gtx.mp3",
        start_s=32.0, dur_s=32.0, target_dbfs=-15.0,
        label_a="existing_control_soundfont",
        label_b="combined_candidate_metal_gtx",
    )

    # 3. A/B 2: Original 24-bar synthetic metal piece — FIXED Metal GTX timbre, isolating ONLY riff legacy vs phrase_answer_v2!
    print("[Stage 5] 3. Rendering isolated Riff A/B (legacy vs phrase_answer_v2) under FIXED Metal GTX timbre on synth_24...")
    s_leg_dir = OUT / "synth24_riff_legacy"
    s_p2_dir = OUT / "synth24_riff_phrase_v2"
    synth_shared = [
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo",
        "--guitar-articulation", "tab_pick_v1",
        "--section-energy-mode", "role_guided_v2",
        "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(VEL_V3),
        "--busy-lead-velocity-cap",
        "--export-metal-gtx",
        "--synth", str(FS_EXE), "--soundfont", str(GM_SF),
        "--guitar-bank", str(GTR_SF), "--clean-bank", str(CLN_SF), "--drum-bank", str(DRUM_SF),
        "--mix-profile", "vocal_focus_v1",
    ]
    run_cli([str(SYNTH_24), str(PLANNER), "-", str(s_leg_dir), *synth_shared, "--riff-phrase-mode", "legacy"])
    run_cli([str(SYNTH_24), str(PLANNER), "-", str(s_p2_dir), *synth_shared, "--riff-phrase-mode", "phrase_answer_v2"])

    for d in (s_leg_dir, s_p2_dir):
        di_s = d / "metal_gtx_rhythm_di.wav"
        amp_s = d / "metal_gtx_rhythm_amp.wav"
        render_metal_gtx_sfz_di(d / "cover_metal_gtx_rhythm.mid", SFZ_PROG, di_s, stereo_double=True)
        apply_metal_amp_cab(di_s, amp_s)
        mix_metal_gtx_into_cover(d, amp_s, d / "cover_metal_gtx.wav", mix_profile="vocal_focus_v1", has_real_vocal=False)

    ab2 = make_equal_loudness_ab(
        s_leg_dir / "cover_metal_gtx.wav",
        s_p2_dir / "cover_metal_gtx.wav",
        OUT / "ab2_synth24_riff_legacy_vs_phrase_v2_metal_gtx.wav",
        OUT / "ab2_synth24_riff_legacy_vs_phrase_v2_metal_gtx.mp3",
        start_s=0.0, dur_s=30.0, target_dbfs=-15.0,
        label_a="riff_legacy_metal_gtx",
        label_b="riff_phrase_answer_v2_metal_gtx",
    )

    # 4. Full Regression Checks: --midi-only, multi-track vs lead-only V4+V7 isolation, cover.json weight hashes
    print("[Stage 5] 4. Running CLI regressions (--midi-only, multi-track vs lead-only V4+V7 isolation)...")
    reg_midi_only = OUT / "reg_midi_only"
    run_cli([
        str(SYNTH_24), str(PLANNER), "-", str(reg_midi_only),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--guitar-articulation", "tab_pick_v1",
        "--section-energy-mode", "role_guided_v2", "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(VEL_V3), "--busy-lead-velocity-cap",
        "--export-metal-gtx", "--midi-only",
    ])
    reg_lead_only = OUT / "reg_lead_only_v4_v7"
    run_cli([
        str(LEAD_SYNTH), str(PLANNER), "-", str(reg_lead_only),
        "--style", "metal", "--arrangement-mode", "E", "--full-song",
        "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(V4_CKPT),
        "--silent-reranker-checkpoint", str(V7_CKPT),
        "--midi-only",
    ])
    rep_mo = json.loads((reg_midi_only / "cover.json").read_text(encoding="utf-8"))
    rep_lo = json.loads((reg_lead_only / "cover.json").read_text(encoding="utf-8"))

    regressions = {
        "midi_only_ok": (reg_midi_only / "cover.mid").is_file() and not (reg_midi_only / "cover.wav").is_file(),
        "midi_only_metal_gtx_exported": bool(rep_mo.get("metal_gtx_export", {}).get("musical_notes_exact_match")),
        "multitrack_does_not_load_lead_harmony_or_v7": (
            rep_mo["weights_loaded"]["lead_harmony"] is None and rep_mo["weights_loaded"]["silent_reranker"] is None
        ),
        "multitrack_logged_hashes": {
            "band_planner": rep_mo["weights_loaded"]["band_planner"]["sha256"],
            "velocity_model": rep_mo["weights_loaded"]["velocity_model"]["sha256"],
        },
        "lead_only_v4_v7_loaded_hashes": {
            "lead_harmony": rep_lo["weights_loaded"]["lead_harmony"]["sha256"],
            "silent_reranker": rep_lo["weights_loaded"]["silent_reranker"]["sha256"],
        },
        "lead_only_v7_changed_outside_silent_bars": rep_lo["silent_reranker_v7"]["changed_outside_silent_bars"],
        "knock_metal_gtx_exact_notes": cand_knock_rep["metal_gtx_export"]["musical_notes_exact_match"],
        "knock_metal_gtx_exact_tempo": cand_knock_rep["metal_gtx_export"]["tempo_events_exact_match"],
        "knock_metal_gtx_keyswitches_before_attack": cand_knock_rep["metal_gtx_export"]["keyswitches_before_chord_attack"],
        "knock_demo_wav_mp3_dur_diff_s": round(abs(sf.info(demo_wav).duration - sf.info(demo_mp3).duration), 3),
        "knock_demo_clipped_samples": mix_k_stats["clipped_samples"],
    }

    report = {
        "symbolic_motif_dev_6songs": motif_sym,
        "knock_full_song_demo": {
            "control_cover_wav": str((ctrl_knock_dir / "cover.wav").resolve()),
            "control_weights": ctrl_knock_rep["weights_loaded"],
            "candidate_weights": cand_knock_rep["weights_loaded"],
            "candidate_metal_gtx_export": cand_knock_rep["metal_gtx_export"],
            "candidate_metal_gtx_di": di_k_stats,
            "candidate_metal_gtx_amp_cab": amp_k_stats,
            "candidate_metal_gtx_mix": mix_k_stats,
        },
        "ab1_knock_ctrl_vs_cand_metal_gtx": ab1,
        "ab2_synth24_riff_legacy_vs_phrase_v2_metal_gtx": ab2,
        "regressions": regressions,
    }
    (OUT / "stage5_delivery_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Stage 5] Regressions:", json.dumps(regressions, indent=2))
    print("[Stage 5] AB1:", json.dumps(ab1, indent=2))
    print("[Stage 5] AB2:", json.dumps(ab2, indent=2))
    print(f"[Stage 5] Saved full delivery report to {OUT / 'stage5_delivery_report.json'}")


if __name__ == "__main__":
    main()
