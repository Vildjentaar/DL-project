"""Stage 5 (arrangement_nightly_v2): Combined Nightly v2 Candidate vs Control A & Control B,
2 Short Equal-Loudness Comparisons, 1 Original 40-Bar Full-Band Demo (NO Knock as main demo!),
Full Regressions, and Complete SHA-256 File & Checkpoint Inventory.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from io import BytesIO
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile, tempo2bpm
from scipy.signal import resample_poly

from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    active_rms_dbfs,
    apply_metal_amp_cab,
    export_metal_gtx_rhythm,
    mix_metal_gtx_into_cover,
    render_metal_gtx_sfz_di,
    wav_to_mp3,
)
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import extract_lead_bar_velocities

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT = ROOT / "outputs/arrangement_nightly_v2/stage5_delivery"
OUT.mkdir(parents=True, exist_ok=True)

PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
VEL_V2 = ROOT / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"
VEL_V3 = ROOT / "outputs/arrangement_nightly_v1/stage3b_accent/role_velocity_v3_noleak_s42.pt"
VEL_V4_MOD = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
V4_CKPT = ROOT / "outputs/arrangement_lead_harmony_v4/lead_harmony_v4.pt"
V7_AUX = ROOT / "outputs/arrangement_lead_harmony_v7/checkpoints/V7_rank_plus_change_aux_s42.pt"

SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"
LEAD_SYNTH = ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony/synthetic_v4_v7_check/synth_16bar_lead_only.mid"
SFZ_AMP_REF = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/parity_audit/sforzando_amp.wav"
OFF_AMP_V2 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/parity_audit/offline_v2_amp.wav"
STAGE1_JSON = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/stage1_metal_gtx_report.json"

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


def _load_44k(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float64", always_2d=True)
    if sr != 44100:
        g = gcd(sr, 44100)
        x = resample_poly(x, 44100 // g, sr // g, axis=0)
    return x


def make_equal_loudness_ab(
    wav_a: Path,
    wav_b: Path,
    out_wav: Path,
    out_mp3: Path,
    *,
    start_a_s: float,
    start_b_s: float,
    dur_s: float,
    gap_s: float = 1.2,
    target_dbfs: float = -15.0,
    label_a: str,
    label_b: str,
) -> dict:
    sr = 44100
    a = _load_44k(wav_a)
    b = _load_44k(wav_b)
    seg_a = a[int(round(start_a_s * sr)) : int(round((start_a_s + dur_s) * sr))].copy()
    seg_b = b[int(round(start_b_s * sr)) : int(round((start_b_s + dur_s) * sr))].copy()
    n = min(len(seg_a), len(seg_b))
    seg_a, seg_b = seg_a[:n], seg_b[:n]

    fade = np.linspace(0.0, 1.0, int(0.02 * sr))[:, None]
    for seg in (seg_a, seg_b):
        seg[: len(fade)] *= fade
        seg[-len(fade) :] *= fade[::-1]

    ga = target_dbfs - active_rms_dbfs(seg_a, sr)
    gb = target_dbfs - active_rms_dbfs(seg_b, sr)
    seg_a *= 10.0 ** (ga / 20.0)
    seg_b *= 10.0 ** (gb / 20.0)

    pk = max(float(np.max(np.abs(seg_a))), float(np.max(np.abs(seg_b))))
    if pk > 0.94:
        sc = 0.94 / pk
        seg_a *= sc
        seg_b *= sc
        ex = float(20.0 * np.log10(sc))
        ga += ex
        gb += ex

    gap = np.zeros((int(round(gap_s * sr)), 2), dtype=np.float64)
    ab = np.vstack([seg_a, gap, seg_b]).astype(np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, ab, sr, subtype="PCM_24")
    wav_to_mp3(out_wav, out_mp3)

    dw = sf.info(out_wav).duration
    dm = sf.info(out_mp3).duration
    return {
        "wav_path": str(out_wav.resolve()),
        "mp3_path": str(out_mp3.resolve()),
        "wav_sha256": sha256_file(out_wav),
        "mp3_sha256": sha256_file(out_mp3),
        "timeline_s": {
            label_a: [0.0, round(n / sr, 3)],
            "gap": [round(n / sr, 3), round(n / sr + gap_s, 3)],
            label_b: [round(n / sr + gap_s, 3), round(2 * n / sr + gap_s, 3)],
        },
        "gain_db": {label_a: round(ga, 3), label_b: round(gb, 3)},
        "active_dbfs_after": {
            label_a: round(active_rms_dbfs(seg_a, sr), 2),
            label_b: round(active_rms_dbfs(seg_b, sr), 2),
        },
        "loudness_diff_db": round(abs(active_rms_dbfs(seg_a, sr) - active_rms_dbfs(seg_b, sr)), 3),
        "peak_linear": round(float(np.max(np.abs(ab))), 4),
        "clipped_samples": int(np.sum(np.abs(ab) >= 0.999)),
        "wav_duration_s": round(dw, 3),
        "mp3_duration_s": round(dm, 3),
        "duration_diff_s": round(abs(dw - dm), 3),
    }


def eval_symbolic_controls_vs_cand() -> dict:
    """Compare Control A (pre-v1), Control B (nightly-v1), and Candidate V2 across motif_dev 6 full songs + synth_40."""
    from run_section_energy_eval_v1 import MOTIF_DEV_6
    from run_v3_symbolic_evaluation import symbolic_midi_check

    planner = band_cover.load_planner(PLANNER)
    entries = [{"tag": e["tag"], "path": Path(e["path"]), "kind": "motif_dev"} for e in MOTIF_DEV_6 if Path(e["path"]).is_file()]
    entries.append({"tag": "synth_40bar_demo", "path": SYNTH_40, "kind": "synthetic"})

    configs = {
        "Control_A": dict(guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
                          velocity_model_checkpoint=VEL_V2, busy_lead_velocity_cap=False),
        "Control_B": dict(guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v2",
                          velocity_model_checkpoint=VEL_V3, busy_lead_velocity_cap=True),
        "Candidate_V2": dict(guitar_articulation="tab_pick_v1", section_energy_mode="role_guided_v3",
                             velocity_model_checkpoint=VEL_V4_MOD, busy_lead_velocity_cap=True),
    }

    rows = []
    for ent in entries:
        mp = ent["path"]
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

        song_res = {}
        for cname, cfg in configs.items():
            sdir = OUT / "symbolic_compare" / ent["tag"]
            sdir.mkdir(parents=True, exist_ok=True)
            mid_p = sdir / f"{cname}.mid"
            band_cover.write_source_aware_cover(
                mid_p, planner, src_mid, parts, lk, win_lead, bars, tempo, "metal",
                mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
                preserve_source_lead=True, harmony_color_mode="color_layer_v1", **cfg,
            )
            sym = symbolic_midi_check(mid_p, mp, lk, 1, bars)
            m = MidiFile(mid_p)
            tps = m.ticks_per_beat // 4
            rhy_st, bas_st, kck_st = set(), set(), set()
            rhy_att_bar = np.zeros(bars, dtype=float)
            back_bar = np.zeros(bars, dtype=float)
            busy_rhy_v, busy_lead_v = [], []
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
                                    busy_rhy_v.append(float(ev.velocity))
                                    busy_lead_v.append(float(lead_bar_vels[b]))
                            elif tr.name == "bass":
                                bas_st.add(st)
                            elif tr.name == "drums" and ev.note in (35, 36):
                                kck_st.add(st)
            act_corr = float(np.corrcoef(src_counts, back_bar)[0, 1]) if (np.std(src_counts) > 1e-6 and np.std(back_bar) > 1e-6) else 0.0
            gb = 2 * len(rhy_st & bas_st) / max(1, len(rhy_st) + len(bas_st))
            bk = 2 * len(bas_st & kck_st) / max(1, len(bas_st) + len(kck_st))
            off_coll = sum(1 for st in rhy_st if (st % 8 != 0) and (st in lead_occ))
            busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
            song_res[cname] = {
                "lead_exact": sym["lead_exact_match"],
                "tempo_exact": sym["tempo_map_exact_match"],
                "overlaps": sym["same_pitch_overlaps_non_lead"],
                "dangling": sym["dangling_unclosed_notes"],
                "bar_activity_corr": round(act_corr, 4),
                "guitar_bass_lock": round(gb, 4),
                "bass_kick_lock": round(bk, 4),
                "busy_lead_rhy_attacks": round(float(np.mean(rhy_att_bar[busy_bars])), 3) if busy_bars else None,
                "rhy_offbeat_lead_collisions": int(off_coll),
                "busy_lead_rhy_vel": round(float(np.mean(busy_rhy_v)), 2) if busy_rhy_v else None,
                "rhy_below_lead": (float(np.mean(busy_rhy_v)) < float(np.mean(busy_lead_v))) if busy_rhy_v else True,
            }
        rows.append({"song": ent["tag"], "kind": ent["kind"], "bars": bars, **song_res})

    md = [r for r in rows if r["kind"] == "motif_dev"]
    def _m(c, k):
        vs = [r[c][k] for r in md if r[c].get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    return {
        "motif_dev_avg": {
            c: {
                **{k: _m(c, k) for k in ("bar_activity_corr", "guitar_bass_lock", "bass_kick_lock",
                                         "busy_lead_rhy_attacks", "rhy_offbeat_lead_collisions", "busy_lead_rhy_vel")},
                "rhy_below_lead_songs": f"{sum(1 for r in md if r[c]['rhy_below_lead'])}/{len(md)}",
                "all_lead_tempo_exact": all(r[c]["lead_exact"] and r[c]["tempo_exact"] for r in md),
                "all_zero_overlaps_dangling": all(r[c]["overlaps"] == 0 and r[c]["dangling"] == 0 for r in md),
            }
            for c in configs
        },
        "per_song": rows,
    }


def main() -> None:
    print("[Stage 5] 1. Running symbolic comparison (Control A vs Control B vs Candidate V2) on motif_dev + synth_40...")
    sym_cmp = eval_symbolic_controls_vs_cand()
    print("  motif_dev avg:", json.dumps(sym_cmp["motif_dev_avg"], indent=2))

    # 2. Render Original 40-Bar Full-Band Demo with Candidate V2 AND Control A under FIXED Metal GTX sound!
    print("[Stage 5] 2. Rendering Original 40-bar piece for Control A (default Sus_Down Metal GTX) & Candidate V2 (keyswitched Metal GTX)...")
    ctrl_a_dir = OUT / "orig40_control_A"
    cand_v2_dir = OUT / "orig40_candidate_V2"
    shared_audio = [
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--harmony-color-mode", "color_layer_v1",
        "--synth", str(FS_EXE), "--soundfont", str(GM_SF),
        "--guitar-bank", str(GTR_SF), "--clean-bank", str(CLN_SF), "--drum-bank", str(DRUM_SF),
        "--mix-profile", "vocal_focus_v1",
    ]
    run_cli([
        str(SYNTH_40), str(PLANNER), "-", str(ctrl_a_dir), *shared_audio,
        "--guitar-articulation", "articulated_v1", "--section-energy-mode", "role_guided_v1",
        "--velocity-model-checkpoint", str(VEL_V2),
    ])
    run_cli([
        str(SYNTH_40), str(PLANNER), "-", str(cand_v2_dir), *shared_audio,
        "--guitar-articulation", "tab_pick_v1", "--section-energy-mode", "role_guided_v3",
        "--velocity-model-checkpoint", str(VEL_V4_MOD), "--busy-lead-velocity-cap",
        "--export-metal-gtx",
    ])

    # For Control A under FIXED Metal GTX sound: export rhythm track with default Sus_Down (no palm-mute/pick keyswitches)
    ctrl_a_mid = MidiFile(ctrl_a_dir / "cover.mid")
    rhy_a = [t for t in ctrl_a_mid.tracks if t.name == "rhythm"][0]
    tps = ctrl_a_mid.ticks_per_beat // 4
    steps_a = set()
    tk = 0
    for ev in rhy_a:
        tk += ev.time
        if ev.type == "note_on" and ev.velocity > 0:
            steps_a.add(tk // tps)
    default_plan_a = [{"step": s, "pick": "down", "palm_muted": False} for s in sorted(steps_a)]
    exp_a_mid, _ = export_metal_gtx_rhythm(ctrl_a_mid, default_plan_a)
    exp_a_path = ctrl_a_dir / "cover_metal_gtx_sustain_default.mid"
    exp_a_mid.save(exp_a_path)
    render_metal_gtx_sfz_di(exp_a_path, SFZ_PROG, ctrl_a_dir / "metal_gtx_di.wav", stereo_double=True, sfz_accurate=True, rr_seed=0)
    apply_metal_amp_cab(ctrl_a_dir / "metal_gtx_di.wav", ctrl_a_dir / "metal_gtx_amp.wav")
    mix_a = mix_metal_gtx_into_cover(ctrl_a_dir, ctrl_a_dir / "metal_gtx_amp.wav", ctrl_a_dir / "cover_metal_gtx.wav", mix_profile="vocal_focus_v1")

    # For Candidate V2: full demo WAV + MP3
    di_v2 = render_metal_gtx_sfz_di(cand_v2_dir / "cover_metal_gtx_rhythm.mid", SFZ_PROG, cand_v2_dir / "metal_gtx_di.wav", stereo_double=True, sfz_accurate=True, rr_seed=0)
    amp_v2 = apply_metal_amp_cab(cand_v2_dir / "metal_gtx_di.wav", cand_v2_dir / "metal_gtx_amp.wav")
    demo_wav = OUT / "demo_original_40bar_nightly_v2.wav"
    demo_mp3 = OUT / "demo_original_40bar_nightly_v2.mp3"
    mix_v2 = mix_metal_gtx_into_cover(cand_v2_dir, cand_v2_dir / "metal_gtx_amp.wav", demo_wav, output_mp3=demo_mp3, mix_profile="vocal_focus_v1")

    # 3. Short Comparison 1: Same riff, same keyswitches, same amp — sforzando reference vs offline Metal GTX v2!
    s1_rep = json.loads(STAGE1_JSON.read_text(encoding="utf-8"))
    cap_off_s = max(0.0, s1_rep["part1_sforzando_parity"]["di_parity_v2_vs_sforzando"]["capture_offset_ms"] / 1000.0)
    ab1 = make_equal_loudness_ab(
        SFZ_AMP_REF, OFF_AMP_V2,
        OUT / "ab1_sforzando_ref_vs_offline_metal_gtx_v2.wav",
        OUT / "ab1_sforzando_ref_vs_offline_metal_gtx_v2.mp3",
        start_a_s=cap_off_s, start_b_s=0.0, dur_s=24.0, target_dbfs=-14.0,
        label_a="sforzando_metal_gtx_reference",
        label_b="offline_metal_gtx_sfz_v2",
    )

    # 4. Short Comparison 2: Fixed Metal GTX sound — Control A vs Candidate V2 on Original 40-bar (Chorus -> Solo -> Return, bars 17-32 = 29.09s..58.18s)
    bar_s = 240.0 / 132.0
    ab2 = make_equal_loudness_ab(
        ctrl_a_dir / "cover_metal_gtx.wav", demo_wav,
        OUT / "ab2_orig40_ctrlA_vs_candV2_fixed_metal_gtx.wav",
        OUT / "ab2_orig40_ctrlA_vs_candV2_fixed_metal_gtx.mp3",
        start_a_s=16 * bar_s, start_b_s=16 * bar_s, dur_s=16 * bar_s, target_dbfs=-15.0,
        label_a="control_A_pre_nightly_v1",
        label_b="candidate_V2_nightly_v2",
    )

    # 5. CLI Regressions: --midi-only invariance, multi-track vs lead-only isolation, logged hashes
    reg_mo = OUT / "reg_midi_only_v2"
    run_cli([
        str(SYNTH_40), str(PLANNER), "-", str(reg_mo),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--guitar-articulation", "tab_pick_v1",
        "--section-energy-mode", "role_guided_v3", "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(VEL_V4_MOD), "--busy-lead-velocity-cap",
        "--export-metal-gtx", "--midi-only",
    ])
    reg_lo = OUT / "reg_lead_only_v4_v7"
    run_cli([
        str(LEAD_SYNTH), str(PLANNER), "-", str(reg_lo),
        "--style", "metal", "--arrangement-mode", "E", "--full-song",
        "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(V4_CKPT),
        "--silent-reranker-checkpoint", str(V7_AUX),
        "--midi-only",
    ])
    rep_mo = json.loads((reg_mo / "cover.json").read_text(encoding="utf-8"))
    rep_lo = json.loads((reg_lo / "cover.json").read_text(encoding="utf-8"))
    rep_cand = json.loads((cand_v2_dir / "cover.json").read_text(encoding="utf-8"))

    regressions = {
        "midi_only_no_wav": (reg_mo / "cover.mid").is_file() and not (reg_mo / "cover.wav").is_file(),
        "midi_only_metal_gtx_exact_notes": rep_mo["metal_gtx_export"]["musical_notes_exact_match"],
        "midi_only_metal_gtx_exact_tempo": rep_mo["metal_gtx_export"]["tempo_events_exact_match"],
        "midi_only_keyswitches_before_attack": rep_mo["metal_gtx_export"]["keyswitches_before_chord_attack"],
        "multitrack_never_loads_v4_or_v7": (
            rep_mo["weights_loaded"]["lead_harmony"] is None and rep_mo["weights_loaded"]["silent_reranker"] is None
        ),
        "lead_only_v7_zero_outside_changes": rep_lo["silent_reranker_v7"]["changed_outside_silent_bars"] == 0,
        "demo_wav_mp3_dur_diff_s": round(abs(sf.info(demo_wav).duration - sf.info(demo_mp3).duration), 3),
        "demo_clipped_samples": mix_v2["clipped_samples"],
        "demo_solo_window": rep_cand["solo_window_one_based"],
        "demo_solo_notes": rep_cand["solo_notes"],
    }

    hash_inventory = {
        "checkpoints": {
            "band_planner_clean_v2.pt": sha256_file(PLANNER),
            "role_velocity_v2.pt": sha256_file(VEL_V2),
            "role_velocity_v3_noleak_s42.pt": sha256_file(VEL_V3),
            "role_velocity_v4_modular_s42.pt": sha256_file(VEL_V4_MOD),
            "lead_harmony_v4.pt": sha256_file(V4_CKPT),
            "V7_rank_plus_change_aux_s42.pt": sha256_file(V7_AUX),
        },
        "deliverables": {
            "synth_full_metal_demo_40bar.mid": sha256_file(SYNTH_40),
            "demo_original_40bar_nightly_v2.wav": sha256_file(demo_wav),
            "demo_original_40bar_nightly_v2.mp3": sha256_file(demo_mp3),
            "ab1_sforzando_ref_vs_offline_metal_gtx_v2.wav": ab1["wav_sha256"],
            "ab1_sforzando_ref_vs_offline_metal_gtx_v2.mp3": ab1["mp3_sha256"],
            "ab2_orig40_ctrlA_vs_candV2_fixed_metal_gtx.wav": ab2["wav_sha256"],
            "ab2_orig40_ctrlA_vs_candV2_fixed_metal_gtx.mp3": ab2["mp3_sha256"],
        },
    }

    report = {
        "symbolic_comparison": sym_cmp,
        "demo_original_40bar": {
            "wav_path": str(demo_wav.resolve()),
            "mp3_path": str(demo_mp3.resolve()),
            "weights_loaded": rep_cand["weights_loaded"],
            "metal_gtx_export": rep_cand["metal_gtx_export"],
            "di_stats": di_v2,
            "amp_stats": amp_v2,
            "mix_stats": mix_v2,
        },
        "ab1_sforzando_vs_offline_v2": ab1,
        "ab2_orig40_ctrlA_vs_candV2": ab2,
        "regressions": regressions,
        "hash_inventory": hash_inventory,
    }
    (OUT / "stage5_delivery_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Stage 5] Regressions:", json.dumps(regressions, indent=2))
    print("[Stage 5] AB1:", json.dumps({k: ab1[k] for k in ("timeline_s", "active_dbfs_after", "loudness_diff_db", "clipped_samples", "duration_diff_s")}, indent=2))
    print("[Stage 5] AB2:", json.dumps({k: ab2[k] for k in ("timeline_s", "active_dbfs_after", "loudness_diff_db", "clipped_samples", "duration_diff_s")}, indent=2))
    print(f"[Stage 5] Saved report to {OUT / 'stage5_delivery_report.json'}")


if __name__ == "__main__":
    main()
