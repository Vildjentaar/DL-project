"""Frozen Blind A/B Listening Pilot Pack Builder & End-to-End MP3 Verifier (blind_listening_pilot_v1).

Frozen comparison:
  - Control   : V2b + Mode E (`riff_cell_ranker_scope="off"`)
  - Candidate : B_simple_rule (`riff_cell_ranker_scope="small_edit_rule"`)
  - Fixed audio chain: Metal GTX Full SFZ (`sfz_accurate=True`), amp/cab (`drive_db=19.0`),
    FluidSynth stems (`MuldjordKit` + `TimGM6mb`), `vocal_focus_v1` mix profile.

Key guarantees:
  1. Cuts exact bar-aligned musical section excerpts containing lead/section transitions with full context.
  2. Separately reports windows where Candidate made 0 edits (`noop_windows`) and applies IDENTICAL gain
     (never forcing independent loudness gain to manufacture a fake audible difference!).
  3. Balances Clip A / Clip B order 50/50 across active excerpts with recorded seed in `sealed/sealed_blind_key.json`.
  4. Strictly separates listener-facing files (`listener_pack/`) from model identities (`sealed/`).
  5. Encodes final 192 kbps MP3s and decodes those FINAL MP3s back to PCM to verify:
     - start/end alignment & onset cross-correlation lag,
     - final MP3 active RMS loudness equality & zero clipping,
     - symbolic reference lead & tempo map exact preservation (`symbolic_midi_check`).

Zero fabricated human ratings; never renders copyrighted songs in `--smoke` mode.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile, tempo2bpm

from run_v3_symbolic_evaluation import symbolic_midi_check
from songgen.cover import band_cover
from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    active_rms_dbfs,
    apply_metal_amp_cab,
    mix_metal_gtx_into_cover,
    render_metal_gtx_sfz_di,
    wav_to_mp3,
)
from songgen.cover.pilot_data import read_parts

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
VEL_V4 = ROOT / "outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt"
SFZ_PROG = ROOT / DEFAULT_METAL_GTX_SFZ

FS_EXE = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe")
GM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-upstream\outputs\audit_deps\pretty_midi\TimGM6mb.sf2")
DRUM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2")
GTR_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2")
CLN_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2")

SMOKE_ORIGINAL_SYNTH_SOURCES = [
    {
        "composition_id": "SYNTH-SMOKE-01",
        "working_title": "Original 40-Bar 4-Section Synthetic Metal Demo",
        "source_midi_path": str(ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"),
        "origin": "project_authored_original_synthetic",
        "excerpts": [
            {"excerpt_id": "SYNTH-01_E1", "start_bar": 1, "end_bar": 16, "transition_desc": "Quiet Intro (1-8, lead 0-2) -> Driving Verse lift (9-16, lead 5)"},
            {"excerpt_id": "SYNTH-01_E2", "start_bar": 17, "end_bar": 32, "transition_desc": "Dense Chorus (17-24, lead 6) -> Open Solo Gap (25-28, lead 0) -> Band Return (29-32, lead 6)"},
        ],
    },
    {
        "composition_id": "SYNTH-SMOKE-02",
        "working_title": "Original 24-Bar 3-Section Synthetic Metal Demo",
        "source_midi_path": str(ROOT / "outputs/arrangement_audio_quality_v1/sources/synth_3section_metal_24bar.mid"),
        "origin": "project_authored_original_synthetic",
        "excerpts": [
            {"excerpt_id": "SYNTH-02_E1", "start_bar": 1, "end_bar": 12, "transition_desc": "Verse (1-8, back 17) -> Chorus Entry (9-12, back 20)"},
            {"excerpt_id": "SYNTH-02_E2", "start_bar": 9, "end_bar": 24, "transition_desc": "Dense Chorus (9-16, lead 6) -> Open Solo Gap (17-20, lead 0) -> Band Return (21-24, lead 6)"},
        ],
    },
]

SHORT_SYNTH_PROBES = [
    ROOT / "outputs/arrangement_quality_v1/guitar/sources/synth_guitar_study_8bar.mid",
    ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony/synthetic_v4_v7_check/synth_16bar_lead_only.mid",
    ROOT / "outputs/arrangement_quality_v2/combined_eval/short_answer_regression/synth_short_answer_12bar.mid",
    ROOT / "outputs/arrangement_nightly_v1/stage4_riff_energy_solo/synth_short_answer_8bar.mid",
    ROOT / "outputs/arrangement_musicality_v3/stage1_solo_symbolic/synthetic_2bar_internal_gap_short_answer.mid",
]

# Legacy alias preserved for test compatibility + v1 listener sheet columns
BLIND_RATING_COLUMNS = [
    "excerpt_id",
    "composition_id",
    "bars_1based",
    "transition_context",
    "source_ref_mp3",
    "clip_A_mp3",
    "clip_B_mp3",
    "loudness_target_dbfs",
    "mix_profile",
    # Strictly EMPTY human rater columns (zero fabricated ratings!)
    "rater_id",
    "primary_pref_completed_metal_arrangement_A_B_Tie",
    "which_section_and_why",
    "clipA_song_identity_1to5",
    "clipA_riff_flow_1to5",
    "clipA_section_contrast_1to5",
    "clipA_band_lock_1to5",
    "clipA_metal_idiom_1to5",
    "clipB_song_identity_1to5",
    "clipB_riff_flow_1to5",
    "clipB_section_contrast_1to5",
    "clipB_band_lock_1to5",
    "clipB_metal_idiom_1to5",
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _midi_bars_and_bpm(p: Path) -> tuple[int, float]:
    m = MidiFile(p)
    max_tk = max((sum(msg.time for msg in tr) for tr in m.tracks), default=0)
    bars = max(1, int(round(max_tk / max(1, m.ticks_per_beat * 4))))
    bpm = next((float(tempo2bpm(msg.tempo)) for msg in m.merged_track if msg.type == "set_tempo"), 120.0)
    return bars, round(bpm, 2)


def _bar_time_seconds(midi_path: Path, target_bar_zero_based: int) -> float:
    """Exact elapsed wall-clock seconds at the start of `target_bar_zero_based` from the MIDI tempo map."""
    m = MidiFile(midi_path)
    target_ticks = target_bar_zero_based * 4 * m.ticks_per_beat
    cur_tempo = 500000  # default 120 BPM
    cur_ticks = 0
    elapsed_s = 0.0
    for msg in m.merged_track:
        dt = msg.time
        if cur_ticks + dt >= target_ticks:
            rem = target_ticks - cur_ticks
            elapsed_s += (rem / m.ticks_per_beat) * (cur_tempo / 1_000_000.0)
            return elapsed_s
        elapsed_s += (dt / m.ticks_per_beat) * (cur_tempo / 1_000_000.0)
        cur_ticks += dt
        if msg.type == "set_tempo":
            cur_tempo = msg.tempo
    rem = max(0, target_ticks - cur_ticks)
    elapsed_s += (rem / m.ticks_per_beat) * (cur_tempo / 1_000_000.0)
    return elapsed_s


def audit_original_local_inputs() -> dict:
    """Count truly authorized original local MIDI inputs (excluding all third-party copyrighted corpora)."""
    multi_section = []
    for item in SMOKE_ORIGINAL_SYNTH_SOURCES:
        p = Path(item["source_midi_path"])
        if p.is_file():
            bars, bpm = _midi_bars_and_bpm(p)
            multi_section.append({
                "composition_id": item["composition_id"],
                "path": str(p),
                "bars": bars,
                "bpm": bpm,
                "sha256": _sha256(p)[:16],
                "origin": item["origin"],
            })
    short_probes = []
    for p in SHORT_SYNTH_PROBES:
        if p.is_file():
            bars, bpm = _midi_bars_and_bpm(p)
            short_probes.append({
                "name": p.name,
                "path": str(p),
                "bars": bars,
                "bpm": bpm,
                "sha256": _sha256(p)[:16],
                "origin": "project_authored_short_unit_probe",
            })
    return {
        "target_initial_human_pilot_compositions": "4-6 (full pilot 12-16)",
        "musician_authored_original_compositions_local": 0,
        "project_authored_multi_section_synthetic_midis_local": len(multi_section),
        "project_authored_short_unit_probes_local": len(short_probes),
        "ready_for_human_listening_pilot": False,
        "coverage_statement": (
            "0 authorized human-composed original compositions exist locally yet; "
            "2 project-authored multi-section synthetic MIDIs (40-bar and 24-bar) are kept strictly "
            "for technical pipeline verification (never duplicated to fill 16 slots)."
        ),
        "multi_section_synthetic_sources": multi_section,
        "short_unit_probes": short_probes,
    }


def _slice_audio_excerpt(wav_path: Path, start_s: float, end_s: float, fade_ms: float = 15.0) -> tuple[np.ndarray, int]:
    """Slice exact `[start_s, end_s]` sample window with tiny click-free boundary fades."""
    x, sr = sf.read(wav_path, dtype="float64", always_2d=True)
    s0 = max(0, int(round(start_s * sr)))
    s1 = min(len(x), int(round(end_s * sr)))
    seg = x[s0:s1].copy()
    if len(seg) < int(round((end_s - start_s) * sr)):
        pad = int(round((end_s - start_s) * sr)) - len(seg)
        seg = np.pad(seg, ((0, pad), (0, 0)))
    n_fade = min(int(round(fade_ms * sr / 1000.0)), len(seg) // 10)
    if n_fade > 1:
        ramp = np.linspace(0.0, 1.0, n_fade)[:, None]
        seg[:n_fade] *= ramp
        seg[-n_fade:] *= ramp[::-1]
    return seg, sr


def _compute_loudness_gain(x: np.ndarray, sr: int, target_active_dbfs: float = -14.0, peak_ceiling_dbfs: float = -1.0) -> tuple[float, bool]:
    before_rms = float(active_rms_dbfs(x, sr))
    before_peak = float(20.0 * np.log10(max(1e-12, float(np.max(np.abs(x))))))
    gain_db = target_active_dbfs - before_rms if before_rms > -100.0 else 0.0
    max_gain = peak_ceiling_dbfs - before_peak
    peak_limited = False
    if gain_db > max_gain:
        gain_db = max_gain
        peak_limited = True
    return float(gain_db), peak_limited


def _apply_gain_and_export_mp3(
    x: np.ndarray,
    sr: int,
    gain_db: float,
    out_mp3: Path,
    *,
    peak_ceiling_dbfs: float = -1.0,
) -> dict:
    """Apply exact `gain_db`, clamp safely at ceiling, write temporary WAV, and encode 192k MP3."""
    ceil_lin = 10.0 ** (peak_ceiling_dbfs / 20.0)
    y = np.clip(x * (10.0 ** (gain_db / 20.0)), -ceil_lin, ceil_lin)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        sf.write(tmp_wav, y, sr, subtype="PCM_16")
        wav_to_mp3(tmp_wav, out_mp3, bitrate="192k")
    finally:
        tmp_wav.unlink(missing_ok=True)
    return {
        "applied_gain_db": round(float(gain_db), 3),
        "pre_mp3_active_dbfs": round(float(active_rms_dbfs(y, sr)), 2),
        "pre_mp3_peak_dbfs": round(float(20.0 * np.log10(max(1e-12, float(np.max(np.abs(y)))))), 2),
    }


def decode_mp3_to_array(mp3_path: Path) -> tuple[np.ndarray, int]:
    """Decode a FINAL MP3 file back to float64 PCM via ffmpeg to verify true post-encode loudness/alignment."""
    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(mp3_path), str(tmp_wav)], check=True)
        arr, sr = sf.read(tmp_wav, dtype="float64", always_2d=True)
    finally:
        tmp_wav.unlink(missing_ok=True)
    return arr, int(sr)


def verify_final_mp3_pair(mp3_a: Path, mp3_b: Path) -> dict:
    """Measure start/end alignment, onset lag, final MP3 loudness equality, peak, and clipping."""
    xa, sra = decode_mp3_to_array(mp3_a)
    xb, srb = decode_mp3_to_array(mp3_b)
    dur_a = len(xa) / sra
    dur_b = len(xb) / srb
    rms_a = float(active_rms_dbfs(xa, sra))
    rms_b = float(active_rms_dbfs(xb, srb))
    pk_a = float(20.0 * np.log10(max(1e-12, float(np.max(np.abs(xa))))))
    pk_b = float(20.0 * np.log10(max(1e-12, float(np.max(np.abs(xb))))))
    clip_a = int(np.count_nonzero(np.abs(xa) >= 0.9999))
    clip_b = int(np.count_nonzero(np.abs(xb) >= 0.9999))

    # 5ms envelope cross-correlation lag check (±100 ms)
    hop = max(1, sra // 200)  # 5ms
    n = min(len(xa), len(xb))
    n_trim = (n // hop) * hop
    ma = xa[:n_trim].mean(axis=1).reshape(-1, hop)
    mb = xb[:n_trim].mean(axis=1).reshape(-1, hop)
    ea = np.sqrt(np.mean(ma ** 2, axis=1))
    eb = np.sqrt(np.mean(mb ** 2, axis=1))
    best_lag = 0
    best_corr = -2.0
    for lag in range(-20, 21):
        if lag >= 0:
            u, v = ea[lag:], eb[: len(eb) - lag]
        else:
            u, v = ea[: len(ea) + lag], eb[-lag:]
        if len(u) > 20 and np.std(u) > 1e-8 and np.std(v) > 1e-8:
            cc = float(np.corrcoef(u, v)[0, 1])
            if cc > best_corr:
                best_corr = cc
                best_lag = lag
    return {
        "sample_rate_match": (sra == srb),
        "duration_A_s": round(dur_a, 4),
        "duration_B_s": round(dur_b, 4),
        "duration_delta_ms": round(abs(dur_a - dur_b) * 1000.0, 2),
        "onset_lag_ms": round(best_lag * 5.0, 1),
        "envelope_corr": round(best_corr, 4),
        "mp3_active_dbfs_A": round(rms_a, 2),
        "mp3_active_dbfs_B": round(rms_b, 2),
        "mp3_loudness_delta_db": round(abs(rms_a - rms_b), 3),
        "mp3_peak_dbfs_A": round(pk_a, 2),
        "mp3_peak_dbfs_B": round(pk_b, 2),
        "mp3_clipping_samples_A": clip_a,
        "mp3_clipping_samples_B": clip_b,
        "mp3_max_abs_sample_diff": round(float(np.max(np.abs(xa[:n] - xb[:n]))), 6) if n > 0 else 0.0,
    }


def render_source_reference_wav(src_midi: Path, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(FS_EXE), "-ni", "-F", str(out_wav), "-r", "44100", str(GM_SF), str(src_midi)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"FluidSynth source render failed:\n{r.stderr}\n{r.stdout}")


def render_cover_metal_gtx(
    src_midi: Path,
    work_dir: Path,
    *,
    ranker_scope: str,
    mix_profile: str = "vocal_focus_v1",
) -> tuple[Path, dict]:
    """Run cover_song (V2b + Mode E) + Metal GTX Full SFZ DI + amp/cab + full-band mix."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "songgen.cover.cover_song",
        str(src_midi), str(V2B_CKPT), "-", str(work_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo",
        "--guitar-articulation", "tab_pick_v1", "--section-energy-mode", "role_guided_v3",
        "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(VEL_V4), "--busy-lead-velocity-cap",
        "--riff-cell-ranker-scope", ranker_scope,
        "--export-metal-gtx",
        "--synth", str(FS_EXE), "--soundfont", str(GM_SF),
        "--guitar-bank", str(GTR_SF), "--clean-bank", str(CLN_SF), "--drum-bank", str(DRUM_SF),
        "--mix-profile", mix_profile,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cover_song failed ({ranker_scope}):\n{r.stderr}\n{r.stdout}")

    di_wav = work_dir / "metal_gtx_di.wav"
    amp_wav = work_dir / "metal_gtx_amp.wav"
    mix_wav = work_dir / "cover_metal_gtx_raw.wav"
    render_metal_gtx_sfz_di(
        work_dir / "cover_metal_gtx_rhythm.mid", SFZ_PROG, di_wav,
        stereo_double=True, sfz_accurate=True, rr_seed=0,
    )
    apply_metal_amp_cab(di_wav, amp_wav, drive_db=19.0)
    mix_metal_gtx_into_cover(
        work_dir, amp_wav, mix_wav, output_mp3=None,
        mix_profile=mix_profile, has_real_vocal=False,
    )
    cov_json = json.loads((work_dir / "cover.json").read_text(encoding="utf-8"))
    parts = read_parts(src_midi.read_bytes())
    lk = band_cover.select_lead_key(parts, None)
    bars = int(cov_json["bars"])
    sym = symbolic_midi_check(work_dir / "cover.mid", src_midi, lk, 1, bars)

    cr = cov_json.get("edits", {}).get("cell_ranker") or {}
    edited_bars = [
        int(rec["bar_one_based"])
        for rec in cr.get("records", [])
        if rec.get("switched_from_default")
    ]
    return mix_wav, {
        "cover_mid_sha256": _sha256(work_dir / "cover.mid"),
        "ranker_scope": ranker_scope,
        "bars": bars,
        "edited_bars_1based": edited_bars,
        "symbolic_check": {
            "lead_exact_match": bool(sym["lead_exact_match"]),
            "tempo_map_exact_match": bool(sym["tempo_map_exact_match"]),
            "overlaps": int(sym["same_pitch_overlaps_non_lead"]),
            "dangling": int(sym["dangling_unclosed_notes"]),
        },
    }


def _balanced_assignment(n_items: int, seed: int) -> list[bool]:
    """Return balanced boolean list (`True` => Clip A is Control, `False` => Clip A is Candidate)."""
    half = n_items // 2
    flags = [True] * half + [False] * (n_items - half)
    rng = random.Random(seed)
    rng.shuffle(flags)
    return flags


def write_rater_instructions(out_md: Path) -> None:
    out_md.write_text(
        """# Kör Dinleme Değerlendirme Yönergesi

Bu klasördeki klipler çift-kör olarak hazırlanmıştır; hiçbir dosya adında sistem veya model adı yer almaz.

## Dinleme Sırası ve Kuralı
1. Her satır için önce `source_ref_mp3` referans klibini dinleyin (kaynak melodi ve bölüm akışını tanımak için).
2. Ardından aynı ses seviyesinde eşleştirilmiş `clip_A_mp3` ve `clip_B_mp3` kliplerini sırasıyla dinleyin.
3. `blind_rating_sheet.csv` dosyasını doldurun:
   - **Birincil soru (`primary_pref_completed_metal_arrangement_A_B_Tie`):** *"Hangisini tamamlanmış bir metal aranjman olarak tercih edersin?"* → `A`, `B` veya `Tie` (beraberlik geçerlidir).
   - **Kısa gerekçe (`which_section_and_why`):** *"Hangi bölümde, neden?"* (örn. nakarat girişi, yoğun vokal/lead altı, solo çıkışı).
   - **Beş ayrı kriter (hem A hem B için 1–5 puan):**
     1. **Şarkı kimliği (`song_identity_1to5`)**: Kaynak melodi ve armonik karakter ne kadar net tanınıyor?
     2. **Riff akışı (`riff_flow_1to5`)**: Ritim gitar riff'i doğal, tutarlı ve akıcı mı?
     3. **Bölüm kontrastı (`section_contrast_1to5`)**: Sakin/yoğun geçişler ve dinamik fark duyuluyor mu?
     4. **Grup uyumu (`band_lock_1to5`)**: Gitar, bas ve davul birlikte kilitleniyor ve lead/vokale alan bırakıyor mu?
     5. **Metal hissi (`metal_idiom_1to5`)**: Tamamlanmış bir rock/metal grup aranjmanı gibi mi duyuluyor?
""",
        encoding="utf-8",
    )


def run_frozen_pilot_pack(
    song_specs: list[dict],
    out_dir: Path,
    *,
    mix_profile: str = "vocal_focus_v1",
    target_dbfs: float = -14.0,
    seed: int = 20261227,
) -> dict:
    """Build listener-separated blind A/B MP3 pack (`A_model=V2b+ModeE` vs `B_model=B_simple_rule`)."""
    listener_dir = out_dir / "listener_pack"
    clips_dir = listener_dir / "clips"
    sealed_dir = out_dir / "sealed"
    work_root = sealed_dir / "_internal_render_work"
    clips_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: render full songs once and inspect which excerpts have B_simple_rule edits vs no-op!
    rendered_songs = {}
    active_excerpts = []
    noop_excerpts = []
    for spec in song_specs:
        cid = spec["composition_id"]
        src_p = Path(spec["source_midi_path"])
        raw_ref = work_root / cid / "source_ref_raw.wav"
        render_source_reference_wav(src_p, raw_ref)
        ctrl_wav, ctrl_meta = render_cover_metal_gtx(src_p, work_root / cid / "control", ranker_scope="off", mix_profile=mix_profile)
        cand_wav, cand_meta = render_cover_metal_gtx(src_p, work_root / cid / "candidate", ranker_scope="small_edit_rule", mix_profile=mix_profile)
        rendered_songs[cid] = {
            "src_p": src_p, "raw_ref": raw_ref,
            "ctrl_wav": ctrl_wav, "ctrl_meta": ctrl_meta,
            "cand_wav": cand_wav, "cand_meta": cand_meta,
        }
        for ex in spec["excerpts"]:
            b0, b1 = int(ex["start_bar"]), int(ex["end_bar"])
            edits_in_win = [b for b in cand_meta["edited_bars_1based"] if b0 <= b <= b1]
            entry = {**ex, "composition_id": cid, "edits_in_window_1based": edits_in_win}
            if edits_in_win:
                active_excerpts.append(entry)
            else:
                noop_excerpts.append(entry)

    # Balanced 50/50 A/B assignment strictly over active excerpts!
    a_is_ctrl_flags = _balanced_assignment(len(active_excerpts), seed)
    sealed_items = []
    noop_reports = []
    sheet_rows = []

    for ex, a_is_ctrl in zip(active_excerpts, a_is_ctrl_flags):
        cid = ex["composition_id"]
        ex_id = ex["excerpt_id"]
        rs = rendered_songs[cid]
        b0, b1 = int(ex["start_bar"]), int(ex["end_bar"])
        t0_s = _bar_time_seconds(rs["src_p"], b0 - 1)
        t1_s = _bar_time_seconds(rs["src_p"], b1)

        seg_ref, sr = _slice_audio_excerpt(rs["raw_ref"], t0_s, t1_s)
        seg_ctrl, _ = _slice_audio_excerpt(rs["ctrl_wav"], t0_s, t1_s)
        seg_cand, _ = _slice_audio_excerpt(rs["cand_wav"], t0_s, t1_s)

        g_ref, _ = _compute_loudness_gain(seg_ref, sr, target_active_dbfs=target_dbfs)
        g_ctrl, pl_ctrl = _compute_loudness_gain(seg_ctrl, sr, target_active_dbfs=target_dbfs)
        g_cand, pl_cand = _compute_loudness_gain(seg_cand, sr, target_active_dbfs=target_dbfs)
        # Ensure identical peak-safe headroom if either clip hit peak limiter so final active RMS stays matched!
        if pl_ctrl or pl_cand:
            shared_g = min(g_ctrl, g_cand)
            g_ctrl = g_cand = shared_g

        ref_mp3 = clips_dir / f"{ex_id}_source_ref.mp3"
        a_mp3 = clips_dir / f"{ex_id}_clip_A.mp3"
        b_mp3 = clips_dir / f"{ex_id}_clip_B.mp3"

        ref_enc = _apply_gain_and_export_mp3(seg_ref, sr, g_ref, ref_mp3)
        if a_is_ctrl:
            a_enc = _apply_gain_and_export_mp3(seg_ctrl, sr, g_ctrl, a_mp3)
            b_enc = _apply_gain_and_export_mp3(seg_cand, sr, g_cand, b_mp3)
            role_a, role_b = "control_V2b_ModeE", "candidate_B_simple_rule"
        else:
            a_enc = _apply_gain_and_export_mp3(seg_cand, sr, g_cand, a_mp3)
            b_enc = _apply_gain_and_export_mp3(seg_ctrl, sr, g_ctrl, b_mp3)
            role_a, role_b = "candidate_B_simple_rule", "control_V2b_ModeE"

        mp3_check = verify_final_mp3_pair(a_mp3, b_mp3)
        sealed_items.append({
            "excerpt_id": ex_id,
            "composition_id": cid,
            "bars_1based": [b0, b1],
            "time_window_s": [round(t0_s, 3), round(t1_s, 3)],
            "transition_desc": ex["transition_desc"],
            "b_edits_in_window_1based": ex["edits_in_window_1based"],
            "clip_A_role": role_a,
            "clip_B_role": role_b,
            "encode_stats": {"source_ref": ref_enc, "clip_A": a_enc, "clip_B": b_enc},
            "final_mp3_verification": mp3_check,
            "control_symbolic_check": rs["ctrl_meta"]["symbolic_check"],
            "candidate_symbolic_check": rs["cand_meta"]["symbolic_check"],
        })

        row = {
            "excerpt_id": ex_id,
            "composition_id": cid,
            "bars_1based": f"{b0}-{b1}",
            "transition_context": ex["transition_desc"],
            "source_ref_mp3": f"clips/{ref_mp3.name}",
            "clip_A_mp3": f"clips/{a_mp3.name}",
            "clip_B_mp3": f"clips/{b_mp3.name}",
            "loudness_target_dbfs": f"{target_dbfs:.1f}",
            "mix_profile": mix_profile,
        }
        for col in BLIND_RATING_COLUMNS:
            row.setdefault(col, "")
        sheet_rows.append(row)

    # Separately audit & report NO-OP windows (0 edits by B_simple_rule -> IDENTICAL gain, NO forced-gain fake difference!)
    for ex in noop_excerpts:
        cid = ex["composition_id"]
        ex_id = ex["excerpt_id"]
        rs = rendered_songs[cid]
        b0, b1 = int(ex["start_bar"]), int(ex["end_bar"])
        t0_s = _bar_time_seconds(rs["src_p"], b0 - 1)
        t1_s = _bar_time_seconds(rs["src_p"], b1)
        seg_ctrl, sr = _slice_audio_excerpt(rs["ctrl_wav"], t0_s, t1_s)
        seg_cand, _ = _slice_audio_excerpt(rs["cand_wav"], t0_s, t1_s)
        shared_g, _ = _compute_loudness_gain(seg_ctrl, sr, target_active_dbfs=target_dbfs)
        noop_dir = sealed_dir / "noop_window_checks"
        p_c = noop_dir / f"{ex_id}_ctrl.mp3"
        p_b = noop_dir / f"{ex_id}_cand.mp3"
        _apply_gain_and_export_mp3(seg_ctrl, sr, shared_g, p_c)
        _apply_gain_and_export_mp3(seg_cand, sr, shared_g, p_b)
        noop_reports.append({
            "excerpt_id": ex_id,
            "composition_id": cid,
            "bars_1based": [b0, b1],
            "transition_desc": ex["transition_desc"],
            "b_edits_in_window_1based": [],
            "excluded_from_active_ab_sheet": True,
            "shared_gain_db_no_forced_diff": round(shared_g, 3),
            "final_mp3_verification": verify_final_mp3_pair(p_c, p_b),
        })

    sheet_path = listener_dir / "blind_rating_sheet.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BLIND_RATING_COLUMNS)
        w.writeheader()
        w.writerows(sheet_rows)
    write_rater_instructions(listener_dir / "RATER_INSTRUCTIONS.md")

    # Verify ZERO model-name leakage anywhere inside listener_pack/
    leak_tokens = ("v2b", "joint8", "indep3", "simple_rule", "small_edit", "control", "candidate", "mode_e", "modee")
    leaks = []
    for p in listener_dir.rglob("*"):
        if any(tok in p.name.lower() for tok in leak_tokens):
            leaks.append(f"filename:{p.name}")
        if p.is_file() and p.suffix.lower() in (".csv", ".md", ".txt", ".json"):
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in leak_tokens:
                if tok in txt:
                    leaks.append(f"{p.name}:{tok}")

    n_a_ctrl = sum(1 for it in sealed_items if it["clip_A_role"].startswith("control"))
    n_b_ctrl = sum(1 for it in sealed_items if it["clip_B_role"].startswith("control"))

    sealed_key = {
        "WARNING": "SEALED — KEEP SEPARATE FROM listener_pack/ UNTIL ALL HUMAN RATINGS ARE COMPLETE.",
        "frozen_comparison": {
            "A_model_control": "V2b + Mode E (riff_cell_ranker_scope=off)",
            "B_model_candidate": "V2b + Mode E + B_simple_rule (riff_cell_ranker_scope=small_edit_rule)",
            "audio_chain": "Metal GTX Full SFZ (sfz_accurate=True) + amp_cab (19 dB) + FluidSynth stems + vocal_focus_v1",
            "loudness_target_dbfs": target_dbfs,
        },
        "order_balance": {
            "seed": seed,
            "active_excerpts": len(sealed_items),
            "clip_A_is_control": n_a_ctrl,
            "clip_B_is_control": n_b_ctrl,
            "balanced_50_50": abs(n_a_ctrl - n_b_ctrl) <= 1,
        },
        "items": sealed_items,
    }
    key_path = sealed_dir / "sealed_blind_key.json"
    key_path.write_text(json.dumps(sealed_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ver_report = {
        "listener_pack_dir": str(listener_dir),
        "sealed_dir": str(sealed_dir),
        "listener_pack_model_name_leaks": leaks,
        "human_ratings_filled": 0,
        "active_excerpts_count": len(sealed_items),
        "noop_windows_count": len(noop_reports),
        "order_balance": sealed_key["order_balance"],
        "active_items_verification": sealed_items,
        "noop_windows_reported_separately": noop_reports,
    }
    (sealed_dir / "pilot_verification_report.json").write_text(
        json.dumps(ver_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return ver_report


def decode_ratings(sheet_csv: Path, sealed_key_json: Path) -> dict:
    """Unblind a completed `blind_rating_sheet.csv` against `sealed_blind_key.json`."""
    key = json.loads(sealed_key_json.read_text(encoding="utf-8"))
    role_map = {}
    for it in key["items"]:
        k_id = it.get("excerpt_id") or it.get("composition_id")
        role_map[k_id] = {
            "A": "control" if str(it["clip_A_role"]).startswith("control") else "candidate",
            "B": "control" if str(it["clip_B_role"]).startswith("control") else "candidate",
        }
    wins = {"control": 0, "candidate": 0, "tie": 0, "unrated": 0}
    for row in csv.DictReader(sheet_csv.open("r", encoding="utf-8")):
        pref = (
            row.get("primary_pref_completed_metal_arrangement_A_B_Tie")
            or row.get("overall_preference_A_B_Tie")
            or ""
        ).strip().upper()
        k_id = row.get("excerpt_id") or row.get("composition_id")
        if pref in ("A", "B") and k_id in role_map:
            wins[role_map[k_id][pref]] += 1
        elif pref == "TIE":
            wins["tie"] += 1
        else:
            wins["unrated"] += 1
    return {"unblinded_counts": wins}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Build frozen blind MP3 pack strictly on original synthetic MIDIs")
    parser.add_argument("--manifest", type=Path, default=None, help="CSV manifest with composition_id, source_midi_path, start_bar, end_bar, transition_desc")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/blind_listening_pilot_v1/technical_smoke_pack")
    parser.add_argument("--mix-profile", choices=("standard", "vocal_focus_v1"), default="vocal_focus_v1")
    parser.add_argument("--target-dbfs", type=float, default=-14.0)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--decode", type=Path, default=None)
    parser.add_argument("--sealed-key", type=Path, default=None)
    args = parser.parse_args()

    if args.decode is not None:
        kp = args.sealed_key or (args.decode.parent.parent / "sealed/sealed_blind_key.json")
        print(json.dumps(decode_ratings(args.decode, kp), indent=2))
        return

    inv = audit_original_local_inputs()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "original_input_inventory.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.smoke:
        specs = [s for s in SMOKE_ORIGINAL_SYNTH_SOURCES if Path(s["source_midi_path"]).is_file()]
    elif args.manifest is not None:
        by_song: dict[str, dict] = {}
        for r in csv.DictReader(args.manifest.open("r", encoding="utf-8")):
            sp = r.get("source_midi_path", "").strip()
            if not sp or not Path(sp).is_file():
                continue
            cid = r["composition_id"].strip()
            if cid not in by_song:
                by_song[cid] = {"composition_id": cid, "source_midi_path": sp, "excerpts": []}
            bars_tot, _ = _midi_bars_and_bpm(Path(sp))
            b0 = int(r.get("start_bar") or 1)
            b1 = int(r.get("end_bar") or min(bars_tot, b0 + 15))
            ex_id = (r.get("excerpt_id") or f"{cid}_E{len(by_song[cid]['excerpts']) + 1}").strip()
            by_song[cid]["excerpts"].append({
                "excerpt_id": ex_id, "start_bar": b0, "end_bar": b1,
                "transition_desc": r.get("transition_desc") or r.get("section_map") or f"Bars {b0}-{b1}",
            })
        specs = list(by_song.values())
        if not specs:
            print(json.dumps({"inventory": inv, "status": "no_populated_human_original_midis_in_manifest"}, indent=2))
            return
    else:
        parser.error("Specify either --smoke or --manifest <csv>")
        return

    ver = run_frozen_pilot_pack(specs, args.out_dir, mix_profile=args.mix_profile, target_dbfs=args.target_dbfs, seed=args.seed)
    print(json.dumps({"inventory": inv, "verification": ver}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
