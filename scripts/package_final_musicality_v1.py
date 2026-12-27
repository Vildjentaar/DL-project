"""Package final max-3 equal-loudness A/B clips and full Mode E song outputs under outputs/arrangement_musicality_v1."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from mido import MidiFile

from run_stage2_riff_and_band_lock import make_ab_clip
from songgen.cover.performance import midi_tick_seconds

H = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
ROOT = H / "outputs" / "arrangement_musicality_v1"
AB_DIR = ROOT / "ab_listening"
FULL_DIR = ROOT / "full_songs"


def copy_song_bundle(src_dir: Path, dst_dir: Path) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for fn in ("cover.mid", "cover.wav", "cover.mp3", "cover.json"):
        sp = src_dir / fn
        if sp.is_file():
            dp = dst_dir / fn
            shutil.copy2(sp, dp)
            copied[fn] = str(dp)
    return copied


def main() -> int:
    AB_DIR.mkdir(parents=True, exist_ok=True)
    FULL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy full new outputs for both songs (MIDI + MP3 bass_only)
    full_outputs = {
        "tubthumping_full_midi_modeE_phrased": copy_song_bundle(
            ROOT / "stage3_solo" / "tubthumping_modeE_phrased_solo",
            FULL_DIR / "tubthumping_full_midi_modeE_phrased",
        ),
        "tubthumping_mp3_bass_only_modeE": copy_song_bundle(
            ROOT / "stage2_riff_lock" / "tubthumping_mp3_bass_only_modeE",
            FULL_DIR / "tubthumping_mp3_bass_only_modeE",
        ),
        "heart_full_midi_modeE_phrased": copy_song_bundle(
            ROOT / "stage3_solo" / "heart_modeE_phrased_solo",
            FULL_DIR / "heart_full_midi_modeE_phrased",
        ),
    }

    # 2. Build the exact 3 final equal-loudness A/B clips
    # A/B 1: Tubthumping (MP3 bass_only, Bars 5-14 / 9.2 - 32.5s: Intro transition -> Chorus 1 two 4-bar riff returns -> quiet Verse drop!)
    ab1 = make_ab_clip(
        H / "outputs/release_candidate_local/stage2_runs/tubthumping_auto_bass_only/cover.wav",
        ROOT / "stage2_riff_lock/tubthumping_mp3_bass_only_modeE/cover.wav",
        "old_cleanD_bass_only",
        "new_modeE_cohesive_riff_bass_only",
        9.2,
        32.5,
        AB_DIR / "ab1_tubthumping_band_oldD_vs_newE",
    )
    ab1["what_to_listen_for"] = (
        "Olcu 5-14 (nakarat girisi + iki adet 4 olculuk riff donusu): ilk surumde (0.0-23.3 s) her yarim olcude "
        "eklenen 16'lik sus/pickup'larin olusturdugu kesintisiz GGGGGGGGGGGGGGGG duvari, cift crash'ler ve daginik kick/hat; "
        "ikinci surumde (24.8-48.1 s, ayni ses bankasi ve miks) 1. vurusta uzayan acik guc akoru + palm-mute 8'likler, "
        "2 olculuk riff hucresinin geri gelisi, 4. olcu bas yaklasim donusu ve bas-kick-snare kilitlenmesi."
    )

    # A/B 2: Heart - Straight On (Bars 70-78 / 144.00 - 162.78s: isolated old solo -> new phrased solo + Bar 75 band re-entry, byte-identical backing!)
    ab2 = make_ab_clip(
        ROOT / "stage3_solo/heart_modeE_legacy_solo/cover.wav",
        ROOT / "stage3_solo/heart_modeE_phrased_solo/cover.wav",
        "old_solo_same_modeE_backing",
        "new_phrased_solo_same_modeE_backing",
        144.00,
        162.78,
        AB_DIR / "ab2_heart_solo_old_vs_new_with_band_entry",
    )
    ab2["what_to_listen_for"] = (
        "Olcu 70-78 (eslik izleri iki surumde bayt duzeyinde bire bir ayni; yalnizca solo degisti, Olcu 75 grup girisi dahil): "
        "ilk surumde (0.0-18.78 s) pitchwheel=0 duz notalar, Olcu 71'de G#4 carpismasi ve Olcu 73'te 8 adet mekanik C5-B4 salinimi; "
        "ikinci surumde (20.28-39.07 s) 3 notalik cagri + nefes, daha yuksekte cevap + nefes, Olcu 73'te tek yonlu 5 notalik tirmanis "
        "ve Olcu 74'te bend + gecikmeli vibrato ile D5 cozulurken 4. vurustaki gitar/bas pickup + davul fill'inin Olcu 75 grup girisine baglanmasi."
    )

    # A/B 3: Timbre isolation on identical Mode E MIDI (Tubthumping Bars 5-14: single-track SF2 vs stereo double-track + recorded palm_mutes.npz)
    tub_mid = MidiFile(ROOT / "stage3_solo/tubthumping_modeE_phrased_solo/cover.mid")
    sec_map = midi_tick_seconds(tub_mid)
    tpb = tub_mid.ticks_per_beat
    ab3 = make_ab_clip(
        ROOT / "stage3_solo/tubthumping_modeE_phrased_solo/cover.wav",
        ROOT / "stage4_verify/timbre_tubthumping_recorded_mutes_and_stereo/cover.wav",
        "modeE_standard_sf2_render",
        "modeE_same_midi_stereo_and_recorded_palm_mutes",
        float(sec_map[4 * 4 * tpb]),
        float(sec_map[14 * 4 * tpb]),
        AB_DIR / "ab3_tubthumping_timbre_same_modeE_midi_sf2_vs_recorded_mutes",
    )
    ab3["what_to_listen_for"] = (
        "Olcu 5-14 (MIDI partisi ve tum nota/sure/hizlar bire bir ayni; yalnizca gitar render/tinisi degisti): "
        "ilk surumde (0.0-22.86 s) standart tek izli EGuitarFSBS-dist2 SF2 renderi; ikinci surumde (24.36-47.21 s) "
        "ayni acik akorlarin L/R ciftlenmis stereo SF2 ile, palm-mute vuruslarin ise gercek elektro gitar kaydi (palm_mutes.npz) "
        "ile calmasi — kalan yapayligin partiden mi tinidan mi kaynaklandigini ayirmak icin."
    )

    manifest = {
        "full_song_outputs": full_outputs,
        "ab_clips": {
            "1_tubthumping_band_oldD_vs_newE": ab1,
            "2_heart_solo_old_vs_new_with_band_entry": ab2,
            "3_tubthumping_timbre_same_midi_sf2_vs_recorded_mutes": ab3,
        },
    }
    manifest_path = AB_DIR / "ab_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in manifest["ab_clips"].items():
        print(f"OK {k}: {v['timeline'][0]['start_s']}-{v['timeline'][0]['end_s']}s vs {v['timeline'][2]['start_s']}-{v['timeline'][2]['end_s']}s | LUFS={v['matched_lufs']} | peak={v['peak_dbfs']}dBFS | clip={v['clipped_samples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
