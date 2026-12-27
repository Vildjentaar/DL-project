"""Modular CLI for Metal GTX Full keyswitch export, SFZ DI render, local amp/cab chain, and full-band mix/MP3.

Each stage can be run independently or end-to-end:
  1. export    : cover.mid + cover.json -> cover_metal_gtx_rhythm.mid + metal_gtx_export.json
  2. render-di : cover_metal_gtx_rhythm.mid + 01-METAL-GTX Full.sfz -> metal_gtx_rhythm_di.wav
                 (OR skip render-di and feed a Plogue sforzando exported DI WAV directly into amp-cab!)
  3. amp-cab   : DI WAV -> metal_gtx_rhythm_amp.wav
  4. mix-mp3   : amp WAV + cover stems (drums, bass, lead, lead_guitar) -> cover_metal_gtx.wav + .mp3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    apply_metal_amp_cab,
    export_metal_gtx_from_cover,
    mix_metal_gtx_into_cover,
    render_metal_gtx_sfz_di,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export cover_metal_gtx_rhythm.mid from cover.mid + cover.json")
    p_exp.add_argument("cover_dir", type=Path)
    p_exp.add_argument("--out-midi", type=Path, default=None)
    p_exp.add_argument("--out-json", type=Path, default=None)

    p_di = sub.add_parser("render-di", help="Render keyswitch MIDI offline via local Metal GTX Full SFZ FLAC samples")
    p_di.add_argument("keyswitch_midi", type=Path)
    p_di.add_argument("out_di_wav", type=Path)
    p_di.add_argument("--sfz", type=Path, default=DEFAULT_METAL_GTX_SFZ)
    p_di.add_argument("--mono", action="store_true", help="Disable dual-RR stereo double tracking")

    p_amp = sub.add_parser("amp-cab", help="Process a Metal GTX DI WAV (offline SFZ or sforzando) through amp+cab")
    p_amp.add_argument("di_wav", type=Path)
    p_amp.add_argument("out_amp_wav", type=Path)
    p_amp.add_argument("--drive-db", type=float, default=19.0)
    p_amp.add_argument("--target-dbfs", type=float, default=-14.0)

    p_mix = sub.add_parser("mix-mp3", help="Mix Metal GTX amp WAV with existing cover stems and encode MP3")
    p_mix.add_argument("cover_dir", type=Path)
    p_mix.add_argument("amp_wav", type=Path)
    p_mix.add_argument("out_wav", type=Path)
    p_mix.add_argument("--out-mp3", type=Path, default=None)
    p_mix.add_argument("--mix-profile", choices=("standard", "vocal_focus_v1"), default="vocal_focus_v1")
    p_mix.add_argument("--real-vocal", action="store_true")

    p_all = sub.add_parser("all", help="Run export -> render-di (or external DI) -> amp-cab -> mix-mp3")
    p_all.add_argument("cover_dir", type=Path)
    p_all.add_argument("--out-dir", type=Path, default=None)
    p_all.add_argument("--sfz", type=Path, default=DEFAULT_METAL_GTX_SFZ)
    p_all.add_argument("--external-di-wav", type=Path, default=None,
                       help="Optional DI WAV captured from Plogue sforzando GUI (skips offline SFZ render)")
    p_all.add_argument("--drive-db", type=float, default=19.0)
    p_all.add_argument("--mix-profile", choices=("standard", "vocal_focus_v1"), default="vocal_focus_v1")
    p_all.add_argument("--real-vocal", action="store_true")

    args = parser.parse_args()

    if args.cmd == "export":
        cov_dir = args.cover_dir
        rep = json.loads((cov_dir / "cover.json").read_text(encoding="utf-8"))
        out_mid = args.out_midi or (cov_dir / "cover_metal_gtx_rhythm.mid")
        out_js = args.out_json or (cov_dir / "metal_gtx_export.json")
        stats = export_metal_gtx_from_cover(cov_dir / "cover.mid", rep, out_mid, output_json_path=out_js)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.cmd == "render-di":
        stats = render_metal_gtx_sfz_di(
            args.keyswitch_midi, args.sfz, args.out_di_wav, stereo_double=not args.mono
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.cmd == "amp-cab":
        stats = apply_metal_amp_cab(
            args.di_wav, args.out_amp_wav, drive_db=args.drive_db, target_active_dbfs=args.target_dbfs
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.cmd == "mix-mp3":
        stats = mix_metal_gtx_into_cover(
            args.cover_dir,
            args.amp_wav,
            args.out_wav,
            output_mp3=args.out_mp3,
            mix_profile=args.mix_profile,
            has_real_vocal=args.real_vocal,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.cmd == "all":
        cov_dir = args.cover_dir
        out_dir = args.out_dir or cov_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        rep = json.loads((cov_dir / "cover.json").read_text(encoding="utf-8"))
        ks_mid = out_dir / "cover_metal_gtx_rhythm.mid"
        ks_js = out_dir / "metal_gtx_export.json"
        exp_stats = export_metal_gtx_from_cover(cov_dir / "cover.mid", rep, ks_mid, output_json_path=ks_js)

        if args.external_di_wav is not None:
            di_wav = args.external_di_wav
            di_stats = {"engine": "external_sforzando_di", "di_wav": str(di_wav.resolve())}
        else:
            di_wav = out_dir / "metal_gtx_rhythm_di.wav"
            di_stats = render_metal_gtx_sfz_di(ks_mid, args.sfz, di_wav, stereo_double=True)

        amp_wav = out_dir / "metal_gtx_rhythm_amp.wav"
        amp_stats = apply_metal_amp_cab(di_wav, amp_wav, drive_db=args.drive_db)

        mix_stats = None
        if (cov_dir / "drums.wav").is_file():
            mix_stats = mix_metal_gtx_into_cover(
                cov_dir,
                amp_wav,
                out_dir / "cover_metal_gtx.wav",
                output_mp3=out_dir / "cover_metal_gtx.mp3",
                mix_profile=args.mix_profile,
                has_real_vocal=args.real_vocal,
            )

        summary = {"export": exp_stats, "di": di_stats, "amp_cab": amp_stats, "mix": mix_stats}
        (out_dir / "metal_gtx_pipeline_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
