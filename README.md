# Motif-Guided Rock/Metal Cover Generation

Deep Learning course project, 2026 · Demirhan Uray and Yusuf Kalkan

This project turns a source composition into an editable rock or metal band arrangement. It preserves the selected lead and the MIDI tempo map, then builds new rhythm guitar, bass and drum parts around the source harmony, activity and phrasing. The symbolic output is the interface to a DAW, instrument plugin or other renderer.

## Current handoff

- [Run the arrangement engine and connect a renderer](docs/renderer-handoff.md) for the current **BandPlanner V2b + Mode E + RoleVelocity V4** profile, supported inputs and output contract.
- [Read the development and evaluation report](docs/arrangement-development/README.md) for model changes, experiments, data provenance, metrics and discarded candidates.
- [Read the original symbolic handoff](docs/symbolic-cover-handoff.md) for the earlier motif-guided workflow and initial checkpoints.

Install Python 3.11+ and run `python -m pip install -e ".[cover]"`. Place the two release checkpoints in `models/` and run:

```text
python -m songgen.cover.render_handoff input.mid exports/demo
```

The output includes `cover.mid`, individual MIDI tracks under `parts/`, `cover.json` and `render_manifest.json`. Use `--metal-gtx` only when the selected guitar instrument consumes the Metal GTX keyswitch layout. An aligned lead WAV can accompany parts derived from audio input. For audio input, local transcription assets are required as described in the handoff.

Training archives, checkpoints, commercial recordings and third-party instrument assets are managed outside Git. The team handoff ZIP contains the two release weights and an original synthetic MIDI example. The current delivery was exercised on metal MIDI, rock MIDI and local audio input. The repository suite passed 216 tests with two PyTorch deprecation warnings. Run `python -m pytest -q` after installing the project and any dependencies required by the tests.
