import tempfile
from pathlib import Path
import pretty_midi
import pytest

from songgen.tokens import vocab as V
from songgen.tokens.encode import Event, encode_bars
from songgen.render.export_midi import (
    events_to_midi,
    export_role_tokens_to_midi,
    export_multitrack_tokens,
    export_chunk_from_store,
)


def test_events_to_midi_drums():
    evs = [
        Event(0, 0, 0, 0),   # kick (class 0 -> GM 36)
        Event(0, 4, 1, 0),   # snare (class 1 -> GM 38)
        Event(0, 2, 3, 0),   # closed hat (class 3 -> GM 42)
    ]
    pm = events_to_midi("drums", evs, tempo=120.0)
    assert len(pm.instruments) == 1
    inst = pm.instruments[0]
    assert inst.is_drum is True
    pitches = {n.pitch for n in inst.notes}
    assert pitches == {36, 38, 42}
    assert all(n.end > n.start for n in inst.notes)


def test_events_to_midi_pitched_with_transposition():
    evs = [
        Event(0, 0, 60, 4),  # C4, quarter note
        Event(0, 4, 64, 4),  # E4, quarter note
    ]
    # No transpose
    pm0 = events_to_midi("lead", evs, tempo=120.0, transpose=0)
    inst0 = pm0.instruments[0]
    assert inst0.is_drum is False
    assert inst0.program == 30  # Distortion Guitar
    assert [n.pitch for n in inst0.notes] == [60, 64]

    # Transpose +2 semitones
    pm2 = events_to_midi("lead", evs, tempo=120.0, transpose=2)
    inst2 = pm2.instruments[0]
    assert [n.pitch for n in inst2.notes] == [62, 66]


def test_export_role_tokens_to_midi(tmp_path):
    evs = [Event(0, 0, 40, 4), Event(0, 8, 43, 8)]
    toks = encode_bars("rhythm", evs, 1)
    out_f = tmp_path / "rhythm_test.mid"

    res = export_role_tokens_to_midi("rhythm", toks, out_f, tempo=130.0)
    assert res == out_f
    assert out_f.exists()

    # Re-parse with pretty_midi to ensure standard MIDI compliance
    pm = pretty_midi.PrettyMIDI(str(out_f))
    assert len(pm.instruments) == 1
    assert len(pm.instruments[0].notes) == 2
    assert pm.get_tempo_changes()[1][0] == pytest.approx(130.0, abs=0.01)


def test_export_multitrack_tokens(tmp_path):
    drum_evs = [Event(0, 0, 0, 0), Event(0, 8, 1, 0)]
    bass_evs = [Event(0, 0, 36, 4), Event(0, 8, 38, 4)]
    rhy_evs = [Event(0, 0, 52, 4), Event(0, 0, 55, 4), Event(0, 0, 59, 4)]

    role_toks = {
        "drums": encode_bars("drums", drum_evs, 1),
        "bass": encode_bars("bass", bass_evs, 1),
        "rhythm": encode_bars("rhythm", rhy_evs, 1),
    }

    written = export_multitrack_tokens(
        role_tokens=role_toks,
        out_dir=tmp_path,
        prefix="demo",
        tempo=124.0,
        export_combined=True,
    )

    assert (tmp_path / "demo_drums.mid").exists()
    assert (tmp_path / "demo_bass.mid").exists()
    assert (tmp_path / "demo_rhythm.mid").exists()
    assert (tmp_path / "demo_multitrack.mid").exists()
    assert "drums" in written and "bass" in written and "rhythm" in written and "multitrack" in written

    # Check multi-track file has 3 distinct tracks
    pm_multi = pretty_midi.PrettyMIDI(str(tmp_path / "demo_multitrack.mid"))
    assert len(pm_multi.instruments) == 3
    inst_names = [inst.name for inst in pm_multi.instruments]
    assert "Drums" in inst_names
    assert "Bass (Finger)" in inst_names
    assert "Rhythm Guitar" in inst_names
