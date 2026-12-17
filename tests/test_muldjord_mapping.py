from mido import Message, MidiTrack

from songgen.cover.performance import MULDJORD_DRUM_NOTES, retarget_track


def test_muldjord_kit_remaps_gm_hits_and_releases():
    original = MidiTrack([Message("note_on", channel=9, note=36, velocity=95),
                          Message("note_off", channel=9, note=36, time=30),
                          Message("note_on", channel=9, note=38, velocity=80, time=5),
                          Message("note_on", channel=9, note=42, velocity=70, time=4)])
    rendered = retarget_track(original, 0, 0, percussion=True, drum_notes=MULDJORD_DRUM_NOTES)
    hits = [msg for msg in rendered if msg.type in {"note_on", "note_off"}]
    assert [msg.note for msg in hits] == [48, 48, 50, 52]
    assert [msg.time for msg in hits] == [0, 30, 5, 4]
    standard = retarget_track(original, 0, 128, percussion=True)
    assert [msg.note for msg in standard if msg.type == "note_on"] == [36, 38, 42]
