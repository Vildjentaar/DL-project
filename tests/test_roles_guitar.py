import pandas as pd

from songgen.data.roles_guitar import pick_guitar_roles


def tracks(*rows):
    cols = ["track_idx", "name", "program", "is_drum", "n_notes", "mean_polyphony"]
    return pd.DataFrame(rows, columns=cols)


def test_two_guitars_split_by_polyphony():
    t = tracks((1, "Guitar 1", 25, False, 400, 2.6), (2, "Guitar 2", 29, False, 300, 1.05))
    assert pick_guitar_roles(t) == {"lead": 2, "rhythm": 1}


def test_name_hint_overrides_polyphony():
    # A polyphonic track explicitly named "Lead Guitar" is the lead.
    t = tracks((1, "Lead Guitar", 29, False, 300, 1.8), (2, "Rhythm", 25, False, 400, 2.9))
    assert pick_guitar_roles(t) == {"lead": 1, "rhythm": 2}


def test_single_chordal_track_is_rhythm_only():
    assert pick_guitar_roles(tracks((1, "Gtr", 25, False, 400, 2.8))) == {"rhythm": 1}


def test_single_monophonic_track_is_lead_only():
    assert pick_guitar_roles(tracks((1, "Gtr", 30, False, 200, 1.0))) == {"lead": 1}


def test_ambiguous_single_track_abstains():
    assert pick_guitar_roles(tracks((1, "Gtr", 25, False, 400, 1.5))) == {}


def test_a_track_never_fills_both_roles():
    t = tracks((1, "Gtr A", 25, False, 400, 1.0), (2, "Gtr B", 25, False, 400, 1.1))
    picks = pick_guitar_roles(t)
    assert picks.get("lead") == 1 and "rhythm" not in picks  # B is not chordal enough: abstain


def test_non_guitar_drums_short_and_excluded_tracks_ignored():
    t = tracks(
        (1, "Piano", 0, False, 500, 3.0),          # not a guitar program
        (2, "Drums", 30, True, 500, 1.0),          # drum channel
        (3, "Tiny", 25, False, 10, 2.5),           # too few notes
        (4, "Bass-as-guitar", 25, False, 400, 2.5),  # already used by bass
    )
    assert pick_guitar_roles(t, exclude={4}) == {}


def test_program_28_muted_chug_excluded_from_lead_by_default():
    # Monophonic muted guitar chug with no name hint should NOT be assigned to lead
    t = tracks((1, "Muted Gtr", 28, False, 600, 1.02))
    assert pick_guitar_roles(t) == {}


def test_program_28_melodic_exception_retained_in_lead():
    # Monophonic muted guitar explicitly named Solo / Lead IS retained in lead
    t = tracks((1, "Solo Muted Gitr", 28, False, 400, 1.05))
    assert pick_guitar_roles(t) == {"lead": 1}


def test_program_28_does_not_hijack_lead_from_real_lead_guitar():
    # Unnamed muted chug (program 28, poly 1.0) must not beat an overdriven guitar (program 29, poly 1.15)
    t = tracks(
        (1, "Muted Track", 28, False, 800, 1.00),
        (2, "Guitar Overdrive", 29, False, 500, 1.15),
    )
    assert pick_guitar_roles(t) == {"lead": 2}

