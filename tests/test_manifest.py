"""Tests for the dataset manifest and audit comparison."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import pretty_midi
import pytest

from songgen.data.filters import FilterParams
from songgen.data.manifest import (
    _jaccard_bottomk,
    build_lmd,
    build_starock,
    compare,
    composition_key,
    fuzzy_clusters,
    normalize_name,
)
from songgen.data.splits import assign_split


def _write_midi(path: Path, pitches=(60, 62, 64, 65), guitar: bool = True) -> None:
    """Eight bars of a simple 4/4 arrangement, written deterministically."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=480)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for beat in range(16):
        drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=beat * 0.25,
                                           end=beat * 0.25 + 0.1))
    pm.instruments.append(drums)
    bass = pretty_midi.Instrument(program=34, name="Bass")
    for beat in range(16):
        bass.notes.append(pretty_midi.Note(velocity=90, pitch=40, start=beat * 0.5,
                                          end=beat * 0.5 + 0.45))
    pm.instruments.append(bass)
    if guitar:
        lead = pretty_midi.Instrument(program=27, name="Lead Guitar")
        for i, pitch in enumerate(pitches * 16):
            lead.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=i * 0.25,
                                              end=i * 0.25 + 0.2))
        pm.instruments.append(lead)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


def test_normalize_and_key():
    assert normalize_name("AC/DC") == "acdc"
    assert normalize_name("AC_DC") == "acdc"
    assert composition_key("The Beatles", "Hey Jude!") == composition_key("the_beatles", "hey jude")


def test_jaccard_and_fuzzy_clusters():
    assert _jaccard_bottomk([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert _jaccard_bottomk([1, 2, 3], [4, 5, 6]) == 0.0
    shared = list(range(30)) + [100, 101]
    almost = list(range(30)) + [102, 103]
    different = list(range(200, 232))
    clusters = fuzzy_clusters({"a": shared, "b": almost, "c": different})
    assert clusters["a"] == clusters["b"] == "a"
    assert "c" not in clusters


def test_build_starock_manifest(tmp_path):
    data = tmp_path / "data"
    _write_midi(data / "Artist_One" / "song.mid")
    _write_midi(data / "Artist_One" / "song_copy.mid")   # near-identical edition
    _write_midi(data / "Artist_Two" / "other.mid", pitches=(50, 52, 55, 57))
    out = tmp_path / "manifests"

    meta = build_starock(data, out, "test", None, workers=1,
                         params=FilterParams(min_bars=0, min_active_tracks=1), fuzzy=True)

    songs = pd.read_parquet(out / "starock-test.songs.parquet")
    tracks = pd.read_parquet(out / "starock-test.tracks.parquet")
    assert meta["counts"]["compositions"] == 3
    assert len(songs) == 3
    assert set(songs.columns) >= {
        "composition_id", "composition_key", "source_sha256", "roles_present",
        "has_three_roles", "split", "dedupe_group", "status", "drop_reason",
    }
    assert songs.composition_key.is_unique
    assert {"drums", "bass", "lead"} <= set(songs.iloc[0].roles_present)
    assert "drums" in set(tracks.role)
    # the two editions of the same arrangement are clustered together
    pair = songs[songs.composition_id.str.startswith("Artist_One/")]
    assert pair.dedupe_group.nunique() == 1
    assert pair.dedupe_group.iloc[0] != ""
    # a different arrangement is not swept into the cluster
    assert songs[songs.composition_id.str.startswith("Artist_Two/")].dedupe_group.iloc[0] == ""
    # splits are stable and artist-level
    assert songs[songs.artist == "Artist_One"].split.nunique() == 1
    assert set(songs.split) <= {"train", "val", "test"}
    assert assign_split("Artist_One") == songs[songs.artist == "Artist_One"].split.iloc[0]


def test_build_lmd_manifest_fully_joined(tmp_path):
    track_id = "TRABCDEFGHIJKLMNOP"
    midi_path = tmp_path / "track.mid"
    _write_midi(midi_path)

    lmd = tmp_path / "lmd_matched.tar.gz"
    with tarfile.open(lmd, "w:gz") as archive:
        archive.add(midi_path, arcname=f"{track_id}/edition_a.mid")
        archive.add(midi_path, arcname=f"{track_id}/edition_b.mid")  # one edition kept
        archive.add(midi_path, arcname="TRZZZZZZZZZZZZZZZZ/other.mid")

    labels = tmp_path / "msd_tagtraum_cd2c.cls.zip"
    with ZipFile(labels, "w", ZIP_DEFLATED) as archive:
        archive.writestr("msd_tagtraum_cd2c.cls", f"# comment\n{track_id}\tRock\n")

    out = tmp_path / "manifests"
    meta = build_lmd(lmd, labels, "Rock", out, "test", limit=None, seed=42,
                     params=FilterParams(min_bars=0, min_active_tracks=1), fuzzy=True)
    songs = pd.read_parquet(out / "lmd_tagtraum-test.songs.parquet")
    assert meta["counts"]["compositions"] == 1
    assert songs.iloc[0].composition_id == track_id
    assert songs.iloc[0].genre_label == "Rock"
    assert songs.iloc[0].composition_key == track_id


def test_compare_report(tmp_path):
    data = tmp_path / "data"
    _write_midi(data / "Artist_One" / "song.mid")
    out = tmp_path / "manifests"
    meta = build_starock(data, out, "test", None, workers=1,
                         params=FilterParams(min_bars=0, min_active_tracks=1), fuzzy=True)
    meta_path = out / f"starock-{meta['version']}.meta.json"
    report = tmp_path / "comparison.md"
    compare([meta_path, meta_path], report)
    text = report.read_text(encoding="utf-8")
    assert "Dataset comparison" in text
    assert "Stable 4/4 rate" in text
    assert "shared composition keys" in text
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_json["schema_version"] == 1
