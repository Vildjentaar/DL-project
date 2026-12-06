"""Artist-level train/val/test splits (S6).

Songs from the same artist always share a split (the artist is the folder
name), and the assignment is a fixed hash so it never changes between runs.
Multiple labelings of one song therefore stay together automatically.
"""

from __future__ import annotations

import hashlib

SPLIT_SALT = "songgen-split-v1"
TRAIN_PCT, VAL_PCT = 90, 5  # remaining 5% is test


def artist_of(song_id: str) -> str:
    return song_id.split("/")[0].strip().lower()


def assign_split(artist: str, salt: str = SPLIT_SALT) -> str:
    digest = hashlib.sha256(f"{salt}|{artist.strip().lower()}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < TRAIN_PCT:
        return "train"
    if bucket < TRAIN_PCT + VAL_PCT:
        return "val"
    return "test"


def split_of_song(song_id: str) -> str:
    return assign_split(artist_of(song_id))
