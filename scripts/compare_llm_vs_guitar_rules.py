"""Compare LLM role picks (pilot) with the guitar rule picker on the same songs.

Usage: python scripts/compare_llm_vs_guitar_rules.py data/parquet/picks_llm_pilot40.parquet
"""
import sys

import pandas as pd

from songgen.data.roles_guitar import pick_guitar_roles
from songgen.data.roles_schema import gm_family

llm = pd.read_parquet(sys.argv[1])
tracks = pd.read_parquet("data/parquet/tracks.parquet").set_index(["song_id", "track_idx"])
songs = llm.song_id.unique()
base = pd.read_parquet("data/parquet/picks.parquet")
used = base.groupby("song_id").track_idxs.apply(lambda s: {int(i) for v in s for i in v}).to_dict()
alltracks = pd.read_parquet("data/parquet/tracks.parquet")

fam = {"rhythm": {}, "lead": {}}
agree = {"rhythm": [0, 0], "lead": [0, 0]}  # [same track, both picked a guitar]
for sid in songs:
    rules = pick_guitar_roles(alltracks[alltracks.song_id == sid], used.get(sid, ()))
    for role in ("rhythm", "lead"):
        row = llm[(llm.song_id == sid) & (llm.role == role)].iloc[0]
        if pd.isna(row.track_idx):
            f = "abstain"
        else:
            f = gm_family(int(tracks.loc[(sid, int(row.track_idx)), "program"]))
            if f == "guitar" and role in rules:
                agree[role][1] += 1
                agree[role][0] += int(int(row.track_idx) == rules[role])
        fam[role][f] = fam[role].get(f, 0) + 1

print(f"{len(songs)} songs")
for role in fam:
    ordered = sorted(fam[role].items(), key=lambda kv: -kv[1])
    print(f"LLM {role}: " + ", ".join(f"{k}={v}" for k, v in ordered))
    same, both = agree[role]
    print(f"   when LLM and rules both chose a guitar: same track {same}/{both}")
