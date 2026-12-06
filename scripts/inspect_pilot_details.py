"""Deep dive inspection into LLM pilot picks vs guitar rule picks on the 40 pilot songs.
"""

from __future__ import annotations
import pandas as pd
from songgen.data.roles_guitar import pick_guitar_roles
from songgen.data.roles_schema import gm_family, gm_program_name

llm = pd.read_parquet("data/parquet/picks_llm_pilot40.parquet")
tracks = pd.read_parquet("data/parquet/tracks.parquet")
base = pd.read_parquet("data/parquet/picks.parquet")
used = base.groupby("song_id").track_idxs.apply(lambda s: {int(i) for v in s for i in v}).to_dict()

songs = llm.song_id.unique()

print(f"=== Detailed Inspection of 40 Pilot Songs ===")
guitar_songs = 0
for sid in songs:
    sub = tracks[tracks.song_id == sid]
    g_tracks = sub[~sub.is_drum & (sub.program.between(24, 31)) & (sub.n_notes >= 16)]
    has_guitar = len(g_tracks) > 0
    if has_guitar:
        guitar_songs += 1
    
    r_pick = pick_guitar_roles(sub, used.get(sid, ()))
    llm_sub = llm[llm.song_id == sid].set_index("role")
    
    llm_rhy_idx = llm_sub.loc["rhythm", "track_idx"]
    llm_rhy_fam = llm_sub.loc["rhythm", "family"]
    llm_rhy_conf = llm_sub.loc["rhythm", "confidence"]
    llm_rhy_reason = llm_sub.loc["rhythm", "reasoning"]

    llm_lead_idx = llm_sub.loc["lead", "track_idx"]
    llm_lead_fam = llm_sub.loc["lead", "family"]
    llm_lead_conf = llm_sub.loc["lead", "confidence"]
    llm_lead_reason = llm_sub.loc["lead", "reasoning"]

    # Show cases where guitars exist
    if has_guitar:
        print(f"\nSong: {sid}")
        print(f"  Available guitars in MIDI ({len(g_tracks)} tracks):")
        for g in g_tracks.itertuples():
            print(f"    [Trk {g.track_idx}] '{g.name}' Prog {g.program} ({gm_program_name(g.program)}) | Poly {g.mean_polyphony:.1f} | Npb {g.notes_per_bar:.1f} | Range {g.pitch_min}-{g.pitch_max}")
        print(f"  -> Guitar Rule Picker : Rhythm={r_pick.get('rhythm')}, Lead={r_pick.get('lead')}")
        print(f"  -> LLM Functional Pick: Rhythm=Trk {llm_rhy_idx} ({llm_rhy_fam}, conf {llm_rhy_conf:.2f}) '{llm_rhy_reason}'")
        print(f"                         Lead  =Trk {llm_lead_idx} ({llm_lead_fam}, conf {llm_lead_conf:.2f}) '{llm_lead_reason}'")

print(f"\nTotal songs with guitars in pilot: {guitar_songs} / {len(songs)}")
