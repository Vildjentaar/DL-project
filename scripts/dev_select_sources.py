"""List verified development-source candidates (motif_dev split) without touching held-out/calibration groups."""
import hashlib, json, sys
from pathlib import Path

import pandas as pd
from mido import MidiFile, tempo2bpm

from songgen.cover.band_cover import select_lead_key
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import choose_roles, read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
PKG = P / "screened_eval_handoff/screened_eval_handoff"
HELD_OUT = {"motif_eval", "cover_eval_target", "cover_eval_non_target", "excluded_overlap"}


def main():
    splits = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet")
    songs = pd.read_parquet(PKG / "data/unified-v1.songs.parquet")
    calib = pd.read_csv(PKG / "calibration/calibration_manifest.csv")
    calib_ids = set(calib["composition_id"])
    held = set(splits[splits.split.isin(HELD_OUT)].group_key_v2)
    calib_groups = set(splits[splits.composition_id.isin(calib_ids)].group_key_v2)
    dev = splits[(splits.split == "motif_dev") & ~splits.group_key_v2.isin(held | calib_groups)]
    print("motif_dev rows", int((splits.split == "motif_dev").sum()), "after exclusions", len(dev),
          "groups", dev.group_key_v2.nunique(), "calibration groups excluded", len(calib_groups))
    rows = []
    for rec in dev.merge(songs, on="composition_id", suffixes=("", "_s")).to_dict("records"):
        if rec["dataset_source"] != "starock_local":
            continue
        path = P / "data" / str(rec["local_path"]).replace("\\", "/")
        out = {"composition_id": rec["composition_id"], "group": rec["group_key_v2"], "artist": rec["artist"],
               "title": rec["title"], "path": str(path), "exists": path.is_file()}
        if path.is_file():
            data = path.read_bytes()
            out["sha256_ok"] = hashlib.sha256(data).hexdigest() == rec["sha256"]
            parts = read_parts(data)
            out["parsed_4_4"] = bool(parts)
            if parts:
                try:
                    key = select_lead_key(parts, None)
                    lead = monophonic(parts[key])
                    out["lead"] = [key[0], key[1], key[2], key[3][:20], len(lead)]
                except Exception as exc:
                    out["lead_error"] = str(exc)[:60]
                roles = choose_roles(parts)
                out["has_guitar_bass_drums"] = roles is not None
                mid = MidiFile(file=__import__("io").BytesIO(data))
                tempos = [round(tempo2bpm(m.tempo)) for m in mid.merged_track if m.type == "set_tempo"]
                out["tempos"] = sorted(set(tempos))[:5]
                out["bars"] = max(p + d for notes in parts.values() for p, _, d in notes) // 16
        rows.append(out)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
