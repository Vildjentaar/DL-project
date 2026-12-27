"""v2 stage 2a: per-bar evidence (activity, lead density, harmony loop, accents) for section decisions on motif_dev sources."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from songgen.cover import source_aware as sa
from songgen.cover.band_cover import select_lead_key
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
SONGS = {
    "heart": (P / r"data\data\Heart\Straight_On.mid", 5),
    "tub": (P / r"data\data\Chumbawamba\Tubthumping.mid", 6),
}


def bar_features(path, lead_track):
    parts = read_parts(path.read_bytes())
    lk = select_lead_key(parts, lead_track)
    lead = monophonic(parts[lk])
    bars = (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16
    counts = sa.bar_activity(parts, lk, bars)
    lead_on = np.zeros(bars); lead_dur = np.zeros(bars)
    for pos, _, d in lead:
        if pos // 16 < bars:
            lead_on[pos // 16] += 1; lead_dur[pos // 16] += d
    chords = source_harmony(None, parts, lk, bars * 2, use_markers=False)
    sig = []
    for b in range(bars):
        a, c = chords[2 * b], chords[2 * b + 1]
        sig.append(((a.root, tuple(a.tones)) if a else None, (c.root, tuple(c.tones)) if c else None))
    # total pitched+drum note onsets per bar (all tracks) and mean velocity is not available in parts; use onsets
    total = np.zeros(bars)
    for key, ns in parts.items():
        for pos, _, _ in ns:
            if pos // 16 < bars:
                total[pos // 16] += 1
    return dict(bars=bars, counts=counts, lead_on=lead_on, lead_dur=lead_dur, total=total, sig=sig)


def main():
    out = {}
    for name, (path, lt) in SONGS.items():
        f = bar_features(path, lt)
        bars = f["bars"]
        print(f"=== {name}: {bars} bars ===")
        c = f["counts"]
        print("counts   :", c.astype(int).tolist())
        print("lead_on  :", f["lead_on"].astype(int).tolist())
        print("total    :", f["total"].astype(int).tolist())
        # chord-loop repetition: distance between 4-bar chord windows
        sigs = f["sig"]
        rep = []
        for b in range(0, bars - 3):
            w = sigs[b:b + 4]
            same = [k for k in range(0, b) if sigs[k:k + 4] == w]
            rep.append(len(same))
        print("chord-4bar-window earlier repeats:", rep)
        out[name] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.items() if k != "sig"}
        out[name]["chord_repeats"] = rep
    Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\arrangement_musicality_v2").mkdir(parents=True, exist_ok=True)
    (Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\arrangement_musicality_v2") / "section_evidence.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
