"""Render three conditions per listening song with one engine/soundfont, match loudness, build comparison files."""
import csv, hashlib, json, subprocess, shutil, wave
from pathlib import Path
import numpy as np

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
E = P / "DL-project-handoff/outputs/screened_eval_full"
FS_EXE = P / r"DL-project-main\DL-project-main\outputs\listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
SF2 = P / r"DL-project-upstream\outputs\audit_deps\pretty_midi\TimGM6mb.sf2"
OUT = E / "listening_pack"
SR = 44100
CLIP_SEC = 18.0            # 16 s of music (8 bars at 120 bpm) + 2 s tail, identical for every clip
GAP = 1.5                  # silence between conditions in comparison file
SONGS = {
    "lamb_of_god_omerta": "single:gigamidi:71db70559b6db9eb9020b13d99537daa",
    "symphony_x_premonition": "grp2:cfbd1d58b2f7aca2",
    "earth_wind_fire_sunday_morning": "grp2:94b194a33e49eed7",
    "pink_floyd_marooned": "single:gigamidi:c12a8b810a65731bfe27b90223419f81",
}
COND = ("reference", "rule_based", "learned")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getframerate() == SR, (w.getsampwidth(), w.getframerate())
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768
    return x.reshape(-1, ch)


def write_wav(path, x):
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1]); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())


def kweight(x):
    A = 10 ** (3.999843853973347 / 40); w0 = 2 * np.pi * 1681.974450955533 / SR
    al = np.sin(w0) / (2 * 0.7071752369554196); c = np.cos(w0); sq = 2 * np.sqrt(A) * al
    b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
    a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    w1 = 2 * np.pi * 38.13547087602444 / SR; al2 = np.sin(w1) / (2 * 0.5003270373238773); c2 = np.cos(w1)
    b2 = [(1 + c2) / 2, -(1 + c2), (1 + c2) / 2]; a2 = [1 + al2, -2 * c2, 1 - al2]
    n = 1 << int(np.ceil(np.log2(len(x) + 8192)))
    om = 2 * np.pi * np.fft.rfftfreq(n)
    z = np.exp(-1j * om)
    H = np.ones_like(z)
    for bb, aa in ((b, a), (b2, a2)):
        H *= (bb[0] + bb[1] * z + bb[2] * z ** 2) / (aa[0] + aa[1] * z + aa[2] * z ** 2)
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * H[:, None], n, axis=0)[: len(x)]


def lufs(x):
    y = kweight(x); blk, hop = int(0.4 * SR), int(0.1 * SR)
    ms = np.array([np.sum(np.mean(y[i:i + blk] ** 2, axis=0)) for i in range(0, len(y) - blk + 1, hop)])
    l = -0.691 + 10 * np.log10(np.maximum(ms, 1e-12))
    keep = ms[l > -70]
    if not len(keep): return -70.0
    rel = -0.691 + 10 * np.log10(keep.mean()) - 10
    keep = ms[(l > -70) & (l > rel)]
    return float(-0.691 + 10 * np.log10(keep.mean()))


def render(mid, wav):
    cmd = [str(FS_EXE), "-ni", "-g", "0.6", "-r", str(SR), "-F", str(wav), str(SF2), str(mid)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode or not Path(wav).is_file():
        raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
    return " ".join(cmd)


def main():
    inv = {r["group_key"]: r for r in json.loads((E / "inventory.json").read_text(encoding="utf-8"))}
    OUT.mkdir(exist_ok=True)
    all_manifest = {"engine": "fluidsynth 2.6.3 (identical settings for all conditions: -g 0.6, default reverb/chorus, no per-condition changes)",
                    "fluidsynth_exe": str(FS_EXE), "soundfont": str(SF2), "soundfont_sha256": sha(SF2),
                    "sample_rate": SR, "clip_seconds": CLIP_SEC, "songs": {}}
    for slug, g in SONGS.items():
        r = inv[g]; d = OUT / slug; (d / "midi").mkdir(parents=True, exist_ok=True); (d / "raw").mkdir(exist_ok=True)
        mids = {"reference": E / "scores/restored_reference" / f"{g.replace(':', '_')}.reference_restored.mid",
                "rule_based": Path(r["rule_based_midi"]), "learned": Path(r["learned_midi"])}
        raw, cmds = {}, {}
        for c in COND:
            shutil.copy2(mids[c], d / "midi" / f"{c}.mid")
            wav = d / "raw" / f"{c}.raw.wav"
            cmds[c] = render(d / "midi" / f"{c}.mid", wav)
            x = read_wav(wav); n = int(CLIP_SEC * SR)
            raw[c] = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
        l = {c: lufs(raw[c]) for c in COND}
        pk = {c: float(np.max(np.abs(raw[c]))) for c in COND}
        # common target: mean loudness, lowered if any matched clip would exceed -1 dBFS peak
        target = float(np.mean(list(l.values())))
        for c in COND:
            if pk[c] > 0:
                target = min(target, l[c] + 20 * np.log10(10 ** (-1 / 20) / pk[c]))
        gains = {c: target - l[c] for c in COND}
        clips, check = {}, {}
        for c in COND:
            y = raw[c] * 10 ** (gains[c] / 20); clips[c] = y
            check[c] = {"raw_lufs": l[c], "raw_peak_dbfs": 20 * np.log10(max(pk[c], 1e-9)), "gain_db": gains[c],
                        "matched_lufs": lufs(y), "matched_peak_dbfs": 20 * np.log10(max(np.max(np.abs(y)), 1e-9))}
            write_wav(d / f"{c}.wav", y)
        gap = np.zeros((int(GAP * SR), 2)); pieces, t, timeline = [], 0.0, []
        for c in COND:
            timeline.append({"condition": c, "start_s": round(t, 3), "end_s": round(t + CLIP_SEC, 3),
                             "music_end_s": round(t + 16.0, 3)})
            pieces += [clips[c], gap]; t += CLIP_SEC + GAP
        write_wav(d / "comparison.wav", np.concatenate(pieces[:-1]))
        (d / "comparison_timeline.json").write_text(json.dumps(
            {"order": list(COND), "timeline": timeline, "note": "each clip = 16 s (8 bars at 120 bpm) + 2 s tail; 1.5 s silence between clips"}, indent=2), encoding="utf-8")
        with (d / "comparison_timeline.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(timeline[0])); w.writeheader(); w.writerows(timeline)
        (d / "loudness_gains.json").write_text(json.dumps({"target_lufs": target, "method": "ITU-R BS.1770 K-weighted gated loudness, pure gain, no limiter/compressor", "conditions": check}, indent=2), encoding="utf-8")
        all_manifest["songs"][slug] = {"group_key": g, "artist": r["artist"], "title": r["title"].strip(), "window": r["window"],
                                       "midi_sha256": {c: sha(d / "midi" / f"{c}.mid") for c in COND},
                                       "render_commands": cmds, "target_lufs": target,
                                       "gains_db": {c: gains[c] for c in COND}}
        print(slug, "rawpeaks", {c: round(pk[c],3) for c in COND}, {c: (round(l[c], 1), round(gains[c], 2), round(check[c]["matched_lufs"], 1)) for c in COND}, round(target, 1))
    (OUT / "render_manifest.json").write_text(json.dumps(all_manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
