"""Measurement-based per-bar diagnosis for the listening-pack songs (no audio listening involved)."""
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from mido import MidiFile

from score_screened_midi import load_condition

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
E = P / "DL-project-handoff/outputs/screened_eval_full"
PACK = E / "listening_pack"
COND = ("reference", "rule_based", "learned")
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BARS = 8


def parse(path, generated):
    mid = MidiFile(path); tpb = mid.ticks_per_beat; notes = []
    for track in mid.tracks:
        programs = defaultdict(int); active = defaultdict(list); tname = (track.name or "").lower()
        tick = 0
        for m in track:
            tick += m.time
            if m.type == "program_change": programs[m.channel] = m.program
            elif m.type == "note_on" and m.velocity: active[(m.channel, m.note)].append((tick, programs[m.channel], m.velocity))
            elif m.type in ("note_on", "note_off") and active[(m.channel, m.note)]:
                on, prog, vel = active[(m.channel, m.note)].pop(0)
                step = int(round(4 * on / tpb))
                if m.channel == 9: role = "drums"
                elif generated and tname in ("bass", "rhythm", "lead", "drums"): role = {"rhythm": "guitar", "lead": "lead"}.get(tname, tname)
                elif 32 <= prog <= 39: role = "bass"
                elif 24 <= prog <= 31: role = "guitar"
                else: role = "other"
                if 0 <= step < BARS * 16:
                    notes.append({"step": step, "bar": step // 16, "pos": step % 16, "pitch": m.note, "vel": vel, "role": role})
    return notes


def f1(a, b):
    return None if not (a or b) else 2 * len(a & b) / (len(a) + len(b))


def jac(a, b):
    return None if not (a or b) else len(a & b) / len(a | b)


def bass_pcs(notes):
    out = []
    bass = [n for n in notes if n["role"] == "bass"]
    src = "bass_program"
    if not bass:
        bass = [n for n in notes if n["role"] != "drums"]; src = "lowest_pitch_fallback"
    for b in range(BARS):
        bn = [n for n in bass if n["bar"] == b]
        if not bn: out.append(None); continue
        if src == "lowest_pitch_fallback":
            by = defaultdict(list)
            for n in bn: by[n["step"]].append(n["pitch"])
            pcs = [min(v) % 12 for v in by.values()]
        else: pcs = [n["pitch"] % 12 for n in bn]
        out.append(Counter(pcs).most_common(1)[0][0])
    return out, src


def role_stats(notes):
    res = {}
    for role in sorted({n["role"] for n in notes}):
        rn = [n for n in notes if n["role"] == role]; v = [n["vel"] for n in rn]
        res[role] = {"notes": len(rn), "per_bar": [sum(n["bar"] == b for n in rn) for b in range(BARS)],
                     "velocity": {"unique": len(set(v)), "min": min(v), "max": max(v), "std": round(float(np.std(v)), 2)},
                     "on_beat_share": round(sum(n["pos"] % 4 == 0 for n in rn) / len(rn), 3),
                     "offbeat_16th_share": round(sum(n["pos"] % 2 == 1 for n in rn) / len(rn), 3),
                     "downbeat_share": round(sum(n["pos"] == 0 for n in rn) / len(rn), 3)}
    return res


def overlap(notes):
    pos = lambda sel: {n["step"] for n in notes if sel(n)}
    g, b, d = pos(lambda n: n["role"] == "guitar"), pos(lambda n: n["role"] == "bass"), pos(lambda n: n["role"] == "drums")
    kick = pos(lambda n: n["role"] == "drums" and n["pitch"] in (35, 36)); snare = pos(lambda n: n["role"] == "drums" and n["pitch"] in (38, 40))
    r = lambda x: None if x is None else round(x, 3)
    return {"guitar_bass_onset_jaccard": r(jac(g, b)), "guitar_drums_onset_jaccard": r(jac(g, d)),
            "bass_drums_onset_jaccard": r(jac(b, d)), "bass_kick_onset_jaccard": r(jac(b, kick)),
            "guitar_kick_or_snare_share": r(len(g & (kick | snare)) / len(g)) if g else None,
            "n_guitar_onsets": len(g), "n_bass_onsets": len(b), "n_drum_onsets": len(d)}


def riff(notes, riff_roles=("guitar",)):
    sel = [n for n in notes if n["role"] in riff_roles]
    ev = lambda bar: {(n["pos"], n["pitch"]) for n in sel if n["bar"] == bar}
    evv = lambda bar: {(n["pos"], n["pitch"]): n["vel"] for n in sel if n["bar"] == bar}
    a, b = ev(0), ev(4); va, vb = evv(0), evv(4)
    norm = lambda s: {(p, (q - min(s, key=lambda x: (x[0], x[1]))[1]) % 12) for p, q in s} if s else set()
    shared = a & b
    allev = lambda bar: {(n["pos"], n["pitch"], n["vel"], n["role"]) for n in notes if n["bar"] == bar}
    r = lambda x: None if x is None else round(x, 3)
    return {"notes_bar1": len(a), "notes_bar5": len(b), "exact_f1_pitch_and_position": r(f1(a, b)),
            "transposition_normalized_f1": r(f1(norm(a), norm(b))),
            "shared_events_with_identical_velocity": (sum(va[k] == vb[k] for k in shared) / len(shared)) if shared else None,
            "all_roles_exact_identical_pitch_pos_vel_f1_bar1_vs_bar5": r(f1(allev(0), allev(4)))}


def phrase(total, chord_roots, notes):
    out = []
    for half, start in (("bar 1-4", 0), ("bar 5-8", 4)):
        c = total[start:start + 4]; mean = float(np.mean(c)) if np.mean(c) else 1
        peak = int(np.argmax(c[1:])) + 1 if len(c) > 1 else 0
        last = c[3]
        dr = [sum(n["bar"] == start + i and n["role"] == "drums" for n in notes) for i in range(4)]
        fr, lr = chord_roots[2 * start], chord_roots[2 * start + 7]
        out.append({"span": half, "start_bar": start + 1, "bar_note_counts": c, "peak_after_start_bar": start + peak + 1,
                    "last_bar_vs_span_mean": round(last / mean, 2), "last_bar_drum_vs_prior_mean": round(dr[3] / (np.mean(dr[:3]) or 1), 2),
                    "first_chord_root": None if fr is None else NAMES[fr], "last_chord_root": None if lr is None else NAMES[lr],
                    "returns_to_first_root_at_end": None if fr is None or lr is None else fr == lr})
    return out


def analyze(slug, spec):
    d = PACK / slug
    cases = {c["id"]: c for c in json.loads((E / "scores/paired_inputs.json").read_text(encoding="utf-8"))["cases"]}
    case = cases[spec["group_key"]]
    data = {}
    for c in COND:
        notes = parse(d / "midi" / f"{c}.mid", c != "reference")
        chords, _, activity, accents, _ = load_condition(E / "scores", case[c], BARS)
        roots = [None if x is None else x.root for x in chords]
        bpc, bsrc = bass_pcs(notes)
        total = [sum(n["bar"] == b for n in notes) for b in range(BARS)]
        data[c] = {"notes": notes, "roots": roots, "tones": [None if x is None else sorted(x.tones) for x in chords],
                   "bass_pc": bpc, "bass_src": bsrc, "total": total, "activity": activity.tolist(),
                   "roles": role_stats(notes), "overlap": overlap(notes),
                   "riff": riff(notes), "phrase": phrase(total, roots, notes)}
    ref = data["reference"]; res = {"group_key": spec["group_key"], "conditions": {}}
    med = float(np.median(ref["total"])) or 1
    res["source_density"] = {"median_notes_per_bar": med,
                             "sparse_bars_lt_0.6_median": [b + 1 for b, v in enumerate(ref["total"]) if v < 0.6 * med],
                             "dense_bars_gt_1.4_median": [b + 1 for b, v in enumerate(ref["total"]) if v > 1.4 * med]}
    for c in COND[1:]:
        o = data[c]
        rm = [f"{i//2+1}.{i%2+1}" for i, (a, b) in enumerate(zip(ref["roots"], o["roots"])) if a is not None and b is not None and a != b]
        agree = [f"{i//2+1}.{i%2+1}" for i, (a, b) in enumerate(zip(ref["roots"], o["roots"])) if a is not None and b is not None and a == b]
        bm = [i + 1 for i, (a, b) in enumerate(zip(ref["bass_pc"], o["bass_pc"])) if a is not None and b is not None and a != b]
        dref = np.diff(ref["total"]); dc = np.diff(o["total"])
        nz = dref != 0
        follow = float(np.mean(np.sign(dref[nz]) == np.sign(dc[nz]))) if nz.any() else None
        corr = float(np.corrcoef(ref["total"], o["total"])[0, 1]) if np.std(ref["total"]) > 0 and np.std(o["total"]) > 0 else None
        res["conditions"][c] = {"root_mismatch_halfbars": rm, "root_agree_halfbars": agree, "bass_pc_mismatch_bars": bm,
                                "density_change_direction_agreement": follow, "note_count_corr": corr,
                                "notes_per_bar": o["total"]}
    # listening candidates
    dis = []
    for b in range(BARS):
        s = 0.0
        for k in (2 * b, 2 * b + 1):
            s += (data["rule_based"]["roots"][k] != data["learned"]["roots"][k]) * 1.0
        s += (data["rule_based"]["bass_pc"][b] != data["learned"]["bass_pc"][b]) * 1.0
        s += abs(data["rule_based"]["total"][b] - data["learned"]["total"][b]) / max(1, max(data["rule_based"]["total"][b], data["learned"]["total"][b]))
        dis.append(s)
    trans = [0] + [abs(int(x)) for x in np.diff(ref["total"])]
    res["listening_candidates"] = {"most_divergent_rule_vs_learned_bar": int(np.argmax(dis)) + 1,
                                   "largest_source_density_change_bar": int(np.argmax(trans)) + 1}
    return data, res


def fmt(x):
    return "null" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def pc(x): return "–" if x is None else NAMES[x]


def write_md(slug, spec, data, res):
    d = PACK / slug; ref = data["reference"]; tl = json.loads((d / "comparison_timeline.json").read_text())["timeline"]
    t0 = {t["condition"]: t["start_s"] for t in tl}
    L = []; A = L.append
    A(f"# Teşhis: {spec['artist']} — {spec['title']}\n")
    A("Etiketler: **[ÖLÇÜM]** MIDI'den hesaplandı; **[HEURİSTİK]** MIDI'den çıkarılan varsayım, doğrulanmadı; **[DİNLENMEDİ]** ses dinlenmedi, dinleme yorumu yok. Akorlar MIDI'den tahmin edilmiştir (el etiketi yok). Tüm bar numaraları 1 tabanlı, pencere kaynağın "
      f"{spec['window']['start_bar']}. ölçüsünden başlar; tempo 120 bpm (2 s/ölçü).\n")
    A("## 1. Akor kökü ve bas hareketi [ÖLÇÜM]\n")
    A("| Yarım ölçü | " + " | ".join(f"{i//2+1}.{i%2+1}" for i in range(16)) + " |\n|---|" + "---|" * 16)
    for c in COND: A(f"| {c} | " + " | ".join(pc(x) for x in data[c]["roots"]) + " |")
    A("")
    A("| Ölçü | " + " | ".join(str(i + 1) for i in range(8)) + " |\n|---|" + "---|" * 8)
    for c in COND: A(f"| bas {c} ({data[c]['bass_src']}) | " + " | ".join(pc(x) for x in data[c]["bass_pc"]) + " |")
    A("")
    for c in COND[1:]:
        o = res["conditions"][c]
        A(f"- {c}: akor kökü kaynaktan ayrılan yarım ölçüler: {', '.join(o['root_mismatch_halfbars']) or 'yok'}; eşleşenler: {', '.join(o['root_agree_halfbars']) or 'yok'}; baskın bas notası kaynaktan ayrılan ölçüler: {o['bass_pc_mismatch_bars'] or 'yok'}.")
    A("")
    A("## 2. Yoğunluk [ÖLÇÜM]\n")
    A("| Ölçü | " + " | ".join(str(i + 1) for i in range(8)) + " |\n|---|" + "---|" * 8)
    for c in COND: A(f"| nota/ölçü {c} | " + " | ".join(map(str, data[c]["total"])) + " |")
    sd = res["source_density"]
    A(f"\nKaynak medyanı {sd['median_notes_per_bar']:.0f} nota/ölçü. Seyrek ölçüler (<0,6×medyan): {sd['sparse_bars_lt_0.6_median'] or 'yok'}; yoğun ölçüler (>1,4×medyan): {sd['dense_bars_gt_1.4_median'] or 'yok'}.")
    for c in COND[1:]:
        o = res["conditions"][c]
        A(f"- {c}: ölçü-ölçü değişim yönü kaynakla uyumu {fmt(o['density_change_direction_agreement'])}, nota sayısı korelasyonu {fmt(o['note_count_corr'])}.")
    A("\n## 3. Roller ve vurgular [ÖLÇÜM]\n")
    A("| Koşul | Rol | Nota | Velocity (farklı/min–maks/std) | Vuruş üstü payı | 16'lık zayıf pay | Ölçü başı payı |\n|---|---|---:|---|---:|---:|---:|")
    for c in COND:
        for role, s in data[c]["roles"].items():
            v = s["velocity"]
            A(f"| {c} | {role} | {s['notes']} | {v['unique']} / {v['min']}–{v['max']} / {v['std']} | {s['on_beat_share']} | {s['offbeat_16th_share']} | {s['downbeat_share']} |")
    A("\nRoller arası onset örtüşmesi:\n")
    A("| Koşul | gitar∩bas | gitar∩davul | bas∩davul | bas∩kick | gitar onsetlerinin kick/snare ile çakışma payı |\n|---|---:|---:|---:|---:|---:|")
    for c in COND:
        o = data[c]["overlap"]
        A(f"| {c} | {fmt(o['guitar_bass_onset_jaccard'])} | {fmt(o['guitar_drums_onset_jaccard'])} | {fmt(o['bass_drums_onset_jaccard'])} | {fmt(o['bass_kick_onset_jaccard'])} | {fmt(o['guitar_kick_or_snare_share'])} |")
    A("\nAyrı değerlendirme: *velocity değişimi* = tablodaki farklı velocity sayısı/std (1 farklı değer = hiç dinamik değişim yok); *ritmik vurgu* = vuruş üstü/ölçü başı payları ve roller arası örtüşme; *nota yoğunluğu* = bölüm 2 ve rol başına nota sayıları. Üç ölçüt birbirinden bağımsızdır; biri diğerini kanıtlamaz.\n")
    A("## 4. Riff tekrarı (1. ve 5. ölçü) [ÖLÇÜM]\n")
    A("| Koşul | Nota b1/b5 | Tam F1 (perde+konum) | Transpoze-normalize F1 | Ortak olaylarda aynı velocity | Tüm roller tam aynı F1 |\n|---|---|---:|---:|---:|---:|")
    for c in COND:
        r = data[c]["riff"]
        A(f"| {c} | {r['notes_bar1']}/{r['notes_bar5']} | {fmt(r['exact_f1_pitch_and_position'])} | {fmt(r['transposition_normalized_f1'])} | {fmt(r['shared_events_with_identical_velocity'])} | {fmt(r['all_roles_exact_identical_pitch_pos_vel_f1_bar1_vs_bar5'])} |")
    A("\nTam F1 ve velocity aynılığı 1,0'a yakınsa iki konum mekanik kopyadır (dinamik/ifade farkı yok). Bu ölçü müzikal kalite değildir.\n")
    A("### Cümle başı / cevap / çözülme [HEURİSTİK]\n")
    A("Başlangıç = motif yerleşimleri (ölçü 1 ve 5, runner ayarı, kesin). Cevap adayı = başlangıçtan sonraki en yoğun ölçü; çözülme adayı = dört ölçülük bölümün son ölçüsünde yoğunluk düşüşü ve/veya akor kökünün bölüm başı köküne dönmesi.\n")
    A("| Koşul | Bölüm | Nota/ölçü | Cevap adayı ölçü | Son ölçü / bölüm ort. | Son ölçü davul / önceki ort. | Başlangıç→bitiş kökü |\n|---|---|---|---:|---:|---:|---|")
    for c in COND:
        for p in data[c]["phrase"]:
            A(f"| {c} | {p['span']} | {p['bar_note_counts']} | {p['peak_after_start_bar']} | {p['last_bar_vs_span_mean']} | {p['last_bar_drum_vs_prior_mean']} | {p['first_chord_root']}→{p['last_chord_root']} ({'döner' if p['returns_to_first_root_at_end'] else 'dönmez'}) |")
    lc = res["listening_candidates"]
    A("\n## 5. Dinlemeye değer ölçüler [ÖLÇÜM tabanlı öneri; DİNLENMEDİ]\n")
    for key, why in (("most_divergent_rule_vs_learned_bar", "kural tabanlı ile öğrenilmiş arasında akor kökü, bas notası ve nota yoğunluğu farkının en büyük olduğu ölçü"),
                     ("largest_source_density_change_bar", "kaynakta önceki ölçüye göre nota sayısının en çok değiştiği ölçü (iki cover'ın izleyip izlemediği buradan duyulabilir)")):
        b = lc[key]
        A(f"- Ölçü {b}: {why}. Klip içi zaman {2*(b-1)}–{2*b} s; karşılaştırma dosyasında reference {t0['reference']+2*(b-1):.1f} s, rule_based {t0['rule_based']+2*(b-1):.1f} s, learned {t0['learned']+2*(b-1):.1f} s.")
    A("\n## 6. Dinleme yorumu\n[DİNLENMEDİ] Bu belgede işitsel yorum yoktur; yalnız MIDI ölçümleri raporlanmıştır.\n")
    (d / "diagnosis.md").write_text("\n".join(L), encoding="utf-8")


def main():
    man = json.loads((PACK / "render_manifest.json").read_text(encoding="utf-8"))["songs"]
    summary = {}
    for slug, spec in man.items():
        data, res = analyze(slug, spec)
        slim = {c: {k: v for k, v in data[c].items() if k not in ("notes",)} for c in COND}
        (PACK / slug / "diagnosis.json").write_text(json.dumps({"summary": res, "per_condition": slim}, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        write_md(slug, spec, data, res)
        summary[slug] = res
        print(slug, res["listening_candidates"], res["source_density"])
    return summary


if __name__ == "__main__":
    main()
