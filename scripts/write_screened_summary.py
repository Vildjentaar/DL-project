import json, csv
from pathlib import Path
E = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\screened_eval_full")
s = json.loads((E / "scores/summary_stats.json").read_text(encoding="utf-8"))
v = json.loads((E / "verification.json").read_text(encoding="utf-8"))
inv = {r["group_key"]: r for r in json.loads((E / "inventory.json").read_text(encoding="utf-8"))}
cases = {c["id"]: c for c in json.loads((E / "scores/paired_scores.json").read_text(encoding="utf-8"))["cases"]}
f = lambda x: "null" if x is None else f"{x:.3f}"
names = {"root_accuracy": "Akor kökü eşleşmesi", "root_and_major_minor_accuracy": "Kök + majör/minör",
         "bar_activity_correlation": "Ölçü etkinliği korelasyonu (Pearson)", "accent_f1": "Velocity vurgu F1",
         "riff_repeat_f1": "Ritim gitarı tekrar F1 (1. ve 5. ölçü)"}
def table(block):
    out = ["| Ölçüm | Kural tabanlı | Öğrenilmiş | Ortak beste (n) | Referans öz-kontrol (n) |", "|---|---:|---:|---:|---:|"]
    for k, n in names.items():
        e = block["metrics"][k]; p = e["paired_common_set"]
        out.append(f"| {n} | {f(p['rule_based_mean'])} | {f(p['learned_mean'])} | {p['n_songs']} | {f(e['reference_self_check']['mean'])} ({e['reference_self_check']['n_measurable']}) |")
    return "\n".join(out)
picks = [
 ("single:gigamidi:71db70559b6db9eb9020b13d99537daa", "Öğrenilmiş öne çıkıyor", "kök eşleşmesi 0,86 (kural 0,43); iki yöntemde de etkinlik korelasyonu pozitif"),
 ("grp2:cfbd1d58b2f7aca2", "Kural tabanlı öne çıkıyor", "kök eşleşmesi 0,57 (öğrenilmiş 0,00); etkinlik korelasyonu öğrenilmişte 0,57"),
 ("grp2:94b194a33e49eed7", "İkisi de zorlanmış (pilot)", "kök eşleşmesi 0 / 0, etkinlik korelasyonları negatif"),
 ("single:gigamidi:c12a8b810a65731bfe27b90223419f81", "İkisi de zorlanmış", "kök eşleşmesi 0 / 0, vurgu ölçülemedi"),
]
lines = []
A = lines.append
A("# Taranmış 70 grup — üç koşullu ön karşılaştırma\n")
A("23 Aralık 2026. **70 grup ortak taranmış ön karşılaştırma setidir; tam v2 bağımsız testi olarak raporlanmaz.** Yeni model eğitimi yapılmadı, checkpoint değişmedi, hiçbir şey dışarı yüklenmedi.\n")
A("## Durum\n")
A(f"- Kalan grup üretimi: **64/64 tamamlandı, 0 başarısız** (`remaining/errors.jsonl` yok). Tekrar çalıştırma 64 grubu atladı, üzerine yazmadı.")
A(f"- Pilot yeniden üretim: 6/6; kimlik, motif, pencere, olay sayıları ve Jaccard paketle eşleşti. Üç koşul ölçümleri (`paired_scores.json`) bundle'daki pilot sonuçlarla bire bir (1e-9) yeniden çıktı.")
A(f"- 6 pilot + 64 yeni grup, `run_manifest.csv`'deki 70 kimlikle tam ve tekil eşleşti; 70 kaynak SHA-256 doğrulandı; ölçüm 70/70 beste için tamamlandı.\n")
A("## Kullanılan komutlar\n")
A("Python: `Labs\\MIT_Lab3\\.venv` (torch 2.11, CUDA yok gerekli değil). Bu ortamda `mido`/`packaging` yoktu; ortama dokunmadan yerel `_extra_site` klasörüne kopyalanıp `PYTHONPATH`'e eklendi. `pip install -e` denenmedi, `code\\src` doğrudan kullanıldı (runner kendisi ekliyor).\n")
A("```powershell\n$env:PYTHONPATH=\"$E\\_extra_site\"\n# her grup için tek satırlık manifest ile, değiştirilmemiş runner (--source-manifest ... --group-set pilot|remaining --audit --splits --models)\npython DL-project-handoff\\scripts\\run_screened_remaining.py --package screened_eval_handoff\\screened_eval_handoff --out $E\\pilot_rerun --group-set pilot\npython DL-project-handoff\\scripts\\run_screened_remaining.py --package screened_eval_handoff\\screened_eval_handoff --out $E\\remaining --group-set remaining\n# ölçüm (prepare_screened_bundle.restore_reference + score_screened_midi.score_case yeniden kullanıldı)\npython DL-project-handoff\\scripts\\prepare_screened_bundle.py screened_eval_bundle $E\\pilot_bundle_rescore\npython DL-project-handoff\\scripts\\score_screened_full.py --package ... --run-dirs $E\\pilot_rerun $E\\remaining --out $E\\scores\npython DL-project-handoff\\scripts\\finalize_screened_full.py\n```\n")
A("Runner tek tek gruplar için çağrıldığından bir beste durursa diğerleri sürer; hata `errors.jsonl`'a grup kimliğiyle yazılır. Bu çalıştırmada hata olmadı.\n")
A("## Ölçüm yöntemi\n")
A("- Referans: orijinal `reference.mid` **kullanılmadı**; kaynak MIDI'den rapordaki aynı sekiz ölçü `restore_reference` ile kanal/program/velocity korunarak yeniden kesildi.\n- **Akor referansı el etiketli değil, MIDI'den tahmin edildi** (70/70 `reference_midi_inference`). Skorlar tahmin eşleşmesidir.\n- Tanımsız değerler `null`. Ortalamalar ölçülebilir ortak bestelerde alınır; `n` her metrik için verilir. Referans öz-kontrol sütunu referansın kendi değeridir (riffte referansın gitar izi yoksa ölçülemez).\n- Velocity vurgu F1: ölçülebilir bestelerin hepsinde iki koşulda da 0; üretilen MIDI'lerde sabit velocity olduğu için bu bir yöntem bulgusu, kalite değil.\n- Olay Jaccard ve riff tekrar puanı müzikal kalite değildir; riff tekrarı yalnız iç tutarlılığı gösterir.\n")
A("## Genel (70 beste)\n"); A(table(s["overall"])); A("")
for p in ("motif_eval", "cover_eval_target", "cover_eval_non_target"):
    A(f"## {p} ({s['by_partition'][p]['n_songs']} beste)\n"); A(table(s["by_partition"][p])); A("")
A("Yorum: öğrenilmiş koşul kök eşleşmesinde ortalamada önde (0,33 vs 0,26), ama bu MIDI'den tahmin edilen akorlarla ve beste başına çok değişken. Majör/minör neredeyse hiç tanınmıyor (güç akorları). Etkinlik korelasyonu iki koşulda da ortalamada ≈0/negatif. Her metrik ayrı bakılmalı; müzikal üstünlük iddiası yok.\n")
A("## Dinleme turu\n")
A("Seçim, beste başına kök eşleşmesi ve etkinlik korelasyonu farklarına dayanır (sadece sayısal; müzikal kalite dinlenerek doğrulanmalı).\n")
for g, role, why in picks:
    r = inv[g]
    A(f"### {r['artist']} — {r['title'].strip()} ({r['partition']}) — {role}\n- Gerekçe: {why}\n- Grup: `{g}`, pencere ölçü {r['window']['start_bar']}–{r['window']['start_bar']+7}\n- source: `{r['source_midi']}`\n- reference (orijinal dışa aktarma, kanalları birleştirir): `{r['reference_midi']}`\n- restored reference: `{E}\\scores\\restored_reference\\{g.replace(':','_')}.reference_restored.mid`\n- rule_based: `{r['rule_based_midi']}`\n- learned: `{r['learned_midi']}`\n")
A("## Dosyalar\n")
A("`scores/per_song_results.csv`, `scores/paired_scores.json`, `scores/summary_stats.json`, `inventory.csv|json`, `remaining_production_report.json`, `verification.json`, `remaining/groups/*/`, `pilot_rerun/groups/*/`.\n")
A("## Kalan engeller\n- Akor referansı el etiketli değil; kalibrasyon etiketleri doldurulmadı (istenmedi).\n- Üretilen MIDI'lerde sabit velocity vurgu ölçümünü anlamsız kılıyor.\n- Tam v2 bağımsız test iddiası yok; 70 grup ortak ön karşılaştırma seti.\n- Torch/donanım farkı küçük sayısal sapma yaratabilir; burada pilotlar bire bir eşleşti.\n")
(E / "SUMMARY.md").write_text("\n".join(lines).replace("$E", str(E)), encoding="utf-8")
print("ok")
