"""Write comprehensive README/report for the 4-version arrangement study."""
import csv
import json
from pathlib import Path

OUT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\arrangement_dev")
d = json.load((OUT / "dev_results.json").open(encoding="utf-8"))
rm = json.load((OUT / "render_manifest.json").open(encoding="utf-8"))
metrics = list(csv.DictReader((OUT / "version_metrics.csv").open(encoding="utf-8-sig")))
bars = list(csv.DictReader((OUT / "per_bar_differences.csv").open(encoding="utf-8-sig")))

f = lambda x: "null" if x in ("", None) else f"{float(x):.3f}"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
pc = lambda x: "–" if x in ("", None, "None") else NAMES[int(x)]

lines = []
A = lines.append

A("# Kaynak-Duyarlı Aranjman İyileştirmesi — 4 Sürümlü Geliştirme Raporu (A / B / C / D)\n")
A("Tarih: 23 Aralık 2026 | Çalışma dalı: `dev/source-aware-arrangement`\n")
A("> **Önemli Metodoloji Notu:** 70 taranmış değerlendirme grubuna (`motif_eval`, `cover_eval_target`, `cover_eval_non_target`), bunların grup eşleşmelerine (`excluded_overlap`) ve bağımsız anotasyon için ayrılmış 3 kalibrasyon bestesine (`MB-DEV-005` Bad Religion, `MB-DEV-004` The Beatles, `MB-DEV-S01` Palestrina ve tüm alternatif aranjmanlarına) **hiçbir şekilde bakılmadı, açılmadı ve ayar/eşik seçiminde kullanılmadı**. Aşağıdaki sayısal metrikler yapısal doğrulama içindir; **dinleme kalitesinin yerine geçmez**. Hiçbir ses klibi model tarafından dinlenmemiştir.\n")

A("## 1. Geliştirme Girdileri ve Doğrulama\n")
A("`unified-v1.splits.v2.parquet` içindeki `motif_dev` bölmesinden, yerel diskte bulunan ve SHA-256 özeti manifest ile bire bir eşleşen 4 bağımsız grup seçildi:\n")
A("| Beste | Grup (`group_key_v2`) | Kaynak (`composition_id`) | Pencere (1-tabanlı) | Tempo | Güvenilir Armoni Yarı-Ölçüsü |\n|---|---|---|---:|---:|---:|")
for slug, s in d["songs"].items():
    t = s["verification"]["written_tempo_bpm"]
    w = s["window_start_bar_one_based"]
    A(f"| {s['artist']} — {s['title']} | `{s['group']}` | `{s['composition_id']}` | {w}–{w+7} | {t} BPM | {s['confident_half_bars']} / {s['half_bars']} |")
A("\nTüm 4 bestede otomatik doğrulamalar (`dev_results.json` -> `verification`):")
A("- `lead_notes_identical_in_objects = True` ve `lead_notes_identical_in_midi = True` (A, B, C, D sürümlerinin tamamında lead notaları, süreleri ve velocity değerleri bire bir aynı).")
A("- `tempo_and_meter_identical = True` (4/4 ölçü ve tempo haritası 4 sürümde de aynı).")
A("- `A_byte_identical_to_existing_writer = True` (A kontrol sürümü, mevcut `prototype.write_midi` çıktısıyla bayt düzeyinde bire bir aynı).\n")

A("## 2. Dört Sürümün Tanımı (İzole Değişiklikler)\n")
A("- **A (Kontrol):** Mevcut `band_cover.plan` + `band_cover.arrange` çıktısı (`band_planner.pt`, yeni eğitim yok, sabit velocity=90).")
A("- **B (A + Kaynak Armonisi):** Yalnızca `source_harmony` tahmininin güvenilir olduğu yarı-ölçülerde gitar ve bas kök/akor sesleri kaynak armoniye ve değişim anlarına bağlanır (`slots_left_to_planner` olan düşük güvenli bölmelerde A'nın planlayıcı akoru korunur). Akor değişimlerinden hemen önce yakın yönden yaklaşım/pickup notaları eklenir. Güç akorları zorla üçlüye çevrilmez (`metal` stilinde üçlü tınısı akoru bozmadan tek notalık melodik cevapla duyurulur).")
A("- **C (A + Kaynak Ölçü Etkinliği, Vurgu ve Cümleleme):** Armoni A ile aynı kalır. Pencere medyanının ±%20 bandı (`mid`) sabit kaynakları yapay olarak inceltmemek için korunur; belirgin düşüşlerde (`low`, <0.6×medyan civarı) veya lead/vokalin aktif olduğu orta yoğunlukta eşlik seyrekleşir, yükselişlerde (`high`) ve boşluklarda sürüş artar, ani yükseliş başlarına crash eklenir. Velocity sabit veya rastgele değildir: vuruş gücü (downbeat/backbeat), gitar-bas-kick birlikteliği, riff çekirdeği ve bölüm enerjisinden hesaplanır. İkinci 4 ölçülük cümlenin başında (ölçü 5–6) 1. cümlenin riff çekirdeği korunur; 7. ölçüde senkoplu itki + staccato artikülasyon, 8. ölçüde stop-time bitiriş ve trampet fill uygulanır.")
A("- **D (B + C):** B'nin armonik olarak hizalanmış notaları üzerine C'nin yoğunluk, cümleleme ve vurgu katmanı uygulanır.\n")

A("## 3. Beste Başına Sayısal Sonuçlar (Ölçüm — Dinleme Kalitesi Değildir)\n")
A("Referans ölçümleri, kaynak MIDI'den aynı 8 ölçünün `restore_reference` ile kanal/program/velocity korunarak kesilmesiyle elde edilmiştir (akor referansı el etiketi değil MIDI çıkarımıdır).\n")
A("| Beste | Sürüm | Akor Kökü | Kök + Maj/Min | Ölçü Etkinliği Kor. | Vurgu F1 (olay) | Riff Tekrar F1 | Gitar / Bas / Davul Nota | Gitar Farklı Vel. |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
for r in metrics:
    acc_str = "null" if r["accent_f1"] == "" else f"{float(r['accent_f1']):.3f} ({r['accent_events']})"
    A(f"| `{r['song']}` | **{r['version']}** | {f(r['root_accuracy'])} | {f(r['root_and_major_minor_accuracy'])} | {f(r['bar_activity_correlation'])} | {acc_str} | {f(r['riff_repeat_f1'])} | {r['n_rhythm_guitar']} / {r['n_bass']} / {r['n_drums']} | {r['guitar_unique_velocities']} |")

A("\n## 4. Gerilemeler, Ödünleşimler ve Sınırlamalar\n")
A("Bir ayarın her bestede ve her metrikte aynı anda iyileşme sağladığı varsayılmamalıdır; gözlenen gerilemeler şunlardır:\n")
A("1. **Riff Tekrar F1 düşüşü (`buddy_holly` A: 0.86 → B: 0.70 → C: 0.67 → D: 0.47; `chumbawamba` A: 0.80 → C: 0.53; `hall_oates` A: 0.60 → B/D: 0.43):** İki nedenden kaynaklanır. Birincisi, `buddy_holly`'de kaynak 5. ölçüde aniden seyrekleşir (23→9 atak, `low` katmanı); C ve D sürümleri kaynağı izleyerek 5. ölçüde gitarı seyrekleştirdiği için 1. ölçü (`high`, yoğun) ile 5. ölçü (`low`, seyrek) arasındaki bire bir nota örtüşmesi doğal olarak düşer (yalnızca güçlü vuruş çekirdeği korunur). İkincisi, B'de 1. ve 5. ölçüdeki kaynak akor yapıları veya geçiş pickup'ları farklı olduğunda mekanik kopya bozulur.")
A("2. **`buddy_holly` ölçü etkinliği korelasyonunda B > D (B: 0.90, C/D: 0.85, A: 0.81):** A ve B'yi yine geçse de, C/D'nin 8. ölçüde yaptığı stop-time cümle bitirişi + trampet fill kaynak 8. ölçüde düz devam ettiği için korelasyonu B'ye kıyasla 0.90'dan 0.85'e çeker.")
A("3. **`heart_straight_on` vurgu F1 = 0.00 (C ve D'de 104 vurgu olayı üretilmesine rağmen):** Kaynak MIDI'nin kendisinde tüm izlerde velocity tekdüzedir (`reference_accent_events = 0`, A ve B'de `null`). Kaynakta medyan üstü dinamik vurgu olayı bulunmadığı için C/D'nin ürettiği yapısal vurguların referansla kesişimi 0 çıkar. Ayrıca bu bestede kaynak etkinlik dar bir bantta (15–24) dalgalandığından korelasyon 0.30'da sabit kalmıştır.")
A("4. **Gitar nota sayısı artışı (B ve D):** A sürümü bazı yarı-ölçülerde eksik veya iki sesli kalırken B sürümü rock akor tınısını ve değişim pickup'larını tamamladığı için gitar nota sayısı artar (örn. `hall_oates` A: 146 → B: 212, D: 200). Yoğun bestelerde bu tınıyı kalınlaştırabilir; dinleyerek kontrol edilmelidir.\n")

A("## 5. Render ve Eş Ses Seviyesi Bilgileri\n")
A("- Motor ve ses bankası: FluidSynth 2.6.3 (`-g 0.6`), `TimGM6mb.sf2` (4 sürüm için özdeş ayarlar, kompresör/limiter/farklı preset yok).")
A("- Ses eşitleme: K-ağırlıklı kapılı LUFS üzerinden yalnızca saf lineer gain (`render_manifest.json` ve her klasördeki `render_info.json` içinde kayıtlı; sürüm gain farkları ±0.73 dB aralığında). Her beste klasöründe `A.wav`, `B.wav`, `C.wav`, `D.wav` ve ardışık `comparison_ABCD.wav` (aralarda 1.5 s boşluk) yer alır.\n")

A("## 6. Yusuf İçin En Açıklayıcı İki Dinleme Karşılaştırması\n")
A("1. **Buddy Holly — That'll Be The Day.2 (`buddy_holly_thatll_be_the_day`, ölçü 13–20, 127 BPM):**")
A("   - **Neden dinlenmeli:** Hem B'nin hem C'nin etkisini ve aralarındaki ödünleşimi en net ayıran örnek. A'da akor kökü isabeti 0.40 (maj/min 0.00) iken B ve D'de 1.00'a (maj/min 0.93–1.00) çıkar; 16 yarı-ölçünün 15'i güvenilir armonidir ve 1 düşük güvenli bölme planlayıcıya bırakılmıştır. Aynı pencerede kaynak 5. ölçüde aniden düşer (23→9 atak): A ve B 5. ölçüde yoğun çalmaya devam ederken C ve D 5. ölçüyü seyrekleştirip 6. ölçü girişine yükseliş crash'i koyar, 7–8. ölçüde ikinci cümleyi senkop ve stop-time bitirişle kapatır.")
A(f"   - **Dosya:** `{OUT / 'buddy_holly_thatll_be_the_day' / 'comparison_ABCD.wav'}` (ve ayrı klipler `A.wav`..`D.wav`, MIDI'ler `A.mid`..`D.mid`).\n")
A("2. **Chumbawamba — Tubthumping (`chumbawamba_tubthumping`, ölçü 5–12, 105 BPM):**")
A("   - **Neden dinlenmeli:** Seyrek bir giriş ölçüsünden (`bar 1`: 12 atak, `low`) tam grup sürüşüne (`bar 2–8`: 40–42 atak) sıçrayan keskin bir bölüm geçişi içerir. A sürümü armoniyi tutturamaz (kök 0.47, maj/min 0.11) ve tekdüze velocity=90 ile çalar; B armoniyi A→D→G döngüsüne oturtur (kök 1.00, maj/min 1.00); C 1. ölçüyü açıp 2. ölçü patlamasını crash ve güçlü vuruş/birliktelik aksanlarıyla (vurgu F1: 0.00 → 0.46, 19 farklı gitar velocity seviyesi) kurar; D her ikisini birleştirir.")
A(f"   - **Dosya:** `{OUT / 'chumbawamba_tubthumping' / 'comparison_ABCD.wav'}` (ve ayrı klipler `A.wav`..`D.wav`, MIDI'ler `A.mid`..`D.mid`).\n")

(OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
print("Wrote", OUT / "README.md")
