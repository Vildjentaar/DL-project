# Rock/metal MIDI teslim adayı

> Bu belge önceki deney profilini kaydeder. Güncel çalıştırma komutu ve model paketi için [renderer handoff](renderer-handoff.md) belgesini kullanın.

Ders demosu için Mode E, `melodic_v2` ve temiz band planner birlikte kullanılır. Planner melodi özelliklerinden yarım ölçülük armoni ve grup vuruşları önerir. Mode E kaynak armonisi, bölüm etkinliği ve lead alanıyla bu önerileri düzenler. Solo uygun boşlukta ayrı bir elektro gitar izi olarak eklenir. Kısa cevap, eşlik bölümünü ya da sonraki riff'in sırasını değiştirmez.

## Başka bilgisayarda MIDI çıkarımı

Repo kökünde komutları çalıştır. `input.mid` yerine kullanma yetkin olan 4/4 MIDI dosyasını, checkpoint yolu yerine ekipten aldığın temiz planner dosyasını yaz. Buradaki MIDI yolu için ses bankası, FluidSynth veya transkripsiyon modeli gerekmiyor.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[cover]"
$checkpoint = ".\band_planner_clean_v2.pt"
$expected = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"
if ((Get-FileHash -Algorithm SHA256 $checkpoint).Hash -ne $expected) {
    throw "Beklenmeyen clean band planner SHA-256"
}
& $python -m songgen.cover.cover_song ".\input.mid" $checkpoint "-" ".\outputs\demo" --style metal --arrangement-mode E --solo-mode melodic_v2 --full-song --add-solo --midi-only
```

`outputs/demo` altında `cover.mid` ve `cover.json` oluşur. Otomatik lead seçimi yanlış izi alırsa `--lead-track N` ile MIDI'nin sıfır tabanlı iz numarasını ver. Çıktının `cover.json` kaydında `arrangement_mode` değerinin `E` ve `arrangement_pipeline` değerinin `source_aware_E` olduğunu kontrol et. `solo_notes` uygun boşluk yoksa sıfır olabilir.

## Yalnızca melodi içeren MIDI için (lead-only armoni adayı)

Giriş MIDI'sinde yalnızca tek bir melodi izi varsa (bas, eşlik ve akor işareti yoksa), mevcut çok-izli teslim adayını değiştirmeden aşağıdaki opt-in komutla bağlamsal melodi-only armoni tahmincisi (`lead_harmony_v3.pt`) kullanılabilir. Bu yol `band_planner_clean_v2.pt` groove tahminini birebir dondurur (`0.0` fark) ve yalnızca melodi üzerinden tahmin edilen majör/minör akorları `color_layer_v1` ile cover çıktısına aktarır:

```powershell
$planner = ".\outputs\clean_band_v2\run_clean_v2\band_planner_clean_v2.pt"
$lead_harmony = ".\outputs\arrangement_lead_harmony_v3\lead_harmony_v3.pt"
$expected_lh = "cda4314af07bde441c79c34da525f053ce081ef51507c25380d1d5475ffa46a7"
if ((Get-FileHash -Algorithm SHA256 $lead_harmony).Hash -ne $expected_lh) {
    throw "Beklenmeyen lead_harmony_v3 SHA-256"
}
& $python -m songgen.cover.cover_song ".\melody_only.mid" $planner "-" ".\outputs\demo_lead_only" `
  --style metal --arrangement-mode E --solo-mode melodic_v2 --full-song --add-solo `
  --guitar-articulation articulated_v1 --section-energy-mode role_guided_v1 `
  --harmony-color-mode color_layer_v1 --lead-harmony-checkpoint $lead_harmony --midi-only
```

Çok izli MIDI veya MP3 girişlerinde mevcut çok-izli aday (`--lead-harmony-checkpoint` olmadan, `band_planner_clean_v2.pt`) kullanılmaya devam eder.

## Ölçüm

- Mevcut taranmış setin desteklenen **48/70** kısa penceresinde solo modu değişikliği lead ve eşlik olaylarına veya beş skora yansımadı. 22 dışlama ölçü haritası veya melodik iz kapsamıyla ilgili.
- Ortak tam solo slotu olan **28/28** şarkıda iki solo sürümü de sembolik kontrolden geçti ve lead, gitar, bas ve davul eşliği aynı kaldı. İncelenen iki ölçülük cevap beş gitar notası üretti ve önceki eşlik farkları giderildi.
- Tempo denetimindeki Kyrie örneğinde kaynak ve iki çıktının tick çözünürlüğü ile üç etkin tempo olayı eşleşti. Kaynaktaki aynı değerli tekrarlar conductor izinde tekilleştiriliyor.
- Aynı Mode E ve aynı pencereler üzerinde sabit plan → öğrenilmiş planner karşılaştırmasında akor kökü **0,829 → 0,853** ve kök ile majör/minör **0,358 → 0,389** (47 geçerli çift). Akor referansı MIDI'den tahmin edildi. Etkinlik korelasyonu **0,008 → 0,012** (45 çift), vurgu F1 **0,218 → 0,218**, riff tekrar F1 **0,796 → 0,801** (48 çift). 48 MIDI çiftinin 11'i bayt düzeyinde aynı. Bu deney, sabit bir backbeat ve melodiden çıkarılan güç akoru planına karşı ölçülen katkıdır.
- Son tam test koşusu **165 geçti**. Python paketi wheel olarak derlendi ve mevcut bağımlılıklarla kaynak ağacından ayrı çalıştırıldı. Başka bilgisayarda bağımlılık kurulumu ve demo provası ekip devrinden önce yapılmalı.

Yerel değerlendirme arşivi varsa aynı planner karşılaştırmasını `python scripts/compare_release_planner.py` ile yeniden çalıştır. Betik, arşiv manifestine ve önceki eşleşmiş v2 sonuçlarının yollarına ihtiyaç duyar. Demo için bu arşiv gerekmez.

## Sesli demo öncesi açık işler

1. **Enstrüman sesi ve çalım.** Önceki dinlemelerde gitarın klavyeye benzemesi, tiz ve kısa vuruşlar esas sorunlardı. Aynı MIDI’yi sabit miksle kullanarak ses bankası, sustain ve artikülasyonun katkısını ölçmek bir sonraki ses deneyinin konusu.
2. **Kaynağın bölüm enerjisi.** Öğrenilmiş planlayıcının kısa pencerelerdeki etkinlik korelasyonu yaklaşık sıfır. Kıta–nakarat yoğunluk farkını ve vurguyu daha iyi takip etmek için bağımsız geliştirme bestelerinde bölüm düzeyinde ölçüm gerekiyor.
3. **Daha geniş girdi ve etiketli geçişler.** Ölçü değişimleri ve 4/4 dışı girdiler sınırlı. %75 geçiş hedefi için insan etiketleri, v2 final testi için ortak protokol bekleniyor.

Bu ölçümler MIDI yapısını ve modelin katkısını gösteriyor. Son MP3'ün gitar tınısı ve cover hissi için sesli demo ayrıca değerlendirilmeli.
