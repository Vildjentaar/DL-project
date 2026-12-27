# Rock ve metal cover projesi ekip devri

> Bu belge önceki deney profilini kaydeder. Güncel çalıştırma komutu ve model paketi için [renderer handoff](renderer-handoff.md) belgesini kullanın.

## Projenin hedefi

Girdi şarkının tanınabilir melodisini, armonisini, tempo haritasını ve bölüm dinamiklerini koruyarak eşliği rock veya metal diline dönüştürmek. Değerlendirme birimi MIDI olaylarıdır. Gitarın ses bankasıyla nasıl duyulduğu, MIDI çıktısını dinlemek için kullanılan ayrı bir render aşamasıdır.

## Çalışan akış

1. Kaynak MIDI'den önder melodi, tekrar eden motifler, tempo, yarım ölçülük armoni ve ölçü başına etkinlik çıkarılıyor.
2. Armoni ve etkinlik ile koşullanan model gitar, bas ve davul olaylarını üretiyor. Akorlar ve vurgu yoğunluğu şarkı boyunca değişebiliyor. Önder melodi korunuyor. Rock ve metal koşulları iki ayrı çıktı üretebiliyor.
3. Tekrar örüntülerine bakan geçiş modeli motifin hangi ölçüde değiştiğini tahmin ediyor. Aranjman planı, vokal ya da MIDI melodi yoğunluğu, enerji ve öğrenilmiş gitar etkinliğini kullanıyor. Kıta ve nakarat adları planlama sezgisinden geliyor.
4. Metal aranjmanı, uygun enstrümantal boşlukta dört ölçülük solo yerleştiriyor. Kaynaktan alınan motif bir cevap ve çıkış cümlesiyle geliştiriliyor. Uygun boşluk bulunmazsa açılışa dört ölçü ekleniyor ve kaynak MIDI zaman çizgisi kaydırılıyor. Solo cümlesinin planı ve bend kararları kural tabanlı, cevap ve hızlı pasajın ritmi öğrenilmiş modellerden besleniyor.

## Ölçümler

Her satır kendi deneyine ait. Aynı test bölümü kullanılmayan satırlardan tek bir toplam kalite puanı çıkarılamaz.

| Aşama | Test sonucu | Sınır |
| --- | --- | --- |
| Kaynak armonisi | 126 GigaMIDI şarkısında akor kökü doğruluğu %36,2 → %86,7. Majör/minör kök ve nitelik doğruluğu %22,5 → %87,0. | MIDI akor işaretleri referans. Ölçümler ham sesten akor bulma puanı değil. [Deney](experiments/character-conditioning.json) |
| Bölüm enerjisi | Metal çıktının ölçü etkinliğiyle kaynak etkinliğinin şarkı içi korelasyonu 0,221 → 0,863. Rock için 0,213 → 0,890. | Etkinlik, nota yoğunluğundan gelen bir vekil ölçüm. [Deney](experiments/character-conditioning.json) |
| Motif değişimi | 28 şarkıda tam ölçü recall %48,0 → %82,1. Yeni çalışma noktasında precision %42,3, F1 %55,8. Bir ölçü toleransla recall %91,4. | Önceki model aynı yüksek-recall ayarına getirildiğinde recall %85,5 ve precision %30,0. Yeni model daha seçici adaylar verir. Aranjman bunun için ayrı bir eşik kullanır. [Deney](experiments/motif-boundaries.json) |
| Motifi devam ettirme | 194 şarkıda dört adımlık devamın giriş hatası 3,09 → 2,38 onaltılık adım. Perde hatası 3,15 → 2,96 yarım ses. | Ritimde kaynak örüntüsünü tekrar etme, perdede önceki sesi sabit tutma referans alındı. [Deney](experiments/motif-continuation.json) |
| Metal lead ritmi | 19 test şarkısında sonraki nota aralığı hatası 0,94 → 0,76 onaltılık adım, önceki aralığı tekrar etme referansına göre. | Bu, gerçek partide sonraki aralığın tahmini. Serbest üretilen solonun müzikal kalitesini ölçmez. [Deney](experiments/lead-rhythm.json) |
| Tel seçimi | 4.809 test notasında tel doğruluğu %59,1 → %61,6. Tam cümlede %33,0 → %35,3. | Palm mute, hammer-on, slide ve let-ring sınıflandırıcısı yeterli başarıya ulaşmadı. [Deney](experiments/tab-sequence.json) |

Nota tutuşunu öğrenme denemeleri SynthTab ve yerel metal MIDI partilerinde basit medyanı toplam hatada geçemedi. Metal testinde hata 0,0477 yerine 0,0481 oldu. Ağırlıklar varsayılan aranjmana bağlı değil. [SynthTab](experiments/lead-articulation-synthtab.json) · [Metal MIDI](experiments/lead-articulation-metal.json)

Yoğunluk modelinin kazanımı enstrümana ve stile göre değişiyor. Bas ve davul için, metal ritim üretimini bitmiş bir problem olarak sunmayalım. [Deney](experiments/arrangement-density.json)

## MIDI üzerinden yeniden üretim

Komutları depo kökünden çalıştır. Python 3.11 ve `pip install -e ".[cover,dev]"` yeterli. `input.mid` yerine kullanma yetkin olan, 4/4 bir MIDI dosyası seç.

```bash
python -m songgen.cover.cover_song input.mid models/symbolic-cover/band_planner.pt models/symbolic-cover/character_groove.pt outputs/handoff/metal --style metal --midi-only
python -m songgen.cover.cover_song input.mid models/symbolic-cover/band_planner.pt models/symbolic-cover/character_groove.pt outputs/handoff/rock --style rock --midi-only
python scripts/plan_automatic_arrangement.py outputs/handoff/metal models/symbolic-cover/arrangement_density.pt outputs/handoff/metal/plan.json --midi-source input.mid --boundary-model models/symbolic-cover/recurrence_boundaries.pt
python scripts/render_section_arrangement.py outputs/handoff/metal outputs/handoff/metal/plan.json outputs/handoff/metal/arrangement --midi-only --solo-model models/symbolic-cover/joint_motif.pt --lead-rhythm models/symbolic-cover/lead_rhythm.pt
python -m pytest -q
```

Her stil klasöründe `cover.mid` ve `cover.json` bulunur. Metal klasöründe ayrıca `plan.json`, `arrangement/cover.mid` ve `arrangement/arrangement.json` üretilir. Son dosya solo ölçülerini, perdelerini, onaltılık konumlarını ve enstrüman başına olay sayılarını gösterir. Bir MIDI editöründe kaynak ve çıktı melodisini üst üste inceleyip gitar, bas ve davul katmanlarını ayrı ayrı karşılaştırmak mümkün.

Yerel uçtan uca kontrolde aynı 54 ölçülük Warriors transkripsiyonunda rock ve metal çıktılarının ikisinde de 412 lead nota başlangıcı vardı. Metal eşlikte 770 palm mute gitar olayı, rock eşlikte 0 vardı. Bas olayı sayısı metalde 811, rock'ta 783 oldu. Bölüm planı uygulanan metal çıktıda 36–39. ölçülerde 17 solo notası üretildi. Bu sayımlar, iki stilin farklı MIDI ürettiğini gösteren bir örnektir. Stil başarısı için ayrıca referans karşılaştırması gerekir. Depoda 133 yazılım testi geçti.

## Veri ve ağırlıklar

| Ağırlık | Kaynak ve kullanım |
| --- | --- |
| `band_planner.pt`, `character_groove.pt` | GigaMIDI tabanlı enstrüman ve karakter koşullama deneyleri. |
| `arrangement_density.pt` | GigaMIDI gitar, bas ve kick yoğunluğu. |
| `recurrence_boundaries.pt` | Çift insan etiketli POP909 yapı altkümesi. 95 eğitim, 16 doğrulama, 28 test şarkısı. |
| `joint_motif.pt` | Akor etiketli POP909 melodik cümlelerinde ortak nota ve zamanlama modeli. |
| `lead_rhythm.pt` | Yerel rock ve metal MIDI koleksiyonundaki tek sesli elektro gitar parçaları. 76 eğitim, 14 doğrulama, 19 test şarkısı. |

Depodaki altı küçük ağırlık dosyası çıkarım için yeterli. Eğitim kodu `scripts/train_*.py` altında. Eğitim verisi, kullanıcı ses dosyaları, ses bankaları, üçüncü taraf ağırlıkları ve ara çıktı klasörleri yerel kalıyor. SynthTab ile tel/teknik, Guitar-TECHS ile çalım ve örnekleme deneyleri yapıldı. İndirilmiş arşivlerin tamamının her modelde kullanıldığına dair bir iddia yok. `scripts/Cover-Sarki.ps1` çalışma bilgisayarındaki sesli demo için yerel varlıklara bağlı.

## Demirhan ile bir sonraki değerlendirme

1. Eğitimde kullanılmamış MIDI şarkılarını sabitle. Aynı girişlerin referans eşliğini, kural tabanlı dönüşümünü ve öğrenilmiş dönüşümünü kaydet. Şarkı ve sanatçı tekrarlarını bölümler arasında denetle.
2. Melodi olay eşleşmesi, akor kökü/niteliği, ölçü etkinlik korelasyonu, gitar–bas–kick vurgu uyumu ve tekrar eden riff tutarlılığını yan yana raporla. Stil puanını eklersek onu bağımsız bir karşılaştırma ile doğrula.
3. Kaynak armonisi ve enerji koşullarını tek tek kapatıp etkilerini ölç. Böylece ders sunumunda hangi bileşenin hangi kazanımı getirdiği ayrıştırılabilir.
4. Kaynak ile metal referansı bir arada bulunan birkaç eserde gerçek cover ile olay düzeyinde karşılaştırma yap. Şu anki sonuçlar kaynak karakteri koruma ve alt görev ölçümlerini gösteriyor. Eşlenmiş cover kalitesi henüz nicel olarak ölçülmedi.

Warriors dinleme denemesinde solo yerleşimi ve melodik gelişim doğrulandı. Kullanıcı son gitar tınısını şarkı için fazla yumuşak buldu. Bu geri bildirim ses renderında açık bir eksik olarak duruyor. Ders projesi devrinde değerlendirme odağı MIDI düzeyindeki dönüşüm.
