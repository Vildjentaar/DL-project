# Metal aranjman motoru ve ses motoru bağlantısı

Bu teslimin ana akışı çok izli bir 4/4 MIDI'den düzenlenebilir rock/metal aranjmanı üretir. Sabit profil BandPlanner V2b, Mode E ve RoleVelocity V4 kullanır. Planner ve velocity modeli öğrenilmiştir. Bölüm enerjisi, gitar artikülasyonu, armonik renk ve uygun boşluktaki solo/cevap, kaynak bilgisiyle koşullanan aranjman katmanında uygulanır. Uygun boşluk yoksa solo atlanır. Solo için kaynak zaman çizgisine ölçü eklenmez.

## Çalıştırma

Paketi aç ve içindeki klasörde çalıştır. Python 3.11 ve üzeri.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[cover]"
& .\.venv\Scripts\python.exe -m songgen.cover.render_handoff examples/section_study.mid exports/demo --metal-gtx
```

Kendi 4/4 dosyan için ilk yolu değiştir. Melodi başka bir izdeyse sıfır tabanlı `--lead-track N` ver. Rock için `--style rock` kullan. Yeni/boş bir çıkış klasörü seç. `models/` iki çıkarım checkpoint'ini içerir; başlatma klasörü farklıysa `--models <klasör>` ver. Model dosyalarının beklenen SHA-256 değerleri paketteki `CHECKPOINTS.sha256` dosyasındadır.

| Dosya | Ses motoru nasıl kullanır? |
| --- | --- |
| `render_manifest.json` | Giriş noktası. Dosya yolları bu manifestin klasörüne göredir. Olmayan isteğe bağlı alanlar null ya da roller sözlüğünde eksiktir. |
| `cover.mid` | Düzenlenebilir, çok izli ana aranjman. Tam MIDI içe aktarma için kullan. |
| `parts/lead.mid`, `rhythm.mid`, `bass.mid`, `drums.mid` | Ses atamak için ayrı MIDI dosyaları. Her biri tam tempo/ölçü haritasıyla ve ortak tick sıfırından başlar. Nota süreleri, velocity, MIDI kanalı ve pitch bend korunur. Davul MIDI kanal 10'dadır. |
| `parts/harmony_color.mid`, `parts/guitar_feature.mid` | Yalnızca oluştuğunda. Armonik üst ses ve gitar cevabı/solo. |
| `cover_metal_gtx_rhythm.mid`, `metal_gtx_export.json` | Metal GTX Full kullanılıyorsa `--metal-gtx` ile çıkan ritim gitar alternatifi. Normal `rhythm.mid` yerine yükle. Keyswitch içeren bu dosya Metal GTX'e özeldir. |
| `cover.json` | Kullanılan ayarlar, akor/enerji ve aranjman analizi, rol bazlı nota sayıları ve checkpoint özeti. |
| `transcription.mid`, `aligned_lead.wav` | İsteğe bağlı ses girişi yolu. Transkripsiyon MIDI olarak çıkar. Ayrıştırılmış veya sağlanmış vokal/lead varsa WAV, MIDI tick sıfırına göre kırpılmış ya da başı doldurulmuş olarak çıkar. |

Önce `cover.mid` ile oturumun tempo haritasını al. Rol dosyalarını aynı oturum başlangıcına yerleştir, içlerindeki tempo haritasını yeniden uygulama. `aligned_lead.wav` gerçek vokal olarak kullanılacaksa `lead.mid` kılavuz izini sustur. Böylece hem vokali hem sentetik rehber melodiyi üst üste çalmazsın. Motor seçimi, gitar/bas/davul enstrümanları, amfi, tını, miks ve mastering bu dosyaların sonraki kullanım adımıdır.

### İsteğe bağlı MP3/WAV girişi

MIDI girişi için ses bankası, ses sentezleyici veya GPU gerekmez. Ham ses girişi yerel Basic Pitch ONNX, FFmpeg ve isteğe bağlı stem/beat modelleri gerektirir. Ses modeli ağırlıkları ve araçlar bu pakete dahil değildir. Kullandığın hazırlık ve lisanslı yerel araçların yollarını ver:

```powershell
python -m songgen.cover.render_handoff input.mp3 exports/audio --pitch-model basic_pitch.onnx --separator-model 955717e8-8726e21a.th --beat-model small0.ckpt --metal-gtx
```

Hazır vokal varsa isteğe bağlı `--lead-stem vocals.wav` veya zamanlama referansı varsa `--beat-guide aligned.mid` kullanılabilir. Tam şarkı MP3 çıktısı beat ve akor çıkarımına duyarlıdır. Native 4/4 dışı MIDI, ölçüyü bozmak yerine tanımlı hatayla durur.

## Hangi sonuçları birleştirdik?

- V2b ile eski planner karşılaştırmasında, clean_band_v2 iç testinde akor kökü doğruluğu 0.3886'dan 0.4342'ye, groove F1 0.6443'ten 0.6502'ye çıktı (seçilen s202). Altı geliştirme şarkısında cover lead ve temposu 6/6 eşleşti. Gitar–bas kilidi 0.8468 → 0.8559, bas–kick 0.6878 → 0.7085. Bunlar planner ve aranjman ölçümleri.
- Ortak groove başlığı bazı ara ölçümleri artırdı. Nihai MIDI'de tutarlı kazanım çıkmadığı için ortak başlık ve küçük riff düzelticisi teslim profilinde kapalı. Royals ve Counting Stars dinleme geri bildirimleri de küçük düzelticiyi varsayılana almak için destek vermedi.
- Armonik renk ve bölüm etkinliği kaynak karakterini taşımaya yarıyor. Tek iz melodiden akor çıkarımı ayrı ve daha zor bir görev. Bu paket çok izli yolu sabitliyor. İstenirse ayrı bir yerel checkpoint ile `--lead-harmony-checkpoint` verilebilir.
- İnsan etiketli %75 geçiş hedefi ölçülmedi. Ekip final testine ait bir skor yok. Warriors dinlemesi uçtan uca ses örneğidir, MIDI exporter ya da genel cover kalite ölçümü değildir.
