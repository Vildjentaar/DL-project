# Altı bestelik taranmış ön karşılaştırma

23 Aralık 2026. Demirhan’ın paketindeki 70 grup benzersiz. Dağılımı 8 motif, 30 hedef cover ve 32 hedef dışı cover grubu. Altı deneme bestesinin kimlikleri, bölüm bilgileri, ölçü pencereleri ve motif kayıtları paketle eşleşti. Gönderilen MIDI’lerden hesaplanan 18 ikili olay Jaccard değeri de Demirhan’ın raporundaki değerlerle eşleşti.

## Ölçüm yöntemi

Orijinal koşunun referans yazıcısı her vuruşu 90 velocity ile kaydediyor ve bir kaynak izindeki notaları tek program ve kanala atıyor. Bazı çok kanallı referanslar bunun sonucunda yalnızca davul kanalı olarak görünüyor. Bu ek ölçümde kaynak MIDI’den, aynı başlangıç ölçüsü ve aynı sekiz ölçü kullanılarak referans yeniden kesildi. Kanal, program ve velocity değerleri korundu. Kural tabanlı ve öğrenilmiş MIDI dosyaları paketteki halleriyle ölçüldü. Üç koşulun tamamında akor, aktivite ve vurgu hesapları bütün duyulan izleri kapsar. Bu, referans için belirsiz bir lead izi seçme gereksinimini ortadan kaldırır. Riff ölçümü kaynakta gitar programlarını, üretilen çıktılarda ritim gitarı izini karşılaştırır.

## Sonuçlar

| Ölçüm | Kural tabanlı | Öğrenilmiş | Kapsam |
|---|---:|---:|---|
| Akor kökü eşleşmesi | %11,7 | %24,4 | Beste başına ortalama, 6 beste ve 68 referans yarım ölçüsü |
| Kök ve majör/minör niteliğinin birlikte eşleşmesi | %0 | %0 | 62 referans yarım ölçüsü. Öğrenilmiş çıktıda majör/minör üçlü çıkarımı hiç tanınmadı, kural tabanlıda 2 yarım ölçü tanındı. |
| Ölçü etkinliği korelasyonu | +0,157 | −0,256 | Aynı 5 bestede ortalama Pearson korelasyonu. Altıncıda kural tabanlı aktivite sabit olduğu için korelasyon tanımsız. |
| Velocity vurgusu F1 | 0 | 0 | Referansta bir izdeki medyanın üzerinde eşiklenen 217 benzersiz rol/vuruş olayı var. İki üretimde de bu tanımı karşılayan olay yok. |
| Ritim gitarında iki motif konumu arasındaki tekrar F1 | 1,000 | 0,981 | Altı beste, 1. ve 5. ölçünün ilk birer ölçüsü. İç tekrar ölçümü, referanstaki motif doğruluğunu veya müzikal kaliteyi ölçmez. |

Akor değerleri MIDI’den çıkarılan akor tahminlerinin eşleşmesini ölçüyor. El etiketli akor doğrulaması yapılmadı. Majör/minör olmaması özellikle eksik üçlü içeren güç akorlarında beklenebilir. Velocity ölçümü dinamik vurguyu ölçüyor. Senkopu, güçlü vuruşlara yerleşimi veya enstrüman birleşiminden gelen ritmik vurguyu tek başına değerlendirmiyor.

Öğrenilmiş koşul, bu altı örnekte kaynak akor kökünü daha sık yakaladı. Kural tabanlı koşul, ortak beş örnekte ölçü etkinliğinin kaynakla değişimini daha iyi izledi. Ritim gitarının iki yerde neredeyse aynı çıktıyı üretmesi her iki yöntemde de güçlü. Bu, bir yöntemin genel müzikal kalitesinde üstünlük kurduğu anlamına gelmez. 70 grup, ortak ön karşılaştırma seti olarak onaylı. Bunların 64’ü için pakette üç koşulu içeren MIDI çıktıları bulunmuyor. Tam v2 bağımsız değerlendirme iddiası yapılmadı.

Kalibrasyon kimlikleri teslim edildi. `MB-DEV-005` Bad Religion, `MB-DEV-004` The Beatles ve `MB-DEV-S01` Palestrina. Paket bağımsız etiketleme yönergesini içeriyor. Bu üç kimliğe bağlı kanonik MIDI’ler ve bağlayıcı kaynak manifesti pakette yer almıyor. Etiketlemeye başlanmadı.

Yeniden üretim için `scripts/prepare_screened_bundle.py` betiğine yerel paket klasörü ve çıktı klasörü verilir. `paired_scores.json` beste başına sonuçları tutar. Referans MIDI’leri yerel proje çıktısıdır.
