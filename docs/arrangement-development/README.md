# Rock/metal aranjman motoru geliştirme raporu

Güncel teslim, [renderer handoff](../renderer-handoff.md) belgesindeki **V2b + Mode E + RoleVelocity V4** profilidir. Bu rapor, modelin katkısını, aranjman kurallarının katkısını ve seslendirme zincirini kendi deneyleri üzerinden açıklar.

## 1. Sistem ne üretir?

```mermaid
flowchart LR
    A["Kaynak MIDI / ses"] --> B["Melodi, armoni ve enerji"]
    B --> C["V2b grup planı"]
    C --> D["Mode E aranjmanı"]
    D --> E["MIDI partileri ve manifest"]
```

MIDI girdisinde kaynak nota olayları ve tempo haritası saklanır. Ham ses yolunda vuruş, akor ve melodi çıkarımı yapılır; uygun yerel modelle elde edilen vokal, MIDI başlangıcına hizalı olarak dışarı verilebilir. V2b yarım ölçü düzeyinde armoni ve grup ritim planı önerir. Mode E bu planı kaynak armonisi, bölüm etkinliği, vokal/lead alanı ve riff hücreleriyle düzenler. RoleVelocity, mevcut atakları enstrümana göre vurgular. Ritim gitarın pena ve susturma kararları ile uygun boşluktaki gitar cevabı/solosu aranjman katmanında uygulanır.

Renderer, seçtiği sanal enstrüman ve miks ile `render_manifest.json` üzerinden aranjmanı alır. Standart MIDI ayrı ritim, bas, davul, melodi ve gerektiğinde renk/solo partileri içerir. Metal GTX düzeni isteğe bağlı ikinci bir ritim MIDI’sidir.

## 2. Deneyler ve teslim kararları

| Soru | Sonuç | Teslim kararı |
| --- | --- | --- |
| Kaynak armonisi nasıl korunur? | Power chord üçüncüyü taşımadığında kaynak majör/minör rengi kaybolabiliyor. Çok izli POP909 testinde, 86 şarkının 2.265 uygun slotunda, önceki temiz planner korunarak H0 renk katmanı kök+majör/minör eşleşmesini makro %30,19’dan %88,35’e çıkardı. | Ana profilde `color_layer_v1`. |
| Yalnızca melodiden armoni tahmin edilirse ne olur? | Ayrı POP909 tam şarkı yeniden kıyasında V4 %49,02 makro kök+majör/minör elde etti. V5 çapraz ensemble + refiner %51,01’e çıktı. V8 CRF ensemble + uzun boşluk köprüsü %51,79’a ulaştı. RWC-Pop dış alanında hata daha yüksekti. | Melodiye özel modeller isteğe bağlı. Çok izli ana profil, mevcut kaynak eşliğini kullanabiliyor. |
| Kaynak enerjisi aranjmana yansıyor mu? | Eski Mode E geliştirme çalışmasında rol bazlı enerjiyle altı şarkıda etkinlik korelasyonu 0,528 → 0,661. Mode E2 denemesinde riff tekrarı arttı; bazı armoni, etkinlik ve vurgu metrikleri geriledi. | Mode E ve rol bazlı enerji profili, güncel sürümde `role_guided_v3`. Eski `v1` ölçümleri ayrı bir deney. |
| Yeni planner, temiz baseline’ı geçiyor mu? | V2b s202, clean_band_v2 iç testinde akor kökü 0,3886 → 0,4342 ve groove F1 0,6443 → 0,6502. Altı geliştirme şarkısında gitar–bas kilidi 0,8468 → 0,8559, bas–kick 0,6878 → 0,7085; lead ve tempo 6/6 aynı. | `band_planner_v2b_s202.pt`. |
| Ortak bas–gitar–kick başlığı çıktıdaki groove’u iyileştirdi mi? | Ara tahminde gitar–bas F1 arttı. İlk sürümde Mode E hücreleri farkları büyük ölçüde sildi. V2’de kararlar nihai MIDI’ye geçti fakat bazı parçalarda lead çarpışmaları ve yanlış üçlü ataklar arttı. V3 küçük editte üç seed’de kararlı kazanç görülmedi. | Joint8 ve küçük riff düzelticisi kapalı. |
| Vurgu modeli her rolde aynı mı? | Modüler adayda davul için V4 çapraz-rol, ritim gitar için V3, bas için daha küçük V2 seçildi. Yoğun lead altında gitar velocity sınırı, referans aksan F1’inde bir miktar düşüş karşılığında gitar aşımını azalttı. | `role_velocity_v4_modular_s42.pt` ve yoğun lead sınırı. |
| Solo ve tını nereye oturuyor? | `melodic_v2` doğal boşlukta motiften cevap üretiyor ve uygun boşlukta kısa 2 ölçülük cevaba düşebiliyor. Metal GTX pena/yön, sustain ve palm mute için ayrı keyswitch’ler aldı. | Solo MIDI ve standart gitar ayrı izler. Ses tonu, amfi ve miks renderer tarafında. |

## 3. Değerlendirme ve veri kapsamı

- Eski üç GigaMIDI checkpoint’inde 100 ayrılmış bestenin 99’u tarihsel sanatçı kuralına göre **potansiyel** eğitim kümesine düşüyordu. Bu kontrol, bestelerin fiilen eğitime girdiğini göstermez. Temiz hat için beste grubu ve dosya kimliği üzerinden ayrı denetim uygulandı.
- V2b için raporlanan clean_band_v2 bölümleri 6.259 etiketli train, 613 validation ve 779 iç test örneği/penceresidir. Bunları farklı bestelerin sayısı olarak okumamak gerekir. Altı `motif_dev` şarkısı geliştirme kontrolüdür. Ekip final testi ve üç ortak kalibrasyon bestesi açık hedef olarak kaldı.
- İlk taranmış benchmark 70 grup içeriyordu. Native ölçü ve pencere denetimi sonrası entegrasyon karşılaştırması **48/70** grubu kapsadı. Bazı kaynaklarda 4/4 dışı ölçü, gerçek ölçü değişimi, downbeat kayması veya boş lead penceresi vardı. 48’lik sette armoni referansı MIDI’den çıkarıldı.
- Yerel eşleşmeli veri araştırmasında 33 adayın 23’ü teknik denetimi geçti. Sekiz beste kilitli validation/test listeleriyle çakıştı. Kalan 15’ten yalnızca beşi denetlenen eski eğitim manifestlerinden de bağımsızdı. Son iki ek adaydan biri aynı isimli farklı beste, diğeri kopya/bozuk sürüm olarak elendi. Ana model bu çiftlerle yeniden eğitilmedi.
- Son doğrulamada metal/rock MIDI ve yerel ses girişi yolunda lead ve tempo korunumu, ayrı MIDI partilerinin nota/velocity ve kontrol olaylarını bire bir taşıması ve ses girişindeki hizalı vokal kontrol edildi. %75 insan etiketli bölüm geçişi hedefi ölçülmedi.
- Küçük gitar riff düzelticisi için Royals berabere, Counting Stars mevcut aranjman lehine hafif tercih aldı. Warriors eski ve güncel render kıyasında güncel tercih edildi. Warriors kıyasının aranjmanı, gitar tonu ve miksi birlikte değişiyor. Bu geri bildirimler tek dinleyiciye ve seçilmiş kesitlere ait.

## 4. Kod ve yeniden üretim

| Alan | Giriş noktası |
| --- | --- |
| Güncel çıkarım ve dosya sözleşmesi | [render_handoff.py](../../src/songgen/cover/render_handoff.py) ve [kullanım rehberi](../renderer-handoff.md) |
| Planner eğitimi ve uçtan uca yapısal kontrol | [train_band_planner_v2b.py](../../scripts/train_band_planner_v2b.py), [verify_model_dev_v3_e2e.py](../../scripts/verify_model_dev_v3_e2e.py) |
| Veri hazırlığı ve ölçü kapsamı | [prepare_clean_band_v2.py](../../scripts/prepare_clean_band_v2.py), [run_integration_eval_v2.py](../../scripts/run_integration_eval_v2.py) |
| Armoni ve vurgu değerlendirmesi | [run_combined_candidate_v2.py](../../scripts/run_combined_candidate_v2.py), [v2_stage2_accent_crossrole_gpu.py](../../scripts/v2_stage2_accent_crossrole_gpu.py), [train_lead_harmony_v8_crf.py](../../scripts/train_lead_harmony_v8_crf.py) |
| Groove ablation ve kör dinleme | [joint_groove_v2_eval_abc.py](../../scripts/joint_groove_v2_eval_abc.py), [joint_groove_v3_eval_refiner.py](../../scripts/joint_groove_v3_eval_refiner.py), [run_blind_listening_pilot.py](../../scripts/run_blind_listening_pilot.py) |
| Eşleşme denetimi ve renderer | [joint_groove_v3_metadata_join.py](../../scripts/joint_groove_v3_metadata_join.py), [audit_2_new_metadata_candidates.py](../../scripts/audit_2_new_metadata_candidates.py), [render_metal_gtx_pipeline.py](../../scripts/render_metal_gtx_pipeline.py) |

Güncel çıkarım komutunda giriş, çıkış ve model dizini parametreyle taşınabilir. Araştırma betiklerinin bir bölümü tarihsel yerel arşivleri, manifestleri ve ses araçlarını bekler; bunları yeniden çalıştırırken ilgili veri yollarını kendi makinenize uyarlayın. Git teslimi kodu ve raporları taşır; ham veri ve checkpoint’ler ayrı paketlenir.
