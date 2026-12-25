# Mnemore · 128K token üzerinde kısa yanıt deneyi

[English report](../report.md) · [İlk deneyi Colab’da aç](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb) · [Ek deneyi Colab’da aç](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb)

## Özet

**Qwen3-4B’ye her soru için kodun ortalama %1’ini gösterdik. Model 36 sorudan 29’unu doğru yanıtladı.** Hangi bölümlerin gösterileceğini seçmek için kodun tamamını bilgisayarda tarayan bir araç geliştirdik. Örneğin araç, bir fonksiyonun çağrıldığı satırı bulunca fonksiyonun başka bir dosyada nasıl tanımlandığını da modele gösterebiliyor.

Django, pytest ve Rich’in her birinden 131.072 token’lık bir kod örneği aldık. Aynı model, örneğin tamamını gördüğünde 27 soruyu doğru yanıtladı. Aracımızla aynı uzunluk sınırını kullanıp satırları yalnızca anahtar sözcüklere göre seçtiğimizde doğru sayısı 22 oldu. Aracımızla GPU belleği kullanımı en yüksek noktada 18,04 GiB’den 8,17 GiB’ye düştü. Bu küçük deney, iki soruluk farkın başka projelerde de süreceğini göstermeye yetmiyor.

## Deney düzeni

[Etkileşimli karşılaştırmayı indir](https://github.com/bilalbayram/mnemore/releases/download/v1.1.0/comparison.html) · [Soru, kaynak ve yanıtlar](../../results/v1.0.0/processed/answers.csv) · [Yöntem ve tekrar adımları](methodology.tr.md) · [Tüm ölçümler](../../results/v1.0.0/processed/results.json)

[Django 5.2.8](https://github.com/django/django/tree/47fe39af56ecd0ad73b9c7562511015e96b91b80) kesitinde 98, [pytest 8.4.2](https://github.com/pytest-dev/pytest/tree/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae) kesitinde 35 ve [Rich 14.2.0](https://github.com/Textualize/rich/tree/494f83c923ca54ecc943bf5e60c0004e65fbb54e) kesitinde 43 dosyanın içeriği var. Son dosyalar kısmi olabilir. Yedi yöntemde aynı Qwen3-4B-Instruct-2507, aynı 36 soru ve aynı tam eşleşme kuralı kullanıldı. Toplam 252 model yanıtı var.

## Sonuçlar

| Yöntem | Django | pytest | Rich | Toplam | Soru öncesi ortalama token | En yüksek GPU tahsisi |
|---|---:|---:|---:|---:|---:|---:|
| Kod çevresi ve tanımlar | 12 | 10 | 7 | **29/36** | 1.290 | 8,17 GiB |
| Tam metin, CPU destekli KV | 10 | 9 | 8 | 27/36 | 131.075 | 18,04 GiB |
| BM25, eşit bütçe | 9 | 6 | 7 | 22/36 | 1.285 | 8,16 GiB |
| BM25, en fazla altı satır | 6 | 4 | 3 | 13/36 | 66 | 7,57 GiB |
| Kaynak yok | 4 | 2 | 2 | 8/36 | 3 | 7,53 GiB |
| Son bölüm | 3 | 1 | 3 | 7/36 | 1.536 | 8,19 GiB |
| Hybrid CLS-v2, dışarıya yönlendirmeden | 3 | 1 | 2 | 6/36 | 1.256 | 14,66 GiB |

Dış tırnakları kabul eden ikinci puanlamada tam metin 28, eşit bütçeli BM25 23, yeni yöntem 29 doğru aldı. Başka yöntemlerin puanı değişmedi. Örneğin R02 sorusu tırnaksız yanıt istiyordu. İki yöntem de doğru sözcüğü tırnak içinde verdi.

- **Tam metinle kıyas** · 24 soruyu ikisi de bildi. Beşinde yalnızca yeni yöntem, üçünde yalnızca tam metin doğruydu. Dördünü ikisi de kaçırdı. Rich’te tam metin öndeydi.
- **Eşit bütçe** · Yeni yöntem yaklaşık aynı uzunluktaki BM25 girdisine karşı sekiz soruda kazandı ve birinde kaybetti. Her iki yöntem 21 soruda birlikte doğruydu. Altı satır sınırını kaldırmak tek başına BM25’i 13’ten 22’ye taşıdı. Yeni yöntemi değerlendirirken en yararlı arama karşılaştırması eşit bütçeli sürümdür.
- **Kaynak satırları** · İşaretlenen kanıtların tümünü yeni yöntem 26, eşit bütçeli BM25 23, altı satır yöntemi 7 soruda getirdi. Yeni yöntem tüm satırların geldiği 26 soruda 24 doğru verdi. Kalan 10 soruda 5 doğru verdi. Doğru yanıt, tek başına modelin referans satırını kullandığını kanıtlamaz.
- **CLS uyarıları** · Orijinal Hybrid CLS-v2 her soruda `CAPACITY_EXCEEDED` döndürdü. 6/36, bu uyarıdan sonra ikinci bir sisteme başvurmadan alınan çıktıların puanıdır. Her proje için 129 uyarlama adımı kaydedildi. CLS depoyu önceden sıkıştırır. Yeni yöntem tam kaynak kopyasını saklar ve sorguyu öğrendikten sonra arama yapar. Bu fark, belleğin sabit boyutta sıkıştırılmasına ilişkin bir sonuca izin vermez.

## Ne öğrendik?

**Doğrudan değerlerde en güçlü sonuç alındı.** Yeni yöntem 15 soruda 13, tam metin 11, eşit bütçeli BM25 8 doğru verdi. Örneğin [Django görsel boyutu okuma kodunda](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/core/files/images.py#L58) ilk okuma boyutu 1.024 bayttır. Yeni yöntemin yanıtı 1024, tam metnin yanıtı 64 oldu.

**İki dosyayı bağlayan sorularda gelişme alanı var.** Bu dokuz soruda eşit bütçeli BM25 7, yeni yöntem 6, tam metin 5 doğru verdi. Kod davranışını soran 12 örnekte ise tam metin 11, yeni yöntem 10, eşit bütçeli BM25 7 doğru verdi. Örneğin R11’de yeni yöntem hem [hata fırlatılan satırı](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/console.py#L1828) hem de [sınıf tanımını](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/errors.py#L33) getirdi. Model üst sınıf olan ConsoleError yerine NoAltScreen dedi. Burada hatayı düzeltmek için yalnızca daha çok metin getirmek yetersiz kalabilir.

**En ucuz hata düzeltmesi çıktının biçimini denetlemek olabilir.** R09’da model çıplak sınıf adı yerine `errors.StyleSyntaxError` verdi. Soru açıkça çıplak sınıf adını istediği için bu örnek ana puanda yanlış kaldı.

## Bellek ve maliyet

Tüm başarılı ölçümler Google Colab NVIDIA L4 üzerinde bf16 ile alındı. GPU tablosu, model dahil PyTorch tarafından ayrılan canlı tensörlerin deney aşamasındaki tepe değerini gösterir. Sistem belleği ve ekran kartı sürücüsünün ek tahsisleri buna dahil değildir.

- Yeni yöntemde modelin soru öncesi gördüğü token sayısı tam girdinin ortalama %0,98’i oldu. Dizini kurmak proje başına yaklaşık 0,21 saniye sürdü. Ortanca soru süresi arama dahil 0,44 saniyeydi.
- Saklanan JSON kaynak kopyaları 0,59–0,60 MiB tuttu. Bu aralıkta içerik 614.072–633.486 bayttır. Yerel Python ölçümünde dizinle birlikte tutulan ek bellek 16,7–18,8 MiB oldu. Bu ölçüm model ve tokenizer belleğini içermez. Kaynak boyutu arttıkça dizin ve arama maliyeti de artar.
- Tam metin doğrudan L4 belleğine sığmadı. Son karşılaştırmada tüm 36 katmanda 131.075 konum korundu. Yaklaşık 18 GiB KV önbelleğinin 16 katmanı GPU’da, 20 katmanı sistem belleğinde tutuldu. Ön hazırlık ortalama 161 saniye, ortanca soru süresi 8,53 saniye oldu. CPU aktarım maliyeti bu sayıya dahildir.
- Hybrid CLS-v2’nin ortalama hazırlığı 129 saniye, ortanca sorgusu 0,24 saniyeydi. Kayıt, açılmış uyarlama ağırlıkları ve oturum önbelleği farklı kalemlerdir. [Ham ölçümler](../../results/v1.0.0/raw/gpu.json) her birini içerir. Hız sonuçlarını farklı ön hazırlık koşulları nedeniyle genellememek gerekir.

## Sınırlar ve sonraki deney

Üç Python kütüphanesi, tek model, elle seçilen 36 kısa soru ve birer deterministik üretim kullanıldı. Sorular test edilen kesitler incelendikten sonra oluşturuldu. Sonuçlar daha önce görülmemiş projeleri, tüm depoyu anlama yeteneğini, kalıcı hafızayı, kaynak değişikliklerini veya doğru bir yama üretmeyi ölçmüyor. Ölçülen 8,17 GiB tepe değeri, 8 GB belleği olan bir kartın kapasitesini aşıyor.

Bir sonraki sınama için mevcut arayıcıyı sabitleyip yeni depolarda, işlev adı verilmeyen sorularda ve sürüm değişince doğru cevabı değişen örneklerde ölçmek en yararlı adım olur. İki dosyalı örneklerde içe aktarılan sembolleri ve kalıtımı izlemek ayrıca sınanabilir.

## Sonuçları doğrulama

Depoyu indirdikten sonra proje dizininde `make verify` veya `python3 -B -m scripts.verify` komutunu çalıştırabilirsiniz. Doğrulayıcı Python 3.11 standart kütüphanesiyle ham kayıtları, 252 yanıtı ve iki defterdeki kodu denetler. Üç çıktı dosyasını geçici bir dizinde yeniden üretir. Bu aşama için GPU veya ağ bağlantısı gerekmez. Colab defterleri ise GPU kredisi tüketebilir ve çalışma sonunda oturumun kapatılmasını ister.

Mnemore, [MIT + No Claude (MITNC-1.0)](../../LICENSE) lisansını kullanır. Symbolia projesinin [lisansı ve telif bildirimi](../../HYBRID-CLS-LICENSE.txt), 2. bölüm dahil olmak üzere bu yayında yer alır.

## Dosyalar

- [Sabit kaynak özeti ve satır bağlantıları](../../datasets/manifest.json), [sorular](../../datasets/questions.tsv), [yanıt matrisi](../../results/v1.0.0/processed/answers.csv)
- [İlk defter](../../notebooks/01-benchmark.ipynb), [tam bağlam ve eşit bütçe defteri](../../notebooks/02-full-context.ipynb)
- [İlk ham kayıt](../../results/v1.0.0/raw/gpu.json), [ek ham kayıt](../../results/v1.0.0/raw/extra.json), [yerel bellek profili](../../results/v1.0.0/raw/profile.json)
- [Arama kodu](../../src/mnemore/retrieval.py), [yerel kanıt inceleme aracı](../../scripts/inspect_evidence.py), [yeniden çalıştırma](methodology.tr.md)
