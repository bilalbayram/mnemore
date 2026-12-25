# Mnemore · 128K token üzerinde kısa yanıt deneyi

[English report](../report.md) · [İlk deneyi Colab’da aç](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb) · [Ek deneyi Colab’da aç](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb)

## Özet

**Bir soruyu yanıtlamak için modelin ne kadar kod görmesi gerekir?** Django, pytest ve Rich’in her birinden 131.072 token’lık bir kod kesiti aldık. Mnemore her kesiti yerel olarak saklar. Kod satırlarını, dosya yollarını, fonksiyonları, sınıfları ve sabitleri dizine ekler. Sorudaki sözcükleri içeren satırları sıralarken kodda seyrek geçen sözcüklere daha fazla ağırlık verir.

Mnemore en yüksek puanlı satırları çevrelerindeki kodla birlikte seçer. Bu satırların yakınında geçen bir adın dizindeki tek tanımı başka bir dosyadaysa o tanımı da ekleyebilir. Eklediği tanımlardaki adları tekrar izlemez. Deneyde soru başına en çok on kod parçası seçtik. Kod parçalarına 1.533, sohbet şablonunun başlangıcına 3 token ayırdık. Böylece soru öncesindeki bağlamı 1.536 token ile sınırladık.

**Qwen3-4B, soru başına ortalama 1.290 token’lık bağlamla (tam girdinin yaklaşık %1’i) 36 sorudan 29’unu doğru yanıtladı.** Aynı model kesitin tamamıyla 27, eşit token bütçesiyle satır seçen BM25 ile 22 doğru yanıt verdi. PyTorch’un ayırdığı GPU belleği tam metinle en çok 18,04 GiB’ye, Mnemore ile 8,17 GiB’ye ulaştı. Bu küçük deney, iki soruluk farkın başka projelerde de süreceğini göstermeye yetmiyor.

## Bir sorunun izini sürelim

**D10 · Django’da `Urlizer.handle_word`, basit URL kalıbını denerken `middle` için en fazla kaç karaktere izin veriyor?**

![D10’da 98 dosyalık Django kesitinden iki dosya öne çıkıyor. Sınır html.py içinde denetleniyor, http.py içinde tanımlanıyor. Model toplam 1.250 token içeren on kod parçasıyla 2048 yanıtını verdi.](../../results/v1.0.0/charts/d10.svg)

1. Mnemore [`django/utils/html.py` dosyasının 356. satırındaki](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/html.py#L356) `len(middle) <= MAX_URL_LENGTH` koşulunu buldu. Bu satır sınırı belirleyen sabitin adını veriyor.
2. Mnemore bu adı dizinde arayıp [`django/utils/http.py` dosyasının 40. satırındaki](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/http.py#L40) `MAX_URL_LENGTH = 2048` tanımını da seçti.
3. Qwen3-4B, bu iki satırı da içeren 1.253 token’lık bağlamla `2048` yanıtını verdi. Eşit bütçeli BM25 ile de `2048`, tam metinle `500` dedi.

## Deney düzeni

[Etkileşimli karşılaştırmayı indir](https://github.com/bilalbayram/mnemore/releases/download/v1.1.0/comparison.html) · [Soru, kaynak ve yanıtlar](../../results/v1.0.0/processed/answers.csv) · [Yöntem ve tekrar adımları](methodology.tr.md) · [Tüm ölçümler](../../results/v1.0.0/processed/results.json)

[Django 5.2.8](https://github.com/django/django/tree/47fe39af56ecd0ad73b9c7562511015e96b91b80) kesitinde 98, [pytest 8.4.2](https://github.com/pytest-dev/pytest/tree/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae) kesitinde 35 ve [Rich 14.2.0](https://github.com/Textualize/rich/tree/494f83c923ca54ecc943bf5e60c0004e65fbb54e) kesitinde 43 dosyanın içeriği var. Son dosyalar kısmi olabilir. Yedi yöntemde aynı Qwen3-4B-Instruct-2507, aynı 36 soru ve aynı tam eşleşme kuralı kullanıldı. Toplam 252 model yanıtı var.

## Sonuçlar

| Yöntem | Django | pytest | Rich | Toplam | Soru öncesi ortalama token | En yüksek GPU tahsisi |
|---|---:|---:|---:|---:|---:|---:|
| Mnemore | 12 | 10 | 7 | **29/36** | 1.290 | 8,17 GiB |
| Tam metin, CPU destekli KV | 10 | 9 | 8 | 27/36 | 131.075 | 18,04 GiB |
| BM25, eşit bütçe | 9 | 6 | 7 | 22/36 | 1.285 | 8,16 GiB |
| BM25, en fazla altı satır | 6 | 4 | 3 | 13/36 | 66 | 7,57 GiB |
| Kaynak yok | 4 | 2 | 2 | 8/36 | 3 | 7,53 GiB |
| Son bölüm | 3 | 1 | 3 | 7/36 | 1.536 | 8,19 GiB |
| Hybrid CLS-v2, dışarıya yönlendirmeden | 3 | 1 | 2 | 6/36 | 1.256 | 14,66 GiB |

![Mnemore ve tam metinle alınan yanıtların soru bazında karşılaştırması. 24 soruda ikisi de doğru, 5 soruda yalnızca Mnemore, 3 soruda yalnızca tam metin doğru. 4 soruda ikisi de yanlış.](../../results/v1.0.0/charts/paired.svg)

**Sekiz soruda sonuç değişti.** Model beş soruyu yalnızca Mnemore ile, üç soruyu yalnızca tam metinle doğru yanıtladı. Diğer 28 sorunun 24’ünde iki yöntemle de doğru, dördünde iki yöntemle de yanlış yanıt verdi. Rich’te tam metin bir soru öndeydi.

- **Puanlama** · Dış tırnakları kabul ettiğimizde tam metinle doğru sayısı 28’e, eşit bütçeli BM25 ile 23’e çıktı. Mnemore’un puanı 29’da kaldı. Başka yöntemlerin puanı değişmedi. Örneğin R02 sorusu tırnaksız yanıt istiyordu. Model hem tam metinle hem de eşit bütçeli BM25 ile doğru sözcüğü tırnak içinde verdi.
- **Eşit bütçe** · Altı satır sınırını kaldırıp BM25’e her soruda Mnemore’un kullandığı kadar yer verdiğimizde doğru sayısı 13’ten 22’ye çıktı. Model 21 soruyu her iki yöntemle, sekiz soruyu yalnızca Mnemore ile, bir soruyu yalnızca BM25 ile doğru yanıtladı.
- **Kaynak satırları** · İşaretlenen satırların tümünü Mnemore 26, eşit bütçeli BM25 23, altı satırla sınırlı BM25 ise 7 soruda getirdi. Model, Mnemore’un tüm satırları getirdiği 26 sorunun 24’ünü, kalan 10 sorunun da 5’ini doğru yanıtladı. Doğru yanıt, tek başına modelin referans satırını kullandığını kanıtlamaz.
- **CLS uyarıları** · Orijinal Hybrid CLS-v2 her soruda `CAPACITY_EXCEEDED` döndürdü. 6/36, bu uyarıdan sonra ikinci bir sisteme başvurmadan alınan çıktıların puanıdır. Her proje için 129 uyarlama adımı kaydedildi. CLS depoyu önceden sıkıştırır. Mnemore tam kaynak kopyasını saklar ve soru geldiğinde arama yapar. Bu fark, belleğin sabit boyutta sıkıştırılmasına ilişkin bir sonuca izin vermez.

## Ne öğrendik?

**Doğrudan bir değer sorulduğunda Mnemore öne çıktı.** Model 15 sorunun 13’ünü Mnemore ile, 11’ini tam metinle, 8’ini eşit bütçeli BM25 ile doğru yanıtladı. Örneğin D06’da [Django’nun bir görselin boyutlarını belirlemek için ilk seferde kaç bayt okuduğunu](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/core/files/images.py#L58) sorduk. Model Mnemore ile `1024`, tam metinle `64` dedi. Doğru yanıt `1024`.

**İki dosyadaki ilgili satırları bulmak bazen yetmedi.** R11’de Rich’in alternatif ekranı etkin değilken oluşan hatanın doğrudan üst sınıfını sorduk. Mnemore hem [hatanın fırlatıldığı satırı](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/console.py#L1828) hem de [`class NoAltScreen(ConsoleError)` tanımını](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/errors.py#L33) getirdi. Model, üst sınıf `ConsoleError` yerine hata sınıfının kendi adını yazdı (`NoAltScreen`).

İki dosyayı ilişkilendirmeyi gerektiren dokuz soruda model eşit bütçeli BM25 ile 7, Mnemore ile 6, tam metinle 5 doğru yanıt verdi. Kodun nasıl davrandığını soran 12 örnekte ise tam metinle 11, Mnemore ile 10, eşit bütçeli BM25 ile 7 doğru yanıt verdi.

**En ucuz hata düzeltmesi çıktının biçimini denetlemek olabilir.** R09’da model çıplak sınıf adı yerine `errors.StyleSyntaxError` verdi. Soru açıkça çıplak sınıf adını istediği için bu örnek ana puanda yanlış kaldı.

## Bellek ve maliyet

![Mnemore ile ortalama bağlam uzunluğu tam metnin %0,98’i, en yüksek GPU belleği tahsisi ise %45,3’ü oldu.](../../results/v1.0.0/charts/memory.svg)

Modele hiç kaynak kod vermediğimizde bile ağırlıklar GPU belleğinde yer tutuyor. Bu koşulda bellek tahsisi 7,53 GiB’ye ulaştı. Mnemore ile ortalama bağlam uzunluğu tam metnin yaklaşık %1’ine inerken GPU belleği kullanımı en yüksek noktada tam metinle ölçtüğümüz değerin %45,3’ü oldu.

Tüm başarılı ölçümler Google Colab NVIDIA L4 üzerinde bf16 ile alındı. GPU tablosu, model dahil PyTorch tarafından ayrılan canlı tensörlerin deney aşamasındaki tepe değerini gösterir. Sistem belleği ve ekran kartı sürücüsünün ek tahsisleri buna dahil değildir.

- Mnemore ile modelin sorudan önce gördüğü token sayısı tam girdinin ortalama %0,98’i oldu. Dizini kurmak proje başına yaklaşık 0,21 saniye sürdü. Ortanca soru süresi arama dahil 0,44 saniyeydi.
- Saklanan JSON kaynak kopyaları 0,59–0,60 MiB tuttu. Bu aralıkta içerik 614.072–633.486 bayttır. Yerel Python ölçümünde dizinle birlikte tutulan ek bellek 16,7–18,8 MiB oldu. Bu ölçüm model ve tokenizer belleğini içermez. Kaynak boyutu arttıkça dizin ve arama maliyeti de artar.
- Tam metin doğrudan L4 belleğine sığmadı. Son karşılaştırmada tüm 36 katmanda 131.075 konum korundu. Yaklaşık 18 GiB KV önbelleğinin 16 katmanı GPU’da, 20 katmanı sistem belleğinde tutuldu. Ön hazırlık ortalama 161 saniye, ortanca soru süresi 8,53 saniye oldu. CPU aktarım maliyeti bu sayıya dahildir.
- Hybrid CLS-v2’nin ortalama hazırlığı 129 saniye, ortanca sorgusu 0,24 saniyeydi. Kayıt, açılmış uyarlama ağırlıkları ve oturum önbelleği farklı kalemlerdir. [Ham ölçümler](../../results/v1.0.0/raw/gpu.json) her birini içerir. Hız sonuçlarını farklı ön hazırlık koşulları nedeniyle genellememek gerekir.

## Sınırlar ve sonraki deney

Üç Python kütüphanesi, tek model, elle seçilen 36 kısa soru ve birer deterministik üretim kullanıldı. Sorular test edilen kesitler incelendikten sonra oluşturuldu. Sonuçlar daha önce görülmemiş projeleri, tüm depoyu anlama yeteneğini, kalıcı hafızayı, kaynak değişikliklerini veya doğru bir yama üretmeyi ölçmüyor. Ölçülen 8,17 GiB tepe değeri, 8 GB belleği olan bir kartın kapasitesini aşıyor.

Bir sonraki sınama için mevcut arayıcıyı sabitleyip yeni depolarda, işlev adı verilmeyen sorularda ve sürüm değişince doğru cevabı değişen örneklerde ölçmek en yararlı adım olur. İki dosyalı örneklerde içe aktarılan sembolleri ve kalıtımı izlemek ayrıca sınanabilir.

## Sonuçları doğrulama

Depoyu indirdikten sonra proje dizininde `make verify` veya `python3 -B -m scripts.verify` komutunu çalıştırabilirsiniz. Doğrulayıcı Python 3.11 standart kütüphanesiyle ham kayıtları, 252 yanıtı, dört grafiği ve iki defterdeki kodu denetler. Üç çıktı dosyasını geçici bir dizinde yeniden üretir. Bu aşama için GPU veya ağ bağlantısı gerekmez. Colab defterleri ise GPU kredisi tüketebilir ve çalışma sonunda oturumun kapatılmasını ister.

Mnemore, [MIT + No Claude (MITNC-1.0)](../../LICENSE) lisansını kullanır. Symbolia projesinin [lisansı ve telif bildirimi](../../HYBRID-CLS-LICENSE.txt), 2. bölüm dahil olmak üzere bu yayında yer alır.

## Dosyalar

- [Sabit kaynak özeti ve satır bağlantıları](../../datasets/manifest.json), [sorular](../../datasets/questions.tsv), [yanıt matrisi](../../results/v1.0.0/processed/answers.csv)
- [İlk defter](../../notebooks/01-benchmark.ipynb), [tam bağlam ve eşit bütçe defteri](../../notebooks/02-full-context.ipynb)
- [İlk ham kayıt](../../results/v1.0.0/raw/gpu.json), [ek ham kayıt](../../results/v1.0.0/raw/extra.json), [yerel bellek profili](../../results/v1.0.0/raw/profile.json)
- [Arama kodu](../../src/mnemore/retrieval.py), [yerel kanıt inceleme aracı](../../scripts/inspect_evidence.py), [yeniden çalıştırma](methodology.tr.md)
