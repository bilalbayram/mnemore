# Mnemore bir milyon token’lık kodda ne kadar işe yarıyor?

**Özet.** PyTorch, Transformers, Ray, TensorFlow ve pandas’ın her birinden 1.048.576 token’lık Python kodu aldık. 300 yeni soru için Mnemore, her seferinde ortalama 1.381 kaynak token’ı seçip aynı 4 milyar parametreli modele verdi. Model **187 soruyu doğru yanıtladı (%62,3)**. Benzer miktarda kodu satır satır BM25 ile seçtiğimizde 79 doğru (%26,3), hiç kod vermediğimizde 24 doğru (%8,0) aldık. Mnemore beş projenin her birinde daha çok doğru yanıt sağladı. Özellikle işlev adlarını ve varsayılan değerleri bulmada işe yaradı. Koşul içindeki çağrıları izleme ve birden çok dosya arasında bağlantı kurma zor kaldı.

**Nasıl çalışıyor?** Mnemore, kaynak satırlarını, dosya adlarını ve tanımları bilgisayarda dizine ekliyor. Sorudaki seyrek sözcüklere daha fazla ağırlık veriyor. Eşleşen satırların çevresinden kısa kod parçaları alıyor. Bir parçada geçen adın dizinde tek bir tanımı varsa ve o tanım başka bir dosyadaysa onu da getirebiliyor. En fazla on parçayı birleştirip soruyla birlikte Qwen3-4B’ye gönderiyor.

**1M, aranan kod miktarıdır.** Mnemore bu kodun ortalama %0,132’sini modele iletti. Bir milyon token’ı tek seferde modele vermedik. Tam metin deneyi, kanıtı ilk 131.072 token içinde bulunan aynı 60 soruyla sınırlıdır.

[Sonuçları filtrele](results.html) · [300 soru, model yanıtları ve GitHub satırları](answers.csv) · [Yöntem ve tekrar çalıştırma](YONTEM.md) · [Colab defteri](repeat_gpu.ipynb)

## Hangi sorularda fark yarattı?

| Soru türü | Soru | Mnemore | Satır BM25 | Kaynaksız | Mnemore tüm işaretli satırları buldu |
|---|---:|---:|---:|---:|---:|
| Açıklamadan işlevin adını bulma | 80 | 74 | 32 | 6 | 73 |
| Parametrenin varsayılan değeri | 80 | 61 | 34 | 11 | 49 |
| Koşullu dönüşte çağrılan işlev | 80 | 28 | 7 | 0 | 75 |
| İki dosyayı ilişkilendirme | 60 | 24 | 6 | 7 | 17 |
| **Toplam** | **300** | **187** | **79** | **24** | **214** |

Açıklama soruları işlevin kendi açıklamasından bir satırı aynen içerir. Bu en kolay grubu çıkarınca Mnemore **113/220**, BM25 **47/220**, kaynaksız model **18/220** doğru verdi. En az bir işaretli satırı 128K kesitinin dışında olan 240 soruda sonuçlar sırasıyla **145**, **63** ve **20** doğru oldu. Bu iki ek incelemeyi ilk sonuçları gördükten sonra yaptık.

## İki gerçek soru

**Bir örnek.** PyTorch’ta [bu çağrının](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/_dynamo/output_graph.py#L3094) kullandığı sınıfın kurucusunda `self` sonrasındaki ilk parametrenin adı soruldu. Mnemore başka dosyadaki [kurucu tanımını](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/multiprocessing/reductions.py#L33) da buldu. Model doğru cevap olan `storage` değerini verdi. BM25 ile `StorageWeakRef`, kod olmadan `obj` yanıtını verdi.

![PyTorch’ta çağrıdan kurucu tanımına giden arama ve üç model cevabı](example.svg)

**Bir hata.** [Bu koşulda](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/onnx/_internal/fx/type_utils.py#L68-L69) çağrılan metot `get`. Mnemore iki satırı da getirdiği hâlde model dıştaki işlevin adını yazdı. Koşul grubundaki 52 yanlış yanıtın 21’inde aynı örüntüyü gördük. Bu grupta aramayı iyileştirmek tek başına yeterli olmayabilir.

İşaretli satırların tümü Mnemore ile 214, BM25 ile 90 soruda bulundu. Mnemore’un kanıtı eksiksiz getirdiği 214 sorunun 153’ü doğru yanıtlandı. Kalan 86 soruda da 34 doğru yanıt var. Bir tanım satırı eksik olsa bile başka bir satır, önceki model bilgisi veya tahmin yeterli olabilir. Satır kapsaması ve cevap doğruluğu bu yüzden ayrı ölçülür.

## Fark tek bir projeden mi geliyor?

| Proje | Dosya | Mnemore | Satır BM25 | Kaynaksız |
|---|---:|---:|---:|---:|
| PyTorch | 253 | 37/60 | 17/60 | 5/60 |
| Transformers | 180 | 37/60 | 18/60 | 7/60 |
| Ray | 420 | 39/60 | 15/60 | 3/60 |
| TensorFlow | 246 | 38/60 | 12/60 | 3/60 |
| pandas | 164 | 36/60 | 17/60 | 6/60 |

Aynı 300 sorunun 66’sı iki arama yöntemiyle de doğru yanıtlandı. 121 soruda yalnızca Mnemore, 13 soruda yalnızca BM25 başarılı oldu. 100 soruda ikisi de yanlış yanıt üretti. Net fark **108 soru veya 36 yüzde puanı**. Buradaki karşılaştırma düz satırları sıralayan belirli bir BM25 uygulamasıyla sınırlı. Sembol dizinleri, daha güçlü kod arama araçları ve anlamsal arama bu deneyde yok.

## Aranan kod sekiz katına çıkınca ne oldu?

60 kontrol sorusunun tamamı hem 128K hem 1M kaynakta aynı kanıt satırlarına sahip. Bu sorular ana 300 sorunun içinde. Her projeden dörder varsayılan değer, koşul ve açıklama sorusu seçildi. İki dosyalı sorular bu karşılaştırmanın dışında kaldı.

| Yöntem | Doğru / 60 | Ortalama kaynak token’ı |
|---|---:|---:|
| Mnemore, 128K içinde arama | 40 | 1.374 |
| Mnemore, 1M içinde arama | 42 | 1.390 |
| 128K metnin tamamı | 33 | 131.072 |

Mnemore ile 38 soru her iki boyutta da doğru yanıtlandı. Kaynak büyüdüğünde dört soru doğruya, iki soru yanlışa döndü. Geri kalan 16 soru iki durumda da yanlış kaldı. Tüm referans satırlarını bulma sayısı 55’ten 52’ye düştü. İki doğru yanıtlık fark, kaynağı büyütmenin doğruluğu artırdığına dair güçlü bir kanıt sunmuyor.

1M içinde Mnemore ile 128K tam metni karşılaştırdığımızda 32 soru iki yöntemle de doğru yanıtlandı. Yalnızca Mnemore ile 10, yalnızca tam metinle 1 doğru yanıt vardı. 17 soru iki yöntemle de yanlış kaldı. Bu sonuç yalnızca 60 kontrol sorusu için geçerli.

Puanlama biçimi de farkı etkiledi. Yanıtlardaki dış tırnakları kaldırdığımızda 1M arama 43, tam metin 39 doğruya ulaştı. Bu daha esnek ölçümde fark dokuz sorudan dört soruya indi. Ana ölçümde beklenen yazım biçimini koruduk.

## Ne kadar kaynak harcadı?

- Beş ayrı örnekte toplam 5.242.880 token ve 1.263 tam ya da kısmi dosya kullanıldı. Depoların seçilen Python dizinlerinden birer kesit alındı.
- 1M aramada Mnemore ortalama 1.380,84 kaynak token’ı, BM25 1.374,25 kullandı. Her iki koşulda da aynı soru ve aynı yanıt sınırı geçerliydi.
- Bir projenin kaynak kopyası 4,37–4,87 MiB yer tuttu. Dizin kurulurken bağımsız Python sürecinin tepe RAM’i 128K için 40–43 MiB, 1M için 183–211 MiB oldu. Bu ölçümde tokenizer ve model yok. [Ölçüm kayıtları](rss.json)
- Yerelde 1M içinde ortanca arama süresi Mnemore için 102 ms, BM25 için 45 ms oldu. Modelin yanıt üretme süreleri bunlara dahil değil. Daha isabetli seçim bu uygulamada daha uzun sürdü.
- Colab’da tek NVIDIA L4 üzerinde Qwen3-4B-Instruct-2507 ile 1.020 yanıt üretildi. Mnemore’un 1M koşulunda PyTorch’un GPU üzerinde ayırdığı tepe bellek 7,84 GiB, 128K tam metin koşulunda 18,06 GiB oldu. Tam metinde yaklaşık 18 GiB olan KV önbelleğinin bir bölümü ayrıca ana belleğe taşındı. Bu ölçümler tüm sistemin RAM kullanımı olarak yorumlanamaz.
- İlk GPU talebinden çalışma ortamının silinmesine kadar 37 dakika 53 saniye geçti. Oturum kapatılırken yaşanan hizmet hatası ve kapanış kontrolü [yöntem notunda](YONTEM.md) açıklanmıştır.

## Sınırlar ve doğrulama

Soru ve cevaplar gerçek GitHub kodundan Python sözdizimi kullanılarak otomatik üretildi. Soru metninde dosya, sembol veya doğrudan alıntı gibi güçlü ipuçları bulunuyor. Bu deney kod bulma ve kısa cevap verme becerisini ölçüyor. Gerçek geliştirici talepleriyle hata çözme, kod düzenleme, bir yazılım projesini bütünüyle anlama ve kalıcı öğrenme konuları açık kalıyor. Önceki 36 elle yazılmış sorunun zorluğu farklıydı. İki deneyin genel yüzdeleri zaman içinde gelişim ölçüsü olarak kullanılamaz.

Birincil puan harf büyüklüğüne duyarlı tam eşleşmedir. Yalnızca baştaki ve sondaki boşluklar kaldırıldı. Yanıtın çevresindeki tek çift tırnağı veya ters tırnağı da kaldıran ek ölçümde Mnemore 196, BM25 85 ve kaynaksız model 26 doğru aldı. İlk puanlar değiştirilmedi.

[Kilitleme dosyası](protocol.sha256) · [Kaynaklar](sources.json) · [Soru ve cevap anahtarı](questions.json) · [Arama sonuçları](evidence.json) · [Ham yanıtlar](predictions.json) · [Özet ve eşleştirmeler](summary.json)
