# Mnemore ile 1 milyon token içinde arama

Bu deney, modele gönderilen kod miktarını sabit tutarken aranan kaynak büyüdüğünde ne olduğunu ölçer. Tam metinle karşılaştırma, modelin bağlam sınırına uygun ayrı bir alt kümede yapılır.

## Sabitlenen kaynaklar

| Proje | Sürüm | Seçilen dizin | 128K dosya | 1M dosya |
|---|---|---|---:|---:|
| [PyTorch](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7) | v2.8.0 | torch | 26 | 253 |
| [Transformers](https://github.com/huggingface/transformers/tree/47b0e478f324b54f177ea7998a0791870fdd0324) | v4.57.3 | src/transformers | 28 | 180 |
| [Ray](https://github.com/ray-project/ray/tree/479fa716904109d9df4b56b98ca3c3350e1ec13c) | ray-2.49.2 | python/ray | 64 | 420 |
| [TensorFlow](https://github.com/tensorflow/tensorflow/tree/e36baa302922ea3c7131b302c2996bd2051ee5c4) | v2.19.0 | tensorflow/python | 33 | 246 |
| [pandas](https://github.com/pandas-dev/pandas/tree/9c8bc3e55188c8aff37207a74f1dd144980b8874) | v2.3.3 | pandas | 21 | 164 |

Her depodan tek bir örnek oluşturulur. Seçili dizinlerdeki Python dosyalarının yolları SHA-256 ile sıralanır. Boş, tekrarlanan, UTF-8 olarak okunamayan ve özel sohbet işaretleri içeren dosyalar elenir. Test, örnek ve dış kütüphane dizinleri için ad filtreleri [corpus_large.py](corpus_large.py) içinde görülebilir. Kod çalıştırılmaz. Her dosyaya bir yol etiketi eklenir. İlk 131.072 ve ilk 1.048.576 token ayrı ayrı kesilir ve yeniden kodlanarak kontrol edilir. Dosya sayıları kesitin sonunda kısmen görünen dosyayı da içerir. [sources.json](sources.json) tam yolları ve özetleri taşır.

## 300 yeni soru

Her projede 16 varsayılan değer, 16 koşul, 16 açıklama ve 12 dosya bağlantısı sorusu vardır. İngilizce soru metinleri Python sözdizimi ağacından türetilmiştir. 45 soruda çağrıdan tanıma, 15 soruda iki basamaklı sınıf kalıtımına gidilir. Toplam 287 başlangıç dosyası, 592 ayrı kaynak satırı ve 275 farklı cevap vardır. Her sorunun referans yanıtı ve satırları model çalıştırılmadan önce [questions.json](questions.json) içinde sabitlenmiştir. Sıralama, seçilen soru ve kaynak kimlikleri [protocol.sha256](protocol.sha256) dosyasında denetlenebilir.

- **Varsayılan değer** soruları, belirtilen parametrenin imzadaki değerini ister. Sayılarda kaynak yazımı, dizgilerde tırnaksız içerik kabul edilir.
- **Koşul** soruları, belirtilen dala girildiğinde ilk dönüş ifadesinde çağrılan en dıştaki fonksiyon veya metodun adını ister. Koşulun çalışma anında gerçekleşip gerçekleşmeyeceği sorulmaz.
- **Açıklama** soruları, dokümantasyonun ilk satırını aynen verir ve fonksiyon veya metot adını ister. Bu grupta birebir sözcük örtüşmesi yüksektir.
- **Dosya bağlantısı** soruları, içe aktarılan bir çağrının tanımındaki ilk parametreyi ya da bir üst sınıfın ilk üst sınıfını ister. Kanıt satırları iki ayrı dosyadadır. İçe aktarımlar statik olarak çözülür. Çalışma anında değişen nesneler bu yöntemle doğrulanmaz.

Adaylar birden çok aynı cevabı ve aynı dosyayı seçmeyi azaltacak şekilde deterministik sıralanır. Aynı projede aynı dosya ve tanım ikilisi bir kez kullanılır. Örneklem rastgele geliştirici sorularını temsil etmez. Bazı sorularda dosya adı veya sembol verilmiştir. Birden çok soruda aynı hedef tanım geçebilir. Kaynakları sabitlemek modelin bu kamuya açık kodları daha önce görmediğini garanti etmez.

## Karşılaştırma

Ana deneyde 300 sorunun her biri için üç bağımsız yanıt alınır.

1. **Mnemore** bütün 1.048.576 token’lık kesitte çalışır. Eşleşen satırları, yakın satırları, dosya yollarını ve seçilen tanımları bir araya getirir.
2. **BM25** aynı kesitte satırları ayrı ayrı sıralar. Her soruda Mnemore’un gerçekten kullandığı kaynak token sayısı üst sınırdır. Sığan tam satırlar kullanılır. Önceki puanlama, eşitlik bozma sırası ve satırları yerleştirme yönü korunmuştur. Daha hızlı olması için terimden satıra giden bir dizin kullanılır. [check_inputs.py](check_inputs.py) küçük kesitlerde önceki uygulamadan örneklerle eşitliği sınar.
3. **Kaynaksız** koşulda model yalnızca aynı sohbet şablonunu ve soruyu görür.

128K alt deneyinde proje başına 12 soru seçilir. Bunların dörder tanesi varsayılan değer, koşul ve açıklama grubundadır. Dosya bağlantısı soruları bu alt deneyde yer almaz. Tüm işaretli satırların ilk 131.072 token’da bulunduğu doğrulanır. Bu 60 sorunun 1M Mnemore yanıtları ana deneyden alınır. Aynı sorular önce 128K içinde arama yapılarak, ardından 128K kesitin tamamı modele verilerek tekrar sorulur. Böylece 900 ana yanıta 120 yeni yanıt eklenir. Modelin bağlam sınırı 262.144 token olduğu için 1M tam metin karşılaştırması yoktur.

## Neleri sabit tuttuk?

Mnemore arama kodu [önceki sürümden](https://github.com/bilalbayram/mnemore/tree/d451ced04689e34d2cd84fa63d6387ecfdc56cfb) olduğu gibi alınmıştır. Aynı sınıf ve işlevlerin Python sözdizimi ağacı v1.1.0 ile eşleşir. JSON kaynak saklama sınırı, büyüyen kesitlerin sığması için 1 MiB’den 8 MiB’ye çıkarıldı. Bu sayı toplam çalışma belleği değildir. Arama dizini ek RAM kullanır. Dosya boyutu ve dizin süreleri [evidence.json](evidence.json) içindedir. [profile_store.py](profile_store.py) her kaynak boyutu ve proje için ayrı bir Python sürecinin dizin oluşturana kadarki en yüksek yerleşik bellek kullanımını ölçer. [rss.json](rss.json) yorumlayıcı, girdinin açılması, kaynak kopyası ve dizini içerir. Tokenizer, sorgular, BM25 ve model bu ölçümün dışındadır. Sabit bellek veya kalıcı öğrenme iddiası yoktur.

Model [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) ve ağırlık türü bf16. Kısa bağlam sınırı soru öncesi 1.536 token’dır. Bunun üçü konuşma başlangıcıdır. Sorular ve 24 token’lık üretim sınırı ayrıca eklenir. Her adımda en yüksek olasılıklı token seçilir. Tam metinde her katmanın 131.075 konumu içerdiği ve her soru sonrasında KV önbelleğinin bu uzunluğa döndüğü denetlenir. Önbelleğin sığmayan bölümü CPU’da saklanır ve ihtiyaç duyulduğunda GPU’ya taşınır.

Yalnızca soru, seçilen metinler, kimlikler ve 128K kaynak kesitleri Colab'a girdi olarak gönderilir. Cevap anahtarları ve kanıt etiketleri yerelde kalır. Asıl puanlama yalnızca dış boşlukları kaldırır ve yanıtın tamamını harf büyüklüğüne duyarlı biçimde karşılaştırır. İkincil puanlama bir çift dış tırnağı kaldırır. Kanıt kapsaması tüm işaretli satırların getirilme oranıdır. Alternatif bir açıklama veya modelin ön bilgisi de doğru cevabı sağlayabilir. Sürelerin GPU bölümü yerelde yapılan aramayı içermez. Bu yüzden GPU süresi uçtan uca hizmet gecikmesi değildir.

## Yanıt dosyasını okuma

[answers.csv](answers.csv) içindeki her satır tek bir sorudur. `windows` 1M’de Mnemore’u, `matched` 1M’de BM25’i, `closed` kaynaksız modeli, `small` 128K’de Mnemore’u, `full128` 128K metnin tamamını gösterir. `_exact` tam eşleşmeyi, `_all_evidence` tüm işaretli satırların bulunduğunu belirtir. 1 başarı, 0 başarısızlık, boş puan o koşulun soruya uygulanmadığı anlamına gelir. `_source_tokens` konuşma şablonu hariç kaynak uzunluğudur. Satır sonundaki bağlantılar ilgili sabit GitHub sürümünü açar.

## Tekrar çalıştırma

Kaydedilmiş sonuçları internet, model veya GPU kullanmadan doğrulamak için Python 3.11 ile `python3 -B report.py` çalıştırın. Bu komut dosya özetlerini ve karşılaştırılan koşulları denetler, özet ve CSV dosyalarını yeniden üretir. `python3 -B chart.py` grafiği günceller.

Tüm kaynakları ve model girdilerini kayıtlı dosyalara dokunmadan yeniden oluşturmak için aşağıdaki komutlar yeterlidir. GitHub arşivleri için curl kullanılır. Tokenizer Hugging Face’den indirilir. Yerel bir kopya için `QWEN_TOKENIZER` ortam değişkenini ayarlayabilirsiniz.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B replay.py
```

[replay.py](replay.py) geçici bir dizinde kaynakları indirir, örneklemi yeniden oluşturur, 660 aramayı baştan çalıştırır ve referans cevaplarını [audit_questions.py](audit_questions.py) ile dosyaların kesilmemiş hâlinden kontrol eder. Kaynak özetleri, sorular, satır aralıkları, kod parçalarının özetleri, token sayıları ve modele giden etiketlenmemiş paketin özeti birebir aynı olmalıdır. Yerel dizin kurulum ve arama süreleri bu eşitlik kontrolüne girmez.

Yerel depolar hazırsa `--cached` seçeneği kullanılabilir. Mnemore v1.1.0 kaynak ağacındaki uygulamayla aynı denetimi yapmak için `--package-source ../src` ekleyin. Yayımlanan sürümle yapılan kontrol de aynı model girdisini üretti. `--keep yeni-dizin` seçeneği tüm yeniden üretilen girdileri yeni bir dizinde tutar. Dizin kurulurken RAM kullanımını yeniden ölçmek için bu dizinde `python profile_store.py` komutunu çalıştırın.

### İsteğe bağlı GPU tekrarı

Özgün çalıştırma Colab MCP üzerinden [run_colab.py](run_colab.py) ile yapıldı. Aynı GPU kodunu köprü olmadan çalıştırmak için [repeat_gpu.ipynb](repeat_gpu.ipynb) defterini kullanabilirsiniz. Defter `--keep` seçeneğiyle ürettiğiniz `work/inputs.json.gz` dosyasının özetini denetler. Ek ücretli çalıştırma varsayılan olarak kapalıdır. Defterin dosya hazırlığı ve özet kontrolleri yerelde sınandı. Defter üzerinden ikinci bir ücretli koşu yapılmadı. Defteri kullanıyorsanız çalışma zamanını Colab arayüzünden kapatın.

Komut satırındaki otomatik çalıştırma için önceden yapılandırılmış bir Colab MCP bağlantısı gerekir. Betik, `COLAB_MCP_DIR` altında `bridge.py` ve `venv/bin/python` arar. Yeni bir GPU çalıştırması kredi harcar. `--keep` ile üretilmiş dizinde `python run_colab.py` yalnızca girdileri kontrol eder. `python run_colab.py run` tek bir oturum açar, tahminleri aralıklarla indirir, hesaplama süresini başlangıçtan itibaren 45 dakika ile sınırlar ve işi bittiğinde o oturumu siler. Alternatif olarak uygun bir CUDA ortamına yalnızca `work/inputs.json.gz`, `inference.py` ve `prefix.py` dosyalarını aynı dizine koyarak `python inference.py` çalıştırılabilir. MCP betiği yeni tahminlerin SHA-256 özetini kaydeder. Doğrudan CUDA ile çalıştırırsanız aynı dizinde `shasum -a 256 predictions.json | cut -d " " -f 1 > predictions.sha256` komutuyla özeti oluşturun. Puanlamayı `python report.py` ile yapın. Her koşunun çıktısını ayrı tutun.

Asıl çalışmada NVIDIA L4, PyTorch 2.14.1+cu130 ve Transformers 4.57.3 kullanıldı. Yerel bağımlılık dosyası CPU kontrolleri içindir. Hesap ayarları, bağlantı bilgileri, model ağırlıkları ve kaynak kod arşivleri deney paketine dahil edilmez.

## Oturum kaydı

[Çalıştırma kaydında](run.log) süreler ilk GPU talebinden itibaren saniye cinsindendir. A100 tahsisi gerçekleşmedi. Tek L4 ile 2.239. saniyede 1.020 yanıtın tamamı indirildi ve doğrulandı. Sonrasında `delete_session` çağrısı geçici hizmet hatası verdi. Üst çalışma ortamını silme işlemi başarılı oldu. 2.273. saniyedeki listelemede ve bağımsız tekrar kontrolünde etkin çalışma ortamı sayısı sıfırdı. Toplam 37 dakika 53 saniye ilk tahsis talebini ve kapatmayı kapsar. Bu süre kredi faturası ölçümü değildir.

Paketlenen çalıştırıcıda bu denemeden sonra yalnızca kapanış hata yönetimi değiştirildi. Artık oturum hatası uyarı olarak bildirilir ve ilgili üst çalışma ortamının silindiği ayrıca kontrol edilir. Model kodu, girdiler, puanlama kuralı ve ham tahminler bu işlemden etkilenmedi.
