# 128K proje belleği deneyi

Soru, 131.072 token’lık bir kaynak kümesini gören bir sistemin, modelin her sorguda gördüğü metni yaklaşık yüzde bire indirerek kısa kod sorularını ne kadar iyi yanıtlayabildiğidir. Her proje bağımsız bir deneydir. Her soru aynı kaynaktan başlar. Önceki soru veya yanıt sonraki girdiye eklenmez.

## Sabitlenen kaynaklar

- [Django 5.2.8](https://github.com/django/django/tree/47fe39af56ecd0ad73b9c7562511015e96b91b80) içinden `django/core` ve `django/utils`.
- [pytest 8.4.2](https://github.com/pytest-dev/pytest/tree/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae) içinden `src/_pytest`.
- [Rich 14.2.0](https://github.com/Textualize/rich/tree/494f83c923ca54ecc943bf5e60c0004e65fbb54e) içinden `rich`. Büyük sabit tabloların dördü dışarıda.
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) ve [Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/787f30969e7eaf6cddecbc3ec7710160b126ec58).

Python dosyaları göreli yolun SHA-256 değerine göre sıralanır. Boş dosyalar, simgesel bağlantılar ve aynı içerik tekrarları alınmaz. Her dosyanın başına göreli yolunu taşıyan bir yorum satırı eklenir. Toplam tam 131.072 token’a kırpılır. Son dosya kısmi olabilir. Bu sayı dosya başlıklarını içerir. Sohbet başlangıcı için 3 token, soru ve yanıt için ek alan vardır. Kırpılmış metin yeniden kodlandığında kimliklerin bire bir aynı olması gerekir. Özetler ve satır bağlantıları [manifest.json](../../datasets/manifest.json) içinde.

Bu deney, üç projenin belirli bölümlerini kapsar. Sınanan depolardan Python kodu çalıştırılmaz. Karşılaştırma sırasında Hybrid CLS-v2 betikleri çalıştırılır. Bağımsız arama bileşenlerinin bu depoya çalışma zamanı bağımlılığı yoktur. Karşılaştırma için kullanılan Symbolia projesinin lisansı [HYBRID-CLS-LICENSE.txt](../../HYBRID-CLS-LICENSE.txt) dosyasındadır.

## Sorular ve puanlama

[questions.tsv](../../datasets/questions.tsv) İngilizce, elle seçilmiş 36 soruyu, kısa yanıtları ve referans satırlarını içerir. Kaynağın başında, ortasında ve sonunda örnekler bulunur. 15 doğrudan değer, 12 davranış, 9 iki dosyayı ilişkilendirme sorusu vardır. Kanıtlar elle incelendi ve kaynak sürümüyle birlikte sabitlendi. Bu çalışma, sorun giderme veya yama üretme testi değildir.

Arayıcıya soru metni verilir. Beklenen yanıtlar ve referans satırları sıralamada kullanılmaz. Modelin aldığı son ek tüm yöntemlerde aynıdır. Üretim en fazla 24 token, örneklemesiz ve her adımda en yüksek olasılıkla yapılır. Ana ölçüt yanıtın iki ucunda boşluklar çıkarıldıktan sonraki tam eşleşmedir. Harf büyüklüğü, alıntı işareti ve sayının yazımı önemlidir. İkincil ölçüt yalnızca bir çift dış tırnağı veya ters tırnağı kaldırır. CLS uyarıları saklanır. Yanıtlar başka bir yöntemle düzeltilmez.

Kanıt kapsaması, işaretlenen tüm satırların gerçekten getirildiği soru sayısıdır. Aynı kodu açıklayan farklı bir satır da model için yeterli olabilir. Tüm referansların gelmesi doğru yanıtı garantilemez. Kaynaksız kontrol, önceden öğrenilmiş bilgilerin veya tahminin etkisini gösterir. Kamuya açık bu kodların modelin eğitiminde yer almış olması mümkündür.

## Karşılaştırmalar

1. **Kaynak yok** yalnızca soru ve konuşma şablonunu alır.
2. **Son bölüm** kaynağın son 1.533 token’ını ve 3 başlangıç token’ını alır.
3. **BM25, 6 satır** pilotun değişmeyen puanlayıcısı ile en fazla altı satır seçer. Satırların başındaki ve sonundaki boşluklar atılır.
4. **Kod çevresi ve tanımlar** satırı, içinde bulunduğu sınıf ve fonksiyon adlarını ve dosya yolunu sözcük nadirliğine göre puanlar. Satır çevresini, başka dosyadaki tekil tanımları ve kalan bütçeye sığan ek blokları seçer. Dosya başlıkları ve girintiler korunur. Çıkarım için 3 başlangıç token’ı dahil en çok 1.536 token kullanılır. Dizin ve arama maliyeti kaynak büyüklüğüyle artar. Bu sürüm arama sırasında bellekteki dizini tarar.
5. **BM25, eşit bütçe** ilk deney başladıktan sonra eklenen kontroldür. Aynı satır sıralaması kullanılır. Altı satır sınırı kaldırılır ve her soru için yeni yöntemin seçtiği kaynak uzunluğu üst sınır yapılır. Sıradaki tam satır sığmıyorsa kalan alan boş bırakılır. Bu kontrol komşu satırların, dosya adlarının ve puanlamanın ortak etkisini ölçer.
6. **Tam 128K** ilk oturumda tüm KV önbelleğini GPU’da tutmayı dener. Ek oturumda aynı girdinin bf16 anahtar ve değerleri katman bazında CPU ve GPU arasında paylaştırılır. Her katmanda 131.075 konum doğrulanır. Dikkat işlemi tüm diziyi kullanır. Yalnızca pozisyon bazlı MLP, geçici bellek tüketimini azaltmak için 4.096 token’lık parçalara ayrılır. Sorgudan sonra soruya ve yanıta ait KV ekleri silinir. CPU aktarımından etkilenen sorgu süresi büyük GPU üzerinde tam bağlamın hızını temsil etmez.
7. **Hybrid CLS-v2** orijinal kodun 32 MiB kayıt bütçesini, 1.024 token’lık parçaları, bir uyarlama adımını ve en çok 1.536 token’lık episodik bağlamı kullanır. Aranacak hedef sembol listesi boş bırakılır. Bu, sıkıştırılmış oturumun tek başına verdiği cevabı ölçer. Dışarıya yönlendirme mekanizmasının başarısını ölçmez.

## Kod parçaları nasıl seçiliyor?

[Arama kodu](../../src/mnemore/retrieval.py) soruyu ve dizini kullanır. Doğru yanıtı, soru numarasını ve kanıt satırlarını görmez.

1. **Dizin oluşturma.** Mnemore boş olmayan satırları tarar. Alt çizgi içeren adları hem bütün olarak hem de parçalarına ayırarak kaydeder. Satırın girintisinden hangi sınıf veya fonksiyonun içinde olduğunu çıkarır. Fonksiyonların, sınıfların ve büyük harfle yazılan sabitlerin konumlarını da kaydeder.
2. **Sıralama.** Aday satırda sorudaki sözcüklerden en az biri geçmelidir. Dizindeki `N` satırın `df` tanesinde geçen sözcüğün ağırlığı `log((N + 1) / (df + 1))` olur. Satırdaki eşleşme tam ağırlık alır. Sınıf veya fonksiyon adındaki ek eşleşmeler %56, dosya yolundakiler %24 ağırlık alır. Her sözcük bir satır için en fazla bir kez sayılır.
3. **Çevredeki satırları ekleme.** Mnemore en çok üç eşleşmenin çevresinden beş satır öncesine ve on iki satır sonrasına kadar kod alır. Yakında geçen bir adın tek tanımı başka dosyadaysa o tanımı da getirmeyi dener. En fazla beş başvuruyu değerlendirir. Eklediği tanımlardaki adları yeniden izlemez.
4. **Uzunluk sınırı.** Merkez satırı daha önce seçilmişse, satırların yarıdan fazlası tekrarlanıyorsa veya parça bütçeye sığmıyorsa Mnemore o parçayı atlar. Kalan alanı daha kısa parçalarla doldurur. En fazla on parça seçer. Dosya adları ve başlangıç satır numaraları 1.533 token’lık bütçeye dahildir. İlk seçilen parça sorunun hemen önüne gelir.

[D10 örneği](report.tr.md#bir-sorunun-izini-sürelim) bu adımları iki dosya üzerinde gösteriyor. Dört SVG grafiğini kayıtlı ölçümlerden üretmek için `make figures` komutunu kullanabilirsiniz.

## Yeniden çalıştırma

Yerel betikler Python 3.11 ile sınandı. Yeni bir dizine çıkartılmış kopyada çalışın. İlk hazırlık Git, ağ erişimi ve sabitlenmiş tokenizer dosyalarını gerektirir. Yerel testler büyük modelin ağırlıklarını indirmez. Küçük rastgele model yalnızca çalışma ve önbellek denetimleri içindir.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
make prepare
make test
.venv/bin/python -m scripts.inspect_evidence django "What is the default body_receive_timeout for ASGIRequest?" --links
```

Yerel arama ölçümlerini `make measure` komutuyla yeniden üretebilirsiniz. Geçici kaynaklar `.cache/`, yeni sonuçlar `runs/` dizininde tutulur. İlk sonuçlar `results/v1.0.0/` altında korunur. Yeniden oluşturulan ölçümler makineye göre değişebilir. Yerel bellekte tracemalloc ile ölçüm, kaynak metin ve tokenizer hazırlandıktan sonra başlar. Sonuçlar yalnızca Python tarafından izlenen ek tahsisleri kapsar. Yerel ölçüme GPU, model, tüm süreç belleği ya da tokenizer’ın yerel kütüphane tahsisleri dahil değildir. GPU zirveleri PyTorch tarafından ayrılan canlı tensörlerin boyutudur. Sürücü belleği ve ayrılmış boş bloklar hariçtir.

Colab dosyaları deneyin kendi kodunu ve sürüm listesini taşır. Her defter için boş ve yalnızca o deneye ayrılmış GPU oturumu kullanın. Her ikisi de bittiğinde kendi oturumunu kapatma isteği gönderir. İkinci defter eşit bütçe kontrolünü ve CPU destekli tam bağlamı çalıştırır. Defterleri yeniden çalıştırmak GPU kredisi harcar. Ücretli çalıştırmayı tekrarlamadan sonuçları denetlemek için Python standart kütüphanesi ile aşağıdaki komutlar yeterlidir.

```sh
make verify
```

Ham verilerde `strict` tam eşleşmeyi, `context_tokens` soru öncesi token sayısını, `query_ms` ölçülen sorgu yolunu belirtir. Kısa girdilerde arama ve modelin kaynağı okuması bu sürededir. Sıkıştırılmış ve tam önbellekte ilk hazırlık ayrı ölçülür. Bir defalık hazırlık süreleri ve her yöntemin bellek zirvesi ayrı saklanır. Deney, sorgu geçmişini öğrenme, güncellemeden sonra kalıcılık veya toplam sistem belleğinin sabit kalması iddialarını sınamaz.

## Çalıştırma kayıtları

İlk çalışmada kullanılan defterin güncel karşılığı [01-benchmark.ipynb](../../notebooks/01-benchmark.ipynb). A100 istendi, Colab L4 tahsis etti. Model 131.072 kaynak token’ıyla üç kez GPU bellek sınırına ulaştı. Bu gruplar ham `gpu.json` ve `gpu.log` içinde hata durumlarıyla bırakıldı. Sıfır doğru gibi sayılmadı. Aynı dosyada beş başarılı yöntemin toplam 180 çıktısı yer alıyor.

Ek deney Colab MCP üzerinden, aynı anda tek L4 kullanılarak yürütüldü. İlk MCP denemelerinde akış yanıtının okunması ve uzun çağrının kesilmesi sorunları oldu. Kesilen denemeler rapora dahil edilmedi. Başarılı çalışmada bugünkü adıyla [full_context.py](../../experiments/full_context.py) ayrı süreçte çalıştı. Ara kayıtlar aynı oturumdan kısa çağrılarla alındı. `extra.json` ve `extra.log` bu çalışmaya ait. [02-full-context.ipynb](../../notebooks/02-full-context.ipynb) aynı hesaplamayı yeniden yapmak için taşınabilir bir kopyadır. MCP çalışmasında kurulum ve deney için toplam 22 dakika sınır, 24 dakika yedek kapatma süresi kullanıldı. Defter sürümünde bunlar 25 ve 27 dakikadır. MCP loglarındaki saniyeler ara kayıt okunurken yazılmıştır. Yöntem süreleri için JSON içindeki senkronize ölçümler kullanılır.

Defter çalıştırmasında son hücrenin düz metin çıktısını bir dosyaya kopyalayıp `python3 -m scripts.unpack hucre.txt gpu` veya ek defter için `python3 -m scripts.unpack hucre.txt extra` komutuyla açabilirsiniz. Bu işlem `runs/` dizininde ilgili ham dosyayı ve çalışma kaydını yazar. Aynı adla alınmış önceki yerel ölçümler değiştirilebilir. Arşivlerin SHA-256 özetleri doğrulanır. Referans sonuçların denetleyicisi, burada yaşanan üç GPU kapasite hatasını da kontrol eder. GPU’da doğrudan tam bağlamın başarılı olduğu bir tekrarda bu sonuçlar ayrıca değerlendirilmelidir.
