# Mnemore bir Python işlevinde hangi satıra gidileceğini bulabiliyor mu?

**Özet.** Mnemore’a, Python kaynak kodunu çalıştırmadan koşulları izleyen bir araç ekledik. Önceki sorularda kullanılmamış 25 işlevi üçer farklı girdiyle sınadık. Araç **75 sorunun 73’ünde** doğru çıkışı buldu. Qwen3-4B, aramadan gelen satırlarla 25, işlevin tamamı verildiğinde 23 doğru yanıt verdi. Akış aracı 25 işlevden 23’ünde üç girdinin üçünü de doğru izledi. Bir işlevde tek bir doğru yanıt bulmak, girdiler değiştikçe kodun hangi yolu izleyeceğini anlamak için yeterli olmayabilir.

Bu deneyde dosya ve işlev adları önceden verildi. Araç, parametre değerlerini yapılandırılmış veri olarak alıyor. Qwen aynı bilgileri metin halinde görüyor ve satır numarasını üretmek zorunda. Sonuçlar bu dar görevde, kaynak kodun yapısını doğrudan kullanmanın faydasını gösteriyor. Genel kod anlama, doğal dilde istenen işlevi bulma veya modelin tek başına gelişmesi konusunda bir ölçüm yapmadık.

[Etkileşimli örnek ve sonuçlar](results.html) · [85 soru ve kaynak satırları](answers.csv) · [Karar izleri](traces.json) · [Özet](summary.json)

## Bir girdinin değiştirdiği üç sonuç

pandas’ın [DataFrame._get_agg_axis işlevi](https://github.com/pandas-dev/pandas/blob/9c8bc3e55188c8aff37207a74f1dd144980b8874/pandas/core/frame.py#L11940-L11948) eksen numarasını sırayla 0 ve 1 ile karşılaştırıyor.

| Verilen değer | İlk kontrol | İkinci kontrol | Ulaşılan satır |
|---|---|---|---|
| `0` | Sağlanır | Atlanır | 11944 · `return self.columns` |
| `1` | Sağlanmaz | Sağlanır | 11946 · `return self.index` |
| `-1` | Sağlanmaz | Sağlanmaz | 11948 · `raise ValueError(…)` |

İki Qwen koşulu da ilk iki örneği doğru çözdü ve son örneğe `UNKNOWN` yanıtını verdi. Akış aracı iki koşulu da eleyip son dala ulaştı.

## Araç nasıl çalışıyor?

[FlowIndex](../src/mnemore/flow.py) dosyayı Python’un `ast` modülüyle ayrıştırıyor ve verilen işlevi ya da sınıf metodunu buluyor. Sonra tanıdığı ifadeleri, yalnızca verilen sade değerlerle hesaplıyor. Erken dönüşte duruyor. Koşul çözülemiyorsa her iki dalı inceliyor. Her yol aynı çıkışta birleşiyorsa yine yanıt verebiliyor. Birden çok olası çıkış varsa bunları ayrı ayrı kaydediyor. Her karar için satır, koşul, seçilen yön ve seçimin varsayıma dayanıp dayanmadığı görülebilir.

İşlevin bulunamadığı, birden çok tanım olduğu veya desteklenmeyen bir ifadeye ulaşıldığı durumlarda araç duruyor. Döngü, istisna yakalama, dinamik özellik okuma ve durum değiştiren çağrıların tamamını modellemiyor. Tanınmayan ifadeleri bilinmeyen değer olarak ele alabiliyor. Birbiriyle bağlantılı bilinmeyen koşullar için tüm kısıtları birlikte çözmediğinden gerçekte ulaşılamayan yolları da mümkün sayabilir. Varsayılan sınır 256 deyim. Araç incelenen Python modülünü içe aktarmıyor veya çalıştırmıyor.

## Deney düzeni

- Her biri 1.048.576 token olan beş kesit önceki [sabit proje sürümlerinden](../scale/projects.lock) geliyor. Her kesitin metin özeti yeniden doğrulandı. PyTorch, Transformers, pandas, Ray ve TensorFlow’dan beşer işlev seçtik.
- İşlevleri koşullu çıkışlar içeren kısa örnekler arasından elle seçtik. Önceki 300 soruyla proje, dosya ve tanım üçlüsü örtüşmüyor. Araç bu görev ailesi bilinerek geliştirildi. Örnekler bağımsız bir ekipten gelmedi. Her işlev için üç farklı girdi en az iki farklı doğru sonuca götürüyor.
- [Soru dosyasındaki](cases.json) değerler giriş anında bilinen olgular. Verilmeyen parametreler, imzada varsayılan değer bulunsa bile bilinmiyor. İfadelerin ve dış çağrıların başarıyla tamamlandığını, ilerideki kararlara gizli yan etkileri olmadığını varsaydık. Bazı girdiler yalnızca koşulu sınayan örnek değerler. Gerçek kütüphane nesnelerini oluşturmadık.
- Hedef, ulaşılan ilk açık `return` veya `raise` deyiminin başlangıç satırı. Açık çıkışsız tamamlanma için `END`, eksik bilgiler nedeniyle farklı çıkışların mümkün olduğu sorularda `UNKNOWN` bekleniyor. Aracın desteklemediği işlemlerdeki `ABSTAIN` her zaman başarısız sayılıyor. Yanıtlarda yalnızca baş ve son boşlukları kaldırdık. Puan, ulaşılan sonuca göre veriliyor. Aradaki her adım ayrıca puanlanmıyor.
- [Kaynak ve soru özetleri](protocol.sha256), 165 yerel iz ve 170 model girdisinin özetleri GPU çalışmasından önce sabitlendi. Girdilerde referans etiketleri ve aracın karar izleri bulunmuyor. Soru ve cevap anahtarı kod okunarak hazırlandı. Sonuçlar kodu gerçekten çalıştırarak doğrulanmadı.
- Qwen3-4B-Instruct-2507 her defasında aynı soruyu gördü. Bir koşulda Mnemore’un 1M kesitte bulduğu numaralı parçaları, diğerinde doğru işlevin numaralı tam metnini aldı. İşlevin tamamı arama hatasını ortadan kaldıran bir kontrol. Ortalama kaynak uzunlukları sırasıyla 1.491 ve 231 token. Üst sınır 1.533 kaynak token’ı, üretim sınırı 24 token. En yüksek olasılıklı token seçildi. [170 ham yanıt](predictions.json) ve [arama aralıkları](evidence.json) saklandı.
- Colab MCP üzerinden tek NVIDIA L4 kullanıldı. [Çalıştırma kaydında](run.log) başlatmadan çalışma ortamının silinmesine kadar 238 saniye geçti. Ayrı bir sorgu da etkin çalışma ortamı kalmadığını doğruladı.

## Hangi durumlarda işe yaradı?

| Ölçüm | Mnemore akış analizi | Qwen ve arama | Qwen ve tam işlev |
|---|---:|---:|---:|
| PyTorch | 15/15 | 7/15 | 5/15 |
| Transformers | 15/15 | 7/15 | 1/15 |
| pandas | 14/15 | 3/15 | 6/15 |
| Ray | 14/15 | 4/15 | 3/15 |
| TensorFlow | 15/15 | 4/15 | 8/15 |
| **Çıkışı belirli sorular** | **73/75** | **25/75** | **23/75** |
| Üç girdinin üçü de doğru olan işlevler | 23/25 | 2/25 | 0/25 |
| Ayrı 10 eksik bilgi sorusunda belirsizliği tanıma | 9/10 | 1/10 | 0/10 |

**İki başarısızlık.** pandas `PeriodArray.__array__` içinde `dtype == bool` karşılaştırmasında araç `bool` adını çözemedi. Gereksiz iki olasılık üretti. Ray `ExperimentAnalysis.dataframe` içinde bir `for` döngüsünde durdu. Aynı döngü eksik bilgili bir örnekte de kararı engelledi. Bu soruları sonuçlardan çıkarmadık.

**Satır numarası etkisi.** Tam işlevi gören Qwen 52 hata yaptı. Bunların 19’unda verdiği numara doğru satırdan bir eksik veya fazlaydı. 13 yanıt, aracın incelediği koşul satırlarından biriydi. Bu gruplar örtüşebilir. Bu ek incelemeyi yanıtları gördükten sonra yaptık. Tam eşleşme puanını değiştirmedik. Sayı üretmek ile dalı doğru seçmek bu ölçümde birbirinden ayrılamıyor.

**Önceki 80 koşul sorusu.** Başka bir işlem olan `branch_call`, sorunun doğru kabul ettiği koşulu dosyadaki eşsiz `if` ile eşleştirir. Dalın ilk deyimi doğrudan bir çağrıyı döndürüyorsa dıştaki çağrının adını okur. Önceki 80 soruda bu yöntem 80, önceki Qwen koşulu 28 doğru yanıt verdi. Bu soruları üreten şablon zaten bu yapıyı garanti ediyordu. Sonucu yeni test grubuna katmadık. Önceki kayıtlar değişmedi.

## Yerelde deneme

Komutları proje kökünde Python 3.11 ile çalıştırın. Kendi dosyanız için ilk komuttaki dosya, metot ve parametreleri değiştirin.

```sh
python3 flow/explain.py scale/repos/pandas/pandas/core/frame.py DataFrame._get_agg_axis --values '{"axis_num":1}'
python3 flow/explain.py scale/repos/pytorch/torch/onnx/_internal/fx/type_utils.py from_python_type_to_onnx_attribute_type --branch is_sequence
```

İki örnekteki kaynak dosyaları için `python3 scale/fetch.py` komutu gerekir. Sadece kaydedilmiş sonuçları doğrulamak için indirme, model veya GPU gerekmez.

```sh
python3 -B flow/score.py
python3 -B flow/chart.py
PYTHONPATH=src python3 -B -m unittest tests.test_flow
```

Her örneği sıfırdan hazırlamak için [önceki deneyin bağımlılıklarını](../scale/requirements.txt) kurduktan sonra aşağıdaki komutları kullanın. İlk adım tüm kaynakları indirir ve ayrı bir dizinde yeniden oluşturur. İlgili kesitler `scale/work` altında zaten varsa ilk adımı atlayıp son iki komutu `--source` vermeden çalıştırabilirsiniz.

```sh
python3 -B scale/replay.py --keep flow/work/rebuilt
python3 -B flow/prepare.py --source flow/work/rebuilt/work
python3 -B flow/trace_cases.py --source flow/work/rebuilt/work
```

Ek ücretli GPU denemesi için [çalıştırıcı](run.py), [önceki MCP köprüsünün](../scale/YONTEM.md) yapılandırmasını kullanır. Yeni koşuları ayrı bir kopyada tutun. Hazırlıktan sonra bu kopyadaki eski `flow/predictions.json` ve özetini başka bir dizine taşıyın. `python3 flow/run.py` yerel kontrolleri yapar. Yalnızca `python3 flow/run.py run` yeni bir ücretli L4 oturumu ister. Hesaplamaya 12 dakika, otomatik kapanışa ek süre ayrılmıştır.
