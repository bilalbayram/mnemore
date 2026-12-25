import nbformat as nb
from corpus import BASE
doc=nb.read(BASE/'Deney-128K.ipynb',as_version=4)
doc.metadata.colab.update({'gpuType':'L4','name':'128K-Tam-Baglam.ipynb'})
doc.cells[0].source="""# 128K · Tam bağlam ve eşit bütçeli satır araması
İlk çalışmanın ek kontrolü. Her projede aynı 131.072 kaynak token'ı ve 12 soru, aynı Qwen3-4B-Instruct-2507 modeli ve 24 çıktı token'ı sınırı kullanılır. Her soruda tek tek satırların toplam token sayısı yeni yöntemin gerçek metin uzunluğuyla sınırlandırılır. Sıralama eski BM25 yöntemindeki gibidir. Bu kontrol ilk altı satır sınırını kaldırır. Puanlar büyük/küçük harfe duyarlı tam eşleşmedir.

**Bellek** · Tam girdi tek parçada modele verilir. Kayıpsız bf16 önbelleğin sığmayan katmanları sistem belleğinde tutulur ve sorgu sırasında GPU'ya taşınır. Her sorudan sonra yalnız o soruya ait ekler silinir. Başlangıçta iki kısa örnekle doğrulama yapılır. Bir L4 ve yeterli sistem belleği gerekir.

**Çalıştırma** · Bu deneye ayrılmış yeni bir GPU oturumunda tüm hücreleri çalıştırın. Betik herkese açık sabitlenmiş sürümleri ve modeli indirir. Süre sınırı kurulum dahil 25 dakikadır. Hücre bittiğinde oturum kapatma isteği gönderilir. Bağımsız yedek kapatıcı 27. dakikada devreye girer. Oturum tahsisi ve platform gecikmeleri bu sürenin dışındadır. Çalışma sonunda oturum listesini kontrol edin."""
doc.cells[1].source+='\n'+'\n'.join(f"(bench/{name!r}).write_text(r'''{(BASE/name).read_text()}''',encoding='utf-8')" for name in ['supplement.py','prefix.py','matched.json'])
doc.cells[2].source=doc.cells[2].source.replace("'experiment.py'","'supplement.py'").replace('2100','1500').replace('2280','1620')
nb.validate(doc)
for c in doc.cells:
    if c.cell_type=='code':
        compile(c.source,'<supplement>','exec')
nb.write(doc,BASE/doc.metadata.colab.name)
