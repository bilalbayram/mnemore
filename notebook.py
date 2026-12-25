"""Make the replay notebook. Embed our own scripts only."""
import nbformat as nb
from corpus import BASE, PROJECTS, UPSTREAM
n=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3'},'accelerator':'GPU','colab':{'gpuType':'A100','name':'Deney-128K.ipynb'}})
def md(s): n.cells.append(nb.v4.new_markdown_cell(s))
def code(s): n.cells.append(nb.v4.new_code_cell(s))

md("""# 128K · GitHub projeleriyle kod belleği
Django, pytest ve Rich için ayrı ayrı 131.072 kaynak token'ı ve 12 kısa cevaplı soru kullanılır. Sabitlenen sürümlerin özetleri ve soru dosyasının SHA-256 değeri kontrol edilir. Değerlendirme üç projenin Python kaynaklarını yalnızca metin olarak okur. Model her yöntemde Qwen3-4B-Instruct-2507, bf16. Tam bağlamın KV önbelleği tek başına yaklaşık 18 GiB gerektirir. En az 40 GB sınıfı bir A100 ya da H100 seçin.

**Çalıştırma** · Yeni ve yalnızca deneye ayrılmış bir oturumda tüm hücreleri çalıştırın. Geçici alana bağımlılıklar, herkese açık model ve sabitlenmiş GitHub sürümleri indirilir. Hybrid CLS-v2 kodu karşılaştırma için yüklenip çalıştırılır. Kapalı kitap, son bölüm, tek satır araması, komşu satırlarla tanım araması, tam bağlam ve CLS aynı soruları alır. Model çıktılarına 24 token sınırı uygulanır. Her grupta ilk sayı tam eşleşme sayısıdır.

**Süre ve kayıt** · Kurulum dahil alt süreçler en çok 35 dakika çalışır. Hücre bitince Colab'dan oturumu serbest bırakması istenir. 38. dakikada bağımsız yedek kapatma isteği vardır. Oturum tahsisi, boşta geçen süre ve platform gecikmesi dışarıdan kontrol edilemez. Oturum listesini kontrol edin. Tamamlanan ölçümler en altta sıkıştırılmış JSON olarak yazılır. Bu çıktı oturum kapandığında da saklanabilir.""")
files=['memory.py','corpus.py','audit.py','retrieval.py','experiment.py','manifest.json','questions.tsv']
code("""import tempfile
from pathlib import Path
work=Path(tempfile.mkdtemp(prefix='deney-128k-'))
bench=work/'real128'
bench.mkdir()
"""+'\n'.join(f"(bench/{name!r}).write_text(r'''{(BASE/name).read_text()}''',encoding='utf-8')" for name in files)+f"\nprojects={PROJECTS!r}\nupstream_sha={UPSTREAM!r}\nprint('Betikler ve 36 soru hazır.')")
code('''from google.colab import runtime
import os, sys, subprocess, time, json, threading, base64, gzip, hashlib
start = time.monotonic()
limit = start + 2100
stopper = threading.Timer(2280, runtime.unassign)
stopper.daemon = True
stopper.start()
result = bench / 'gpu.json'
env = dict(os.environ, HF_HUB_DISABLE_XET='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
           HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DOWNLOAD_TIMEOUT='100',
           TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', USE_TF='0', USE_FLAX='0',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
def run(args, directory=work):
    seconds = int(limit-time.monotonic())
    if seconds<1:
        raise TimeoutError('Deney süresi doldu.')
    proc = subprocess.Popen(['timeout','-k','6s',str(seconds)+'s',*args],cwd=directory,env=env,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    tail=[]
    for line in proc.stdout:
        line=line.strip()
        tail=(tail+[line])[-12:]
        if line.startswith(('RUN ','NVIDIA','Tesla','name,')):
            print(round(time.monotonic()-start),'s',line[:480],flush=True)
    if proc.wait():
        print('\\n'.join(s[:300] for s in tail),flush=True)
        raise RuntimeError(f'{args[0]} exited {proc.returncode}')
def checkout(folder, owner, revision):
    folder.mkdir(exist_ok=True,parents=True)
    run(['git','init','-q'],folder)
    run(['git','fetch','-q','--depth=1','https://github.com/'+owner+'.git',revision],folder)
    run(['git','checkout','-q','--detach',revision],folder)
    print('OK',owner,revision[:9],flush=True)
try:
    run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'])
    checkout(work/'upstream','Symbolia-Assurance/hybrid-cls-v2',upstream_sha)
    for name,(owner,revision,_) in projects.items():
        checkout(bench/'repos'/name,owner,revision)
    deps=work/'deps'
    run([sys.executable,'-m','pip','install','--disable-pip-version-check','--quiet','--target',str(deps),'--no-deps',
         'transformers==4.57.3','huggingface-hub==0.36.2','tokenizers==0.22.2','safetensors>=0.4.5'])
    env['PYTHONPATH']=str(deps)+os.pathsep+env.get('PYTHONPATH','')
    run([sys.executable,'-u','experiment.py'],bench)
finally:
    try:
        if result.exists():
            raw=result.read_bytes()
            b64=base64.b64encode(gzip.compress(raw)).decode()
            print('SHA256',hashlib.sha256(raw).hexdigest(),flush=True)
            for offset in range(0,len(b64),2500):
                print('DATA128',offset,b64[offset:offset+2500],flush=True)
            print('END128',len(b64),flush=True)
    finally:
        print('Geçen saniye',round(time.monotonic()-start),flush=True)
        time.sleep(5)
        print('Oturum kapatılıyor.',flush=True)
        runtime.unassign()
        stopper.cancel()''')
md("""### Ham sonuçlar
DATA128 satırlarındaki son sütunu sıra numarasına göre birleştirip Base64 ve ardından gzip ile açın. Sıkıştırma öncesi SHA-256 ile karşılaştırın. Bir yöntem hata verirse JSON içindeki error alanında görünür. Başarısız gruplar doğru yanıt sayısına katılmaz. Sorular önceden seçilmiştir ve sonuçlar bu sürümlerdeki belirli kod bölümleriyle sınırlıdır.""")
nb.validate(n)
for c in n.cells:
    if c.cell_type=='code':
        compile(c.source,'<colab>','exec')
nb.write(n,BASE/'Deney-128K.ipynb')
