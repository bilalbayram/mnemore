"""Build deterministic, self-contained Colab notebooks using only the standard library."""

import json
from pathlib import Path

from experiments.corpus import PROJECTS, UPSTREAM
from experiments.paths import NOTEBOOKS, RAW, ROOT

COMMON = (
    "LICENSE",
    "HYBRID-CLS-LICENSE.txt",
    "src/mnemore/__init__.py",
    "src/mnemore/memory.py",
    "src/mnemore/retrieval.py",
    "experiments/__init__.py",
    "experiments/paths.py",
    "experiments/corpus.py",
    "experiments/audit.py",
    "experiments/benchmark.py",
    "datasets/manifest.json",
    "datasets/questions.tsv",
)
EXTRA = (
    "src/mnemore/prefix.py",
    "experiments/full_context.py",
    (RAW / "matched.json").relative_to(ROOT).as_posix(),
)
BASELINE = "01-benchmark.ipynb"
SUPPLEMENT = "02-full-context.ipynb"
FILES = {BASELINE: COMMON, SUPPLEMENT: COMMON + EXTRA}

INFO = {
    BASELINE: (
        "128K kaynakta altı yöntem",
        "Kaynak yok, son bölüm, en fazla altı satır, kod çevresi ve tanımlar, tam bağlam ve Hybrid CLS-v2 karşılaştırılır. "
        "Tam önbellek yaklaşık 18 GiB tutar. Doğrudan tam bağlam denemesi için 40 GB sınıfı bir A100 ya da H100 kullanın. "
        "L4 üzerinde beklenen bellek hatasını kayıt altında tutuyoruz. İkinci defter L4 üzerinde tam bağlamı çalıştırır.",
        "A100",
        "experiments.benchmark",
        "gpu.json",
        35,
        38,
    ),
    SUPPLEMENT: (
        "Tam bağlam ve eşit bütçeli BM25",
        "Tam bağlam çalışması, 36 katmanın anahtarlarını ve değerlerini kayıpsız olarak GPU ve sistem belleği arasında paylaştırır. "
        "Eşit bütçeli satır araması her soru için ilk deneyde seçilen kaynak uzunluğunu üst sınır olarak alır. "
        "L4 ve yeterli sistem belleği kullanın. İlk defteri çalıştırmanız gerekmez.",
        "L4",
        "experiments.full_context",
        "extra.json",
        25,
        27,
    ),
}


def cell(kind, name, source):
    data = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        compile(source, name, "exec")
        data.update(outputs=[], execution_count=None)
    return data


def setup_code(files):
    lines = [
        "import tempfile",
        "from pathlib import Path",
        "bench = Path(tempfile.mkdtemp(prefix='mnemore-'))",
        "def stage(name, body):",
        "    path = bench / name",
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    path.write_text(body, encoding='utf-8')",
    ]
    for name in files:
        body = (ROOT / name).read_text(encoding="utf-8")
        quotes = "'" * 3
        if quotes in body:
            raise ValueError(f"Cannot embed raw literal from {name}")
        lines.append(f"stage({name!r}, r{quotes}{body}{quotes})")
    lines.append("print('Mnemore ve 36 soru hazır.')")
    return "\n".join(lines)


def build(name):
    title, description, gpu, module, output, minutes, failsafe = INFO[name]
    intro = f"""# Mnemore · {title}

{description}

Her proje için 131.072 kaynak token’ı ve 12 kısa yanıtlı soru kullanılır. Qwen3-4B-Instruct-2507 en fazla 24 token üretir. Betikler dosya ve soru özetlerini denetler.

Mnemore [MIT + No Claude (MITNC-1.0)](https://github.com/bilalbayram/mnemore/blob/v1.1.0/LICENSE) lisansını kullanır. Mnemore ve Symbolia telif bildirimleri ilk kod hücresine dahildir.

**GPU kredisi kullanır.** Bu işe ayrılmış yeni bir çalışma zamanında iki hücreyi sırayla çalıştırın. İlk hücre kaynak dosyalarını geçici klasöre yazar. İkinci hücre herkese açık kaynakları, modeli ve bağımlılıkları indirir. Hybrid CLS-v2 yardımcılarını çalıştırır. Üç örnek projenin kaynakları yalnızca metin olarak okunur.

Kurulum dahil alt süreçlerin süre sınırı {minutes} dakikadır. Hücre bitince Colab’a oturumu kapatma isteği gönderilir. Yedek kapatıcı {failsafe}. dakikada devreye girer. Tahsis ve platform gecikmeleri bu sürenin dışındadır. İşlem sonunda açık oturumları kontrol edin."""
    runner = (ROOT / "scripts/colab_runner.py").read_text(encoding="utf-8")
    runner += f"\nrun_colab(bench, {PROJECTS!r}, {UPSTREAM!r}, {module!r}, {output!r}, {minutes}, {failsafe})"
    export = f"""### Ham kayıtlar

Son hücrenin düz metin çıktısını tüm DATA128 satırlarıyla birlikte kaydedin. Mnemore kök dizininden `python3 -m scripts.unpack hucre.txt {Path(output).stem}` komutu sıkıştırılmış çıktıyı doğrular ve `runs/{output}` dosyasını oluşturur."""
    cells = [
        cell("markdown", "overview", intro),
        cell("code", "stage-files", setup_code(FILES[name])),
        cell("code", "run-experiment", runner),
        cell("markdown", "export", export),
    ]
    metadata = dict(
        kernelspec={"name": "python3", "display_name": "Python 3"},
        accelerator="GPU",
        colab={"gpuType": gpu, "name": name},
    )
    return dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)


if __name__ == "__main__":
    NOTEBOOKS.mkdir(exist_ok=True)
    for name in FILES:
        path = NOTEBOOKS / name
        path.write_text(
            json.dumps(build(name), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(path.relative_to(ROOT))
