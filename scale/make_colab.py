"""Build an optional Colab notebook for the exact frozen, unlabeled GPU workload."""

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent


def build():
    manifest = {
        name: digest
        for digest, name in (
            line.split() for line in (ROOT / "protocol.sha256").read_text().splitlines()
        )
    }
    for name, expected in manifest.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected

    digest = json.loads((ROOT / "evidence.json").read_bytes())["payload_hash"]
    cells = []

    def add(kind, label, source):
        cell = {
            "cell_type": kind,
            "id": label,
            "metadata": {},
            "source": dedent(source).strip().splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            compile("".join(cell["source"]), label, "exec")
        cells.append(cell)

    add(
        "markdown",
        "intro",
        """
    # Mnemore · 1M arama ve 128K tam metin deneyi

    Bu isteğe bağlı defter, kaydedilen deneyin GPU bölümünü baştan çalıştırır.
    Mevcut puanları incelemek için GPU gerekmez. Bunun için yerel paketteki `report.py` yeterlidir.

    1. Yerelde `python replay.py --keep yeni-dizin` çalıştırın. Girdi dosyası `yeni-dizin/work/inputs.json.gz` konumundadır.
    2. Colab’da yalnızca bu deney için ayrılmış, en az L4 düzeyinde bir GPU kullanın. Çalışma zamanı bağlı kaldığı sürece kredi harcanabilir.
    3. Aşağıdaki ilk hücrede üretilen tek girdi dosyasını seçin. Sorular ve kaynak metinleri bu dosyadadır. Referans yanıtları yüklemeyin.
    4. Yeni bir ücretli deneme istiyorsanız son kod hücresinde `RUN_GPU = True` seçin. GPU hesaplamasının 45 dakika sınırı vardır. Bu sınır dosya yükleme süresini ve bağlı oturumun toplam ücretini kapsamaz.
    5. Sonuç arşivi indikten sonra Colab çalışma zamanını hemen kapatın. İki dosyayı yerel `yeni-dizin` içine çıkarıp `python report.py` çalıştırın.

    Bu defter orijinal oturumdaki aynı Python dosyalarını kullanır. Mnemore lisansı MIT + NO CLAUDE (MITNC-1.0). Paketteki LICENSE ve HYBRID-CLS-LICENSE.txt bildirimleri geçerlidir.
    """,
    )
    add(
        "code",
        "check-input",
        f"""
    from pathlib import Path
    from google.colab import files
    import gzip, json, hashlib, tempfile

    expected = "{digest}"
    folder = Path(tempfile.mkdtemp(prefix="mnemore-"))
    incoming = files.upload()
    if len(incoming) != 1:
        raise ValueError("Yalnızca inputs.json.gz yükleyin.")
    data = next(iter(incoming.values()))
    raw = gzip.decompress(data)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Girdi özeti özgün deneyle eşleşmiyor.")
    (folder / "inputs.json.gz").write_bytes(data)
    print(len(json.loads(raw)["prompts"]), "soru doğrulandı.")
    """,
    )
    add(
        "markdown",
        "code-note",
        """
    ## Sabitlenmiş deney kodu

    Bu hücreler yalnızca özgün Python dosyalarını geçici dizine yazar. Gizli anahtar veya hesap bilgisi gerekmez.
    """,
    )
    for filename in ("prefix.py", "inference.py"):
        source = (ROOT / filename).read_text(encoding="utf-8")
        add(
            "code",
            filename.split(".")[0],
            f"""script = folder / "{filename}"\nscript.write_text(r'''{source}''', encoding="utf-8")\nassert hashlib.sha256(script.read_bytes()).hexdigest() == "{manifest[filename]}"\nprint(script.name, "doğrulandı.")""",
        )
    add(
        "markdown",
        "run-note",
        """
    ## İsteğe bağlı ücretli çalıştırma

    Aşağıdaki hücre varsayılan ayarda model indirmez ve çıkarım yapmaz. Çalışma zamanını bu defter otomatik olarak silmez.
    """,
    )
    add(
        "code",
        "run",
        """
    RUN_GPU = False

    if RUN_GPU:
        import os, subprocess, sys, time, torch, zipfile

        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 21 * 2**30:
            raise RuntimeError("En az 21 GiB kullanılabilir cihaz kapasitesine sahip bir CUDA GPU gerekiyor.")
        if (folder / "predictions.json").exists():
            raise FileExistsError("Aynı klasörde ikinci kez çalıştırma durduruldu.")
        deadline = time.monotonic() + 2700
        deps = folder / "deps"
        env = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DOWNLOAD_TIMEOUT="100", TOKENIZERS_PARALLELISM="false",
                   USE_TF="0", USE_FLAX="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps),
                        "--no-deps", "transformers==4.57.3", "huggingface-hub==0.36.2",
                        "tokenizers==0.22.2", "safetensors>=0.4.5"], check=True, timeout=120)
        env["PYTHONPATH"] = str(deps) + os.pathsep + env.get("PYTHONPATH", "")
        remaining = int(deadline - time.monotonic())
        assert remaining > 0
        subprocess.run(["timeout", "-k", "4s", f"{remaining}s", sys.executable, "-u",
                        "inference.py", expected], cwd=folder, env=env, check=True)
        result = (folder / "predictions.json").read_bytes()
        record = json.loads(result)
        assert record["input_sha256"] == expected and record["cache_check"]
        assert {m: len(g["rows"]) for m, g in record["runs"].items()} == {
            "windows": 300, "matched": 300, "closed": 300, "small": 60, "full128": 60}
        output = folder / "mnemore-predictions.zip"
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("predictions.json", result)
            archive.writestr("predictions.sha256", hashlib.sha256(result).hexdigest() + "\\n")
        files.download(str(output))
        print("İndirme tamamlandığında çalışma zamanını kapatın.")
    else:
        print("GPU çalıştırması kapalı. Bağlı kalmış bir oturum varsa kapatın.")
    """,
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    (ROOT / "repeat_gpu.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
