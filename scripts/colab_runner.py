"""GPU runner embedded in both self-contained notebooks."""


def run_colab(bench, projects, upstream_sha, module, output, minutes, failsafe):
    import base64
    import gzip
    import hashlib
    import os
    import subprocess
    import sys
    import threading
    import time

    from google.colab import runtime

    start = time.monotonic()
    limit = start + minutes * 60
    stopper = threading.Timer(failsafe * 60, runtime.unassign)
    stopper.daemon = True
    stopper.start()
    result = bench / "runs" / output
    env = dict(
        os.environ,
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DOWNLOAD_TIMEOUT="100",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        USE_TF="0",
        USE_FLAX="0",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    def run(args, directory=bench):
        seconds = int(limit - time.monotonic())
        if seconds < 1:
            raise TimeoutError("Deney süresi doldu.")
        proc = subprocess.Popen(
            ["timeout", "-k", "6s", str(seconds) + "s", *args],
            cwd=directory,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        tail = []
        for line in proc.stdout:
            line = line.strip()
            tail = (tail + [line])[-12:]
            if line.startswith(("RUN ", "NVIDIA", "Tesla", "name,")):
                print(round(time.monotonic() - start), "s", line[:480], flush=True)
        if proc.wait():
            print("\n".join(s[:300] for s in tail), flush=True)
            raise RuntimeError(f"{args[0]} exited {proc.returncode}")

    def checkout(folder, owner, revision):
        folder.mkdir(exist_ok=True, parents=True)
        run(["git", "init", "-q"], folder)
        run(
            ["git", "fetch", "-q", "--depth=1", "https://github.com/" + owner + ".git", revision],
            folder,
        )
        run(["git", "checkout", "-q", "--detach", revision], folder)
        print("OK", owner, revision[:9], flush=True)

    try:
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
        checkout(bench / ".cache" / "upstream", "Symbolia-Assurance/hybrid-cls-v2", upstream_sha)
        for name, (owner, revision, _) in projects.items():
            checkout(bench / ".cache" / "repos" / name, owner, revision)
        deps = bench / ".cache" / "deps"
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--quiet",
                "--target",
                str(deps),
                "--no-deps",
                "transformers==4.57.3",
                "huggingface-hub==0.36.2",
                "tokenizers==0.22.2",
                "safetensors>=0.4.5",
            ]
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [str(deps), str(bench / "src"), env.get("PYTHONPATH", "")]
        )
        run([sys.executable, "-u", "-m", module], bench)
    finally:
        try:
            if result.exists():
                raw = result.read_bytes()
                b64 = base64.b64encode(gzip.compress(raw)).decode()
                print("SHA256", hashlib.sha256(raw).hexdigest(), flush=True)
                for offset in range(0, len(b64), 2500):
                    print("DATA128", offset, b64[offset : offset + 2500], flush=True)
                print("END128", len(b64), flush=True)
        finally:
            print("Geçen saniye", round(time.monotonic() - start), flush=True)
            time.sleep(5)
            print("Oturum kapatılıyor.", flush=True)
            runtime.unassign()
            stopper.cancel()
