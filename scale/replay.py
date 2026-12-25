"""Rebuild all five datasets and 660 retrievals without touching the recorded run."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
STEPS = [
    "fetch",
    "corpus_large",
    "candidates",
    "select_questions",
    "prepare_inputs",
    "check_inputs",
    "audit_questions",
]


def stable_evidence(path):
    report = json.loads(path.read_bytes())
    for methods in report["index"].values():
        for entry in methods.values():
            entry.pop("build_s")
    for methods in report["inputs"].values():
        for entry in methods.values():
            entry.pop("ms")
    return report


def run(dest, args):
    env = dict(os.environ)
    # Materialize only scripts and the project lock, without any recorded labels or predictions.
    scripts = STEPS + ["memory", "retrieval", "prefix", "inference", "run_colab"]
    for filename in ["projects.lock"] + [name + ".py" for name in scripts]:
        shutil.copyfile(BASE / filename, dest / filename)
    if args.package_source:
        path = args.package_source.resolve(strict=True)
        assert (path / "mnemore" / "__init__.py").is_file()
        env["PYTHONPATH"] = str(path)
        for name in ("retrieval", "memory", "prefix"):
            (dest / f"{name}.py").write_text(f"from mnemore.{name} import *\n")
    if args.cached:
        for name in (BASE / "repos").iterdir():
            if name.is_dir() and (name / ".revision").is_file():
                (dest / "repos").mkdir(exist_ok=True)
                (dest / "repos" / name.name).symlink_to(name.resolve(), target_is_directory=True)
    local = BASE.parent.parent / "real128" / "Qwen3-4B-Instruct-2507"
    if local.is_dir():
        env.setdefault("QWEN_TOKENIZER", str(local))
    for step in STEPS:
        subprocess.run([sys.executable, "-B", step + ".py"], cwd=dest, env=env, check=True)
    for name in ["sources.json", "questions.json"]:
        assert (BASE / name).read_bytes() == (dest / name).read_bytes(), name
    assert stable_evidence(BASE / "evidence.json") == stable_evidence(dest / "evidence.json")
    # A kept directory can be used for a new experiment with the original, standalone runner.
    for name in ("retrieval", "memory", "prefix"):
        shutil.copyfile(BASE / f"{name}.py", dest / f"{name}.py")
    if args.keep:
        for name in (
            "report.py",
            "chart.py",
            "profile_store.py",
            "LICENSE",
            "HYBRID-CLS-LICENSE.txt",
            "requirements.txt",
        ):
            shutil.copyfile(BASE / name, dest / name)
        manifest = []
        for line in (BASE / "protocol.sha256").read_text().splitlines():
            _, name = line.split()
            digest = hashlib.sha256((dest / name).read_bytes()).hexdigest()
            manifest.append(f"{digest}  {name}\n")
        (dest / "protocol.sha256").write_text("".join(manifest))
    print("Verified source snapshots, all 300 labels, 660 retrievals and unlabeled payload.")


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cached", action="store_true", help="Use local repos/ if available")
    ap.add_argument(
        "--package-source", type=Path, help="Test the v1.1.0 package from its src/ tree"
    )
    ap.add_argument("--keep", type=Path, help="Preserve reconstructed files in a new directory")
    args = ap.parse_args()
    for line in (BASE / "protocol.sha256").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == digest, name
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        run(args.keep.resolve(), args)
    else:
        with tempfile.TemporaryDirectory(prefix="mnemore-") as tmp:
            run(Path(tmp), args)


if __name__ == "__main__":
    main()
