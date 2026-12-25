"""Measure peak RSS for indexing in a fresh CPython process for each source size.

No model, tokenizer or GPU is loaded. The process includes the interpreter,
input JSON decoding, snapshot creation, source text and the search index.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def measure(project, size):
    import resource

    from memory import Memory
    from retrieval import Neighborhoods

    def peak():
        units = 1 if sys.platform == "darwin" else 1024
        return units * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    baseline = peak()
    store = Memory(max_bytes=8 * 2**20)
    path = BASE / "work" / f"{project}-{size}.json"
    store.commit(0, json.loads(path.read_text(encoding="utf-8")))
    docs = store.snapshot()[1]
    index = Neighborhoods(docs)
    print(
        json.dumps(
            {
                "baseline_rss": baseline,
                "peak_rss": peak(),
                "stored_bytes": store.stored_bytes,
                "lines": len(index.seeds),
            }
        )
    )


def main():
    if sys.platform not in ("linux", "darwin"):
        raise SystemExit("Peak RSS units supported on Linux and macOS")
    reference = json.loads((BASE / "evidence.json").read_text())["index"]
    result = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "unit": "bytes",
        "by_project": {},
    }
    for project, methods in reference.items():
        rows = result["by_project"][project] = {}
        for size, method in [("131072", "small"), ("1048576", "windows")]:
            output = subprocess.check_output(
                [sys.executable, "-B", __file__, project, size],
                env=dict(os.environ, PYTHONHASHSEED="0"),
            )
            row = rows[size] = json.loads(output)
            assert row["stored_bytes"] == methods[method]["stored_bytes"]
            print(project, size, round(row["peak_rss"] / 2**20, 1), "MiB", flush=True)
    (BASE / "rss.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        main()
