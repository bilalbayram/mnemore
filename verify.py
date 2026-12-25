"""Verify the published records and recompute the report with the standard library."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

from results import LABELS, PROJECTS, checked

ROOT = Path(__file__).resolve().parent
OUTPUTS = ("results.json", "answers.csv", "comparison.html")
INPUTS = (
    "results.py", "chart.py", "corpus.py", "questions.tsv", "manifest.json",
    "gpu.log", "gpu.json", "extra.log", "extra.json", "local.json", "matched.json",
)


def unwrap(text: str) -> str:
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in ("'", '"', chr(96)):
        return text[1:-1]
    return text


def check_notebooks() -> None:
    for path in sorted(ROOT.glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert not cell["outputs"], f"Unexpected stored output in {path.name}"
            compile("".join(cell["source"]), path.name, "exec")
        # The first code cell writes source files as raw string literals.
        import ast
        tree = ast.parse("".join(notebook["cells"][1]["source"]))
        embedded = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "write_text"):
                continue
            name = ast.literal_eval(node.func.value.right)
            assert Path(name).name == name
            body = ast.literal_eval(node.args[0])
            assert (ROOT / name).read_text(encoding="utf-8") == body, name
            embedded.add(name)
        required = {"audit.py", "corpus.py", "experiment.py", "questions.tsv", "manifest.json", "memory.py", "retrieval.py"}
        if path.name == "128K-Tam-Baglam.ipynb":
            required.update(("prefix.py", "supplement.py", "matched.json"))
        assert embedded == required, (path.name, embedded)


def main() -> None:
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    items, _ = checked()
    table = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    with (ROOT / "answers.csv").open(encoding="utf-8-sig", newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert len(csv_rows) == len(items) == 36
    for row, case in zip(csv_rows, items):
        assert row["id"] == case["id"] and row["question"] == case["question"]
        assert row["expected"] == case["answer"]
        repo, sha, _ = PROJECTS[case["project"]]
        for src in case["sources"]:
            assert src["url"].startswith(f"https://github.com/{repo}/blob/{sha}/")
        for method, output in case["outputs"].items():
            assert row[method] == output["answer"]
            assert output["strict"] == (output["answer"].strip() == row["expected"])
            assert output["normalized"] == (unwrap(output["answer"]) == row["expected"])
        assert case["outputs"]["cls"]["spill"] == "CAPACITY_EXCEEDED"
    for name in LABELS:
        total = sum(c["outputs"][name]["strict"] for c in items)
        assert total == table["groups"]["all"][name]["correct"]
        print(f"{name:10} {total:2d} / {len(items)}")
    assert len(list(ROOT.glob("*.ipynb"))) == 2
    check_notebooks()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for name in INPUTS:
            copyfile(ROOT / name, work / name)
        for script in ("results.py", "chart.py"):
            subprocess.run([sys.executable, "-B", "-X", "utf8", script], cwd=work,
                           check=True, stdout=subprocess.DEVNULL)
        for name in OUTPUTS:
            expected = (ROOT / name).read_bytes()
            actual = (work / name).read_bytes()
            if name != "answers.csv":
                actual = actual.replace(b"\r\n", b"\n")
            assert actual == expected, f"Rebuilt {name} differs from the published artifact"
    print(f"Verified {len(items)*len(LABELS)} answers, both notebooks and all three generated files.")


if __name__ == "__main__":
    main()
