"""Verify the published records and recompute the report with the standard library."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from experiments.corpus import PROJECTS
from experiments.paths import CHARTS, NOTEBOOKS, PROCESSED
from scripts import build_notebooks, chart, results
from scripts.figure import figures
from scripts.results import LABELS, checked

OUTPUTS = (PROCESSED / "results.json", PROCESSED / "answers.csv", CHARTS / "comparison.html")


def unwrap(text: str) -> str:
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in ("'", '"', chr(96)):
        return text[1:-1]
    return text


def check_notebooks():
    for name in build_notebooks.FILES:
        path = NOTEBOOKS / name
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved == build_notebooks.build(name), f"Stale notebook {name}. Run make notebooks."
        for cell in saved["cells"]:
            if cell["cell_type"] == "code":
                assert not cell["outputs"], f"Unexpected stored output in {name}"
                compile("".join(cell["source"]), name, "exec")


def main() -> None:
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    items, _ = checked()
    table = json.loads((PROCESSED / "results.json").read_text(encoding="utf-8"))
    with (PROCESSED / "answers.csv").open(encoding="utf-8-sig", newline="") as file:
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
    for filename, svg in figures(table).items():
        root = ElementTree.fromstring(svg)
        assert root.findtext("{*}title") and root.findtext("{*}desc"), filename
        assert (CHARTS / filename).read_text(encoding="utf-8") == svg, (
            f"Stale figure {filename}. Run make figures."
        )
    check_notebooks()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        results.rebuild(work)
        chart.render(work)
        for path in OUTPUTS:
            expected = path.read_bytes()
            actual = (work / path.name).read_bytes()
            if path.suffix != ".csv":
                actual = actual.replace(b"\r\n", b"\n")
            assert actual == expected, f"Rebuilt {path.name} differs from the published artifact"
    print(
        f"Verified {len(items) * len(LABELS)} answers, both notebooks, the README figures and all three original outputs."
    )


if __name__ == "__main__":
    main()
