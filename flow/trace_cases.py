"""Reproduce decisions solely from the source code, locations and question inputs."""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

from prepare import HERE, ROOT, source_docs

from mnemore.flow import FlowIndex

# Only this adapter is specific to the wording of the earlier generated questions.
BRANCH = re.compile(
    r"In ([^,]+), ([\w.]+) tests `(.+)`\. When that branch is taken, which outermost function or method does its first return expression call\? Give the bare name\."
)


def build(where):
    prior = json.loads((ROOT / "scale/questions.json").read_bytes())
    cases = json.loads((HERE / "cases.json").read_bytes())
    output = {"prior": {}, "new": {}}
    for project in sorted({r["project"] for r in cases}):
        index = FlowIndex(source_docs(where, project))
        for r in prior:
            if r["project"] != project:
                continue
            match = BRANCH.fullmatch(r["question"])
            if match:
                output["prior"][r["id"]] = asdict(index.branch_call(*match.groups()))
        for r in cases:
            if r["project"] == project:
                output["new"][r["id"]] = asdict(index.trace(r["path"], r["scope"], r["values"]))
        print(project, "traced", flush=True)
    raw = json.dumps(output, indent=2) + "\n"
    target = HERE / "traces.json"
    if target.exists():
        assert target.read_text() == raw
    else:
        target.write_text(raw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "scale/work")
    build(ap.parse_args().source)
