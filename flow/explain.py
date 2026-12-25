"""Print source-backed branch decisions for a Python file without loading the module."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mnemore.flow import FlowIndex


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("scope", help="function or Class.method")
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--values", type=json.loads, help="Known input values as a JSON object")
    choice.add_argument("--branch", help="Assume this exact condition was reached and true")
    args = ap.parse_args()
    doc = args.file.read_text(encoding="utf-8")
    lines = doc.splitlines()
    idx = FlowIndex({args.file.name: doc})
    if args.branch is not None:
        result = idx.branch_call(args.file.name, args.scope, args.branch)
    else:
        result = idx.trace(args.file.name, args.scope, args.values)
    print(args.file.name, args.scope, result.status, result.reason)
    for n, exit_ in enumerate(result.exits, 1):
        if len(result.exits) > 1:
            print(f"Path {n}")
        for step in exit_.steps:
            note = " (assumed)" if step.assumed else ""
            print(f"  L{step.line}  {step.test} → {step.taken}{note}")
        if exit_.line is None:
            print("  → END")
        else:
            print(f"  → L{exit_.line}  {lines[exit_.line - 1].strip()}")
        if exit_.call:
            print(f"  → {exit_.call}")


if __name__ == "__main__":
    main()
