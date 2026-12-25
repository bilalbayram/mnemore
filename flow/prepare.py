"""Freeze paired Qwen prompts. The decision traces and labels never enter a prompt."""

import argparse
import ast
import gzip
import hashlib
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scale")]
from corpus_large import tokenizer

from mnemore import Neighborhoods

WORK = HERE / "work"
LIMIT = 1533


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def numbered(text):
    lines = []
    for line in text.splitlines():
        if label := re.fullmatch(r"# File: (.+) \(line (\d+)\)", line):
            n = int(label[2])
            lines.append(line)
        elif lines:
            lines.append(f"{n} | {line}" if line else "")
            n += 1
    return "\n".join(lines) + "\n"


def question(r):
    return (
        f"In {r['path']}, trace {r['scope']} from entry with these known values: "
        f"{r['values']!r}. All other inputs are unknown, even if defaults exist. "
        "Assume calls and expressions succeed. Ignore returns in other functions. "
        "Give the original line number of the first explicit return or raise statement reached. "
        "Give END if control falls off the function, UNKNOWN if missing facts can change that answer. "
        "Answer with only the number, END or UNKNOWN."
    )


def selected(doc, scope):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        node = ast.parse(doc)
    for part in scope.split("."):
        (node,) = [
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.name == part
        ]
    return node


def source_docs(where, project):
    docs = json.loads((where / f"{project}-1048576.json").read_bytes())
    meta = json.loads((ROOT / "scale/sources.json").read_bytes())[project]["1048576"]
    assert list(docs) == meta["paths"]
    text = "".join(f"\n# File: {f}\n{code}" for f, code in docs.items())
    assert sha(text.encode()) == meta["sha256"] and meta["tokens"] == 1048576
    return docs


def build(where):
    tok = tokenizer()
    encode = lambda s: tok.encode(s, add_special_tokens=False, verbose=False)
    cases = json.loads((HERE / "cases.json").read_bytes())
    prior = {
        (r["project"], r["path"], r["scope"])
        for r in json.loads((ROOT / "scale/questions.json").read_bytes())
    }
    assert len(cases) == len({r["id"] for r in cases}) == 85
    assert len({question(r) for r in cases}) == 85
    keys = {(r["project"], r["path"], r["scope"]) for r in cases}
    assert not keys & prior and len(keys) == 25
    jobs = {}
    audit = {}
    for proj in sorted({r["project"] for r in cases}):
        docs = source_docs(where, proj)
        index = Neighborhoods(docs)
        rows = [r for r in cases if r["project"] == proj]
        assert len(rows) == 17
        assert set(
            Counter((r["path"], r["scope"]) for r in rows if r["expected"] != "UNKNOWN").values()
        ) == {3}
        for r in rows:
            q = question(r)
            key = r["id"]
            path = r["path"]
            doc = docs[path]
            node = selected(doc, r["scope"])
            lines = doc.splitlines()
            assert set(r["values"]) <= {
                a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            }
            if r["expected"].isdigit():
                assert int(r["expected"]) in [
                    n.lineno for n in ast.walk(node) if isinstance(n, (ast.Return, ast.Raise))
                ]
            function = (
                f"# File: {path} (line {node.lineno})\n"
                + "\n".join(lines[node.lineno - 1 : node.end_lineno])
                + "\n"
            )
            text, refs = index.search(q, lambda s: len(encode(numbered(s))), LIMIT)
            contexts = {"windows": numbered(text), "function": numbered(function)}
            jobs[key] = {"question": q, "contexts": contexts}
            a = audit[key] = {"scope_range": [node.lineno, node.end_lineno], "ranges": refs}
            for m, s in contexts.items():
                # Verify every numbered line against the frozen cut of the repository.
                for line in s.splitlines():
                    if line.startswith("# File: "):
                        file = line[8:].rsplit(" (line ", 1)[0]
                        orig = docs[file].splitlines()
                    elif line:
                        num, original = line.split(" | ", 1)
                        assert orig[int(num) - 1] == original
                ids = encode(s)
                assert 0 < len(ids) <= LIMIT and not set(tok.all_special_ids) & set(ids), (
                    key,
                    m,
                    len(ids),
                )
                a[m] = {"tokens": len(ids), "sha256": sha(s.encode())}
        print(proj, len(rows), "verified", flush=True)
        del index
    raw = json.dumps(dict(sorted(jobs.items())), separators=(",", ":")).encode()
    WORK.mkdir(exist_ok=True)
    (WORK / "prompts.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    evidence = {
        "cases_sha256": sha((HERE / "cases.json").read_bytes()),
        "payload_sha256": sha(raw),
        "requests": audit,
    }
    frozen = HERE / "evidence.json"
    if frozen.is_file():
        assert json.loads(frozen.read_bytes()) == json.loads(json.dumps(evidence))
    else:
        frozen.write_text(json.dumps(evidence, indent=2) + "\n")
    print("Verified 170 contexts", sha(raw))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "scale/work")
    build(ap.parse_args().source)
