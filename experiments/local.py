"""CPU-only source evidence benchmark. No model weights or answer strings used in retrieval."""

import json
import time

from transformers import AutoTokenizer

from experiments.audit import coverage, questions
from experiments.corpus import MODEL, PROJECTS, make_corpus
from experiments.paths import CACHE, DATASETS, output_file
from mnemore.memory import Memory
from mnemore.retrieval import Neighborhoods


def evaluate_sources(tok):
    report = {}
    spec = json.loads((DATASETS / "manifest.json").read_text())
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": "SENTINEL"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ).split("SENTINEL")[0]
    count = lambda s: len(tok.encode(s, add_special_tokens=False))
    budget = 1536 - count(prefix)
    for name in PROJECTS:
        text, ids, docs, offsets, digest = make_corpus(tok, name)
        assert digest == spec["projects"][name]["sha256"]
        mem = Memory()
        version = mem.commit(0, docs)
        t = time.perf_counter()
        index = Neighborhoods(mem.snapshot()[1])
        info = report[name] = dict(
            tokens=len(ids),
            files=len(docs),
            sha256=digest,
            source_bytes=mem.stored_bytes,
            index_build_ms=round((time.perf_counter() - t) * 1000, 2),
            budget=budget,
            rows=[],
        )
        for case in questions(name, docs):
            query = case["question"]
            row = dict(id=case["id"], kind=case["kind"], n=len(case["evidence"]))
            for method in ["lines", "windows"]:
                t = time.perf_counter()
                if method == "lines":
                    ev = mem.search(query, count, budget, revision=version)
                    body = ev.text
                    ranges = [(p, i, i) for p, i in ev.sources]
                else:
                    body, ranges = index.search(query, count, budget)
                ms = round((time.perf_counter() - t) * 1000, 2)
                found = coverage(ranges, case["evidence"])
                assert count(body) <= budget
                row[method] = dict(matches=found, tokens=count(body), ranges=ranges, search_ms=ms)
            info["rows"].append(row)
        print(name, len(ids), mem.stored_bytes, "JSON bytes", flush=True)
        for method in ["lines", "windows"]:
            print(
                method,
                sum(x[method]["matches"] == x["n"] for x in info["rows"]),
                "of",
                len(info["rows"]),
                "all anchors",
                sum(x[method]["matches"] for x in info["rows"]),
                flush=True,
            )
    return report


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)
    report = evaluate_sources(tok)
    (output_file("local.json")).write_text(json.dumps(report, indent=2) + "\n")
