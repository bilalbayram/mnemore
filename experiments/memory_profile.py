"""Local Python allocations with source input and tokenizer outside the measurement."""

import gc
import json
import platform
import tracemalloc

from transformers import AutoTokenizer

from experiments.audit import questions
from experiments.corpus import MODEL, PROJECTS, make_corpus
from experiments.paths import CACHE, output_file
from mnemore.memory import Memory
from mnemore.retrieval import Neighborhoods


def trace(docs, queries, tok, method):
    gc.collect()
    tracemalloc.start()
    mem = Memory()
    rev = mem.commit(0, docs)
    if method == "windows":
        index = Neighborhoods(mem.snapshot()[1])
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    count = lambda s: len(tok.encode(s, add_special_tokens=False))
    for q in queries:
        if method == "windows":
            index.search(q, count, 1533)
        else:
            mem.search(q, count, 1533, revision=rev)
    _, query_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(
        stored_bytes=mem.stored_bytes,
        retained_python_bytes=current,
        build_peak=peak,
        queries_peak_including_retained=query_peak,
    )


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)
    result = {"python": platform.python_version(), "platform": platform.system(), "projects": {}}
    for project in PROJECTS:
        _, _, docs, _, _ = make_corpus(tok, project)
        qs = [r["question"] for r in questions(project, docs)]
        result["projects"][project] = {
            method: trace(docs, qs, tok, method) for method in ("windows", "lines")
        }
        print(project, result["projects"][project], flush=True)
    (output_file("profile.json")).write_text(json.dumps(result, indent=2) + "\n")
