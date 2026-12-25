"""Post-hoc: give the pilot line ranker each question's actual window token count."""

import json

from transformers import AutoTokenizer

from experiments.audit import coverage, questions
from experiments.corpus import MODEL, PROJECTS, make_corpus
from experiments.paths import CACHE, output_file
from mnemore.memory import Memory


def compare(tok):
    old = json.loads((output_file("local.json")).read_text())
    result = {}
    for project in PROJECTS:
        _, _, docs, _, digest = make_corpus(tok, project)
        assert digest == old[project]["sha256"]
        mem = Memory()
        rev = mem.commit(0, docs)
        for case, prev in zip(questions(project, docs), old[project]["rows"], strict=True):
            assert case["id"] == prev["id"]
            limit = prev["windows"]["tokens"]
            # Request the entire ranked list and use the longest fitting top prefix.
            rank = mem.search(case["question"], len, 2**20, revision=rev, top_k=100000)
            lines = rank.text.splitlines(keepends=True)
            assert len(lines) == len(rank.sources)

            def tokens(n):
                return len(tok.encode("".join(lines[-n:]), add_special_tokens=False)) if n else 0

            lo, hi = 0, len(lines) + 1
            while hi > lo + 1:
                middle = (lo + hi) // 2
                if tokens(middle) > limit:
                    hi = middle
                else:
                    lo = middle
            refs = [(path, i, i) for path, i in rank.sources[-lo:]] if lo else []
            result[case["id"]] = dict(
                limit=limit,
                tokens=tokens(lo),
                selected=lo,
                matches=coverage(refs, case["evidence"]),
                n=len(case["evidence"]),
                references=[(path, i) for path, i in case["evidence"] if (path, i, i) in refs],
            )
    print(
        "Matched evidence",
        sum(r["n"] == r["matches"] for r in result.values()),
        "tokens",
        sum(r["tokens"] for r in result.values()),
        "budget",
        sum(r["limit"] for r in result.values()),
    )
    return result


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)
    (output_file("matched.json")).write_text(json.dumps(compare(tok), indent=2) + "\n")
