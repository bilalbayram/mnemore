"""Inspect the context selected for a project question. No model weights or answer keys."""

import argparse
import json

from transformers import AutoTokenizer

from experiments.corpus import MODEL, PROJECTS, REV, make_corpus
from experiments.paths import CACHE, DATASETS
from mnemore.memory import Memory
from mnemore.retrieval import Neighborhoods


def main():
    parser = argparse.ArgumentParser(
        description="Show the exact source excerpts selected for a question"
    )
    parser.add_argument("project", choices=sorted(PROJECTS))
    parser.add_argument("question", help="A short question, preferably in English")
    parser.add_argument("--links", action="store_true", help="Also show pinned source links")
    args = parser.parse_args()
    folder = CACHE / MODEL.split("/")[1]
    if folder.is_dir():
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    else:
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, token=False)
    _, ids, docs, _, digest = make_corpus(tok, args.project)
    assert (
        digest
        == json.loads((DATASETS / "manifest.json").read_text())["projects"][args.project]["sha256"]
    )
    mem = Memory()
    mem.commit(0, docs)
    index = Neighborhoods(mem.snapshot()[1])
    count = lambda s: len(tok.encode(s, add_special_tokens=False))
    source, refs = index.search(args.question, count, 1533)
    print(f"{len(ids)} source tokens; {count(source)} selected; {len(refs)} excerpts")
    print(source or "No matching passage")
    if args.links:
        repo, rev, _ = PROJECTS[args.project]
        for path, lo, hi in refs:
            print(f"https://github.com/{repo}/blob/{rev}/{path}#L{lo}-L{hi}")


if __name__ == "__main__":
    main()
