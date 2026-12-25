import csv
import hashlib
import json

from experiments.corpus import MODEL, PROJECTS, make_corpus
from experiments.paths import CACHE, DATASETS


def questions(project, docs):
    rows = []
    with (DATASETS / "questions.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["id"][0].lower() != project[0]:
                continue
            evidence = []
            for ref in row["evidence"].split(","):
                key, line = ref.split(":")
                path = (
                    ("django" if project == "django" else PROJECTS[project][2]) + "/" + key + ".py"
                )
                n = int(line)
                assert n > 0 and docs[path].splitlines()[n - 1].strip(), (path, n)
                evidence.append((path, n))
            row["evidence"] = evidence
            rows.append(row)
    assert len(rows) == len({r["id"] for r in rows}) == 12
    return rows


def coverage(ranges, refs):
    return sum(any(p == file and a <= line <= z for p, a, z in ranges) for file, line in refs)


def manifest(tok):
    data = {
        "questions_sha256": hashlib.sha256((DATASETS / "questions.tsv").read_bytes()).hexdigest(),
        "projects": {},
    }
    for project in PROJECTS:
        src, ids, docs, offsets, sha = make_corpus(tok, project)
        block = {
            "sha256": sha,
            "source_bytes": len(src.encode()),
            "tokens": len(ids),
            "file_starts": offsets,
            "evidence": {},
        }
        data["projects"][project] = block
        for row in questions(project, docs):
            anchors = []
            for p, n in row["evidence"]:
                lines = docs[p].splitlines(keepends=True)
                pos = offsets[p] + len(
                    tok.encode("".join(lines[: n - 1]), add_special_tokens=False)
                )
                anchors.append(
                    {
                        "url": f"https://github.com/{PROJECTS[project][0]}/blob/{PROJECTS[project][1]}/{p}#L{n}",
                        "approx_token": pos,
                        "line_sha256": hashlib.sha256(lines[n - 1].encode()).hexdigest(),
                    }
                )
                print(row["id"], pos, lines[n - 1].strip()[:92])
            block["evidence"][row["id"]] = anchors
    return data


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)
    path = DATASETS / "manifest.json"
    data = manifest(tok)
    if path.exists():
        assert data == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(data, indent=2) + "\n")
