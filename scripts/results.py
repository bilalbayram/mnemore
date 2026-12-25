"""Check replay archives and produce a row-wise scorecard without retokenizing or rerunning models."""

import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median

from experiments.corpus import LIMIT, MODEL, PROJECTS, REV, UPSTREAM
from experiments.paths import DATASETS, RAW, RUNS

LABELS = {
    "windows": "Kod çevresi ve tanımlar",
    "matched": "BM25 · eşit bütçe",
    "full": "Tam 128K",
    "lines": "BM25 · 6 satır",
    "cls": "Hybrid CLS-v2",
    "closed": "Kaynak yok",
    "tail": "Son 1.536 token",
}
GROUP = {"direct": "Değer bulma", "logic": "Kodun davranışı", "multi": "İki dosya"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original(name):
    raw = (RAW / f"{name}.json").read_bytes()
    expected = re.search(r"SHA256\s+([a-f0-9]{64})", (RAW / f"{name}.log").read_text())[1]
    assert hashlib.sha256(raw).hexdigest() == expected
    return json.loads(raw)


def checked():
    first = original("gpu")
    second = original("extra")
    assert second["cache_check"]
    local = load(RAW / "local.json")
    spec = load(DATASETS / "manifest.json")
    matched = load(RAW / "matched.json")
    with (DATASETS / "questions.tsv").open(encoding="utf-8") as handle:
        qs = {r["id"]: r for r in csv.DictReader(handle, delimiter="\t")}
    assert len(qs) == 36
    assert (
        spec["questions_sha256"]
        == hashlib.sha256((DATASETS / "questions.tsv").read_bytes()).hexdigest()
    )
    for d in (first, second):
        assert (d["model"], d["revision"], d["upstream"]) == (MODEL, REV, UPSTREAM)
        assert d["decode"] == 24 and d["cap"] == 1536 and d["dtype"] == "torch.bfloat16"
        assert d["question_digest"] == spec["questions_sha256"]
        assert set(d["projects"]) == set(PROJECTS)
        for name, p in d["projects"].items():
            assert p["tokens"] == local[name]["tokens"] == LIMIT
            assert p["sha256"] == local[name]["sha256"] == spec["projects"][name]["sha256"]
            assert p["files"] == len(spec["projects"][name]["file_starts"])
    items = {}
    summary = {}
    for name in PROJECTS:
        ref = spec["projects"][name]
        actual = first["projects"][name]["methods"]
        more = second["projects"][name]["methods"]
        assert set(more) == {"matched", "full"}
        assert (
            len(actual["full"].get("rows", [])) == 0
            and "out of memory" in actual["full"]["error"].lower()
        )
        assert more["full"]["cache_tokens"] == LIMIT + 3
        full = more["full"]
        assert full["kv_bytes"] == full["cache_tokens"] * 36 * 8 * 128 * 2 * 2
        assert full["cache_layers_cpu"] + full["cache_layers_gpu"] == 36
        methods = {**actual, **more}
        assert set(methods) == set(LABELS)
        summary[name] = {}
        local_rows = {r["id"]: r for r in local[name]["rows"]}
        for k, arm in methods.items():
            assert "error" not in arm, (name, k, arm.get("error"))
            assert len(arm["rows"]) == 12
            assert {r["id"] for r in arm["rows"]} == set(ref["evidence"]) == set(local_rows)
            summary[name][k] = {field: arm[field] for field in arm if field != "rows"}
            for r in arm["rows"]:
                qid = r["id"]
                question = qs[qid]
                assert r["expected"] == question["answer"] and r["strict"] == (
                    r["answer"].strip() == question["answer"]
                )
                if k != "full":
                    assert r["context_tokens"] <= 1536
                else:
                    assert r["context_tokens"] == full["cache_tokens"]
                case = items.setdefault(
                    qid, dict(**question, project=name, sources=ref["evidence"][qid], outputs={})
                )
                if k in ("lines", "windows"):
                    rr = local_rows[qid][k]
                    assert r["context_tokens"] == rr["tokens"] + 3
                    assert r["ranges"] == rr["ranges"]
                    assert r["anchors_found"] == rr["matches"]
                if k == "matched":
                    assert (
                        r["context_tokens"]
                        == matched[qid]["tokens"] + 3
                        <= local_rows[qid]["windows"]["tokens"] + 3
                    )
                    assert r["anchors_found"] == matched[qid]["matches"]
                assert k not in case["outputs"]
                case["outputs"][k] = {
                    key: r[key] for key in r if key not in ("id", "expected", "ranges")
                }
    assert len(items) == 36 and all(len(c["outputs"]) == len(LABELS) for c in items.values())
    assert all(
        len(set(o["question_tokens"] for o in c["outputs"].values())) == 1 for c in items.values()
    )
    return list(items.values()), summary


def aggregate(items):
    totals = {}
    for k in LABELS:
        rows = [c["outputs"][k] for c in items]
        entry = dict(
            n=len(rows),
            correct=sum(r["strict"] for r in rows),
            normalized=sum(r["normalized"] for r in rows),
            mean_tokens=round(mean(r["context_tokens"] for r in rows), 2),
            median_ms=round(median(r["query_ms"] for r in rows), 2),
        )
        if k in ("lines", "windows", "matched"):
            entry["evidence_complete"] = sum(
                r["anchors_found"] == len(c["sources"]) for c, r in zip(items, rows)
            )
            entry["anchors_found"] = sum(r["anchors_found"] for r in rows)
        totals[k] = entry
    return totals


def paired(items, a, b):
    wins = []
    losses = []
    both = []
    neither = []
    for c in items:
        x = c["outputs"][a]["strict"]
        y = c["outputs"][b]["strict"]
        (both if x and y else wins if x else losses if y else neither).append(c["id"])
    return dict(only_windows=wins, only_other=losses, both=both, neither=neither)


def rebuild(destination: Path = RUNS):
    destination.mkdir(parents=True, exist_ok=True)
    results, meta = checked()
    groups = {"all": aggregate(results)}
    for p in PROJECTS:
        groups[p] = aggregate([r for r in results if r["project"] == p])
    for k in GROUP:
        groups[k] = aggregate([r for r in results if r["kind"] == k])
    compare = {k: paired(results, "windows", k) for k in LABELS if k != "windows"}
    summary = {"groups": groups, "paired": compare, "timing": meta, "items": results}
    (destination / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    with (destination / "answers.csv").open("w", encoding="utf-8-sig", newline="") as file:
        cols = ["id", "project", "kind", "question", "expected", "source_1", "source_2"] + list(
            LABELS
        )
        w = csv.writer(file)
        w.writerow(cols)
        for c in results:
            links = [r["url"] for r in c["sources"]]
            w.writerow(
                [
                    c["id"],
                    c["project"],
                    c["kind"],
                    c["question"],
                    c["answer"],
                    links[0],
                    links[1] if len(links) > 1 else "",
                ]
                + [c["outputs"][k]["answer"] for k in LABELS]
            )


if __name__ == "__main__":
    rebuild()
