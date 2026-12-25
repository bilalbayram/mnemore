"""Verify frozen inputs and grade paired, case-sensitive exact matches without a model."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent
BIG = 1048576
SMALL = 131072
MAIN = ("windows", "matched", "closed")
CONTROL = ("small", "windows", "full128")
KINDS = ("default", "branch", "description", "link")


def load(file):
    return json.loads((BASE / file).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256((BASE / path).read_bytes()).hexdigest()


def loose(text):
    s = text.strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in ("'", '"', chr(96)):
        return s[1:-1]
    return s


def check():
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    for line in (BASE / "protocol.sha256").read_text().splitlines():
        expected, path = line.split()
        assert digest(path) == expected, path
    assert digest("predictions.json") == (BASE / "predictions.sha256").read_text().strip()
    qs = load("questions.json")
    src = load("sources.json")
    data = load("predictions.json")
    ev = load("evidence.json")
    assert data["capacity"] == 262144 and data["dtype"] == "torch.bfloat16"
    assert data["stops"] == [151643, 151645] and data["transformers"] == "4.57.3"
    assert data["cache_check"] and data["input_sha256"] == ev["payload_hash"]
    assert ev["question_hash"] == digest("questions.json")
    assert data["model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert data["rev"] == "cdbee75f17c01a7cc42f958dc650907174af0554" and data["decode"] == 24
    assert len(qs) == len({r["id"] for r in qs}) == len({r["question"] for r in qs}) == 300
    assert len(src) == 5 and set(src) == set(data["full"])
    for p, c in data["full"].items():
        assert (
            c["cache_tokens"] == SMALL + 3 and c["kv_bytes"] == (SMALL + 3) * 36 * 8 * 128 * 2 * 2
        )
        assert c["gpu_layers"] + c["cpu_layers"] == 36
        assert src[p][str(BIG)]["tokens"] == BIG and src[p][str(SMALL)]["tokens"] == SMALL
        assert Counter(r["kind"] for r in qs if r["project"] == p) == {
            "default": 16,
            "branch": 16,
            "description": 16,
            "link": 12,
        }
        assert Counter(r["kind"] for r in qs if r["project"] == p and r["small"]) == {
            "default": 4,
            "branch": 4,
            "description": 4,
        }
    assert len({link for r in qs for link in r["links"]}) == 592
    assert set(ev["inputs"]) == {r["id"] for r in qs}
    assert all(len(r["links"]) == len(r["evidence"]) == len(r["line_hashes"]) for r in qs)
    assert all(len({p for p, _ in r["evidence"]}) == 1 + (r["kind"] == "link") for r in qs)
    runs = data["runs"]
    assert set(runs) == set(MAIN + CONTROL)
    for m, g in runs.items():
        assert set(g["rows"]) == {r["id"] for r in qs if m in MAIN or r["small"]}
    for r in qs:
        key = r["id"]
        e = ev["inputs"][key]
        assert set(e) == ({"windows", "matched", "small"} if r["small"] else {"windows", "matched"})
        assert all(0 < v["tokens"] <= 1533 for v in e.values())
        assert 0 < e["matched"]["tokens"] <= e["windows"]["tokens"] <= 1533
        r["pred"] = {}
        for m, g in runs.items():
            if key not in g["rows"]:
                continue
            row = g["rows"][key]
            expected = SMALL if m == "full128" else (0 if m == "closed" else e[m]["tokens"])
            assert row["tokens"] == expected + 3 and 0 <= row["new"] <= 24
            assert row["ms"] > 0 and row["suffix"] > 0
            row["exact"] = row["answer"].strip() == r["expected"]
            row["unquoted"] = loose(row["answer"]) == r["expected"]
            if m in e:
                hits = e[m]["hits"]
                row["search_ms"] = e[m]["ms"]
                assert len(hits) == len(r["evidence"])
                for hit, (path, n) in zip(hits, r["evidence"]):
                    assert hit == any(p == path and lo <= n <= hi for p, lo, hi in e[m]["ranges"])
                row["all_evidence"] = all(hits)
                row["any_evidence"] = any(hits)
            r["pred"][m] = row
        assert len({x["suffix"] for x in r["pred"].values()}) == 1
    return qs, data


def aggregate(rows, methods):
    result = {}
    for m in methods:
        preds = [r["pred"][m] for r in rows]
        a = result[m] = {
            "n": len(preds),
            "correct": sum(p["exact"] for p in preds),
            "hit_limit": sum(p["new"] == 24 for p in preds),
            "unquoted": sum(p["unquoted"] for p in preds),
            "avg_source": round(mean(p["tokens"] - 3 for p in preds), 2),
            "median_decode_ms": round(median(p["ms"] for p in preds), 2),
        }
        if "all_evidence" in preds[0]:
            a.update(
                all_evidence=sum(p["all_evidence"] for p in preds),
                any_evidence=sum(p["any_evidence"] for p in preds),
                median_search_ms=round(median(p["search_ms"] for p in preds), 3),
                correct_with_evidence=sum(p["exact"] and p["all_evidence"] for p in preds),
            )
    return result


def pairs(rows, a, b):
    bucket = {"both": [], "only_" + a: [], "only_" + b: [], "neither": []}
    for r in rows:
        x, y = (r["pred"][m]["exact"] for m in (a, b))
        bucket["both" if x and y else "only_" + a if x else "only_" + b if y else "neither"].append(
            r["id"]
        )
    return bucket


def main():
    qs, raw = check()
    load_ev = load("evidence.json")["inputs"]
    paired = [r for r in qs if r["small"]]
    report = {
        "all": aggregate(qs, MAIN),
        "control": aggregate(paired, CONTROL),
        "project": {p: aggregate([r for r in qs if r["project"] == p], MAIN) for p in raw["full"]},
        "kind": {k: aggregate([r for r in qs if r["kind"] == k], MAIN) for k in KINDS},
        "diagnostics": {
            "without_description": aggregate([r for r in qs if r["kind"] != "description"], MAIN),
            "outside_128k": aggregate([r for r in qs if not r["small"]], MAIN),
            "branch_scope_error": {
                m: sum(
                    not r["pred"][m]["exact"]
                    and r["pred"][m]["answer"].strip() == r["scope"].split(".")[-1]
                    for r in qs
                    if r["kind"] == "branch"
                )
                for m in MAIN
            },
            "unchanged_context": sum(
                load_ev[r["id"]]["small"]["sha256"] == load_ev[r["id"]]["windows"]["sha256"]
                for r in paired
            ),
        },
        "paired": {
            "bm25": pairs(qs, "windows", "matched"),
            "no_source": pairs(qs, "windows", "closed"),
            "scale": pairs(paired, "windows", "small"),
            "full": pairs(paired, "windows", "full128"),
        },
        "peak_bytes": {k: g["peak_bytes"] for k, g in raw["runs"].items()},
        "full_prefill": raw["full"],
    }
    (BASE / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    methods = list(dict.fromkeys(MAIN + CONTROL))
    with (BASE / "answers.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "project",
                "kind",
                "nested_128k",
                "question",
                "expected",
                *methods,
                *(method + "_exact" for method in methods),
                *(method + "_all_evidence" for method in ("windows", "matched", "small")),
                *(method + "_source_tokens" for method in ("windows", "matched", "small")),
                "reference_1",
                "reference_2",
                "reference_3",
            ]
        )
        for r in qs:
            fields = [r["pred"][k]["answer"] if k in r["pred"] else "" for k in methods]
            writer.writerow(
                [
                    r["id"],
                    r["project"],
                    r["kind"],
                    r["small"],
                    r["question"],
                    r["expected"],
                    *fields,
                    *(int(r["pred"][k]["exact"]) if k in r["pred"] else "" for k in methods),
                    *(
                        int(r["pred"][k]["all_evidence"]) if k in r["pred"] else ""
                        for k in ("windows", "matched", "small")
                    ),
                    *(
                        r["pred"][k]["tokens"] - 3 if k in r["pred"] else ""
                        for k in ("windows", "matched", "small")
                    ),
                    *r["links"],
                    *[""] * (3 - len(r["links"])),
                ]
            )
    for title, group in [
        ("all", report["all"]),
        ("control", report["control"]),
        *report["project"].items(),
        *report["kind"].items(),
    ]:
        print(title, {k: v["correct"] for k, v in group.items()})
    print("VERIFIED", sum(len(r["pred"]) for r in qs), "predictions")


if __name__ == "__main__":
    main()
