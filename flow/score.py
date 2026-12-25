"""Offline verification of all paired outputs and the separate earlier development tasks."""

import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("windows", "function", "flow")


def load(name):
    return json.loads((HERE / name).read_bytes())


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def flow_answer(trace):
    if trace["status"] == "unsupported":
        assert trace["reason"] and not trace["exits"]
        return "ABSTAIN"
    lines = {e["line"] for e in trace["exits"]}
    if trace["status"] == "ambiguous":
        assert len(lines) > 1
        return "UNKNOWN"
    assert trace["status"] == "resolved" and len(lines) == 1
    return str(lines.pop() or "END")


def group(rows):
    return {
        "n": len(rows),
        **{m: sum(r[m].strip() == r["expected"] for r in rows) for m in METHODS},
    }


def previous(traces):
    questions = load("../scale/questions.json")
    pred = load("../scale/predictions.json")["runs"]["windows"]["rows"]
    branch = {r["id"]: r for r in questions if r["kind"] == "branch"}
    assert set(traces) == set(branch) and len(branch) == 80
    n = 0
    for k, t in traces.items():
        r = branch[k]
        if t["status"] == "resolved":
            x = t["exits"][0]
            assert t["path"] == r["path"]
            assert (
                x["steps"][0]["line"] == r["evidence"][0][1] and x["line"] == r["evidence"][-1][1]
            )
            n += x["call"] == r["expected"]
    return {
        "n": len(branch),
        "windows": sum(pred[k]["answer"].strip() == v["expected"] for k, v in branch.items()),
        "branch_call": n,
    }


def score():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for line in (HERE / "protocol.sha256").read_text().splitlines():
        checksum, path = line.split()
        assert sha(path) == checksum, path
    assert sha("predictions.json") == (HERE / "predictions.sha256").read_text().strip()
    meta = load("predictions.json")
    traces = load("traces.json")
    cases = load("cases.json")
    ev = load("evidence.json")
    run = meta["runs"]
    assert meta["model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert meta["revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert meta["dtype"] == "torch.bfloat16" and meta["decode"] == 24
    assert meta["input_sha256"] == ev["payload_sha256"] and sha("cases.json") == ev["cases_sha256"]
    keys = {r["id"] for r in cases}
    assert set(run) == {"windows", "function"}
    assert len(keys) == len(cases) == 85 and all(set(g) == keys for g in run.values())
    assert set(traces["new"]) == set(ev["requests"]) == keys
    owners = {
        p: (user, commit)
        for p, user, _, _, commit in (
            s.split() for s in (HERE / "../scale/projects.lock").read_text().splitlines()
        )
    }
    old = load("../scale/questions.json")
    assert not {(r["project"], r["path"], r["scope"]) for r in old} & {
        (r["project"], r["path"], r["scope"]) for r in cases
    }
    rows = []
    for r in cases:
        k = r["id"]
        t = traces["new"][k]
        e = ev["requests"][k]
        a, b = e["scope_range"]
        assert t["path"] == r["path"]
        for x in t["exits"]:
            assert x["line"] is None or a <= x["line"] <= b
            assert all(a <= step["line"] <= b for step in x["steps"])
        user, commit = owners[r["project"]]
        target = r["expected"]
        if target.isdigit():
            assert a <= int(target) <= b
        else:
            assert target in ("END", "UNKNOWN")
        loc = "L" + target if target.isdigit() else f"L{a}-L{b}"
        row = {
            "id": k,
            "project": r["project"],
            "scope": r["scope"],
            "values": json.dumps(r["values"], ensure_ascii=False),
            "expected": target,
            "flow": flow_answer(t),
            "flow_status": t["status"],
            "reason": t["reason"],
            "link": f"https://github.com/{user}/blob/{commit}/{r['path']}#{loc}",
        }
        for m in ("windows", "function"):
            raw = run[m][k]
            assert 0 < raw["source"] == e[m]["tokens"] <= 1533 and 0 <= raw["new"] <= 24
            row[m] = raw["answer"]
        for m in METHODS:
            row[m + "_exact"] = int(row[m].strip() == target)
        rows.append(row)
    known = [r for r in rows if r["expected"] != "UNKNOWN"]
    unsure = [r for r in rows if r["expected"] == "UNKNOWN"]
    assert len(known) == 75 and len(unsure) == 10
    sets = defaultdict(list)
    for r in known:
        sets[(r["project"], r["scope"], r["link"].split("#")[0])].append(r)
    assert len(sets) == 25
    assert all(len(g) == 3 and len({r["expected"] for r in g}) > 1 for g in sets.values())
    summary = {
        "prior": previous(traces["prior"]),
        "known": group(known),
        "uncertain": group(unsure),
        "all_three": {
            "n": len(sets),
            **{m: sum(all(r[m + "_exact"] for r in g) for g in sets.values()) for m in METHODS},
        },
        "project": {p: group([r for r in known if r["project"] == p]) for p in owners},
        "flow_status": dict(Counter(r["flow_status"] for r in rows)),
        "average_tokens": {
            m: round(statistics.mean(a["source"] for a in run[m].values()), 2) for m in run
        },
        "diagnostics": {
            m: {
                "off_by_one": sum(
                    r[m].strip().isdigit()
                    and r["expected"].isdigit()
                    and abs(int(r[m]) - int(r["expected"])) == 1
                    for r in known
                ),
                "same_output_for_all_three": sum(
                    len({r[m].strip() for r in g}) == 1 for g in sets.values()
                ),
                "wrong_guard_line": sum(
                    not r[m + "_exact"]
                    and r[m].strip().isdigit()
                    and int(r[m])
                    in {
                        step["line"]
                        for ex in traces["new"][r["id"]]["exits"]
                        for step in ex["steps"]
                    }
                    for r in known
                ),
            }
            for m in run
        },
        "paired": {
            m: dict(
                Counter(
                    "both"
                    if r["flow_exact"] and r[m + "_exact"]
                    else "flow_only"
                    if r["flow_exact"]
                    else "model_only"
                    if r[m + "_exact"]
                    else "neither"
                    for r in known
                )
            )
            for m in run
        },
    }
    return summary, rows


def main():
    summary, rows = score()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (HERE / "answers.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    for k, v in summary.items():
        print(k, v)
    print("Verified 170 Qwen responses and 165 traces.")


if __name__ == "__main__":
    main()
