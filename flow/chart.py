"""Build the interactive score comparison from audited results and saved traces."""

import json

from score import HERE, load, score


def build():
    summary, rows = score()
    demo = []
    traces = load("traces.json")["new"]
    for row in rows:
        if row["scope"] != "DataFrame._get_agg_axis":
            continue
        (exit_,) = traces[row["id"]]["exits"]
        demo.append(
            {
                "axis": json.loads(row["values"])["axis_num"],
                "path": [[step["line"], step["test"], step["taken"]] for step in exit_["steps"]],
                "line": exit_["line"],
                "kind": exit_["kind"],
                "link": row["link"],
            }
        )
    assert len(demo) == 3 and all(str(d["line"]) in d["link"] for d in demo)
    data = json.dumps({"results": summary, "cases": demo}, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return (HERE / "template.html").read_text().replace("__DATA__", data)


if __name__ == "__main__":
    (HERE / "results.html").write_text(build(), encoding="utf-8")
