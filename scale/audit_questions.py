"""Independently resolve each recorded answer against its original, untrimmed Python file.

Run after fetch.py. Never import code from the repositories. Use Python's relative
name resolver and the specific source lines recorded in the manifest.
"""

import ast
import json
import re
import warnings
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib.util import resolve_name
from pathlib import Path

BASE = Path(__file__).resolve().parent
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


@lru_cache(24)
def read(project, path):
    source = (BASE / "repos" / project / path).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    return tree, source.splitlines()


def one(seq):
    (item,) = seq
    return item


def qualified(path):
    path = path.removeprefix("src/").removeprefix("python/")
    return ".".join(Path(path).with_suffix("").parts).removesuffix(".__init__")


def origin(tree, path, symbol):
    base, *rest = symbol.split(".")
    name = qualified(path)
    package = name if path.endswith("/__init__.py") else name.rpartition(".")[0]
    bindings = set()
    for imp in tree.body:
        if isinstance(imp, ast.ImportFrom):
            for alias in imp.names:
                if (alias.asname or alias.name) == base:
                    module = resolve_name("." * imp.level + (imp.module or ""), package)
                    bindings.add(".".join([module, alias.name, *rest]))
    return one(bindings)


def check_question(r, owner, rev):
    project, path = r["project"], r["path"]
    question = r["question"]
    tree, lines = read(project, path)
    for (file, n), link, digest in zip(r["evidence"], r["links"], r["line_hashes"], strict=True):
        assert sha256(read(project, file)[1][n - 1].encode()).hexdigest() == digest
        assert link == f"https://github.com/{owner}/blob/{rev}/{file}#L{n}"
    node = tree
    for name in r["scope"].split("."):
        node = one(
            c for c in node.body if isinstance(c, (*FUNCTION, ast.ClassDef)) and c.name == name
        )
    (src, start), (dest, end) = r["evidence"][0], r["evidence"][-1]
    assert src == path and node.lineno <= start <= node.end_lineno
    if r["kind"] == "description":
        assert (
            ast.get_docstring(node)
            .strip()
            .startswith(question.split('beginning "')[1].rsplit('"?', 1)[0])
        )
        assert start == node.lineno
        return node.name
    if r["kind"] == "branch":
        test = question.split("tests `", 1)[1].rsplit("`. When", 1)[0]
        branch = one(
            x
            for x in ast.walk(node)
            if isinstance(x, ast.If) and x.lineno == start and ast.unparse(x.test) == test
        )
        stmt = branch.body[0]
        assert isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call)
        assert stmt.value.func.lineno == end
        return ast.unparse(stmt.value.func).rsplit(".", 1)[-1]
    if r["kind"] == "default":
        param = re.search(r"parameter named (\w+)\.", question)[1]
        args = node.args
        values = dict(
            zip([a.arg for a in reversed(args.posonlyargs + args.args)], reversed(args.defaults))
        )
        values.update({a.arg: v for a, v in zip(args.kwonlyargs, args.kw_defaults)})
        value = values[param]
        assert value.lineno == end and isinstance(value, ast.Constant)
        if isinstance(value.value, str):
            return value.value
        return lines[end - 1].encode()[value.col_offset : value.end_col_offset].decode()
    assert r["kind"] == "link" and src != dest
    other, _ = read(project, dest)
    module = qualified(dest)
    assert "in " + module + "." in question
    if r["note"] == "inheritance":
        assert isinstance(node, ast.ClassDef)
        target = origin(tree, path, ast.unparse(node.bases[0]))
        parent = one(
            c for c in other.body if isinstance(c, ast.ClassDef) and f"{module}.{c.name}" == target
        )
        assert parent.bases[0].lineno == end
        return ast.unparse(parent.bases[0]).rsplit(".", 1)[-1]
    signature_line = r["evidence"][1][1]
    class_call = "calls a class" in question
    if class_call:
        target = one(
            c
            for c in other.body
            if isinstance(c, ast.ClassDef)
            and any(isinstance(x, FUNCTION) and x.lineno == signature_line for x in c.body)
        )
        func = one(x for x in target.body if isinstance(x, FUNCTION) and x.lineno == signature_line)
        assert func.name == "__init__"
    else:
        target = func = one(
            c for c in other.body if isinstance(c, FUNCTION) and c.lineno == signature_line
        )
    symbols = {
        ast.unparse(c.func) for c in ast.walk(node) if isinstance(c, ast.Call) and c.lineno == start
    }
    imports = {
        a.asname or a.name
        for imp in tree.body
        if isinstance(imp, ast.ImportFrom)
        for a in imp.names
    }
    assert f"{module}.{target.name}" in {
        origin(tree, path, s) for s in symbols if s.split(".")[0] in imports
    }
    positional = func.args.posonlyargs + func.args.args
    if class_call:
        assert positional[0].arg == "self"
    first = positional[int(class_call)]
    assert first.lineno == end
    return first.arg


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    lock = {
        p: (owner, rev)
        for p, owner, _, _, rev in (
            line.split() for line in (BASE / "projects.lock").read_text().splitlines()
        )
    }
    questions = json.loads((BASE / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 300
    for r in questions:
        try:
            assert check_question(r, *lock[r["project"]]) == r["expected"]
        except Exception:
            print("Failed:", r["id"])
            raise
    print(
        "Verified", len(questions), "reference answers", dict(Counter(r["note"] for r in questions))
    )
    print(
        "Verified", len({link for r in questions for link in r["links"]}), "distinct source lines"
    )


if __name__ == "__main__":
    main()
