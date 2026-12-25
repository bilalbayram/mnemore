"""Offline checks for Python flow tracing, including intentionally incomplete facts."""

import textwrap
import unittest

from mnemore.flow import FlowIndex


def engine(s):
    return FlowIndex({"lib/demo.py": textwrap.dedent(s).strip() + "\n"})


class FlowTests(unittest.TestCase):
    def test_early_exit_nested_and_fallthrough(self):
        idx = engine("""
        def f(x, enabled):
            if x is None:
                return noop()
            if enabled and x < 0:
                if x < -2:
                    raise ValueError(x)
                return render(int(x))
        """)
        self.assertEqual(idx.trace("demo.py", "f", {"x": None}).target, "3")
        path = idx.trace("demo.py", "f", {"x": -1, "enabled": True}).exits[0]
        self.assertEqual((path.kind, path.line, path.call), ("return", 7, "render"))
        self.assertEqual(
            [(s.line, s.taken) for s in path.steps], [(2, False), (4, True), (5, False)]
        )
        self.assertEqual(
            idx.trace("demo.py", "f", {"x": -3, "enabled": True}).exits[0].kind, "raise"
        )
        self.assertEqual(idx.trace("demo.py", "f", {"x": -1, "enabled": False}).target, "END")

    def test_partial_facts_do_not_silently_use_defaults(self):
        idx = engine("""
        def f(x=1):
            if x == 1:
                return fast()
            else:
                return slow()
        """)
        result = idx.trace("demo.py", "f", {})
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.target)
        self.assertEqual({x.line for x in result.exits}, {3, 5})
        self.assertTrue(all(x.steps[0].assumed for x in result.exits))

    def test_converging_paths_and_assignments(self):
        idx = engine("""
        def f(enabled, x):
            y = x + 1
            if enabled:
                y -= 1
            if 0 <= y < 10:
                return ok(y)
            return retry()
        """)
        self.assertEqual(idx.trace("demo.py", "f", {"x": 3}).target, "6")
        self.assertEqual(idx.trace("demo.py", "f", {"x": 9}).status, "ambiguous")
        self.assertEqual(idx.trace("demo.py", "f", {"x": 9, "enabled": False}).target, "7")
        self.assertEqual(idx.trace("demo.py", "f", {"x": 9}, limit=1).status, "unsupported")

    def test_no_execution_or_attribute_access(self):
        idx = engine("""
        raise AssertionError('never import this file')
        def f(x):
            if external(x):
                return yes()
            return no()
        """)
        self.assertEqual(idx.trace("demo.py", "f", {"x": True}).status, "ambiguous")

        class Object:
            def __bool__(self):
                raise AssertionError

        self.assertEqual(idx.trace("demo.py", "f", {"x": Object()}).status, "unsupported")

    def test_unique_names_only_and_do_not_enter_nested_definitions(self):
        code = "def f(x):\n    def inner():\n        if x: return bad()\n    if x: return api.good(extra())"
        idx = FlowIndex({"a/a.py": code, "b/a.py": code})
        self.assertIsNone(idx.branch_call("a.py", "f", "x").target)
        res = idx.branch_call("a/a.py", "f", "(x)")
        self.assertEqual((res.target, res.exits[0].call), ("4", "good"))
        self.assertIsNone(idx.branch_call("b/a.py", "f", "not x").target)
        self.assertIsNone(idx.trace("../a.py", "f", {}).target)

    def test_scopes_predicates_and_multiline_returns(self):
        idx = engine("""
        class Writer:
            async def send(self, data):
                if data is None or len(data) == 0:
                    return response.empty(
                        fallback()
                    )
                elif "items" in data:
                    return send_batch(data)
                return skip()
        """)
        branch = idx.branch_call("demo.py", "Writer.send", "(data is None) or len(data)==0")
        self.assertEqual(branch.exits[0].call, "empty")
        for value, expected in [(None, "4"), ({}, "4"), ({"items": True}, "8"), ({"a": 1}, "9")]:
            self.assertEqual(idx.trace("demo.py", "Writer.send", {"data": value}).target, expected)

    def test_do_not_treat_a_shadowed_len_as_builtin(self):
        idx = engine("def f(x, len):\n    if len(x): return yes()\n    return no()")
        self.assertEqual(idx.trace("demo.py", "f", {"x": "a"}).status, "ambiguous")

    def test_syntax_errors_loops_and_ambiguous_guards(self):
        self.assertEqual(engine("def f(:").trace("demo.py", "f", {}).status, "unsupported")
        idx = engine(
            "def f(x):\n    if x: return go()\n    if x: return other()\n    for y in x: return y"
        )
        self.assertIsNone(idx.branch_call("demo.py", "f", "x").target)
        self.assertEqual(idx.trace("demo.py", "f", {"x": []}).status, "unsupported")
        self.assertEqual(idx.trace("demo.py", "f", {"x": [1]}).target, "2")


class RecordedFlowTests(unittest.TestCase):
    def test_paired_report(self):
        import csv

        from flow.score import HERE, load, score

        summary, rows = score()
        self.assertEqual(summary, load("summary.json"))
        with (HERE / "answers.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(
                list(csv.DictReader(f)), [{k: str(v) for k, v in row.items()} for row in rows]
            )
        self.assertEqual(summary["known"]["n"], 75)
        self.assertEqual(summary["uncertain"]["n"], 10)
        self.assertEqual(summary["all_three"]["n"], 25)


if __name__ == "__main__":
    unittest.main()
