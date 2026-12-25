"""Bounded, source-only Python branch tracing. Never import or evaluate the sampled program.

Given plain input facts, find the first explicit return or raise, assuming successful
expressions. This models statement reachability, not return values or arbitrary Python.
"""

from __future__ import annotations

import ast
import operator
import warnings
from dataclasses import dataclass
from pathlib import PurePosixPath

_MISSING = object()
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


@dataclass(frozen=True)
class Step:
    line: int
    test: str
    taken: bool
    assumed: bool = False


@dataclass(frozen=True)
class Exit:
    line: int | None
    kind: str
    call: str | None
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Trace:
    path: str
    status: str
    exits: tuple[Exit, ...] = ()
    reason: str = ""

    @property
    def target(self):
        """Original source line, END for fallthrough, or None without a unique exit."""
        if self.status != "resolved":
            return None
        line = self.exits[0].line
        return str(line) if line is not None else "END"


class _Stop(Exception):
    pass


def _plain(value, depth=0):
    if depth > 10:
        return False
    if type(value) in (type(None), bool, int, float, str):
        return True
    if type(value) in (tuple, list):
        return all(_plain(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _plain(v, depth + 1) for k, v in value.items())
    return False


def _value(expr, env):
    """Small whitelist. No getattr, user callbacks, imports, eval or general calls."""
    if isinstance(expr, ast.Constant) and _plain(expr.value):
        return expr.value
    if isinstance(expr, ast.Name):
        return env.get(expr.id, _MISSING)
    if isinstance(expr, (ast.Tuple, ast.List)):
        vals = [_value(v, env) for v in expr.elts]
        if not any(v is _MISSING for v in vals):
            return tuple(vals) if isinstance(expr, ast.Tuple) else vals
    if isinstance(expr, ast.UnaryOp):
        x = _value(expr.operand, env)
        if x is not _MISSING:
            if isinstance(expr.op, ast.Not):
                return not x
            if isinstance(expr.op, ast.USub) and type(x) in (int, float):
                return -x
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        x, y = _value(expr.left, env), _value(expr.right, env)
        if type(x) in (int, float) and type(y) in (int, float):
            try:
                return x + y if isinstance(expr.op, ast.Add) else x - y
            except OverflowError:
                return _MISSING
    if isinstance(expr, ast.BoolOp):
        for sub in expr.values:
            value = _value(sub, env)
            if value is _MISSING:
                return _MISSING
            if bool(value) == isinstance(expr.op, ast.Or):
                return value
        return value
    if isinstance(expr, ast.Compare):
        a = _value(expr.left, env)
        for op, sub in zip(expr.ops, expr.comparators, strict=True):
            b = _value(sub, env)
            if a is _MISSING or b is _MISSING:
                return _MISSING
            if isinstance(op, (ast.Is, ast.IsNot)):
                if a is not None and b is not None and type(a) is not bool and type(b) is not bool:
                    return _MISSING
                result = (a is b) == isinstance(op, ast.Is)
            else:
                try:
                    result = _COMPARISONS[type(op)](a, b)
                except (KeyError, TypeError):
                    return _MISSING
            if not result:
                return False
            a = b
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "len"
        and "len" not in env
        and len(expr.args) == 1
        and not expr.keywords
    ):
        x = _value(expr.args[0], env)
        if type(x) in (str, tuple, list, dict):
            return len(x)
    return _MISSING


def _outer(expr):
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name):
            return expr.func.id
        if isinstance(expr.func, ast.Attribute):
            return expr.func.attr
    return None


def _statements(node):
    """Walk one lexical scope without entering a nested function or class."""
    for stmt in ast.iter_child_nodes(node):
        if isinstance(stmt, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            continue
        yield stmt
        yield from _statements(stmt)


def _walk(todo, env, steps, budget):
    while todo:
        budget[0] -= 1
        if budget[0] < 0:
            raise _Stop("step limit")
        stmt, *tail = todo
        if isinstance(stmt, (ast.Return, ast.Raise)):
            is_return = isinstance(stmt, ast.Return)
            return (
                Exit(
                    stmt.lineno,
                    "return" if is_return else "raise",
                    _outer(stmt.value if is_return else stmt.exc),
                    steps,
                ),
            )
        if isinstance(stmt, ast.If):
            if any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt.test)):
                raise _Stop("assignment in condition")
            cond = _value(stmt.test, env)
            possible = (True, False) if cond is _MISSING else (bool(cond),)
            exits = []
            for yes in possible:
                step = Step(stmt.lineno, ast.unparse(stmt.test), yes, cond is _MISSING)
                branch = stmt.body if yes else stmt.orelse
                exits.extend(_walk(branch + tail, env.copy(), steps + (step,), budget))
            return tuple(exits)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            if any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt.value)):
                raise _Stop("assignment expression")
            env[stmt.targets[0].id] = _value(stmt.value, env)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            env[stmt.target.id] = _value(ast.BinOp(stmt.target, stmt.op, stmt.value), env)
        elif isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        ):
            pass
        else:
            raise _Stop(f"{type(stmt).__name__} at line {stmt.lineno}")
        todo = tail
    return (Exit(None, "end", None, steps),)


class FlowIndex:
    """Search by path and lexical name. A bare filename must identify one matching scope."""

    def __init__(self, docs):
        self.docs = dict(docs)

    def _find(self, path, scope):
        files = (
            [path] if path in self.docs else [f for f in self.docs if PurePosixPath(f).name == path]
        )
        found = []
        for file in files:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    module = ast.parse(self.docs[file])
            except (SyntaxError, ValueError, RecursionError):
                if len(files) == 1:
                    raise _Stop("unparseable source") from None
                continue
            nodes = [module]
            for part in scope.split("."):
                nodes = [
                    child
                    for node in nodes
                    for child in node.body
                    if isinstance(child, (*_FUNCTIONS, ast.ClassDef)) and child.name == part
                ]
            found.extend((file, module, n) for n in nodes if isinstance(n, _FUNCTIONS))
        if len(found) != 1:
            raise _Stop(f"{len(found)} matching definitions")
        return found[0]

    def trace(self, path, scope, values, *, limit=256):
        """Values are known facts at entry. Omitted parameters remain unknown."""
        try:
            file, module, fn = self._find(path, scope)
            args = fn.args
            names = {x.arg for x in args.posonlyargs + args.args + args.kwonlyargs}
            names.update(x.arg for x in (args.vararg, args.kwarg) if x)
            if type(values) is not dict or not _plain(values) or not set(values) <= names:
                raise _Stop("expected plain values for named parameters")
            env = {name: values.get(name, _MISSING) for name in names}
            if any(
                isinstance(n, ast.Name)
                and n.id == "len"
                and isinstance(n.ctx, ast.Store)
                or isinstance(n, ast.alias)
                and (n.asname or n.name) in ("len", "*")
                or isinstance(n, (*_FUNCTIONS, ast.ClassDef))
                and n.name == "len"
                for n in ast.walk(module)
            ):
                env["len"] = _MISSING
            exits = _walk(fn.body, env, (), [min(limit, 512)])
            status = "resolved" if len({(e.kind, e.line) for e in exits}) == 1 else "ambiguous"
            return Trace(file, status, exits)
        except (_Stop, RecursionError) as reason:
            return Trace(path, "unsupported", reason=str(reason))

    def branch_call(self, path, scope, test, *, taken=True):
        """Syntactic question, assuming the named IF was reached and its outcome given."""
        try:
            file, _, fn = self._find(path, scope)
            target = ast.dump(ast.parse(test, mode="eval").body)
            matches = [
                n for n in _statements(fn) if isinstance(n, ast.If) and ast.dump(n.test) == target
            ]
            if len(matches) != 1:
                raise _Stop(f"{len(matches)} matching conditions")
            guard = matches[0]
            body = guard.body if taken else guard.orelse
            if not body or not isinstance(body[0], ast.Return) or not _outer(body[0].value):
                raise _Stop("no immediate return call")
            step = Step(guard.lineno, ast.unparse(guard.test), taken, True)
            return Trace(
                file, "resolved", (Exit(body[0].lineno, "return", _outer(body[0].value), (step,)),)
            )
        except (_Stop, RecursionError, SyntaxError, ValueError) as reason:
            return Trace(path, "unsupported", reason=str(reason))
