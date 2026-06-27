"""Contract-bound tools — capabilities a contract can *require* the reasoning to
use, with deterministic verification that they were used.

A contract lists ``required_tools``; the model invokes them inside its CoT with
``>>> name(arg)`` lines; the runner extracts and executes those calls and reports
which tools ran, so the verifier can enforce "you must actually compute this, not
assert it." Built-ins are pure/deterministic (no network); register your own.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass

_CALL = re.compile(r"^\s*>>>\s*([a-zA-Z_]\w*)\s*\((.*)\)\s*$")

# safe arithmetic for the calc tool (no eval of arbitrary code)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.FloorDiv: operator.floordiv}


def _safe_eval(expr: str):
    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp):
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval").body)


@dataclass
class Tool:
    name: str
    description: str
    fn: object


class ToolRegistry:
    def __init__(self):
        self._t: dict[str, Tool] = {}

    def register(self, name: str, description: str, fn) -> None:
        self._t[name] = Tool(name, description, fn)

    def names(self) -> list:
        return list(self._t)

    def call(self, name: str, arg: str):
        if name not in self._t:
            return f"error: unknown tool '{name}'"
        try:
            return self._t[name].fn(arg)
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"


def default_registry() -> ToolRegistry:
    r = ToolRegistry()
    r.register("calc", "evaluate safe arithmetic, e.g. >>> calc(3*(4+5))",
               lambda a: _safe_eval(a))
    r.register("count", "count comma-separated items, e.g. >>> count(a,b,c)",
               lambda a: len([x for x in a.split(",") if x.strip()]))
    return r


def extract_calls(text: str) -> list[tuple]:
    return [(m.group(1), m.group(2)) for line in text.splitlines()
            if (m := _CALL.match(line))]


def execute(registry: ToolRegistry, text: str) -> tuple[set, list]:
    """Run every >>> tool(arg) call in the text; return (used names, results)."""
    used, results = set(), []
    for name, arg in extract_calls(text):
        used.add(name)
        results.append({"tool": name, "arg": arg, "result": registry.call(name, arg)})
    return used, results
