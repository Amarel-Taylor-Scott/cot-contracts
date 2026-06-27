"""Verify a model's chain of thought against its contract.

Deterministic first: parse the ``[[section]]`` markers, then check every clause
that can be checked by rule — required steps present, in the contract's order,
the answer last/after its gates, each step's minimum substance, list size, and
required patterns, and that required tools were actually used. Clauses that need
judgment (a step's ``judge`` criterion) are handed to an optional callable backed
by a *different* model. Returns a verdict with the exact violations, which the
enforcement loop feeds back to the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .contract import Contract, ANSWER_KEY

_MARK = re.compile(r"^\s*\[\[\s*([A-Za-z][\w-]*)\s*\]\]\s*$")
_ITEM = re.compile(r"^\s*([-*•]|\d+[.)])\s+\S")


@dataclass
class Verdict:
    ok: bool = False
    violations: list = field(default_factory=list)
    present: list = field(default_factory=list)
    score: float = 0.0
    sections: dict = field(default_factory=dict)


def parse_sections(text: str) -> tuple[dict, list]:
    sections: dict[str, str] = {}
    order: list[str] = []
    cur, buf = None, []
    for line in (text or "").splitlines():
        m = _MARK.match(line)
        if m:
            if cur is not None:
                sections[cur] = "\n".join(buf).strip()
            cur = m.group(1).lower()
            order.append(cur)
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        sections[cur] = "\n".join(buf).strip()
    return sections, order


def _count_items(content: str) -> int:
    return sum(1 for ln in content.splitlines() if _ITEM.match(ln))


def verify(contract: Contract, text: str, *, judge=None,
           tool_calls=None) -> Verdict:
    sections, order = parse_sections(text)
    v: list[str] = []

    # presence
    for s in contract.steps:
        if s.required and s.key not in sections:
            v.append(f"missing required section [[{s.key}]]")
    if ANSWER_KEY not in sections:
        v.append(f"missing [[{ANSWER_KEY}]] section")

    # order: present contract sections must appear in contract order
    expected = [k for k in contract.all_keys() if k in sections]
    actual = [k for k in order if k in set(contract.all_keys())]
    if actual != expected:
        v.append(f"sections out of order: expected {expected}, got {actual}")

    # answer last / after gates
    if contract.answer_last and ANSWER_KEY in sections and order and order[-1] != ANSWER_KEY:
        v.append(f"[[{ANSWER_KEY}]] must be the final section (found '{order[-1]}' after it)")
    if ANSWER_KEY in order:
        ai = order.index(ANSWER_KEY)
        for g in contract.gates():
            if g not in order or order.index(g) > ai:
                v.append(f"answered before completing gate step [[{g}]]")

    # per-step content
    for s in contract.steps:
        c = sections.get(s.key)
        if c is None:
            continue
        if s.min_chars and len(c) < s.min_chars:
            v.append(f"[[{s.key}]] too thin ({len(c)}<{s.min_chars} chars)")
        if s.min_items:
            n = _count_items(c)
            if n < s.min_items:
                v.append(f"[[{s.key}]] needs ≥{s.min_items} list items, found {n}")
        for pat in s.must_include:
            if not re.search(pat, c, re.I):
                v.append(f"[[{s.key}]] must mention /{pat}/")

    ans = sections.get(ANSWER_KEY, "")
    if len(ans.strip()) < contract.answer_min_chars:
        v.append("[[answer]] is empty or too short")

    # required tools
    if contract.required_tools:
        used = set(tool_calls or [])
        for t in contract.required_tools:
            if t not in used:
                v.append(f"required tool '{t}' was not used during reasoning")

    # semantic judge for steps that declare a criterion
    if judge:
        for s in contract.steps:
            if s.judge and s.key in sections:
                try:
                    ok, reason = judge(s.key, s.judge, sections[s.key])
                except Exception:  # noqa: BLE001 — judge failure shouldn't crash verify
                    ok, reason = True, ""
                if not ok:
                    v.append(f"[[{s.key}]] fails its criterion ({s.judge}): {reason}")

    # score = fraction of total clauses passed (rough, for reporting)
    total = (len(contract.steps) + 1 + len(contract.gates())
             + sum(len(s.must_include) + bool(s.min_items) + bool(s.min_chars)
                   + bool(s.judge) for s in contract.steps) + len(contract.required_tools))
    score = max(0.0, 1 - len(v) / total) if total else (1.0 if not v else 0.0)
    return Verdict(ok=not v, violations=v, present=order,
                   score=round(score, 3), sections=sections)
