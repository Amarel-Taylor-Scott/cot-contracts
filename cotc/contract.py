"""The chain-of-thought contract — a declarative, checkable spec for *how* a
model must reason before it answers.

A contract is an ordered list of reasoning **steps** plus **invariants**. Each
step says what the model must do, and — crucially — how to *verify* it did
(minimum substance, required list size, required patterns, or a natural-language
criterion judged by a second model). Invariants are cross-cutting gates: the
answer may not appear before the gated steps; required tools must have been used.

Contracts are data (JSON), so a library of them ("skills") lives in ``contracts/``
and the engine, verifier, and prompt compiler all read the same shape.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

# section markers the model must emit, e.g.  [[restate]] ... [[answer]] ...
MARK_OPEN, MARK_CLOSE = "[[", "]]"
ANSWER_KEY = "answer"


@dataclass
class Step:
    key: str                          # section id, e.g. "restate", "alternatives"
    instruction: str                  # what the model must do in this section
    required: bool = True
    gate: bool = False                # the answer may not precede this step
    min_chars: int = 0                # minimum substance
    min_items: int = 0                # if the step must be a list, min bullet/numbered lines
    must_include: list = field(default_factory=list)   # regex patterns that must appear
    judge: str = ""                   # semantic criterion for the cross-model judge

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in ("", 0, [], False)
                or k in ("key", "instruction")}


@dataclass
class Contract:
    id: str
    name: str
    description: str = ""
    steps: list = field(default_factory=list)         # list[Step] (excludes the answer)
    answer_instruction: str = "State the final answer."
    answer_min_chars: int = 1
    answer_last: bool = True            # [[answer]] must be the final section
    required_tools: list = field(default_factory=list)
    retries: int = 2                    # re-prompts allowed before giving up
    on_violation: str = "retry"         # retry | refuse | warn

    # -- ordered keys the model must emit --------------------------------
    def step_keys(self) -> list:
        return [s.key for s in self.steps]

    def all_keys(self) -> list:
        return self.step_keys() + [ANSWER_KEY]

    def gates(self) -> list:
        return [s.key for s in self.steps if s.gate]

    def get(self, key: str) -> Step | None:
        return next((s for s in self.steps if s.key == key), None)

    # -- (de)serialization ----------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Contract":
        steps = [Step(**s) if not isinstance(s, Step) else s for s in d.get("steps", [])]
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kw = {k: v for k, v in d.items() if k in known and k != "steps"}
        return cls(steps=steps, **kw)

    @classmethod
    def load(cls, path: str) -> "Contract":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [s.to_dict() if isinstance(s, Step) else s for s in self.steps]
        return d
