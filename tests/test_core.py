"""Offline tests: contract load, prompt compile, deterministic verification,
tools, and dataset export."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cotc import Contract, compile, verify, tools, dataset  # noqa: E402
from cotc.run import Result  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECISION = Contract.load(os.path.join(ROOT, "contracts", "decision.json"))

GOOD = """[[frame]]
We must choose a database for a single-writer desktop app. Constraints: embedded, zero-config, low memory footprint.
[[alternatives]]
- SQLite
- PostgreSQL
[[tradeoffs]]
SQLite: pro embedded + zero-config; con weak multi-writer concurrency.
PostgreSQL: pro strong concurrency; con requires running a server process.
[[verify]]
Check against constraints: embedded -> SQLite yes / PG no; zero-config -> SQLite yes / PG no; low memory -> SQLite yes.
[[answer]]
Use SQLite — it satisfies embedded, zero-config, and low-memory; concurrency isn't needed for a single writer.
"""

BAD = """[[frame]]
db?
[[answer]]
SQLite.
[[tradeoffs]]
sqlite good
"""


# --- contract / compile --------------------------------------------------

def test_skill_loads():
    assert DECISION.id == "decision"
    assert DECISION.step_keys() == ["frame", "alternatives", "tradeoffs", "verify"]
    assert "verify" in DECISION.gates()


def test_compile_lists_sections_in_order():
    p = compile.system_prompt(DECISION)
    for k in ("frame", "alternatives", "tradeoffs", "verify", "answer"):
        assert f"[[{k}]]" in p
    assert p.index("[[frame]]") < p.index("[[answer]]")
    assert "at least 2 items" in p          # alternatives min_items surfaced


# --- verifier (deterministic, judge off) --------------------------------

def test_good_trace_conforms():
    v = verify.verify(DECISION, GOOD)        # no judge → pure deterministic
    assert v.ok, v.violations
    assert v.score == 1.0


def test_bad_trace_caught_precisely():
    v = verify.verify(DECISION, BAD)
    assert not v.ok
    j = " ".join(v.violations)
    assert "alternatives" in j               # missing required step
    assert "verify" in j                     # missing gate step
    assert "order" in j or "final section" in j  # answer not last
    assert "frame" in j                      # too thin


def test_min_items_enforced():
    t = GOOD.replace("- SQLite\n- PostgreSQL", "- SQLite")   # only 1 alternative
    v = verify.verify(DECISION, t)
    assert any("alternatives" in x and "items" in x for x in v.violations)


def test_gate_answer_before_gate():
    # move answer before the verify gate
    t = """[[frame]]
{}
[[alternatives]]
- A
- B
[[answer]]
A.
[[tradeoffs]]
A pro/con; B pro/con here long enough.
[[verify]]
checks A vs constraints.
""".format("x" * 50)
    v = verify.verify(DECISION, t)
    assert any("before" in x for x in v.violations)


# --- tools ---------------------------------------------------------------

def test_tools_extract_and_execute():
    reg = tools.default_registry()
    used, results = tools.execute(reg, "line\n>>> calc(3*(4+5))\n>>> calc(10-1)\n")
    assert used == {"calc"}
    assert results[0]["result"] == 27 and results[1]["result"] == 9


def test_required_tool_violation():
    math = Contract.load(os.path.join(ROOT, "contracts", "math.json"))
    trace = "[[restate]]\nsum 2 and 3 (count)\n[[plan]]\nadd them\n[[compute]]\n2+3=5\n[[check]]\nseems right\n[[answer]]\n5"
    v = verify.verify(math, trace, tool_calls=set())   # no tools used
    assert any("required tool 'calc'" in x for x in v.violations)
    assert any("compute" in x and "must mention" in x for x in v.violations)  # missing >>> calc()


# --- dataset / lora ------------------------------------------------------

def test_export_only_conformant():
    good_res = Result(conformant=True, answer="x", output=GOOD, attempts=1)
    bad_res = Result(conformant=False, answer="", output=BAD, attempts=3)
    assert dataset.to_example(DECISION, "task", good_res) is not None
    assert dataset.to_example(DECISION, "task", bad_res) is None
    spec = dataset.adapter_spec(DECISION, base_model="kimi", dataset_path="d.jsonl")
    assert spec["kind"] == "lora" and spec["contract_id"] == "decision"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print("ok", fn.__name__)
    print(f"\n{len(fns)} passed")
