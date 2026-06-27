"""cotc CLI — run a task under a chain-of-thought contract (enforced), verify a
trace, inspect skills, or export fine-tune data.

    cotc skills                                  # list built-in contracts
    cotc show   decision                         # the compiled system prompt
    cotc run    decision "Postgres or SQLite for a single-writer desktop app?"
    cotc check  decision trace.txt               # verify an existing CoT trace
    cotc run    math "..." --export d.jsonl --lora a.json   # also emit LoRA data + spec
"""

from __future__ import annotations

import argparse
import os
import sys

from . import contract as _c, compile as _compile, verify as _verify, run as _run
from . import engine, tools as _tools, dataset as _dataset

_SKILLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "contracts")


def _resolve(name: str) -> _c.Contract:
    cand = name if name.endswith(".json") else os.path.join(_SKILLS, name + ".json")
    if not os.path.exists(cand) and os.path.exists(name):
        cand = name
    return _c.Contract.load(cand)


def cmd_skills(a) -> int:
    if not os.path.isdir(_SKILLS):
        print("(no contracts/ dir)"); return 0
    for fn in sorted(os.listdir(_SKILLS)):
        if fn.endswith(".json"):
            c = _c.Contract.load(os.path.join(_SKILLS, fn))
            print(f"  {c.id:14} {c.name} — {len(c.steps)} steps "
                  f"({', '.join(c.step_keys())})")
    return 0


def cmd_show(a) -> int:
    print(_compile.system_prompt(_resolve(a.contract)))
    return 0


def cmd_run(a) -> int:
    c = _resolve(a.contract)
    if not engine.available(a.provider):
        print(f"engine '{a.provider}' unavailable (check OLLAMA_API_KEY)", file=sys.stderr)
        return 2
    judge = None if a.no_judge else a.judge
    print(f"running '{c.id}' on {a.provider} (judge: {judge or 'off'})…", file=sys.stderr)
    res = _run.run(c, a.task, provider=a.provider, judge_provider=judge)
    if res.error:
        print(f"engine error (no enforcement run): {res.error}", file=sys.stderr)
        return 2
    print(res.output)
    print("\n" + "=" * 60, file=sys.stderr)
    mark = "✓ CONFORMANT" if res.conformant else "✗ NON-CONFORMANT"
    print(f"{mark} after {res.attempts} attempt(s); score {res.verdict.score}",
          file=sys.stderr)
    for h in res.history:
        if h["violations"]:
            print(f"  attempt {h['attempt']}: " + "; ".join(h["violations"])[:200],
                  file=sys.stderr)
    if a.export and res.conformant:
        n = _dataset.export([(c, a.task, res)], a.export)
        print(f"exported {n} fine-tune example → {a.export}", file=sys.stderr)
    if a.lora:
        spec = _dataset.adapter_spec(c, base_model=a.provider, dataset_path=a.export or "traces.jsonl")
        _dataset.write_adapter_spec(spec, a.lora)
        print(f"wrote LoRA adapter spec → {a.lora}", file=sys.stderr)
    return 0 if res.conformant else 1


def cmd_check(a) -> int:
    c = _resolve(a.contract)
    text = sys.stdin.read() if a.trace == "-" else open(a.trace, encoding="utf-8").read()
    judge = engine.make_judge(a.judge) if (not a.no_judge and engine.available(a.judge)) else None
    used, _ = _tools.execute(_tools.default_registry(), text) if c.required_tools else (None, None)
    v = _verify.verify(c, text, judge=judge, tool_calls=used)
    if v.ok:
        print(f"✓ trace conforms to '{c.id}' (score {v.score})")
        return 0
    print(f"✗ trace violates '{c.id}' (score {v.score}):")
    for viol in v.violations:
        print(f"  - {viol}")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cotc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("skills", help="list built-in contracts").set_defaults(fn=cmd_skills)
    p = sub.add_parser("show", help="print a contract's compiled system prompt")
    p.add_argument("contract"); p.set_defaults(fn=cmd_show)

    p = sub.add_parser("run", help="run a task under an enforced contract")
    p.add_argument("contract"); p.add_argument("task")
    p.add_argument("--provider", default="kimi")
    p.add_argument("--judge", default="glm", help="model for semantic clauses")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--export", help="write a fine-tune JSONL example (if conformant)")
    p.add_argument("--lora", help="write a LoRA adapter spec JSON")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("check", help="verify an existing CoT trace against a contract")
    p.add_argument("contract"); p.add_argument("trace", help="file or '-' for stdin")
    p.add_argument("--judge", default="glm"); p.add_argument("--no-judge", action="store_true")
    p.set_defaults(fn=cmd_check)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
