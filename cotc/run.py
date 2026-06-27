"""The enforcement loop — what makes the contract *binding*.

Compile the contract to a system prompt, run the model, verify the chain of
thought, and if it violated any clause, re-prompt with the exact violations and
try again (up to ``contract.retries``). The model cannot return a "conformant"
result without actually following the required reasoning — the verify→retry gate
forces it. Returns the conformant trace (for an answer you can trust *and* for
exporting as fine-tune data), or a clearly-marked non-conformant result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .contract import Contract
from . import compile as _compile, verify as _verify, engine


@dataclass
class Result:
    conformant: bool
    answer: str
    output: str                       # full final chain of thought
    attempts: int
    verdict: object = None
    sections: dict = field(default_factory=dict)
    history: list = field(default_factory=list)   # all attempts' (output, violations)
    error: str = ""                   # engine/transport error, if any


def run(contract: Contract, task: str, *, provider: str = "kimi",
        model: str | None = None, judge_provider: str | None = "glm",
        tool_calls=None) -> Result:
    sys_prompt = _compile.system_prompt(contract)
    judge = engine.make_judge(judge_provider) if judge_provider else None
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": task}]
    history = []
    last = _verify.Verdict()
    out = ""
    for attempt in range(1, contract.retries + 2):
        try:
            out = engine.chat(messages, provider=provider, model=model)
        except Exception as e:  # noqa: BLE001 — surface provider/rate-limit errors cleanly
            return Result(conformant=False, answer="", output="", attempts=attempt,
                          verdict=last, history=history, error=str(e)[:300])
        last = _verify.verify(contract, out, judge=judge, tool_calls=tool_calls)
        history.append({"attempt": attempt, "violations": last.violations,
                        "ok": last.ok})
        if last.ok:
            break
        if contract.on_violation == "warn":
            break
        # feed the exact violations back and let the model repair its CoT
        messages.append({"role": "assistant", "content": out})
        messages.append({"role": "user",
                         "content": _compile.feedback_prompt(last.violations)})
    return Result(conformant=last.ok, answer=last.sections.get("answer", "").strip(),
                  output=out, attempts=len(history), verdict=last,
                  sections=last.sections, history=history)
