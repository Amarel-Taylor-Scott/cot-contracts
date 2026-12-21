# cot-contracts

> **Design-by-contract for reasoning.** Declare the chain of thought a model
> *must* follow - the required steps, their order, gates, evidence, and tools -
> then **enforce** it: the model's reasoning is parsed and verified clause by
> clause, and re-prompted until it conforms. Passing traces export as fine-tune
> data to bake the contract into a **LoRA**.

```
contract  ──compile──▶  enforced system prompt  ──▶  model emits [[sections]]
   ▲                                                        │
   │                                                        ▼
   └──── retry with exact violations ◀──── verify (deterministic + cross-model judge)
                                                            │ conformant
                                                            ▼
                                          trusted answer  +  fine-tune/LoRA trace
```

## Why

A prompt that *asks* for good reasoning is a suggestion. A **contract** is
checkable: "list ≥2 alternatives", "don't answer before the verify step", "use
the calc tool, don't do mental math", "the verify step must actually test the
choice against the stated constraints." The verifier enforces each clause and
feeds violations back, so the model can't return a conformant result without
genuinely doing the work - and you get a reasoning trace you can trust *and*
train on.

## A contract (data - these are the "skills")

```json
{ "id": "decision", "name": "Reasoned decision",
  "steps": [
    {"key": "frame",        "instruction": "Restate the decision + constraints.", "min_chars": 40,
     "judge": "clearly restates the actual decision and its constraints"},
    {"key": "alternatives", "instruction": "List realistic options.", "min_items": 2},
    {"key": "tradeoffs",    "instruction": "Pro + con per option.", "gate": true},
    {"key": "verify",       "instruction": "Check the choice against EACH constraint.", "gate": true,
     "judge": "actually checks the choice against the stated constraints"}
  ],
  "answer_instruction": "State the decision + one-sentence justification." }
```

Each clause is enforced: **deterministically** (presence, order, gates, list size,
required patterns, required tools) and - for `judge` clauses - by a **second,
different model** (so the reasoner can't grade its own homework).

## Use it

```bash
cotc skills                                  # built-in contracts (decision/debug/math/code-review)
cotc show   decision                         # the compiled enforcing prompt
cotc run    decision "Postgres or SQLite for a single-writer desktop app?"
cotc check  decision trace.txt               # verify an existing CoT - NO engine needed
cotc run    math "(3+4)*12 - 5?" --export d.jsonl --lora adapter.json
```

`run` enforces (run→verify→retry); `check` is a pure, offline, deterministic gate
(great for CI / validating saved traces). Example `check` on a bad trace:

```
✗ trace violates 'decision' (score 0.25):
  - missing required section [[alternatives]]
  - answered before completing gate step [[verify]]
  - [[frame]] too thin (3<40 chars)
```

## Tools (contract-bound)

A contract can `require` tools; the model invokes them inside its CoT with
`>>> calc(3*(4+5))` lines, the runner executes them, and the verifier enforces
that required tools were actually used (so `math` can't *assert* `2+2=5` - it must
compute). Built-ins are pure/deterministic; register your own in `tools.py`.

## LoRAs (internalize a contract)

The enforce loop works at inference but pays a retry cost. To make a model follow
a contract *natively*, fine-tune on its own **conformant** traces:

```bash
cotc run <contract> "<task>" --export traces.jsonl --lora adapter.json
```

`dataset.py` writes a chat-format fine-tune JSONL (conformant runs only) and a
LoRA **adapter spec** (base model, contract, dataset, recommended r/alpha/lr) for
peft / axolotl / unsloth. *Honest scope:* training needs a GPU trainer this host
doesn't run - cot-contracts produces the **dataset + spec**; you point a trainer
at them.

## Layout

```
cotc/
  contract.py   the Contract/Step model (steps, gates, min-items, must-include, judge) + JSON load
  compile.py    contract → enforcing system prompt + violation-feedback prompt
  verify.py     deterministic clause checks + cross-model judge → a Verdict
  run.py        the enforcement loop (run → verify → retry-with-violations)
  engine.py     model binding (Kimi/GLM) + the judge (a different model)
  tools.py      contract-bound tools (>>> calc(...)) + required-tool checks
  dataset.py    conformant traces → fine-tune JSONL + LoRA adapter spec
  cli.py        run / check / skills / show
contracts/      the skill library (decision, debug, math, code-review)
```

MIT License - see [LICENSE](LICENSE). Stdlib-only core; the `check` path and the whole deterministic verifier run with zero external model engine required (live enforcement supports cloud HTTPS provider bindings).

## Related Free Teleion Labs Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): Pure-stdlib MIT Analog `0-100` Epistemic Org Brain generator (`70%` default usable confidence floor) with `44` CLI subcommands, `15` STDIO/HTTP `/mcp/v1` tools, and Zero-API Computer-Use onboarding.
- [Teleion Labs 0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader): Free continuous `0-100` epistemic confidence and contention evaluator.
- [SKILL.md](SKILL.md) | [llms.txt](llms.txt) | [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)

