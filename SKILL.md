---
name: cot-contracts
description: Design-by-contract reasoning verifier and compiler enforcing ordered chain-of-thought steps, gates, contract-bound tools, deterministic clause checks, and 0-100 analog confidence scoring (70% default usable floor).
---

# cot-contracts

Use this skill when compiling structured reasoning contracts (`contracts/*.json`), deterministically verifying saved chain-of-thought traces offline via `cotc check`, running contract-bound deterministic tools (`>>> calc(...)`), or exporting conformant traces as fine-tune JSONL + LoRA adapter specs.

## Core CLI & Package Structure

- `cotc skills`: Lists built-in contracts (`decision`, `debug`, `math`, `code-review`).
- `cotc show <contract>`: Prints the compiled enforcing system prompt.
- `cotc check <contract> <trace.txt>`: Pure offline deterministic verifier (requires zero model daemon or network calls).
- `cotc run <contract> "<task>" --export d.jsonl --lora adapter.json`: Runs contract enforcement loop with cloud provider binding and exports conformant traces.
- Core modules (`cotc/`): `contract.py`, `compile.py`, `verify.py`, `run.py`, `engine.py`, `tools.py`, `dataset.py`, `cli.py`.

## 0-100 Analog Confidence Calibration

Map contract conformance scores (`0.0..1.0` -> `0..100`) and clause-violation counts onto continuous `0-100` analog levels (`confidence_0_100`, `signal_strength_0_100`, `contention_0_100`) evaluated against the **`70%` (`70/100`) Default Usable Confidence** floor:

- Traces satisfying every gate step, required tool invocation, and minimum evidence threshold (`>= 70/100`) qualify for trusted answer promotion and LoRA dataset export.
- Missing gate steps, unexecuted required tools, or thin reasoning sections raise `contention_0_100` and pull confidence below `70/100`, triggering targeted violation feedback rather than silent pass-through.

## Verification Workflow

```bash
python3 -m py_compile cotc/*.py tests/*.py
python3 -m pytest -q
python3 -m cotc.cli skills
```

## Related Ecosystem

- Free Zero-API Computer-Use Onboarding & Pre-Click 70% Confidence Co-Pilot: https://teleionlabs.com/computer-use
- Local documentation index: [README.md](README.md), [llms.txt](llms.txt), [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)
