"""Export contract-passing traces as fine-tune data, and describe the LoRA that
would internalize a contract.

The enforcement loop is great at inference time but pays a retry cost. The way to
make a model follow a contract *natively* is to fine-tune (e.g. a LoRA) on a
corpus of its own **conformant** traces. This module turns passing runs into a
standard chat fine-tune JSONL and writes an adapter spec (base model, contract,
dataset, recommended hyperparameters).

Honest scope: training itself needs a GPU/trainer this airgapped host doesn't run
— so we produce the *dataset* and the *spec*; point your trainer (peft/axolotl/
unsloth) at them to actually build the LoRA.
"""

from __future__ import annotations

import json

from . import compile as _compile


def to_example(contract, task: str, result) -> dict | None:
    """A chat fine-tune example from a CONFORMANT result (else None)."""
    if not getattr(result, "conformant", False):
        return None
    return {"messages": [
        {"role": "system", "content": _compile.system_prompt(contract)},
        {"role": "user", "content": task},
        {"role": "assistant", "content": result.output}]}


def export(pairs: list, path: str) -> int:
    """pairs = [(contract, task, result), ...] → conformant chat JSONL. Returns count."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for contract, task, result in pairs:
            ex = to_example(contract, task, result)
            if ex:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                n += 1
    return n


def adapter_spec(contract, *, base_model: str, dataset_path: str,
                 name: str | None = None) -> dict:
    """A LoRA adapter spec that internalizes a contract (for peft/axolotl/unsloth)."""
    return {
        "name": name or f"lora-{contract.id}",
        "kind": "lora",
        "base_model": base_model,
        "contract_id": contract.id,
        "objective": f"Internalize the '{contract.name}' chain-of-thought contract "
                     "so the model emits conformant [[section]] reasoning without "
                     "an external verify/retry loop.",
        "dataset": dataset_path,
        "format": "chat-messages-jsonl",
        "recommended": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                        "epochs": 3, "lr": 2e-4, "max_seq_len": 8192},
        "eval": "Run `cotc check` on held-out tasks; conformance should approach "
                "100% with the loop disabled.",
        "note": "Training requires a GPU trainer (not run on this host). This spec "
                "+ the exported dataset are what you feed it.",
    }


def write_adapter_spec(spec: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
