"""cot-contracts (cotc) — enforce contract-binding chain-of-thought.

A contract declares the reasoning steps a model must take (order, gates, evidence,
required tools); the runner compiles it to a prompt, runs the model, *verifies*
the chain of thought, and re-prompts until it conforms. Passing traces export as
fine-tune data to bake a contract into a LoRA.

    from cotc import Contract, run, verify
    c = Contract.load("contracts/decision.json")
    res = run.run(c, "Choose a database for ...", provider="kimi")
    print(res.conformant, res.answer)
"""

from .contract import Contract, Step
from . import compile, verify, run, engine, tools, dataset

__all__ = ["Contract", "Step", "compile", "verify", "run", "engine",
           "tools", "dataset"]
__version__ = "0.1.0"
