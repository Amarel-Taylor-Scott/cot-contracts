"""Compile a contract into the system prompt that elicits a checkable CoT.

The model is told to emit its reasoning as labeled ``[[section]]`` blocks in the
exact contract order, ending with ``[[answer]]``. That structure is what makes
the chain of thought verifiable — the verifier parses the markers and checks each
clause. The prompt states every requirement explicitly (order, gates, list sizes,
required content) so a compliant model can satisfy the contract in one pass.
"""

from __future__ import annotations

from .contract import Contract, ANSWER_KEY


def system_prompt(contract: Contract) -> str:
    lines = [
        "You must reason under a CHAIN-OF-THOUGHT CONTRACT. Structure your entire "
        "response as labeled sections using EXACTLY these markers, in this order, "
        "each on its own line:",
        "",
    ]
    for i, s in enumerate(contract.steps, 1):
        req = []
        if s.min_items:
            req.append(f"at least {s.min_items} items (one per line, '- ' bullets)")
        if s.min_chars:
            req.append(f"≥{s.min_chars} characters of real content")
        if s.must_include:
            req.append("must mention: " + ", ".join(s.must_include))
        suffix = f"  [{'; '.join(req)}]" if req else ""
        gate = "  (GATE: do not write the answer until this is done)" if s.gate else ""
        lines.append(f"[[{s.key}]]  — {s.instruction}{suffix}{gate}")
    lines.append(f"[[{ANSWER_KEY}]]  — {contract.answer_instruction}")
    lines += [
        "",
        "Rules:",
        "- Emit every section above, in order, even if a section is brief.",
        f"- The [[{ANSWER_KEY}]] section MUST come last; do NOT state conclusions "
        "before it." if contract.answer_last else "- End with the answer.",
    ]
    if contract.gates():
        lines.append("- Do not answer until these gating steps are complete: "
                     + ", ".join(contract.gates()) + ".")
    if contract.required_tools:
        lines.append("- You must actually use these tools during reasoning: "
                     + ", ".join(contract.required_tools) + ".")
    lines += [
        "- Each section's content goes on the lines AFTER its marker.",
        "- If you cannot satisfy a required step, say so explicitly in that "
        "section rather than skipping it.",
    ]
    return "\n".join(lines)


def feedback_prompt(violations: list[str]) -> str:
    """Re-prompt text when a response violated the contract."""
    return ("Your previous response VIOLATED the chain-of-thought contract:\n"
            + "\n".join(f"  - {v}" for v in violations)
            + "\n\nRedo your entire response, satisfying EVERY requirement and "
              "using the exact [[section]] markers in order. Do not omit any "
              "required section.")
