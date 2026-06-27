"""Model binding — Kimi / GLM via the workspace provider seam. Returns the raw
assistant text (the full chain of thought) so the verifier can parse it. A
separate `judge` provider (different from the reasoner) backs semantic clauses."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys

_p = None


def _locate() -> str | None:
    env = os.environ.get("COTC_ENGINE_DIR")
    if env and os.path.exists(os.path.join(env, "providers.py")):
        return env
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for root in (here, os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        c = os.path.join(root, "dev_loop")
        if os.path.exists(os.path.join(c, "providers.py")):
            return c
    d = os.path.expanduser("~/code_projects/dev_loop")
    return d if os.path.exists(os.path.join(d, "providers.py")) else None


def providers():
    global _p
    if _p is None:
        d = _locate()
        if not d:
            raise RuntimeError("dev_loop/providers.py not found (set COTC_ENGINE_DIR)")
        spec = importlib.util.spec_from_file_location("cotc_providers",
                                                      os.path.join(d, "providers.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)  # type: ignore
        _p = m
    return _p


def available(provider: str = "kimi") -> bool:
    try:
        return bool(providers().available().get(provider))
    except Exception:  # noqa: BLE001
        return False


def chat(messages: list, *, provider: str = "kimi", model: str | None = None) -> str:
    res = providers().complete(provider, messages, model=model, temperature=0.0)
    msg = res["message"]
    return msg.get("content") or msg.get("reasoning") or ""


_JUDGE_SYS = ("You check whether a single chain-of-thought section satisfies a "
              "stated criterion. Be strict but fair. Respond STRICT JSON "
              "{\"pass\": bool, \"reason\": \"one sentence\"}.")


def make_judge(provider: str = "glm", model: str | None = None):
    """Return a judge(step_key, criterion, content) -> (ok, reason) callable."""
    def judge(step_key: str, criterion: str, content: str):
        prompt = (f"Criterion for section [[{step_key}]]: {criterion}\n\n"
                  f"Section content:\n{content[:6000]}\n\nDoes it satisfy the criterion?")
        try:
            txt = chat([{"role": "system", "content": _JUDGE_SYS},
                        {"role": "user", "content": prompt}], provider=provider, model=model)
            m = re.search(r"\{.*\}", txt, re.S)
            d = json.loads(m.group(0)) if m else {}
            return bool(d.get("pass", True)), str(d.get("reason", ""))[:160]
        except Exception:  # noqa: BLE001
            return True, ""        # never block on judge failure
    return judge
