"""Implementation registry (docs/SPEC.md section 2). Architect-owned.

Read IMPLS / IMPORT_ERRORS as module attributes at call time so tests can monkeypatch them.
"""
import importlib

SPECS = [
    ("naive", "experiments.attn_naive", "attention"),
    ("sdpa_flash", "experiments.attn_sdpa", "attention_flash"),
    ("sdpa_efficient", "experiments.attn_sdpa", "attention_efficient"),
    ("sdpa_math", "experiments.attn_sdpa", "attention_math"),
    ("triton", "experiments.attn_triton", "attention"),
]


def load(specs):
    impls, errors = {}, {}
    for key, module, func in specs:
        try:
            impls[key] = getattr(importlib.import_module(module), func)
        except Exception as e:
            lines = f"{type(e).__name__}: {e}".splitlines()
            errors[key] = (lines[0] if lines else type(e).__name__)[:200]
    return impls, errors


IMPLS, IMPORT_ERRORS = load(SPECS)
