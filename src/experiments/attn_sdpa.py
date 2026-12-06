"""PyTorch SDPA pinned to exactly one backend each; never falls back to another."""
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.common import ImplUnavailable

# Warnings about the backends we disabled on purpose are noise, not the reason.
_NOISE = ("not used because:", "has been runtime disabled.")


def _reason(caught, err):
    lines = []
    for w in caught:
        msg = str(w.message).split(" (Triggered internally")[0].strip()
        if msg and not msg.endswith(_NOISE) and msg not in lines:
            lines.append(msg)
    return "; ".join(lines) or str(err)


def _run(backend, q, k, v, causal, sm_scale):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)
        except RuntimeError as e:
            if "No available kernel" not in str(e):
                raise
            reason = _reason(caught, e)
    raise ImplUnavailable(reason)


def attention_flash(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor:
    return _run(SDPBackend.FLASH_ATTENTION, q, k, v, causal, sm_scale)


def attention_efficient(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor:
    return _run(SDPBackend.EFFICIENT_ATTENTION, q, k, v, causal, sm_scale)


def attention_math(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor:
    return _run(SDPBackend.MATH, q, k, v, causal, sm_scale)
