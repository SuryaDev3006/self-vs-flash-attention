import pytest
import torch

from experiments import attn_sdpa
from experiments.common import ImplUnavailable, make_qkv, reference_attention

SCALE = 0.125
WORKING = [attn_sdpa.attention_math, attn_sdpa.attention_efficient]


@pytest.mark.cuda
@pytest.mark.parametrize("fn", WORKING, ids=lambda f: f.__name__)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T", [64, 128, 1000])
def test_matches_reference(fn, T, causal):
    q, k, v = make_qkv(1, 2, T, 64, seed=0)
    out = fn(q, k, v, causal, SCALE)
    assert out.shape == q.shape and out.dtype == torch.float16
    torch.testing.assert_close(out.float(), reference_attention(q, k, v, causal, SCALE), atol=1e-2, rtol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("fn", WORKING, ids=lambda f: f.__name__)
def test_causal_row0_is_v0(fn):
    q, k, v = make_qkv(1, 2, 128, 64, seed=1)
    out = fn(q, k, v, True, SCALE)
    torch.testing.assert_close(out[..., 0, :], v[..., 0, :], atol=1e-3, rtol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("causal", [False, True])
def test_flash_matches_or_unavailable(causal):
    q, k, v = make_qkv(1, 2, 128, 64, seed=0)
    try:
        out = attn_sdpa.attention_flash(q, k, v, causal, SCALE)
    except ImplUnavailable as e:
        assert str(e)  # a reason, not an empty message
        return
    torch.testing.assert_close(out.float(), reference_attention(q, k, v, causal, SCALE), atol=1e-2, rtol=0)


def _raise(msg):
    def f(*args, **kwargs):
        raise RuntimeError(msg)
    return f


@pytest.mark.cuda
def test_no_kernel_becomes_unavailable(monkeypatch):
    monkeypatch.setattr(attn_sdpa.F, "scaled_dot_product_attention", _raise("No available kernel. Aborting execution."))
    q, k, v = make_qkv(1, 1, 64, 64, seed=0)
    with pytest.raises(ImplUnavailable):
        attn_sdpa.attention_math(q, k, v, False, SCALE)


@pytest.mark.cuda
def test_other_runtime_error_propagates(monkeypatch):
    monkeypatch.setattr(attn_sdpa.F, "scaled_dot_product_attention", _raise("something else"))
    q, k, v = make_qkv(1, 1, 64, 64, seed=0)
    with pytest.raises(RuntimeError, match="something else"):
        attn_sdpa.attention_math(q, k, v, False, SCALE)
