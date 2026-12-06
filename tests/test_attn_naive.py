import pytest
import torch

from experiments.attn_naive import attention
from experiments.common import make_qkv, reference_attention

SCALE = 0.125


@pytest.mark.cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T", [64, 128, 1000])
def test_matches_reference(T, causal):
    q, k, v = make_qkv(1, 2, T, 64, seed=0)
    out = attention(q, k, v, causal, SCALE)
    assert out.shape == q.shape and out.dtype == torch.float16
    torch.testing.assert_close(out.float(), reference_attention(q, k, v, causal, SCALE), atol=1e-2, rtol=0)


@pytest.mark.cuda
def test_causal_row0_is_v0():
    q, k, v = make_qkv(1, 2, 128, 64, seed=1)
    out = attention(q, k, v, True, SCALE)
    torch.testing.assert_close(out[..., 0, :], v[..., 0, :], atol=1e-3, rtol=0)
