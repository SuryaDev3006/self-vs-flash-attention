import pytest
import torch

from experiments.common import ImplUnavailable, make_qkv, reference_attention

SM_SCALE = 0.125


@pytest.mark.cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("T", [1, 64, 65, 128, 1000])
def test_matches_reference(T, causal):
    from experiments.attn_triton import attention
    q, k, v = make_qkv(1, 2, T, 64, seed=0)
    out = attention(q, k, v, causal, SM_SCALE)
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out.float(), reference_attention(q, k, v, causal, SM_SCALE), atol=1e-2, rtol=0)


@pytest.mark.cuda
def test_causal_row0_is_v0():
    from experiments.attn_triton import attention
    q, k, v = make_qkv(1, 2, 128, 64, seed=0)
    out = attention(q, k, v, True, SM_SCALE)
    torch.testing.assert_close(out[..., 0, :].float(), v[..., 0, :].float(), atol=1e-3, rtol=0)


@pytest.mark.cuda
def test_d32_unavailable():
    from experiments.attn_triton import attention
    q, k, v = make_qkv(1, 2, 64, 32, seed=0)
    with pytest.raises(ImplUnavailable):
        attention(q, k, v, False, SM_SCALE)
