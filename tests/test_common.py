import math

import pytest
import torch

from experiments.common import (
    ImplUnavailable,
    attention_flops,
    flash_bytes_ideal,
    make_qkv,
    naive_bytes,
    reference_attention,
    time_ms,
)


def test_formulas_by_hand():
    # 4*B*H*T^2*D = 4*1*1*4*2
    assert attention_flops(1, 1, 2, 2, False) == 32
    assert attention_flops(1, 1, 2, 2, True) == 16
    assert attention_flops(1, 8, 1024, 64, False) == 2147483648
    # 2*(4*B*H*T*D + 4*B*H*T^2) = 2*(16 + 16)
    assert naive_bytes(1, 1, 2, 2) == 64
    # 2*4*B*H*T*D = 2*16
    assert flash_bytes_ideal(1, 1, 2, 2) == 32


def test_impl_unavailable_is_exception():
    assert issubclass(ImplUnavailable, Exception)


def _check_make_qkv(device):
    a = make_qkv(1, 2, 8, 4, seed=0, device=device)
    b = make_qkv(1, 2, 8, 4, seed=0, device=device)
    c = make_qkv(1, 2, 8, 4, seed=1, device=device)
    for x, y, z in zip(a, b, c):
        assert x.shape == (1, 2, 8, 4)
        assert x.dtype == torch.float16
        assert x.is_contiguous()
        assert x.device.type == device
        assert torch.equal(x, y)
        assert not torch.equal(x, z)
    assert not torch.equal(a[0], a[1])  # q, k, v are distinct draws


def test_make_qkv_cpu():
    _check_make_qkv("cpu")


@pytest.mark.cuda
def test_make_qkv_cuda():
    _check_make_qkv("cuda")


@pytest.mark.cuda
def test_time_ms_positive_float():
    x = torch.randn(256, 256, device="cuda")
    ms = time_ms(lambda: x @ x, warmup=1, reps=3)
    assert isinstance(ms, float) and ms > 0


def test_reference_attention_2x2_by_hand():
    q = torch.eye(2).reshape(1, 1, 2, 2)
    k = torch.eye(2).reshape(1, 1, 2, 2)
    v = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).reshape(1, 1, 2, 2)
    e = math.e
    v0, v1 = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
    # S = I: row 0 weights [e, 1]/(e+1), row 1 weights [1, e]/(e+1)
    row0 = (e * v0 + v1) / (1 + e)
    row1 = (v0 + e * v1) / (1 + e)

    out = reference_attention(q.half(), k.half(), v.half(), causal=False, sm_scale=1.0)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out[0, 0], torch.stack([row0, row1]))

    out_c = reference_attention(q, k, v, causal=True, sm_scale=1.0)
    torch.testing.assert_close(out_c[0, 0], torch.stack([v0, row1]))
