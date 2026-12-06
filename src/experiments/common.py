"""Shared contract helpers (docs/SPEC.md section 3). Architect-owned."""
import statistics

import torch


class ImplUnavailable(Exception):
    """An attention implementation cannot run on this build, GPU or shape."""


def make_qkv(B, H, T, D, seed, device="cuda", dtype=torch.float16):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return tuple(
        torch.randn((B, H, T, D), generator=g, device=device, dtype=dtype)
        for _ in range(3)
    )


def reference_attention(q, k, v, causal, sm_scale):
    """Plain float32 attention: the single ground truth for correctness checks."""
    s = (q.float() @ k.float().transpose(-2, -1)) * sm_scale
    if causal:
        T = q.shape[-2]
        above = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        s = s.masked_fill(above, float("-inf"))
    return torch.softmax(s, dim=-1) @ v.float()


def attention_flops(B, H, T, D, causal):
    f = 4 * B * H * T * T * D
    return f // 2 if causal else f


def naive_bytes(B, H, T, D):
    return 2 * (4 * B * H * T * D + 4 * B * H * T * T)


def flash_bytes_ideal(B, H, T, D):
    return 2 * 4 * B * H * T * D


def time_ms(fn, warmup=5, reps=20):
    """Median ms of `reps` calls, each timed with its own CUDA event pair."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    pairs = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    return float(statistics.median(s.elapsed_time(e) for s, e in pairs))
