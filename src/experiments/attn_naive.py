"""Naive attention: materialises the full T x T score and probability matrices in fp16."""
import torch


def attention(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor:
    s = (q @ k.transpose(-2, -1)) * sm_scale
    if causal:
        T = q.shape[-2]
        above = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        s = s.masked_fill(above, float("-inf"))
    return torch.softmax(s, dim=-1) @ v
