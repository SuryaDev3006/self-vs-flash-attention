# Task: triton worker

## Goal
A forward-only FlashAttention-2 kernel in Triton, exposed as `experiments.attn_triton.attention` (registry key `triton`, SPEC §1).

## Files you own
`src/experiments/attn_triton.py`, `tests/test_attn_triton.py`, `docs/notes/triton.md`.

## Files you may read
`CLAUDE.md`, `docs/SPEC.md`, `src/experiments/common.py`, `src/experiments/registry.py`, `tests/conftest.py`, `pyproject.toml`,
and Triton's official tutorial 06-fused-attention (online).

## Build
Adapt the tutorial, kept simple:
- **Shapes and precision:**
  - D == 64 only; otherwise `raise ImplUnavailable(f"head dim {D} unsupported (only 64)")`;
  - fp16 inputs, fp32 accumulation;
  - BLOCK_M = BLOCK_N = 64;
  - grid = (cdiv(T, BLOCK_M), B·H).
- **Any T:** mask the last block when T isn't a multiple of 64.
- **Causal:** iterate only over KV blocks at or below the diagonal (that skipping is the causal speed-up), and apply the
  element mask only on the diagonal block.
- **Leave out:** backward pass, FP8, TMA or tensor descriptors, warp specialisation, autotuning.
- **Launch settings:** start with num_warps=4, num_stages=2. If Triton reports "out of resources", lower num_stages first
  and record that in the notes.
- **Comment the online-softmax update line by line:**
  - the running max m;
  - the running sum l;
  - rescaling the accumulator and l by exp(m_old − m_new) when the max grows;
  - the final division by l;
  - if exp2 is used, why sm_scale is multiplied by log₂e.
- Allocate the output with `torch.empty_like(q)` and pass strides explicitly.

## Required tests (all marked `cuda`)
- Matches `reference_attention` with atol 1e-2 at T ∈ {64, 128, 1000}, causal and non-causal, B=1, H=2, D=64
  (T=1000 checks the boundary masking).
- With causal=True, output row 0 equals `v[..., 0, :]` (atol 1e-3): the diagonal is included.
- D=32 raises `ImplUnavailable`.

## Smoke command (< 30 s, first JIT compile included)
`C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_attn_triton.py -q`

## Must not
- benchmark;
- edit bench or registry code;
- fall back to PyTorch inside `attention`;
- catch an `import triton` failure (the registry records it);
- touch files you don't own.

Not a bug: losing to the other implementations at small T (launch overhead).

## Definition of done
The CLAUDE.md "Done". `docs/notes/triton.md` also records what came from the tutorial and what changed,
the final num_warps and num_stages, and anything surprising.
