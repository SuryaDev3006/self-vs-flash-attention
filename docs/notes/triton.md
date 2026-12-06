# triton worker notes

## What I built
- `src/experiments/attn_triton.py`: `attention(q, k, v, causal, sm_scale)`, a forward-only FlashAttention-2 kernel
  (registry key `triton`). One program handles 64 query rows of one (batch, head); grid = (cdiv(T, 64), B·H).
  fp16 in and out, fp32 accumulation, `torch.empty_like(q)` output, all 16 strides (q, k, v, o) passed explicitly.
- `tests/test_attn_triton.py`: 12 tests, all `cuda`: matches `reference_attention` (atol 1e-2) at T ∈ {1, 64, 65, 128, 1000} ×
  causal/non-causal with B=1, H=2, D=64; causal row 0 == `v[..., 0, :]` (atol 1e-3); D=32 raises `ImplUnavailable`.
  - T=1000 checks the **loop bounds**, i.e. that the tail block is visited at all. It does **not** check the tail score mask:
    without that mask the error at T=1000 is only 3.2e-3, under the tolerance.
  - T=1 and T=65 (non-causal) check the **tail score mask** (`COL_BOUNDARY`). There, a few valid columns compete with many
    zero-filled ones, so a missing mask is large (3.4 at T=1, 0.30 at T=65).

## From the tutorial (06-fused-attention) vs changed
Kept: one Q tile per program kept in registers, the online softmax in log2 units with `exp2`, the separate passes for
"off-diagonal" and "diagonal" blocks (the tutorial's STAGE 1 / STAGE 2), the `-1.0e6` additive mask, and the deferred `acc / l`.
Changed or removed:
- Pointer arithmetic with explicit strides instead of tensor descriptors / TMA / block pointers.
- Fixed BLOCK_M = BLOCK_N = 64, HEAD_D = 64; no autotune, no warp specialisation, no FP8, no backward
  (and so no logsumexp `M` buffer).
- Added T-boundary handling (the tutorial assumes T is a multiple of the block size). The inner loop takes a constexpr
  `MASK` mode: `NO_MASK` (plain loads), `CAUSAL_DIAG` and `COL_BOUNDARY` (masked K/V loads with zero fill, plus a score mask).
  - Non-causal: full blocks `[0, T//64·64)` without masks, then the tail `[T//64·64, T)` with `COL_BOUNDARY`. When T is a multiple
    of 64 (every sweep T) the tail loop runs 0 times, so the benchmarked path has no masking cost.
  - Causal: blocks `[0, start_m·64)` without masks, then the diagonal block with `CAUSAL_DIAG`. Blocks above the
    diagonal are never visited.
- `l_i` starts at 0 (the tutorial uses 1.0). This is safe because `alpha = exp2(-inf − m) = 0` on the first block.

## Decisions SPEC didn't cover
- **The causal diagonal mask also handles the T boundary.** Every stored row i < T only sees columns j ≤ i < T, so causal mode
  needs no separate column mask; only the K/V loads are masked. Rows ≥ T compute finite junk (q zero-filled) and are not stored.
- No dtype or contiguity check: SPEC §1 guarantees fp16 contiguous CUDA inputs. Strides are passed anyway, so non-contiguous
  inputs would still be correct.
- The mask value is `-1.0e6`, not `-inf`, so the row max stays finite and avoids `-inf − -inf = NaN`.
- Mask-mode constants are module-level `tl.constexpr`. Triton refuses plain-int globals inside `@triton.jit`.

## Launch settings
- Final values: num_warps=4, num_stages=2 (the brief's starting values). No "out of resources" error, so no fallback was needed.

## Deviations
None from SPEC or the brief.

## Known limits
- D = 64 only (anything else → `ImplUnavailable`). fp16 only (not checked; SPEC guarantees it).
- Slower than SDPA at small T: launch overhead, and the first call per (CAUSAL, T-specialisation) pays the JIT compile cost.
  Triton specialises the int T on divisibility by 16, so T=1000 and T=1024 compile separately. `time_ms` warmup absorbs this.
- Offsets are int32. The largest sweep tensor (1·8·32768·64 ≈ 16.8 M elements) is far below 2^31.
- Not tuned: no autotuning, and no tuning of block sizes or stages for sm_89.

## Surprises
- Compiling is fast on triton-windows 3.6.0: the whole test file took 3.9 s on a cold cache (6.9 s wall time including the
  pytest start), well under the 30 s budget.
- Mutation check: changing `>=` to `>` in the causal mask fails 4 tests (including row 0 == v0), and dropping the tail block
  fails T=1000 non-causal. The tests catch both bugs.
- The first tests missed a tail-mask bug (spec-review found it): replacing the `COL_BOUNDARY` score mask with `0.0` passed at
  T=1000. With T=1 and T=65 added, that mutation fails `[1-False]` and `[65-False]`.

## Environment it was tested on
torch 2.10.0+cu128, triton-windows 3.6.0, RTX 4050 Laptop GPU (sm_89).

## Commands
```
C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_attn_triton.py -q   # smoke, ~4 s
C:/Python/Experiments/.venv/Scripts/python.exe -m pytest -q                             # whole suite
PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -c "from experiments import registry; print(registry.IMPORT_ERRORS.get('triton'))"  # → None
```
