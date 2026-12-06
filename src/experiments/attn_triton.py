"""Forward-only FlashAttention-2 in Triton (docs/SPEC.md section 1, registry key `triton`).

Adapted from Triton's tutorial 06-fused-attention, simplified: D=64 only, fixed 64x64 blocks,
pointer loads (no tensor descriptors/TMA), no autotuning, no warp specialisation, no FP8, no backward.
"""
import torch
import triton
import triton.language as tl

from experiments.common import ImplUnavailable

BLOCK = 64  # BLOCK_M == BLOCK_N
HEAD_D = 64

# MASK modes for _attn_inner
NO_MASK = tl.constexpr(0)
CAUSAL_DIAG = tl.constexpr(1)
COL_BOUNDARY = tl.constexpr(2)


@triton.jit
def _attn_inner(acc, l_i, m_i, q, K_base, V_base, stride_kt, stride_kd, stride_vt, stride_vd,
                offs_m, offs_n, offs_d, T, qk_scale, lo, hi,
                BLOCK_N: tl.constexpr, MASK: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = K_base + cols[:, None] * stride_kt + offs_d[None, :] * stride_kd
        v_ptrs = V_base + cols[:, None] * stride_vt + offs_d[None, :] * stride_vd
        if MASK == NO_MASK:
            # Block lies fully inside [0, T): plain loads.
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        else:
            # Diagonal or tail block may run past T: zero-fill out-of-range rows of K and V.
            in_range = cols[:, None] < T
            k = tl.load(k_ptrs, mask=in_range, other=0.0)
            v = tl.load(v_ptrs, mask=in_range, other=0.0)

        qk = tl.dot(q, tl.trans(k))  # (BLOCK_M, BLOCK_N) raw scores, fp32 accumulation
        if MASK == CAUSAL_DIAG:
            # Query i sees keys j <= i (diagonal included). For every row that gets stored (i < T) this
            # also hides every column >= T, so the diagonal mask doubles as the boundary mask.
            # -1e6 (not -inf) keeps the max finite, so no (-inf) - (-inf) = NaN.
            qk = qk * qk_scale + tl.where(offs_m[:, None] >= cols[None, :], 0.0, -1.0e6)
        elif MASK == COL_BOUNDARY:
            qk = qk * qk_scale + tl.where(cols[None, :] < T, 0.0, -1.0e6)
        else:
            qk = qk * qk_scale

        # --- online softmax, all in log2 units (see qk_scale in _attn_fwd) ---
        # New running max m: max of the old max and this block's row max.
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        # Unnormalised probabilities of this block, shifted by the new max so exp2 never overflows.
        p = tl.math.exp2(qk - m_new[:, None])
        # Correction factor exp(m_old - m_new) <= 1: everything accumulated so far was shifted by
        # m_old, and must now be shifted by m_new instead. It is 0 on the first block (m_old = -inf).
        alpha = tl.math.exp2(m_i - m_new)
        # Running sum l: rescale the old sum by alpha, then add this block's row sums.
        l_i = l_i * alpha + tl.sum(p, 1)
        # Rescale the accumulator by the same alpha, then add P @ V (P cast to fp16 for the
        # tensor-core dot, accumulation stays fp32).
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc)
        # Remember the max for the next block.
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(Q, K, V, O,
              stride_qb, stride_qh, stride_qt, stride_qd,
              stride_kb, stride_kh, stride_kt, stride_kd,
              stride_vb, stride_vh, stride_vt, stride_vd,
              stride_ob, stride_oh, stride_ot, stride_od,
              H, T, sm_scale,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_D: tl.constexpr, CAUSAL: tl.constexpr):
    start_m = tl.program_id(0)  # which BLOCK_M rows of queries
    off_hz = tl.program_id(1)   # which (batch, head)
    off_b = off_hz // H
    off_h = off_hz % H

    Q_base = Q + off_b * stride_qb + off_h * stride_qh
    K_base = K + off_b * stride_kb + off_h * stride_kh
    V_base = V + off_b * stride_vb + off_h * stride_vh
    O_base = O + off_b * stride_ob + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_D)
    row_ok = offs_m[:, None] < T

    # Q tile loaded once, stays in registers for the whole KV loop.
    q = tl.load(Q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=row_ok, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # running row max (log2 units)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                 # running row sum of exp
    acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)          # running unnormalised P @ V

    # softmax needs exp(s * sm_scale). exp2 is the native GPU instruction and exp(x) = 2^(x * log2(e)),
    # so fold log2(e) into the scale once and use exp2 everywhere; the max/sum are then in log2 units,
    # which cancels in the final division.
    qk_scale = sm_scale * 1.44269504

    if CAUSAL:
        # Off-diagonal blocks: every key < every query in this tile, so no mask. Blocks above the
        # diagonal are never visited: that skipping is the causal speed-up.
        lo = start_m * BLOCK_M
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K_base, V_base, stride_kt, stride_kd, stride_vt, stride_vd,
                                    offs_m, offs_n, offs_d, T, qk_scale, 0, lo, BLOCK_N, NO_MASK)
        # The diagonal block: element-wise causal mask.
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K_base, V_base, stride_kt, stride_kd, stride_vt, stride_vd,
                                    offs_m, offs_n, offs_d, T, qk_scale, lo, lo + BLOCK_M, BLOCK_N, CAUSAL_DIAG)
    else:
        # Full blocks, then (only if T % BLOCK_N != 0) one masked tail block.
        full = (T // BLOCK_N) * BLOCK_N
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K_base, V_base, stride_kt, stride_kd, stride_vt, stride_vd,
                                    offs_m, offs_n, offs_d, T, qk_scale, 0, full, BLOCK_N, NO_MASK)
        acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, K_base, V_base, stride_kt, stride_kd, stride_vt, stride_vd,
                                    offs_m, offs_n, offs_d, T, qk_scale, full, T, BLOCK_N, COL_BOUNDARY)

    # Final division by l: the softmax normalisation, deferred to the very end (FlashAttention-2).
    out = acc / l_i[:, None]
    tl.store(O_base + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
             out.to(O.dtype.element_ty), mask=row_ok)


def attention(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor:
    B, H, T, D = q.shape
    if D != HEAD_D:
        raise ImplUnavailable(f"head dim {D} unsupported (only 64)")
    o = torch.empty_like(q)
    grid = (triton.cdiv(T, BLOCK), B * H)
    _attn_fwd[grid](
        q, k, v, o,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        H, T, sm_scale,
        BLOCK_M=BLOCK, BLOCK_N=BLOCK, HEAD_D=HEAD_D, CAUSAL=bool(causal),
        num_warps=4, num_stages=2,
    )
    return o
