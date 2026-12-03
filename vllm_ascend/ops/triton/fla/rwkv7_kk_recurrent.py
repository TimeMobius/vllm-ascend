# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused RWKV7 prefill kernel: ``kk_pre`` normalisation + recurrent scan.

A prefill layer currently runs two device kernels for the same token-head rows:

1. ``rwkv7_kk_pre`` streams ``k``/``a`` once and writes ``k_adj`` and ``kk`` to
   HBM (two fp32 buffers), then
2. ``fused_recurrent_rwkv7`` reads both buffers back and walks the sequence.

Everything ``kk_pre`` computes is a per-(token, head) function of tensors the
recurrent scan already streams -- ``k`` and ``a`` are loaded there anyway -- and
``k_k``/``k_a`` are per-head constants (64 floats) that stay in registers for the
whole scan.  Folding the normalisation into the scan therefore removes one
launch and a full fp32 round trip of ``k_adj``/``kk``.

``k_adj`` is still materialised (the ValueNorm epilogue's recurrent correction
consumes it), but it is now a pure side output of the scan, computed from the
same in-register fp32 values the scan itself uses.

Numerically this is an identity, not an approximation: the loads, the fp32
expression for ``k_adj`` and the 64-lane reduction for the L2 norm are the ones
``rwkv7_kk_pre`` performs, and the reduction is over the same contiguous 64
lanes, so the results are bitwise identical (see
``tests/ut/ops/test_rwkv7_kk_recurrent.py``).
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.fla.rwkv7_kk_pre_token_head import (
    select_token_head_tile,
)

__all__ = [
    "rwkv7_kk_recurrent_available",
    "rwkv7_kk_recurrent_fused",
    "rwkv7_kk_recurrent_matches_kk_pre",
]

if HAS_TRITON:

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
            "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
            "STORE_CHECKPOINT_STATE": lambda args: args["hc"] is not None,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T", "eps"])
    def rwkv7_kk_recurrent_fwd_kernel(
        r,
        w,
        k_raw,
        v,
        a,
        k_k,
        k_a,
        r_k,
        o,
        k_adj_out,
        kk_out,
        corr_out,
        h0,
        ht,
        checkpoint_positions,
        checkpoint_offsets,
        hc,
        cu_seqlens,
        scale,
        eps,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        WRITE_PRE: tl.constexpr,
        WRITE_CORR: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        STORE_CHECKPOINT_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        SCALE_ONE: tl.constexpr,
        EPS_DEFAULT: tl.constexpr,
    ):
        """One program per (value block, sequence * head).

        ``kk`` and ``k_adj`` are produced in-register for the scan and stored
        for the epilogue, which keeps the two-kernel dataflow but not its
        memory traffic.
        """
        i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        i_n, i_h = i_nh // H, i_nh % H

        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = eos - bos
        else:
            bos, eos = i_n * T, i_n * T + T

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        p_r = r + bos * H * K + i_h * K + o_k
        p_w = w + bos * H * K + i_h * K + o_k
        p_k = k_raw + bos * H * K + i_h * K + o_k
        p_v = v + bos * H * V + i_h * V + o_v
        p_a = a + bos * H * K + i_h * K + o_k
        p_o = o + bos * H * V + i_h * V + o_v
        p_k_adj = k_adj_out + bos * H * K + i_h * K + o_k
        p_kk = kk_out + bos * H * K + i_h * K + o_k
        p_corr = corr_out + bos * H + i_h

        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]
        b_h = tl.zeros([BK, BV], dtype=tl.float32)

        # Per-head modulation weights: loop invariant, one 64-lane load each.
        b_k_k = tl.load(k_k + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_k_a = tl.load(k_a + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        if WRITE_CORR:
            b_r_k = tl.load(r_k + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        # Every value block of a head computes the same k_adj/kk, so only the
        # first one writes them out.
        write_mask = (i_v == 0) & mask_k

        if USE_INITIAL_STATE:
            p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

        if STORE_CHECKPOINT_STATE:
            checkpoint_idx = tl.load(checkpoint_offsets + i_n).to(tl.int64)
            checkpoint_end = tl.load(checkpoint_offsets + i_n + 1).to(tl.int64)
            has_checkpoint = checkpoint_idx < checkpoint_end
            checkpoint_pos = tl.load(
                checkpoint_positions + checkpoint_idx,
                mask=has_checkpoint,
                other=0,
            ).to(tl.int64)

        for t in range(0, T):
            if SCALE_ONE:
                # ``scale`` is the model's 1.0: dropping the multiply removes a
                # lane-wise vector op (and its sync) from every token.  We only
                # take this path when the caller's ``scale`` is exactly 1.0, so
                # ``x * 1.0 == x`` bitwise.
                b_r = tl.load(p_r, mask=mask_k, other=0).to(tl.float32)
            else:
                b_r = tl.load(p_r, mask=mask_k, other=0).to(tl.float32) * scale
            b_w = tl.load(p_w, mask=mask_k, other=0).to(tl.float32)
            b_k_raw = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            b_a = tl.load(p_a, mask=mask_k, other=0).to(tl.float32)

            # --- rwkv7_kk_pre, evaluated in-register ---
            b_kk_raw = b_k_raw * b_k_k
            if EPS_DEFAULT:
                # Same value, but a literal keeps the ``eps`` add off the
                # scalar-operand path; the default is what ``kk_pre`` uses.
                b_rstd = tl.rsqrt(tl.sum(b_kk_raw * b_kk_raw, axis=0) + 1e-12)
            else:
                b_rstd = tl.rsqrt(tl.sum(b_kk_raw * b_kk_raw, axis=0) + eps)
            b_kk = b_kk_raw * b_rstd
            b_k = b_k_raw * (1.0 + (b_a - 1.0) * b_k_a)
            if WRITE_PRE:
                tl.store(p_k_adj, b_k, mask=write_mask)
                tl.store(p_kk, b_kk, mask=write_mask)
            if WRITE_CORR:
                # sum(r * k_adj * r_k) for the epilogue: the exact fp32 product
                # and 64-lane reduction order the epilogue performs.
                tl.store(
                    p_corr,
                    tl.sum(b_r * b_k * b_r_k, axis=0),
                    mask=(i_v == 0),
                )

            # --- recurrent scan (identical to fused_recurrent_rwkv7) ---
            b_act_a = -b_kk
            b_b = b_kk * b_a

            b_h = (
                tl.exp(b_w)[:, None] * b_h
                + b_b[:, None] * tl.sum(b_act_a[:, None] * b_h, 0)[None, :]
            )
            b_h += b_k[:, None] * b_v[None, :]
            b_o = tl.sum(b_h * b_r[:, None], 0)

            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

            if STORE_CHECKPOINT_STATE:
                should_store = has_checkpoint & (t == checkpoint_pos)
                safe_checkpoint_idx = tl.where(has_checkpoint, checkpoint_idx, 0)
                p_hc = hc + (safe_checkpoint_idx * H + i_h) * K * V + o_k[:, None] * V + o_v
                tl.store(
                    p_hc,
                    b_h.to(p_hc.dtype.element_ty),
                    mask=mask_h & should_store,
                )
                checkpoint_idx += should_store.to(tl.int64)
                has_checkpoint = checkpoint_idx < checkpoint_end
                checkpoint_pos = tl.load(
                    checkpoint_positions + checkpoint_idx,
                    mask=has_checkpoint,
                    other=checkpoint_pos,
                ).to(tl.int64)

            p_r += H * K
            p_w += H * K
            p_k += H * K
            p_v += H * V
            p_a += H * K
            p_k_adj += H * K
            p_kk += H * K
            p_corr += H
            p_o += H * V

        if STORE_FINAL_STATE:
            p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def rwkv7_kk_recurrent_matches_kk_pre(
    num_tokens: int, num_heads: int, head_dim: int
) -> bool:
    """Whether the fused scan reproduces ``rwkv7_kk_pre`` bit for bit.

    ``rwkv7_kk_pre`` has two implementations: the legacy one-row grid-stride
    kernel, and a token-head tiled kernel used for ``head_dim == 64`` with 8/16/
    32/64 local heads.  Only the legacy one sums a row's 64 lanes in the order
    this scan uses; the tiled variant lowers the same sum with a different tree
    and moves the last bit of ``kk`` by ~1 ulp.  Fusing only where the two agree
    exactly keeps the rewrite bit-exact; the tiled shapes keep the two-kernel
    form, which is what every non-TP1 deployment gets.
    """
    return select_token_head_tile(num_tokens, num_heads, head_dim) is None


def rwkv7_kk_recurrent_available() -> bool:
    """Check if triton-ascend is available and can run the fused scan."""
    return HAS_TRITON and torch.npu.is_available()


def rwkv7_kk_recurrent_fused(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    *,
    r_k: torch.Tensor | None = None,
    eps: float = 1e-12,
    scale: float = 1.0,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    output_checkpoint_states: bool = False,
    write_pre: bool = True,
    k_adj_out: torch.Tensor | None = None,
    kk_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``rwkv7_kk_pre`` followed by ``fused_recurrent_rwkv7`` in one launch.

    Takes the *raw* key/gate tensors (``k``, ``a``, ``k_k``, ``k_a``) instead of
    the ``k_adj``/``kk`` buffers, and returns them as extra side outputs so the
    epilogue keeps consuming exactly what it consumed before.

    Args:
        r: [B, T, H, K] reception gate.
        w: [B, T, H, K] forget gate (log space).
        k: [B, T, H, K] raw key (any float dtype; upcast in-register).
        v: [B, T, H, V] value.
        a: [B, T, H, K] activation gate (same dtype as ``k``).
        k_k: [H, K] fp32 key modulation weight.
        k_a: [H, K] fp32 activation modulation weight.
        r_k: [H, K] fp32 recurrent-correction weight; when given, the scan also
            emits the epilogue's ``correction_scale`` (see ``corr_scale``).
        eps: L2-normalisation epsilon (``rwkv7_kk_pre`` uses 1e-12).
        write_pre: materialise ``k_adj``/``kk`` for the epilogue.
        k_adj_out: optional buffer for ``k_adj`` (allocated when omitted).
        kk_out: optional buffer for ``kk`` (allocated when omitted).

    Returns:
        (output, final_state, checkpoint_states, k_adj, kk, corr_scale)
    """
    if r.ndim != 4:
        raise ValueError(f"`r` must be 4D, got {r.ndim}.")
    if cu_seqlens is not None and r.shape[0] != 1:
        raise ValueError("When `cu_seqlens` is provided, the batch size must be 1.")
    if k.shape != a.shape:
        raise ValueError(f"`k` and `a` must match, got {k.shape} and {a.shape}.")
    if k.shape[2:] != k_k.shape or k_k.shape != k_a.shape:
        raise ValueError(
            f"`k_k`/`k_a` must match the head layout of `k`, got {k.shape[2:]} and {k_k.shape}."
        )
    if output_checkpoint_states and (
        checkpoint_positions is None or checkpoint_offsets is None
    ):
        raise ValueError(
            "`checkpoint_positions` and `checkpoint_offsets` are required "
            "when `output_checkpoint_states=True`."
        )

    B, T, H, K = r.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else int(cu_seqlens.numel() - 1)

    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 64)

    o = torch.empty_like(v)
    pre_dtype = torch.result_type(k, k_k)
    k_adj = (
        k_adj_out
        if k_adj_out is not None
        else torch.empty_like(k, dtype=pre_dtype)
    )
    kk = kk_out if kk_out is not None else torch.empty_like(k, dtype=pre_dtype)
    corr_scale = None
    if r_k is not None:
        corr_scale = torch.empty((B * T * H,), device=r.device, dtype=torch.float32)

    h0 = initial_state
    ht = None
    if output_final_state:
        if initial_state is None:
            h0 = r.new_zeros((N, H, K, V), dtype=torch.float32)
        ht = r.new_empty((N, H, K, V), dtype=torch.float32)

    hc = None
    if output_checkpoint_states:
        # ``checkpoint_positions.numel()`` is the host-side checkpoint count;
        # reading ``checkpoint_offsets[-1]`` would sync the device every layer.
        hc = r.new_empty((checkpoint_positions.numel(), H, K, V), dtype=torch.float32)

    grid = (triton.cdiv(V, BV), N * H)
    rwkv7_kk_recurrent_fwd_kernel[grid](
        r.contiguous(),
        w.contiguous(),
        k.contiguous(),
        v.contiguous(),
        a.contiguous(),
        k_k.contiguous(),
        k_a.contiguous(),
        r_k if r_k is not None else k_k,
        o,
        k_adj,
        kk,
        corr_scale if corr_scale is not None else kk,
        h0,
        ht,
        checkpoint_positions,
        checkpoint_offsets,
        hc,
        cu_seqlens,
        scale,
        eps,
        T,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        WRITE_PRE=write_pre,
        WRITE_CORR=r_k is not None,
        # Specialise the two scalar operands that are constant in every serving
        # call: ``scale`` is 1.0 and ``eps`` is the ``kk_pre`` default, and both
        # cost a scalar-operand vector op per token when left dynamic.
        SCALE_ONE=scale == 1.0,
        EPS_DEFAULT=eps == 1e-12,
        num_warps=4,
        num_stages=3,
    )
    return o, ht, hc, k_adj, kk, corr_scale
