# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused decode-step kernel: RWKV7 recurrent update + output epilogue.

``forward_decode_batch_with_cache`` currently runs two kernels per layer:

1. ``rwkv7_recurrent_t1_cache_fwd_grouped_kernel`` updates the 64x64 FP32 state
   in the mamba cache and writes ``reduce_out = [B, H, V]`` (FP32) to HBM.
2. ``rwkv7_lnx_rkvres_xg`` re-reads that buffer and applies GroupNorm +
   recurrent correction + gating, writing ``[B, H*V]`` in the hidden dtype.

Both kernels are keyed by exactly one ``(batch, head)`` pair, and every extra
input the epilogue needs (``r``, ``k``, ``v``) is already loaded by the
recurrent kernel, so the whole chain fits in one program: the FP32 recurrent
output never leaves registers. That removes one launch per layer plus a 1.3 MB
FP32 round trip at B=128, which measured 4.6 ms of the 30 ms decode step.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

__all__ = [
    "rwkv7_recurrent_epilogue_fused",
    "rwkv7_recurrent_epilogue_kk_fused",
]

if HAS_TRITON:

    @triton.jit(do_not_specialize=["eps", "kk_eps"])
    def rwkv7_recurrent_epilogue_fused_kernel(
        cache_ptr,
        slot_ids_ptr,
        has_init_ptr,
        w_ptr,
        kk_ptr,
        a_ptr,
        k_ptr,
        k_raw_ptr,
        k_k_ptr,
        k_a_ptr,
        v_ptr,
        r_ptr,
        r_k_ptr,
        nw_ptr,
        nb_ptr,
        g_ptr,
        out_ptr,
        B,
        SLOT_STRIDE,
        H: tl.constexpr,
        D: tl.constexpr,
        V: tl.constexpr,
        FOLD_FROM_NS: tl.constexpr,
        FUSE_KK_PRE: tl.constexpr,
        eps,
        kk_eps,
    ):
        """One program per (batch, head): state update, reduce, group norm, gate.

        ``slot_id < 0`` lanes (batch padding of a captured decode graph) mirror
        the two-kernel path exactly: the state row is left untouched and the
        ``[V]`` reduction input is zero, so the epilogue sees the zeros the
        standalone kernel writes.
        """
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        slot_id = tl.load(slot_ids_ptr + batch_idx).to(tl.int64)
        valid = slot_id >= 0

        d_offsets = tl.arange(0, D)[:, None]
        v_offsets = tl.arange(0, V)
        row = batch_idx * H + head_idx
        scalar_base = row * D
        value_base = row * V
        out_row = out_ptr + value_base + v_offsets

        cache_base = cache_ptr + slot_id * SLOT_STRIDE + head_idx * D * V
        # A request whose first step is a single token is dispatched down the
        # decode path but has no stored state yet; masking the load makes it
        # start from zero instead of continuing whatever the recycled row held.
        has_init = tl.load(has_init_ptr + batch_idx).to(tl.int1)
        state = tl.load(
            cache_base + d_offsets * V + v_offsets[None, :],
            mask=valid & has_init,
            other=0.0,
        ).to(tl.float32)
        w = tl.exp(tl.load(w_ptr + scalar_base + d_offsets).to(tl.float32))
        a = tl.load(a_ptr + scalar_base + d_offsets).to(tl.float32)
        if FUSE_KK_PRE:
            # rwkv7_kk_pre evaluated in-register: kk = normalize(k * k_k) and
            # k_adj = k * (1 + (a - 1) * k_a), with k_k/k_a the per-head
            # constants. Same loads, same fp32 expressions and the same 64-lane
            # reduction order as the standalone kernel, so the values are
            # identical -- only the fp32 buffers between the two kernels go away.
            b_kk_w = tl.load(k_k_ptr + head_idx * D + d_offsets).to(tl.float32)
            b_k_a = tl.load(k_a_ptr + head_idx * D + d_offsets).to(tl.float32)
            b_k_raw = tl.load(k_raw_ptr + scalar_base + d_offsets).to(tl.float32)
            b_kk_raw = b_k_raw * b_kk_w
            b_rstd = tl.rsqrt(tl.sum(b_kk_raw * b_kk_raw, axis=0) + kk_eps)
            kk = b_kk_raw * b_rstd
            k = b_k_raw * (1.0 + (a - 1.0) * b_k_a)
        else:
            kk = tl.load(kk_ptr + scalar_base + d_offsets).to(tl.float32)
            k = tl.load(k_ptr + scalar_base + d_offsets).to(tl.float32)
        sa = tl.sum(state * (-kk), axis=0)
        r = tl.load(r_ptr + scalar_base + d_offsets).to(tl.float32)
        value = tl.load(v_ptr + value_base + v_offsets).to(tl.float32)
        new_state = w * state + (kk * a) * sa + k * value[None, :]

        tl.store(
            cache_base + d_offsets * V + v_offsets[None, :], new_state, mask=valid
        )

        if FOLD_FROM_NS:
            # Single [D, V] reduction over the state we already hold.
            folded = tl.sum(new_state * r, axis=0)
            folded = tl.where(valid, folded, 0.0)
            r_k = tl.load(r_k_ptr + head_idx * D + d_offsets).to(tl.float32)
            correction_scale = tl.sum(r * k * r_k, axis=0)
        else:
            # Folded form: sum(new_state * r) == mid + c_scalar * sa + t_scalar * value.
            r_k = tl.load(r_k_ptr + head_idx * D + d_offsets).to(tl.float32)
            c_scalar = tl.sum(r * kk * a, axis=0)
            t_scalar = tl.sum(r * k, axis=0)
            mid = tl.sum(w * state * r, axis=0)
            folded = mid + c_scalar * sa + t_scalar * value
            folded = tl.where(valid, folded, 0.0)
            correction_scale = tl.sum(r * k * r_k, axis=0)

        # Epilogue: same normalisation order as rwkv7_lnx_rkvres_xg.
        mean = tl.sum(folded, axis=0) / V
        centered = folded - mean
        var = tl.sum(centered * centered, axis=0) / V
        rstd = tl.rsqrt(var + eps)

        weight = tl.load(nw_ptr + head_idx * V + v_offsets).to(tl.float32)
        bias = tl.load(nb_ptr + head_idx * V + v_offsets).to(tl.float32)
        g_vals = tl.load(g_ptr + value_base + v_offsets).to(tl.float32)

        y = centered * rstd * weight + bias + correction_scale * value
        tl.store(out_row, (y * g_vals).to(out_ptr.dtype.element_ty))


def rwkv7_recurrent_epilogue_fused(
    recurrent_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    fold_from_ns: bool = False,
    has_initial_state: torch.Tensor | None = None,
    k_eps: float = 1e-12,
) -> torch.Tensor:
    """Fused recurrent update + epilogue; returns ``[B, H*V]`` in ``out_dtype``.

    Mirrors ``rwkv7_recurrent_t1_cache`` followed by ``rwkv7_lnx_rkvres_xg``.
    """
    B = slot_ids.shape[0]
    _, H, D, V = recurrent_cache.shape
    if has_initial_state is None:
        has_initial_state = slot_ids.new_ones(slot_ids.shape, dtype=torch.bool)
    else:
        has_initial_state = has_initial_state.to(
            device=slot_ids.device, dtype=torch.bool
        )
    out = torch.empty((B, H * V), device=recurrent_cache.device, dtype=out_dtype)
    rwkv7_recurrent_epilogue_fused_kernel[(B, H)](
        recurrent_cache,
        slot_ids,
        has_initial_state,
        w,
        kk,
        a,
        k,
        k,
        k,
        k,
        v,
        r,
        r_k,
        weight,
        bias,
        g,
        out,
        B,
        recurrent_cache.stride(0),
        H=H,
        D=D,
        V=V,
        FOLD_FROM_NS=fold_from_ns,
        FUSE_KK_PRE=False,
        eps=eps,
        kk_eps=k_eps,
        num_warps=8,
    )
    return out

def rwkv7_recurrent_epilogue_kk_fused(
    recurrent_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    fold_from_ns: bool = False,
    has_initial_state: torch.Tensor | None = None,
    k_eps: float = 1e-12,
) -> torch.Tensor:
    """Same kernel, but fed the *raw* key: it normalises it in-register.

    Takes ``(w, a, k_raw, v, r)`` plus the per-head ``k_k``/``k_a`` constants and
    performs the ``rwkv7_kk_pre`` normalisation inside the scan, so the two fp32
    ``[B, H, D]`` buffers that op writes -- and the extra launch -- disappear.
    """
    B = slot_ids.shape[0]
    _, H, D, V = recurrent_cache.shape
    if has_initial_state is None:
        has_initial_state = slot_ids.new_ones(slot_ids.shape, dtype=torch.bool)
    else:
        has_initial_state = has_initial_state.to(
            device=slot_ids.device, dtype=torch.bool
        )
    out = torch.empty((B, H * V), device=recurrent_cache.device, dtype=out_dtype)
    rwkv7_recurrent_epilogue_fused_kernel[(B, H)](
        recurrent_cache,
        slot_ids,
        has_initial_state,
        w,
        k,
        a,
        k,
        k,
        k_k,
        k_a,
        v,
        r,
        r_k,
        weight,
        bias,
        g,
        out,
        B,
        recurrent_cache.stride(0),
        H=H,
        D=D,
        V=V,
        FOLD_FROM_NS=fold_from_ns,
        FUSE_KK_PRE=True,
        eps=eps,
        kk_eps=k_eps,
        num_warps=8,
    )
    return out
