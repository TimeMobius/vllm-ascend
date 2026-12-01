# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache-direct shift-state preparation for RWKV7 decode.

The stock decode path materialises the two token-shift states with
``gather_ssm_states_pair`` (two cache rows -> two contiguous buffers), then
runs ``rwkv7_delta`` (attention) and ``rwkv7_shift_addcmul`` (FFN) on those
buffers.  At B=128 that is three launches and two temporary round trips per
layer for a few MB of data.

These kernels read the cache row for each request directly from the slot
table (the same rows the gather would have copied), so the gather and its
temporaries disappear.  The arithmetic is copied from the reference kernels
bit for bit: the cached row is widened/rounded through the hidden dtype
before the subtraction, exactly like ``rwkv7_delta_fwd_kernel`` and
``rwkv7_shift_addcmul_fwd_kernel``.

Enabled by ``VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT=1`` (default 0); every
caller keeps the gather-based path as the fallback.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

__all__ = ["rwkv7_delta_from_cache", "rwkv7_shift_addcmul_from_cache"]

if HAS_TRITON:

    @triton.jit
    def _delta_from_cache_kernel(
        cache_ptr,
        slot_ids_ptr,
        has_init_ptr,
        hidden_ptr,
        out_ptr,
        ROW: tl.constexpr,
        CACHE_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        mask = cols < ROW

        has_init = tl.load(has_init_ptr + batch_idx).to(tl.int1)
        slot_id = tl.load(slot_ids_ptr + batch_idx).to(tl.int64)
        valid = has_init & (slot_id >= 0)
        src = slot_id * CACHE_STRIDE + cols
        dst = batch_idx * ROW + cols

        dtype = hidden_ptr.dtype.element_ty
        cached = tl.load(cache_ptr + src, mask=valid & mask, other=0.0).to(tl.float32)
        cached = cached.to(dtype).to(tl.float32)
        hidden = tl.load(hidden_ptr + dst, mask=mask, other=0.0).to(tl.float32)
        delta = (cached - hidden).to(dtype)
        tl.store(out_ptr + dst, delta, mask=mask)

    @triton.jit
    def _addcmul_from_cache_kernel(
        cache_ptr,
        slot_ids_ptr,
        has_init_ptr,
        hidden_ptr,
        xk_ptr,
        out_ptr,
        ROW: tl.constexpr,
        CACHE_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        mask = cols < ROW

        has_init = tl.load(has_init_ptr + batch_idx).to(tl.int1)
        slot_id = tl.load(slot_ids_ptr + batch_idx).to(tl.int64)
        valid = has_init & (slot_id >= 0)
        src = slot_id * CACHE_STRIDE + cols
        dst = batch_idx * ROW + cols

        dtype = hidden_ptr.dtype.element_ty
        cached = tl.load(cache_ptr + src, mask=valid & mask, other=0.0).to(tl.float32)
        cached = cached.to(dtype).to(tl.float32)
        hidden = tl.load(hidden_ptr + dst, mask=mask, other=0.0).to(tl.float32)
        xk = tl.load(xk_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        delta = (cached - hidden).to(dtype).to(tl.float32)
        tl.store(out_ptr + dst, hidden + delta * xk, mask=mask)

BLOCK = 1024
NUM_WARPS = 4


def _usable(cache: torch.Tensor, slot_ids: torch.Tensor, hidden: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and hidden.device.type == "npu"
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and cache.ndim == 2
        and cache.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and cache.shape[1] == hidden.shape[-1]
        and slot_ids.dtype == torch.long
        and hidden.is_contiguous()
        and slot_ids.is_contiguous()
    )


def rwkv7_delta_from_cache(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    has_initial_state: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """delta = round_hidden_dtype(cache_row - hidden), reading the row by slot."""
    out = torch.empty_like(hidden)
    if not _usable(cache, slot_ids, hidden):
        gathered = cache.index_select(0, slot_ids.clamp_min(0))
        return gathered.to(hidden.dtype) - hidden
    grid = (hidden.shape[0], triton.cdiv(hidden.shape[-1], BLOCK))
    _delta_from_cache_kernel[grid](
        cache,
        slot_ids,
        has_initial_state,
        hidden,
        out,
        ROW=hidden.shape[-1],
        CACHE_STRIDE=cache.stride(0),
        BLOCK=BLOCK,
        num_warps=NUM_WARPS,
    )
    return out


def rwkv7_shift_addcmul_from_cache(
    cache: torch.Tensor,
    slot_ids: torch.Tensor,
    has_initial_state: torch.Tensor,
    hidden: torch.Tensor,
    x_k: torch.Tensor,
) -> torch.Tensor:
    """mixed = hidden + round_hidden_dtype(cache_row - hidden) * x_k."""
    out = torch.empty_like(hidden)
    if not _usable(cache, slot_ids, hidden):
        gathered = cache.index_select(0, slot_ids.clamp_min(0))
        delta = gathered.to(hidden.dtype) - hidden
        return hidden.addcmul(delta, x_k)
    grid = (hidden.shape[0], triton.cdiv(hidden.shape[-1], BLOCK))
    _addcmul_from_cache_kernel[grid](
        cache,
        slot_ids,
        has_initial_state,
        hidden,
        x_k,
        out,
        ROW=hidden.shape[-1],
        CACHE_STRIDE=cache.stride(0),
        BLOCK=BLOCK,
        num_warps=NUM_WARPS,
    )
    return out
