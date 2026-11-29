# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused token-shift for RWKV7.

``token_shift_with_cache_varlen`` used to be a pure-PyTorch sequence per layer
(a ``torch.empty_like``, two slice-assignments, two ``index_select`` calls, a
cast and an ``index_put_``), i.e. roughly eight kernel launches per layer per
prefill step -- twice per block because both the attention and the FFN shift
run it. Host-side profiling attributes ~15% of prefill host time to it.

This module computes the same two results in one launch:

* ``delta[t] = x[t-1] - x[t]`` for a continuation token, and
  ``delta[start_r] = cached[r] - x[start_r]`` for the first token of request
  ``r`` (a sequence boundary), and
* ``final_state[r] = x[end_r - 1]``, the row each request's shift cache must
  hold after the step.

Two tiny scatters map token positions to request indices; everything else is
one Triton kernel. The Python wrapper falls back to the reference
implementation whenever a precondition does not hold, so behaviour never
regresses.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

__all__ = ["token_shift_varlen_fused", "can_use_token_shift_varlen"]

_BLOCK_D: int = 2048


def can_use_token_shift_varlen(
    hidden_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cached_state: torch.Tensor | None,
) -> bool:
    """True when the fused kernel can reproduce the reference exactly."""
    if not HAS_TRITON or hidden_states.device.type not in ("npu", "cuda"):
        return False
    if cached_state is None or hidden_states.dim() != 2:
        return False
    if hidden_states.shape[0] == 0 or hidden_states.shape[1] == 0:
        return False
    if not hidden_states.is_contiguous() or not cached_state.is_contiguous():
        return False
    # The cache holds one row per request, not per token: a prefill batch has
    # many more tokens than requests.
    if cached_state.dim() != 2 or cached_state.shape[1] != hidden_states.shape[1]:
        return False
    if query_start_loc.dim() != 1 or query_start_loc.numel() < 2:
        return False
    if cached_state.shape[0] != query_start_loc.numel() - 1:
        return False
    if query_start_loc.device != hidden_states.device:
        return False
    return query_start_loc.dtype in (torch.int32, torch.int64)


@triton.jit
def _token_shift_varlen_kernel(
    x_ptr,
    delta_ptr,
    cache_ptr,
    req_first_ptr,
    req_last_ptr,
    final_ptr,
    T,
    D,
    BLOCK_D: tl.constexpr,
):
    """One program per (token, feature tile)."""
    t = tl.program_id(0)
    d_block = tl.program_id(1)
    d_offsets = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    row = x_ptr + t.to(tl.int64) * D + d_offsets
    cur = tl.load(row, mask=d_mask, other=0.0)

    first_req = tl.load(req_first_ptr + t)
    has_prev = t > 0
    prev = tl.load(
        x_ptr + (t.to(tl.int64) - 1) * D + d_offsets,
        mask=d_mask & has_prev,
        other=0.0,
    )
    cache_row = tl.load(
        cache_ptr + first_req.to(tl.int64) * D + d_offsets,
        mask=d_mask & (first_req >= 0),
        other=0.0,
    )
    base = tl.where(first_req >= 0, cache_row, prev)
    base = tl.where(has_prev | (first_req >= 0), base, 0.0)
    # The reference rounds the cached row to the activation dtype before
    # subtracting (``cached_state.to(hidden.dtype) - hidden[0]``); doing the
    # subtraction in fp32 and rounding once afterwards differs by an ulp.
    base = base.to(cur.dtype)
    tl.store(delta_ptr + t.to(tl.int64) * D + d_offsets, base - cur, mask=d_mask)

    last_req = tl.load(req_last_ptr + t)
    tl.store(
        final_ptr + last_req.to(tl.int64) * D + d_offsets,
        cur,
        mask=d_mask & (last_req >= 0),
    )


def token_shift_varlen_fused(
    hidden_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cached_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``delta`` plus per-request ``final_state`` for a varlen batch."""
    T, D = hidden_states.shape
    num_reqs = query_start_loc.numel() - 1
    device = hidden_states.device

    # Position -> request maps. ``-1`` marks positions that are not a sequence
    # boundary (resp. not a sequence tail); the kernel keys off the sign.
    req_first = torch.full((T,), -1, dtype=torch.int32, device=device)
    req_last = torch.full((T,), -1, dtype=torch.int32, device=device)
    req_ids = torch.arange(num_reqs, dtype=torch.int32, device=device)
    req_first[query_start_loc[:-1].to(torch.long)] = req_ids
    req_last[(query_start_loc[1:] - 1).to(torch.long)] = req_ids

    delta = torch.empty_like(hidden_states)
    final_state = torch.empty_like(cached_state)
    grid = (T, triton.cdiv(D, _BLOCK_D))
    _token_shift_varlen_kernel[grid](
        hidden_states,
        delta,
        cached_state,
        req_first,
        req_last,
        final_state,
        T,
        D,
        BLOCK_D=_BLOCK_D,
        num_warps=4,
    )
    return delta, final_state
