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

The kernel derives both kinds of boundary from ``query_start_loc`` directly, so
the wrapper no longer materialises position-to-request maps with two
``torch.full`` + two scatter launches per layer (those maps cost more host time
than the kernel itself). The wrapper falls back to the reference implementation
whenever a precondition does not hold, so behaviour never regresses.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.fast_launch import fast_launch

__all__ = ["token_shift_varlen_fused", "can_use_token_shift_varlen"]

_BLOCK_D: int = 2048
# Upper bound on the requests one launch can map. ``max_num_seqs`` defaults to
# 128; larger batches keep the reference implementation instead of paying a
# grid-wide search per program.
_MAX_REQS: int = 128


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
    if cached_state.shape[0] > _MAX_REQS:
        return False
    if query_start_loc.device != hidden_states.device:
        return False
    return query_start_loc.dtype in (torch.int32, torch.int64)


@triton.jit(do_not_specialize=["num_reqs"])
def _token_shift_varlen_kernel(
    x_ptr,
    delta_ptr,
    cache_ptr,
    qsl_ptr,
    final_ptr,
    dim,
    num_reqs,
    BLOCK_D: tl.constexpr,
    MAX_REQS: tl.constexpr,
):
    """One program per (token, feature tile)."""
    t = tl.program_id(0)
    d_block = tl.program_id(1)
    d_offsets = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < dim

    # ``query_start_loc`` holds the first token of every request; a request's
    # last token is one before the next start. Compare this program's token
    # against both boundaries instead of materialising position maps on the
    # host (two ``torch.full`` + two scatter launches per shift).
    r_offsets = tl.arange(0, MAX_REQS)
    r_mask = r_offsets < num_reqs
    starts = tl.load(qsl_ptr + r_offsets, mask=r_mask, other=-1)
    ends = tl.load(qsl_ptr + r_offsets + 1, mask=r_mask, other=0) - 1
    # An empty request (a padding row of a captured graph) starts where the
    # next one starts and "ends" one token before it, so it would claim both a
    # boundary it does not own and, for the trailing rows, sum several request
    # ids into an out-of-range row index.
    non_empty = ends >= starts
    is_first = (starts == t) & non_empty
    is_last = (ends == t) & non_empty
    first_req = tl.sum(tl.where(is_first, r_offsets, 0))
    last_req = tl.sum(tl.where(is_last, r_offsets, 0))
    has_first = tl.sum(is_first.to(tl.int32)) > 0
    has_last = tl.sum(is_last.to(tl.int32)) > 0

    row = x_ptr + t.to(tl.int64) * dim + d_offsets
    cur = tl.load(row, mask=d_mask, other=0.0)

    has_prev = t > 0
    prev = tl.load(
        x_ptr + (t.to(tl.int64) - 1) * dim + d_offsets,
        mask=d_mask & has_prev,
        other=0.0,
    )
    cache_row = tl.load(
        cache_ptr + first_req.to(tl.int64) * dim + d_offsets,
        mask=d_mask & has_first,
        other=0.0,
    )
    base = tl.where(has_first, cache_row, prev)
    base = tl.where(has_first | has_prev, base, 0.0)
    # The reference rounds the cached row to the activation dtype before
    # subtracting (``cached_state.to(hidden.dtype) - hidden[0]``); doing the
    # subtraction in fp32 and rounding once afterwards differs by an ulp.
    base = base.to(cur.dtype)
    tl.store(delta_ptr + t.to(tl.int64) * dim + d_offsets, base - cur, mask=d_mask)

    tl.store(
        final_ptr + last_req.to(tl.int64) * dim + d_offsets,
        cur,
        mask=d_mask & has_last,
    )


def token_shift_varlen_fused(
    hidden_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cached_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``delta`` plus per-request ``final_state`` for a varlen batch."""
    D = hidden_states.shape[1]
    num_reqs = query_start_loc.numel() - 1

    delta = torch.empty_like(hidden_states)
    final_state = torch.empty_like(cached_state)
    grid = (hidden_states.shape[0], triton.cdiv(D, _BLOCK_D))
    fast_launch(
        _token_shift_varlen_kernel,
        grid,
        (
            hidden_states,
            delta,
            cached_state,
            query_start_loc,
            final_state,
            D,
            num_reqs,
            _BLOCK_D,
            _MAX_REQS,
        ),
        num_warps=4,
    )
    return delta, final_state
