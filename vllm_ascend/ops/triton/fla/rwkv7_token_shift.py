# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused token-shift for RWKV7.

``token_shift_with_cache_varlen`` used to be a pure-PyTorch sequence per layer
(a ``torch.empty_like``, two slice-assignments, two ``index_select`` calls, a
cast and an ``index_put_``), i.e. roughly eight kernel launches per layer per
prefill step -- twice per block because both the attention and the FFN shift
run it. Host-side profiling attributes ~15% of prefill host time to it.

The shift itself is ``delta[t] = x[t-1] - x[t]`` for a continuation token and
``delta[start_r] = cached[r] - x[start_r]`` for the first token of request
``r``, plus ``final_state[r] = x[end_r - 1]``, the row each request's shift
cache holds after the step.

An earlier single-launch version derived the request boundary of *every* token
by searching ``query_start_loc`` inside each program (two masked 128-lane
loads and four 128-lane reductions per program, i.e. per (token, feature
tile)). That search, not the data movement, dominated the kernel: at 4000
tokens x 2560 features it measured ~1.2 ms per call against a ~40 us
bandwidth bound. The shift is therefore split by shape instead of searching:

* :func:`_token_shift_bulk_kernel` is a flat elementwise pass that writes
  ``delta[1:]`` with one load pair and one store per element -- fully
  bandwidth bound, no request bookkeeping; and
* :func:`_token_shift_boundary_kernel` rewrites the ``num_reqs`` request-start
  rows with the cached row and emits ``final_state`` -- one program per
  (request, feature tile), so its cost scales with the request count, not with
  the token count.

Both launches stay inside the captured prefill graph, so the extra launch is
device-side only. The wrapper falls back to the reference implementation
whenever a precondition does not hold, so behaviour never regresses.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.fast_launch import fast_launch

__all__ = ["token_shift_varlen_fused", "can_use_token_shift_varlen"]

#: Elements per program in the bulk pass: eight 512-element vector lanes.
_BULK_BLOCK: int = 4096
#: Feature-tile width of the per-request boundary pass.
_BOUNDARY_BLOCK: int = 8192
# Upper bound on the requests one launch can map. ``max_num_seqs`` defaults to
# 128; a batch above this keeps the reference implementation instead of paying
# one boundary program per request.
_MAX_REQS: int = 1024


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


@triton.jit
def _token_shift_bulk_kernel(
    x_ptr,
    delta_ptr,
    n_elem,
    dim,
    BLOCK: tl.constexpr,
):
    """``delta[t] = x[t-1] - x[t]`` for every element of rows ``1..T-1``.

    ``n_elem`` counts the elements of those rows, so the flat index ``i`` maps
    to token row ``i // dim + 1``; both source rows sit ``dim`` elements apart,
    which keeps the pass free of any index arithmetic beyond the offset.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    dst = offs + dim
    cur = tl.load(x_ptr + dst, mask=mask, other=0.0)
    prev = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(delta_ptr + dst, prev - cur, mask=mask)


@triton.jit
def _token_shift_boundary_kernel(
    x_ptr,
    delta_ptr,
    cache_ptr,
    qsl_ptr,
    final_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """One program per (request, feature tile): rewrite a request-start row."""
    r = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    d_mask = d < dim
    start = tl.load(qsl_ptr + r)
    end = tl.load(qsl_ptr + r + 1) - 1
    # An empty request (a padding row of a captured graph) starts where the
    # next one starts and "ends" one token before it, so it must not claim the
    # row: that row belongs to the next request.
    live = end >= start
    start_row = start.to(tl.int64) * dim + d
    cur = tl.load(x_ptr + start_row, mask=d_mask, other=0.0)
    cached = tl.load(cache_ptr + r.to(tl.int64) * dim + d, mask=d_mask, other=0.0)
    # The reference rounds the cached row to the activation dtype before
    # subtracting (``cached_state.to(hidden.dtype) - hidden[0]``); doing the
    # subtraction in fp32 and rounding once afterwards differs by an ulp.
    tl.store(delta_ptr + start_row, cached.to(cur.dtype) - cur, mask=d_mask & live)
    # ``end`` is ``start - 1`` for an empty request (the trailing padding rows of
    # a captured prefill graph), so the source row of ``final_state`` has to
    # carry the same liveness mask as the store that consumes it: an unmasked
    # load would read one row before the tensor when the first request is empty.
    last = tl.load(x_ptr + end.to(tl.int64) * dim + d, mask=d_mask & live, other=0.0)
    tl.store(final_ptr + r.to(tl.int64) * dim + d, last, mask=d_mask & live)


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
    n_elem = (hidden_states.shape[0] - 1) * D
    if n_elem > 0:
        # The bulk pass covers every token but the first; a request start is
        # rewritten by the boundary pass afterwards (same stream, so ordered).
        fast_launch(
            _token_shift_bulk_kernel,
            (triton.cdiv(n_elem, _BULK_BLOCK),),
            (hidden_states, delta, n_elem, D, _BULK_BLOCK),
            num_warps=8,
        )
    fast_launch(
        _token_shift_boundary_kernel,
        (num_reqs, triton.cdiv(D, _BOUNDARY_BLOCK)),
        (
            hidden_states,
            delta,
            cached_state,
            query_start_loc,
            final_state,
            D,
            _BOUNDARY_BLOCK,
        ),
        num_warps=8,
    )
    return delta, final_state
