# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend import envs
from vllm_ascend.ops.triton.fast_launch import fast_launch

STATE_IO_BLOCK_SIZE = 1024


@triton.jit
def _gather_ssm_states_kernel(
    state_ptr,
    indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_has_initial_state,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    has_initial_state = tl.load(has_initial_state_ptr + batch_idx * stride_has_initial_state).to(tl.int1)
    state_idx = tl.load(
        indices_ptr + batch_idx * stride_indices,
        mask=has_initial_state,
        other=0,
    ).to(tl.int64)

    values = tl.load(
        state_ptr + state_idx * stride_state_batch + offsets,
        mask=mask & has_initial_state,
        other=0.0,
    )
    tl.store(output_ptr + batch_idx * row_size + offsets, values, mask=mask)


@triton.jit
def _scatter_ssm_states_kernel(
    state_ptr,
    indices_ptr,
    source_ptr,
    stride_state_batch: tl.int64,
    stride_indices,
    stride_source_batch: tl.int64,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    idx_raw = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    # A negative index marks a padding row (a request slot the graph reserved
    # but no request occupies). Clamp the address before masking: a masked DMA
    # to a negative address faults the vector core on this stack.
    write_row = idx_raw >= 0
    state_idx = tl.where(write_row, idx_raw, 0)
    values = tl.load(
        source_ptr + batch_idx * stride_source_batch + offsets,
        mask=mask,
    )
    tl.store(
        state_ptr + state_idx * stride_state_batch + offsets,
        values,
        mask=mask & write_row,
    )


_VALIDATED_STATE_IO: set[tuple] = set()


def _state_io_signature(state: torch.Tensor, indices: torch.Tensor) -> tuple:
    return (
        state.data_ptr(),
        tuple(state.shape),
        state.stride(0),
        state.dtype,
        indices.dtype,
        indices.shape[0],
    )


def _already_validated(state: torch.Tensor, indices: torch.Tensor) -> bool:
    """Skip repeating the Python-side checks on hot per-layer calls.

    The gather/scatter run once per state component per layer per step, so the
    checks below were a measurable share of prefill host time. The signature
    covers the address, shape, row stride, dtype and batch size; any change in
    layout re-runs the full validation, so a bad tensor cannot slip through.
    """
    if not _VALIDATED_STATE_IO:
        return False
    return _state_io_signature(state, indices) in _VALIDATED_STATE_IO


def _remember_validated(state: torch.Tensor, indices: torch.Tensor) -> None:
    if len(_VALIDATED_STATE_IO) > 256:
        _VALIDATED_STATE_IO.clear()
    _VALIDATED_STATE_IO.add(_state_io_signature(state, indices))


def _validate_state_and_indices(
    state: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    if state.ndim < 2:
        raise ValueError(f"state must have at least 2 dimensions, got {state.ndim}")
    if state.shape[0] == 0:
        raise ValueError("state must contain at least one row")
    if indices.ndim != 1:
        raise ValueError(f"indices must be 1D, got shape={tuple(indices.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices must be int32 or int64, got {indices.dtype}")
    if indices.device != state.device:
        raise ValueError("indices and state must be on the same device")
    row_size = math.prod(state.shape[1:])
    if state.stride(0) < row_size:
        raise ValueError("state stride(0) must be at least the flattened row size")
    if not state[0].is_contiguous():
        raise ValueError("each state row must be contiguous")


def _validate_gather_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    if has_initial_state.ndim != 1 or has_initial_state.shape != indices.shape:
        raise ValueError("has_initial_state must be 1D and match indices")
    if has_initial_state.dtype != torch.bool:
        raise TypeError("has_initial_state must have bool dtype")
    if has_initial_state.device != state.device:
        raise ValueError("has_initial_state and state must be on the same device")


def _validate_scatter_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    expected_shape = (indices.numel(), *state.shape[1:])
    if source.shape != expected_shape:
        raise ValueError(f"source shape must be {expected_shape}, got {tuple(source.shape)}")
    if source.device != state.device:
        raise ValueError("source and state must be on the same device")
    if source.numel() > 0 and not source[0].is_contiguous():
        raise ValueError("each source row must be contiguous")


def _torch_state_io_enabled() -> bool:
    """310P has no Triton backend, so fall back to device-side torch row IO."""
    return bool(envs.VLLM_ASCEND_RWKV7_DISABLE_TRITON)


def _gather_rows_torch(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """Torch equivalent of ``_gather_ssm_states_kernel``.

    Advanced indexing already honours ``state.stride(0)`` padding, so the only
    extra work is zeroing rows whose sequence has no initial state. No host sync
    happens here, which keeps the path usable inside ACL graph capture.
    """
    inner = state.shape[1:]
    out_dtype = state.dtype if output_dtype is None else output_dtype
    idx = indices.to(torch.int64)
    if idx.numel() == 0:
        return torch.zeros((0, *inner), dtype=out_dtype, device=state.device)
    gathered = state[idx].to(out_dtype)
    if all_valid:
        # The caller guarantees every slot already has state (decode), so the
        # mask pass is a no-op: skip the bool cast, zeros_like and where.
        return gathered
    valid = has_initial_state.to(torch.bool).reshape((-1,) + (1,) * len(inner))
    return torch.where(valid, gathered, torch.zeros_like(gathered))


def _scatter_rows_torch(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
    *,
    all_valid: bool = False,
) -> None:
    """Torch equivalent of ``_scatter_ssm_states_kernel``.

    Negative indices mean "no slot"; those positions keep their previous value.
    """
    idx = indices.to(torch.int64)
    if idx.numel() == 0:
        return
    if all_valid:
        # Every requested slot is a real one (decode): write straight through and
        # skip the >=0 mask, the safe-index where, and the read-back of the
        # previous rows (one GatherV2 plus two SelectV2 per layer per step).
        state.index_copy_(0, idx, source.to(state.dtype))
        return
    valid = idx >= 0
    safe = torch.where(valid, idx, torch.zeros_like(idx))
    previous = state.index_select(0, safe)
    merged = torch.where(
        valid.reshape((-1,) + (1,) * (state.dim() - 1)), source.to(state.dtype), previous
    )
    state.index_copy_(0, safe, merged)


def gather_ssm_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """Gather selected rows from a state cache with a padded batch stride.

    Unlike ``state[indices]`` or ``index_select``, this kernel reads only the
    requested rows. ``has_initial_state=False`` produces a zero row without
    reading the state cache.

    ``state`` has shape ``[num_state_rows, *inner_dims]``. The inner
    dimensions must be contiguous; only ``state.stride(0)`` may include
    physical page padding. ``indices`` select physical state rows and may be
    unsorted or non-contiguous. Callers must provide valid row IDs. The
    optional ``output_dtype`` only changes the gathered output dtype.
    """
    if not _already_validated(state, indices):
        _validate_gather_inputs(state, indices, has_initial_state)
        _remember_validated(state, indices)

    if _torch_state_io_enabled():
        return _gather_rows_torch(
            state, indices, has_initial_state,
            output_dtype=output_dtype, all_valid=all_valid,
        )

    output = torch.empty(
        (indices.numel(), *state.shape[1:]),
        dtype=state.dtype if output_dtype is None else output_dtype,
        device=state.device,
    )
    if indices.numel() == 0:
        return output

    row_size = math.prod(state.shape[1:])
    grid = (triton.cdiv(row_size, STATE_IO_BLOCK_SIZE), indices.numel())
    fast_launch(
        _gather_ssm_states_kernel,
        grid,
        state,
        indices,
        has_initial_state,
        output,
        state.stride(0),
        indices.stride(0),
        has_initial_state.stride(0),
        row_size,
        STATE_IO_BLOCK_SIZE,
        num_warps=8,
    )
    return output


def scatter_ssm_states_(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
    *,
    all_valid: bool = False,
) -> None:
    """Write dense state rows into selected slots of a padded state cache.

    The state layout follows :func:`gather_ssm_states`: inner dimensions are
    contiguous and padding is represented by ``state.stride(0)``. ``indices``
    select physical rows and may be unsorted or non-contiguous. ``source``
    must have the logical state shape and contiguous inner dimensions.
    """
    if not _already_validated(state, indices):
        _validate_scatter_inputs(state, indices, source)
        _remember_validated(state, indices)
    if _torch_state_io_enabled():
        _scatter_rows_torch(state, indices, source, all_valid=all_valid)
        return
    if indices.numel() == 0:
        return

    row_size = math.prod(state.shape[1:])
    grid = (triton.cdiv(row_size, STATE_IO_BLOCK_SIZE), indices.numel())
    fast_launch(
        _scatter_ssm_states_kernel,
        grid,
        state,
        indices,
        source,
        state.stride(0),
        indices.stride(0),
        source.stride(0),
        row_size,
        STATE_IO_BLOCK_SIZE,
        num_warps=8,
    )


@triton.jit
def _gather_ssm_states_pair_kernel(
    state_a_ptr,
    state_b_ptr,
    indices_ptr,
    has_initial_state_ptr,
    out_a_ptr,
    out_b_ptr,
    stride_state_batch,
    stride_indices,
    stride_has_initial_state,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Gather the same slots from two identically shaped state caches."""
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    has_initial_state = tl.load(
        has_initial_state_ptr + batch_idx * stride_has_initial_state
    ).to(tl.int1)
    state_idx = tl.load(
        indices_ptr + batch_idx * stride_indices,
        mask=has_initial_state,
        other=0,
    ).to(tl.int64)

    row_mask = mask & has_initial_state
    src = state_idx * stride_state_batch + offsets
    dst = batch_idx * row_size + offsets
    tl.store(
        out_a_ptr + dst,
        tl.load(state_a_ptr + src, mask=row_mask, other=0.0),
        mask=mask,
    )
    tl.store(
        out_b_ptr + dst,
        tl.load(state_b_ptr + src, mask=row_mask, other=0.0),
        mask=mask,
    )


@triton.jit
def _scatter_ssm_states_pair_kernel(
    state_a_ptr,
    state_b_ptr,
    indices_ptr,
    src_a_ptr,
    src_b_ptr,
    stride_state_batch,
    stride_indices,
    stride_source_batch,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter into two identically shaped state caches in one launch."""
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    idx_raw = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    write_row = idx_raw >= 0
    state_idx = tl.where(write_row, idx_raw, 0)
    src = batch_idx * stride_source_batch + offsets
    dst = state_idx * stride_state_batch + offsets
    write_mask = mask & write_row
    tl.store(state_a_ptr + dst, tl.load(src_a_ptr + src, mask=mask), mask=write_mask)
    tl.store(state_b_ptr + dst, tl.load(src_b_ptr + src, mask=mask), mask=write_mask)


def gather_ssm_states_pair(
    state_a: torch.Tensor,
    state_b: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    all_valid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the same slots from two state caches with one launch.

    Both caches must share shape, dtype and row stride; RWKV7's attention and
    FFN shift states do, and gathering them together halves the launches.
    """
    if (
        state_a.shape != state_b.shape
        or state_a.dtype != state_b.dtype
        or state_a.stride(0) != state_b.stride(0)
        or state_a.device != state_b.device
    ):
        raise ValueError("paired state caches must be layout-identical")

    if not _already_validated(state_a, indices):
        _validate_gather_inputs(state_a, indices, has_initial_state)
        _remember_validated(state_a, indices)

    if _torch_state_io_enabled():
        return (
            _gather_rows_torch(state_a, indices, has_initial_state, all_valid=all_valid),
            _gather_rows_torch(
                state_b, indices, has_initial_state,
                output_dtype=state_b.dtype, all_valid=all_valid,
            ),
        )

    shape = (indices.numel(), *state_a.shape[1:])
    out_a = torch.empty(shape, dtype=state_a.dtype, device=state_a.device)
    out_b = torch.empty(shape, dtype=state_b.dtype, device=state_b.device)
    if indices.numel() == 0:
        return out_a, out_b

    row_size = math.prod(state_a.shape[1:])
    grid = (triton.cdiv(row_size, STATE_IO_BLOCK_SIZE), indices.numel())
    fast_launch(
        _gather_ssm_states_pair_kernel,
        grid,
        state_a,
        state_b,
        indices,
        has_initial_state,
        out_a,
        out_b,
        state_a.stride(0),
        indices.stride(0),
        has_initial_state.stride(0),
        row_size,
        STATE_IO_BLOCK_SIZE,
        num_warps=8,
    )
    return out_a, out_b


def scatter_ssm_states_pair_(
    state_a: torch.Tensor,
    state_b: torch.Tensor,
    indices: torch.Tensor,
    source_a: torch.Tensor,
    source_b: torch.Tensor,
    *,
    all_valid: bool = False,
) -> None:
    """Write two identically shaped state caches in one launch."""
    if (
        state_a.shape != state_b.shape
        or state_a.dtype != state_b.dtype
        or state_a.stride(0) != state_b.stride(0)
        or state_a.device != state_b.device
        or source_a.shape != source_b.shape
        or source_a.stride(0) != source_b.stride(0)
    ):
        raise ValueError("paired state caches and sources must be layout-identical")

    if not _already_validated(state_a, indices):
        _validate_scatter_inputs(state_a, indices, source_a)
        _remember_validated(state_a, indices)
    if _torch_state_io_enabled():
        _scatter_rows_torch(state_a, indices, source_a, all_valid=all_valid)
        _scatter_rows_torch(state_b, indices, source_b, all_valid=all_valid)
        return
    if indices.numel() == 0:
        return

    row_size = math.prod(state_a.shape[1:])
    grid = (triton.cdiv(row_size, STATE_IO_BLOCK_SIZE), indices.numel())
    fast_launch(
        _scatter_ssm_states_pair_kernel,
        grid,
        state_a,
        state_b,
        indices,
        source_a,
        source_b,
        state_a.stride(0),
        indices.stride(0),
        source_a.stride(0),
        row_size,
        STATE_IO_BLOCK_SIZE,
        num_warps=8,
    )
