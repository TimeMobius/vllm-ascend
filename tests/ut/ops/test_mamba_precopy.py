# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the align-mode mamba state pre-copy kernel.

The kernel is a byte copy driven entirely by device-side metadata (state base
addresses, block strides, block tables), so the tests build that metadata by
hand and check the copy is byte exact -- including a state size that is not a
multiple of the transfer block (which exercises the masked tail) and a state
split across several temporal tiles.
"""

from __future__ import annotations

import pytest
import torch

from vllm_ascend.ops.triton.v2.mamba import precopy

needs_npu = pytest.mark.skipif(
    not torch.npu.is_available(), reason="needs an NPU"
)

COPY_BLOCK_SIZE = 1024  # the constexpr the upstream caller passes
# The kernel widens the caller's block 4x internally, so passing a quarter of
# the production value reproduces the pre-change transfer (8 KB) exactly.
LEGACY_COPY_BLOCK_SIZE = COPY_BLOCK_SIZE // 4


def _run_precopy(
    n_reqs: int,
    block_bytes: int,
    *,
    temporal_tiles: int = 1,
    src_col: int = 0,
    dst_col: int = 1,
    copy_block_size: int = COPY_BLOCK_SIZE,
) -> torch.Tensor:
    """Copy ``block_bytes`` per request; returns the copied destination blocks."""
    device = "npu"
    n_blocks = 2 * n_reqs
    # One row per block; the "state" is raw bytes so any size is expressible.
    cache = torch.zeros((n_blocks, block_bytes), dtype=torch.uint8, device=device)
    for i in range(n_reqs):
        cache[2 * i].copy_(
            torch.arange(block_bytes, dtype=torch.int64, device=device)
            .remainder(251)
            .to(torch.uint8)
        )
        cache[2 * i] += i & 0xFF
    expected = torch.stack([cache[2 * i].clone() for i in range(n_reqs)])

    block_table = torch.empty((n_reqs, 2), dtype=torch.int32, device=device)
    for i in range(n_reqs):
        block_table[i, 0] = 2 * i + src_col
        block_table[i, 1] = 2 * i + dst_col

    zero_i32 = torch.zeros(1, dtype=torch.int32, device=device)
    mamba_state_idx = torch.full((n_reqs,), 1, dtype=torch.int32, device=device)
    src_cols = torch.full((n_reqs,), src_col, dtype=torch.int32, device=device)
    token_bias = torch.zeros(n_reqs, dtype=torch.int32, device=device)
    idx_mapping = torch.arange(n_reqs, dtype=torch.int32, device=device)

    device_ptrs = torch.tensor(
        [cache.data_ptr(), block_table.data_ptr()], dtype=torch.int64, device=device
    )
    state_base_addrs = device_ptrs[0:1]
    block_table_ptrs = device_ptrs[1:2]
    state_block_strides = torch.tensor([block_bytes], dtype=torch.int64, device=device)
    state_elem_sizes = torch.tensor([1], dtype=torch.int64, device=device)
    state_inner_sizes = torch.tensor([block_bytes], dtype=torch.int64, device=device)
    state_conv_widths = zero_i32.clone()
    state_group_indices = zero_i32.clone()

    precopy.precopy_mamba_align_fused_kernel[(n_reqs, 1, temporal_tiles)](
        mamba_state_idx,
        src_cols,
        token_bias,
        block_table_ptrs,
        block_table.size(1),
        state_base_addrs,
        state_block_strides,
        state_elem_sizes,
        state_inner_sizes,
        state_conv_widths,
        state_group_indices,
        state_conv_widths,  # state_dim_row_count (conv path only)
        state_block_strides,  # state_dim_row_stride (conv path only)
        idx_mapping,
        n_reqs,
        COPY_BLOCK_SIZE=copy_block_size,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=True,
        TEMPORAL_TILES=temporal_tiles,
    )
    torch.npu.synchronize()

    got = torch.stack([cache[2 * i + 1] for i in range(n_reqs)])
    assert torch.equal(got, expected), (
        f"pre-copy mismatch for block_bytes={block_bytes} tiles={temporal_tiles}"
    )
    return got


@needs_npu
@pytest.mark.parametrize(
    "block_bytes",
    [
        40 * 64 * 64 * 4,  # the real recurrent-state block (655 360 B)
        8 * COPY_BLOCK_SIZE * 4,  # exactly one widened transfer
        8 * COPY_BLOCK_SIZE * 4 + 3,  # one widened transfer plus a 3-byte tail
        12345,  # not a multiple of the 8-byte word size
    ],
)
def test_precopy_is_byte_exact(block_bytes: int):
    _run_precopy(n_reqs=3, block_bytes=block_bytes)


@needs_npu
@pytest.mark.parametrize("temporal_tiles", [2, 4])
def test_precopy_across_temporal_tiles(temporal_tiles: int):
    _run_precopy(
        n_reqs=2,
        block_bytes=40 * 64 * 64 * 4 + 5,
        temporal_tiles=temporal_tiles,
    )


@needs_npu
def test_precopy_skips_fresh_requests():
    """``src_col < 0`` (a fresh request) must leave the destination untouched."""
    device = "npu"
    block_bytes = 4096
    cache = torch.full((2, block_bytes), 7, dtype=torch.uint8, device=device)
    cache[1].zero_()
    before = cache[1].clone()
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    zero_i32 = torch.zeros(1, dtype=torch.int32, device=device)
    device_ptrs = torch.tensor(
        [cache.data_ptr(), block_table.data_ptr()], dtype=torch.int64, device=device
    )
    precopy.precopy_mamba_align_fused_kernel[(1, 1, 1)](
        torch.full((1,), 1, dtype=torch.int32, device=device),
        torch.full((1,), -1, dtype=torch.int32, device=device),  # src_col < 0
        zero_i32,
        device_ptrs[1:2],
        block_table.size(1),
        device_ptrs[0:1],
        torch.tensor([block_bytes], dtype=torch.int64, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        torch.tensor([block_bytes], dtype=torch.int64, device=device),
        zero_i32,
        zero_i32,
        zero_i32,
        torch.tensor([block_bytes], dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        1,
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=True,
        TEMPORAL_TILES=1,
    )
    torch.npu.synchronize()
    assert torch.equal(cache[1], before)


@needs_npu
@pytest.mark.parametrize(
    "block_bytes",
    [
        40 * 64 * 64 * 4,
        40 * 64 * 64 * 4 + 5,
        8 * COPY_BLOCK_SIZE * 4 + 3,
    ],
)
def test_precopy_widened_block_is_bit_identical_to_the_8kb_copy(block_bytes: int):
    """The 32 KB transfer must move exactly the bytes the 8 KB one did."""
    legacy = _run_precopy(
        n_reqs=2, block_bytes=block_bytes, copy_block_size=LEGACY_COPY_BLOCK_SIZE
    )
    widened = _run_precopy(
        n_reqs=2, block_bytes=block_bytes, copy_block_size=COPY_BLOCK_SIZE
    )
    assert torch.equal(legacy, widened)
