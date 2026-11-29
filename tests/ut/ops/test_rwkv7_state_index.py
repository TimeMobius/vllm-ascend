# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NULL-slot semantics of the paged SSM state gather/scatter helpers."""

import pytest
import torch

from vllm_ascend.ops.triton.mamba.state_index import (
    gather_ssm_states,
    scatter_ssm_states_,
    scatter_ssm_states_pair_,
)

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")

ROWS, B, H, D, V = 16, 6, 8, 64, 64
STRIDE = H * D * V + 64


def _make_cache(zeros: torch.Tensor):
    return torch.as_strided(zeros.clone(), (ROWS, H, D, V), (STRIDE, D * V, V, 1))


def _flat(cache: torch.Tensor):
    return cache.reshape(ROWS, -1)


def test_scatter_skips_null_slots() -> None:
    # Rows 1, 3 and 5 are reserved by a padded graph batch but hold no request.
    indices = torch.tensor([0, -1, 2, -1, 4, -1], device="npu", dtype=torch.long)
    source = torch.randn(B, H, D, V, device="npu", dtype=torch.float32)
    zeros = torch.zeros(ROWS * STRIDE, device="npu", dtype=torch.float32)

    cache = _make_cache(zeros)
    scatter_ssm_states_(cache, indices, source)

    flat = _flat(cache)
    for row, written in ((0, True), (1, False), (2, True), (3, False), (4, True), (5, False)):
        touched = bool(flat[row].abs().sum() > 0)
        assert touched is written, f"row {row} wrote={touched}, expected {written}"


def test_paired_scatter_skips_null_slots() -> None:
    indices = torch.tensor([0, -1, 2, -1, 4, -1], device="npu", dtype=torch.long)
    source = torch.randn(B, H, D, V, device="npu", dtype=torch.float32)
    zeros = torch.zeros(ROWS * STRIDE, device="npu", dtype=torch.float32)

    first, second = _make_cache(zeros), _make_cache(zeros)
    scatter_ssm_states_pair_(first, second, indices, source, source)

    for cache in (first, second):
        flat = _flat(cache)
        assert bool(flat[0].abs().sum() > 0)
        assert bool(flat[1].abs().sum() == 0)
        assert bool(flat[4].abs().sum() > 0)
        assert bool(flat[5].abs().sum() == 0)


def test_gather_zeroes_rows_without_initial_state() -> None:
    indices = torch.tensor([0, -1, 2, -1, 4, -1], device="npu", dtype=torch.long)
    has_initial = torch.tensor(
        [True, False, True, False, True, False], device="npu", dtype=torch.bool
    )
    source = torch.randn(B, H, D, V, device="npu", dtype=torch.float32)
    zeros = torch.zeros(ROWS * STRIDE, device="npu", dtype=torch.float32)
    cache = _make_cache(zeros)
    scatter_ssm_states_(cache, indices, source)

    gathered = gather_ssm_states(cache, indices, has_initial)
    assert bool(gathered[0].abs().sum() > 0)
    for row in (1, 3, 5):
        assert bool(gathered[row].abs().sum() == 0), f"row {row} should be zero"
