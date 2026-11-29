# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exactness of the fused varlen token shift against the reference."""

import pytest
import torch

import vllm_ascend.models.rwkv7 as rwkv7_model
from vllm_ascend.models.rwkv7 import token_shift_with_cache_varlen
from vllm_ascend.ops.triton.fla.rwkv7_token_shift import (
    can_use_token_shift_varlen,
    token_shift_varlen_fused,
)

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an NPU"
)


def _check(query_start_loc: list[int], dtype: torch.dtype, dim: int = 256) -> None:
    qsl = torch.tensor(query_start_loc, dtype=torch.int32, device="npu")
    total = query_start_loc[-1]
    hidden = torch.randn(total, dim, device="npu", dtype=dtype)
    # The producer stores the shift row in the model dtype; the cache itself is
    # fp32, so the first-token subtraction has to round like the reference.
    cache = torch.randn(len(query_start_loc) - 1, dim, device="npu", dtype=torch.float32)

    assert can_use_token_shift_varlen(hidden, qsl, cache)
    # The fused dispatch is the default now, so the model's own entrypoint would
    # use it too; force the eager decomposition to keep an independent reference.
    previous = rwkv7_model._RWKV7_TOKEN_SHIFT_FUSED
    rwkv7_model._RWKV7_TOKEN_SHIFT_FUSED = False
    try:
        ref_delta, ref_final = token_shift_with_cache_varlen(hidden, qsl, cache)
    finally:
        rwkv7_model._RWKV7_TOKEN_SHIFT_FUSED = previous
    out_delta, out_final = token_shift_varlen_fused(hidden, qsl, cache)

    assert torch.equal(ref_delta, out_delta), "fused delta must be bit-exact"
    assert torch.equal(ref_final, out_final), "fused final state must be bit-exact"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_multi_request_batch_is_bit_exact(dtype: torch.dtype) -> None:
    _check([0, 5, 6, 11], dtype)


def test_single_token_requests_use_the_cached_row() -> None:
    # Every request contributes exactly one token, so each row is simultaneously
    # a sequence start and a sequence tail.
    _check([0, 1, 2, 3], torch.bfloat16)


def test_single_request_spans_the_whole_batch() -> None:
    _check([0, 9], torch.bfloat16)


def test_many_requests_is_bit_exact() -> None:
    _check([0, 3, 4, 17, 18, 19, 20], torch.bfloat16)


def test_int64_query_start_loc_is_bit_exact() -> None:
    qsl = torch.tensor([0, 7, 20], dtype=torch.int64, device="npu")
    hidden = torch.randn(20, 128, device="npu", dtype=torch.bfloat16)
    cache = torch.randn(2, 128, device="npu", dtype=torch.float32)
    ref_delta, ref_final = token_shift_with_cache_varlen(
        hidden, qsl.to(torch.int32), cache
    )
    out_delta, out_final = token_shift_varlen_fused(hidden, qsl, cache)
    assert torch.equal(ref_delta, out_delta)
    assert torch.equal(ref_final, out_final)
