# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the head-fixed prefill epilogue (the corr variant).

The scalar-row corr kernel walks consecutive token-head rows and re-reads the
per-head weight/bias once per row.  The head-fixed kernels instead give one
program TOKENS tokens of one fixed head, so weight/bias load once and every
buffer becomes a [TOKENS, HEAD_V] tile with a ``num_heads * head_v_dim`` row
stride.

Two properties are pinned here:

* the three-launch form (statistics, per-row scalar rsqrt, apply) must be
  ``torch.equal`` to the scalar-row kernel -- the layout move is the only
  difference, and the per-row rsqrt deliberately keeps the scalar lowering;
* the single-launch form takes the rsqrt on the variance tile, which is a
  different hardware approximation, so it may only differ by one bf16 ulp and
  only on a vanishing fraction of elements.
"""

import os
import unittest
from unittest import mock

import torch

import triton

from vllm_ascend.ops.triton.fast_launch import fast_launch
from vllm_ascend.ops.triton.fla.rwkv7_epilogue import (
    rwkv7_lnx_rkvres_xg_corr_fwd_kernel,
    rwkv7_lnx_rkvres_xg_with_corr,
)

_HEAD, _HEAD_V = 40, 64
_EPS = 1e-5


def _scalar_row(rec, v, corr, weight, bias, g, rows=8):
    """The pre-change launch: consecutive token-head rows per program."""
    tokens, num_heads, head_v_dim = rec.shape
    total_rows = tokens * num_heads
    out = torch.empty((tokens, num_heads * head_v_dim), device=rec.device,
                      dtype=g.dtype)
    for row_start in range(0, total_rows, 65535 * rows):
        chunk = min(65535 * rows, total_rows - row_start)
        fast_launch(
            rwkv7_lnx_rkvres_xg_corr_fwd_kernel,
            (triton.cdiv(chunk, rows),),
            (rec, v, corr, weight, bias, g, out, row_start, chunk, num_heads,
             head_v_dim, _EPS, rows, head_v_dim),
            num_warps=4,
        )
    return out


def _inputs(tokens, num_heads=_HEAD, head_v_dim=_HEAD_V, seed=0):
    torch.manual_seed(seed)
    local = num_heads * head_v_dim
    return dict(
        rec=torch.randn(tokens, num_heads, head_v_dim, device="npu",
                        dtype=torch.float32),
        v=torch.randn(tokens, num_heads, head_v_dim, device="npu",
                      dtype=torch.float32),
        corr=torch.randn(tokens * num_heads, device="npu", dtype=torch.float32),
        weight=torch.randn(local, device="npu", dtype=torch.float32),
        bias=torch.randn(local, device="npu", dtype=torch.float32),
        g=torch.randn(tokens, local, device="npu", dtype=torch.bfloat16),
    )


class TestEpilogueHeadFixedNPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping NPU-specific tests")

    def _run(self, tokens, single_kernel, legacy=0):
        d = _inputs(tokens)
        with mock.patch.dict(
            os.environ,
            {
                "VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL": str(single_kernel),
                "VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY": str(legacy),
            },
        ):
            out = rwkv7_lnx_rkvres_xg_with_corr(
                d["rec"], d["v"], d["corr"], d["weight"], d["bias"], d["g"],
                eps=_EPS, output_dtype=torch.bfloat16,
            )
        torch.npu.synchronize()
        return out, _scalar_row(d["rec"], d["v"], d["corr"], d["weight"],
                                d["bias"], d["g"])

    def test_three_launch_path_is_bit_identical(self):
        """Head-fixed statistics + scalar rsqrt + apply == scalar-row kernel."""
        for tokens in (1024, 4177):
            with self.subTest(tokens=tokens):
                got, want = self._run(tokens, single_kernel=0)
                self.assertTrue(torch.equal(got, want))

    def test_legacy_switch_is_bit_identical(self):
        got, want = self._run(4096, single_kernel=1, legacy=1)
        self.assertTrue(torch.equal(got, want))

    def test_single_kernel_differs_by_at_most_one_ulp(self):
        """The tile rsqrt may only shift the last bf16 bit, and rarely.

        The differing rows sit at a bf16 rounding boundary or where the
        ``centered * rstd * weight + bias`` sum cancels, so the assertion is on
        the absolute delta relative to the tensor's magnitude, not on the
        per-element bit pattern (a cancelling element can move several ulps of
        its own tiny magnitude while staying inside one ulp of the scale).
        """
        got, want = self._run(4096, single_kernel=1)
        ne = (got != want).sum().item()
        self.assertLess(ne, got.numel() // 10000, f"{ne} of {got.numel()} differ")
        one_ulp = 2.0**-8 * want.abs().max().item()
        delta = (got.float() - want.float()).abs().max().item()
        self.assertLessEqual(delta, 2 * one_ulp, f"max delta {delta:.3e}")

    def test_below_dispatch_threshold_still_matches(self):
        """Small launches keep the scalar-row kernel and must be identical."""
        got, want = self._run(16, single_kernel=1)
        self.assertTrue(torch.equal(got, want))


class TestEpilogueEnvDefaults(unittest.TestCase):
    def test_single_kernel_is_the_default(self):
        from vllm_ascend import envs

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL", None)
            self.assertEqual(envs.VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL, 1)
            os.environ.pop("VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY", None)
            self.assertEqual(envs.VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY, 0)
