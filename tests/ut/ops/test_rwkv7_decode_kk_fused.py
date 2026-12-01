# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the decode kernel that folds ``kk_pre`` in-register.

The decode step used to run ``rwkv7_kk_pre`` (normalise ``k * k_k`` and adjust
``k`` by ``k_a``) and then feed the two fp32 buffers to the fused
recurrent+epilogue kernel.  The fused variant takes the raw key instead and
performs the same normalisation inside the scan, so both the state update and
the epilogue must stay bit-identical -- the whole cache row and the emitted
``[B, H*V]`` output are compared with ``torch.equal``.
"""

import unittest

import torch

from vllm_ascend.models.rwkv7 import LOG_DECAY_SCALE
from vllm_ascend.ops.triton.fla.rwkv7_kk_pre import rwkv7_kk_pre
from vllm_ascend.ops.triton.fla.rwkv7_mix6 import rwkv7_mix6
from vllm_ascend.ops.triton.fla.rwkv7_postproj import rwkv7_delta, rwkv7_gates
from vllm_ascend.ops.triton.fla.rwkv7_recurrent_epilogue_fused import (
    rwkv7_recurrent_epilogue_fused,
    rwkv7_recurrent_epilogue_kk_fused,
)


def _decay(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    raw = torch.randn(*shape, device="npu", dtype=torch.float32)
    return -torch.nn.functional.softplus(raw).to(dtype)


def _inputs(B, H=40, D=64, V=64, slots=4096, seed=0, pad_rows=0):
    torch.manual_seed(seed)
    # Distinct slots: duplicate destinations would make the two runs race.
    slot_ids = torch.randperm(slots, device="npu")[:B].to(torch.long)
    if pad_rows:
        slot_ids[-pad_rows:] = -1
    return {
        "cache": torch.randn(slots, H, D, V, device="npu", dtype=torch.float32) * 0.05,
        "slot_ids": slot_ids,
        "has_init": torch.ones(B, device="npu", dtype=torch.bool),
        "k": torch.randn(B, H, D, device="npu", dtype=torch.bfloat16),
        "a": torch.randn(B, H, D, device="npu", dtype=torch.bfloat16).float(),
        "w": _decay(B, H, D, dtype=torch.float32),
        "v": torch.randn(B, H, V, device="npu", dtype=torch.float32),
        "r": torch.randn(B, H, D, device="npu", dtype=torch.bfloat16).float(),
        "k_k": torch.randn(H, D, device="npu", dtype=torch.float32) * 0.1,
        "k_a": torch.randn(H, D, device="npu", dtype=torch.float32) * 0.1,
        "r_k": torch.randn(H, D, device="npu", dtype=torch.float32),
        "nw": torch.randn(H * V, device="npu", dtype=torch.float32),
        "nb": torch.randn(H * V, device="npu", dtype=torch.float32),
        "g": torch.randn(B, H * V, device="npu", dtype=torch.bfloat16),
    }


def _two_kernel_path(x):
    cache = x["cache"].clone()
    k_adj, kk = rwkv7_kk_pre(k=x["k"], k_k=x["k_k"], a=x["a"], k_a=x["k_a"])
    out = rwkv7_recurrent_epilogue_fused(
        cache, x["slot_ids"], x["w"], kk, x["a"], k_adj, x["v"], x["r"],
        x["r_k"], x["nw"], x["nb"], x["g"], 1e-6, torch.bfloat16, False,
        x["has_init"],
    )
    return out, cache


def _fused_path(x):
    cache = x["cache"].clone()
    out = rwkv7_recurrent_epilogue_kk_fused(
        cache, x["slot_ids"], x["w"], x["a"], x["k"], x["v"], x["r"],
        x["k_k"], x["k_a"], x["r_k"], x["nw"], x["nb"], x["g"], 1e-6,
        torch.bfloat16, False, x["has_init"],
    )
    return out, cache


class TestDecodeKKFusedParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping RWKV7 tests")

    def test_batch_sizes(self):
        for B in (1, 8, 64, 128):
            with self.subTest(B=B):
                x = _inputs(B, seed=B)
                out0, cache0 = _two_kernel_path(x)
                out1, cache1 = _fused_path(x)
                self.assertTrue(torch.equal(out0, out1))
                self.assertTrue(torch.equal(cache0, cache1))

    def test_missing_initial_state_rows(self):
        x = _inputs(64, seed=7)
        x["has_init"][:8] = False
        out0, cache0 = _two_kernel_path(x)
        out1, cache1 = _fused_path(x)
        self.assertTrue(torch.equal(out0, out1))
        self.assertTrue(torch.equal(cache0, cache1))

    def test_captured_graph_padding_rows(self):
        # A captured decode graph pads the batch with slot_id < 0 rows whose
        # state must be left untouched and whose output is the zero-state one.
        x = _inputs(32, seed=11, pad_rows=4)
        out0, cache0 = _two_kernel_path(x)
        out1, cache1 = _fused_path(x)
        self.assertTrue(torch.equal(out0, out1))
        self.assertTrue(torch.equal(cache0, cache1))

    def test_fp32_key(self):
        x = _inputs(16, seed=3)
        x["k"] = x["k"].float()
        out0, cache0 = _two_kernel_path(x)
        out1, cache1 = _fused_path(x)
        self.assertTrue(torch.equal(out0, out1))
        self.assertTrue(torch.equal(cache0, cache1))

    def test_other_head_counts(self):
        # Generality of the kernel (the dispatch guard restricts production to
        # H*D = local key dim, but the maths must hold elsewhere).
        for H in (5, 10, 20):
            with self.subTest(H=H):
                x = _inputs(16, H=H, seed=H)
                out0, cache0 = _two_kernel_path(x)
                out1, cache1 = _fused_path(x)
                self.assertTrue(torch.equal(out0, out1))
                self.assertTrue(torch.equal(cache0, cache1))


class TestGatesFp32Outputs(unittest.TestCase):
    """``rwkv7_gates(out_dtype=float32)`` must equal the bf16-buffer chain.

    That is what lets the decode path drop ``rwkv7_cast4``: the gate kernel
    reproduces the bf16 rounding its old bf16 output buffers applied, so the
    fp32 values are the ones cast4 used to produce.
    """

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping RWKV7 tests")

    def test_fp32_matches_cast4_chain(self):
        T, H, D = 128, 40, 64
        torch.manual_seed(0)
        w_pre = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        a_pre = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        v_pre = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        v = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        v_first = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)

        w1, a1, v1 = rwkv7_gates(w_pre, a_pre, v_pre, v, v_first, LOG_DECAY_SCALE)
        self.assertEqual(w1.dtype, torch.bfloat16)
        w2, a2, v2 = rwkv7_gates(
            w_pre, a_pre, v_pre, v, v_first, LOG_DECAY_SCALE, out_dtype=torch.float32
        )
        self.assertEqual(w2.dtype, torch.float32)
        self.assertTrue(torch.equal(w1.float(), w2))
        self.assertTrue(torch.equal(a1.float(), a2))
        self.assertTrue(torch.equal(v1.float(), v2))

    def test_fp32_without_value_lerp(self):
        # Layer 0: HAS_V is False and the value tensor is passed through.
        T, H, D = 64, 40, 64
        torch.manual_seed(1)
        w_pre = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        a_pre = torch.randn(T, H * D, device="npu", dtype=torch.bfloat16)
        w2, a2, v2 = rwkv7_gates(
            w_pre, a_pre, None, None, None, LOG_DECAY_SCALE, out_dtype=torch.float32
        )
        w1, a1, v1 = rwkv7_gates(w_pre, a_pre, None, None, None, LOG_DECAY_SCALE)
        self.assertIsNone(v2)
        self.assertTrue(torch.equal(w1.float(), w2))
        self.assertTrue(torch.equal(a1.float(), a2))


class TestMix6DeltaFusion(unittest.TestCase):
    """``delta = shift_cache - hidden`` folded into ``rwkv7_mix6`` (F3)."""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping RWKV7 tests")

    def test_matches_two_kernel_chain(self):
        # The model's width (H=2560) and both graph-friendly batch sizes.
        for B in (8, 128):
            with self.subTest(B=B):
                H = 2560
                torch.manual_seed(B)
                x = torch.randn(B, H, device="npu", dtype=torch.bfloat16)
                cached = torch.randn(B, H, device="npu", dtype=torch.float32)
                xs = [
                    torch.randn(H, device="npu", dtype=torch.float32)
                    for _ in range(6)
                ]
                delta = rwkv7_delta(cached, x)
                expected = rwkv7_mix6(x, delta, *xs)
                actual = rwkv7_mix6(x, None, *xs, cached=cached)
                for ref, got in zip(expected, actual):
                    self.assertTrue(torch.equal(ref, got))

    def test_other_width_falls_back(self):
        # H=2500 is not tile-friendly: the wrapper must keep the delta path.
        H = 2500
        torch.manual_seed(0)
        x = torch.randn(4, H, device="npu", dtype=torch.bfloat16)
        cached = torch.randn(4, H, device="npu", dtype=torch.float32)
        xs = [torch.randn(H, device="npu", dtype=torch.float32) for _ in range(6)]
        delta = rwkv7_delta(cached, x)
        expected = rwkv7_mix6(x, delta, *xs)
        actual = rwkv7_mix6(x, None, *xs, cached=cached)
        for ref, got in zip(expected, actual):
            self.assertTrue(torch.equal(ref, got))


if __name__ == "__main__":
    unittest.main()
