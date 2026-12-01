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

from vllm_ascend.ops.triton.fla.rwkv7_kk_pre import rwkv7_kk_pre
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


if __name__ == "__main__":
    unittest.main()
