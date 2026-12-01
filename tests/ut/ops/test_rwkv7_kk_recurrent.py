# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the fused ``kk_pre`` + recurrent prefill scan.

The fused kernel replaces two launches (``rwkv7_kk_pre`` then
``fused_recurrent_rwkv7``) with one.  It is an exact rewrite, not an
approximation: same loads, same fp32 expressions, same 64-lane reduction, so
every output -- the recurrent state, the checkpoint states, the adjusted key and
the normalised key the epilogue consumes -- must be ``torch.equal``, never
merely close.  These tests assert exactly that across chunk shapes, dtypes,
variable-length batches and the checkpoint plan the cache-all prefill uses.
"""

import unittest

import torch

from vllm_ascend.ops.triton.fla.fused_recurrent_rwkv7 import (
    fused_recurrent_rwkv7,
)
from vllm_ascend.ops.triton.fla.rwkv7_kk_pre import rwkv7_kk_pre
from vllm_ascend.ops.triton.fla.rwkv7_kk_recurrent import (
    rwkv7_kk_recurrent_fused,
)


def _decay(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    """``exp(w)`` must stay in (0, 1) as in the model, not saturate."""
    raw = torch.randn(*shape, device="npu", dtype=torch.float32)
    return -torch.nn.functional.softplus(raw).to(dtype)


def _inputs(T, H, D, V, key_dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    return {
        "k": torch.randn(T, H, D, device="npu", dtype=key_dtype),
        "a": torch.randn(T, H, D, device="npu", dtype=key_dtype),
        "r": torch.randn(T, H, D, device="npu", dtype=key_dtype),
        "w": _decay(T, H, D, dtype=key_dtype),
        "v": torch.randn(T, H, V, device="npu", dtype=torch.float32),
        "k_k": torch.randn(H, D, device="npu", dtype=torch.float32) * 0.1,
        "k_a": torch.randn(H, D, device="npu", dtype=torch.float32) * 0.1,
        "h0": torch.randn(H, D, V, device="npu", dtype=torch.float32) * 0.05,
        "r_k": torch.randn(H, D, device="npu", dtype=torch.float32),
    }


def _checkpoint_plan(T, count=3):
    step = max(1, T // count)
    positions = torch.arange(0, T, step, device="npu", dtype=torch.int32)[:count]
    offsets = torch.tensor([0, positions.numel()], device="npu", dtype=torch.int32)
    return positions, offsets


def _initial_state(x, cu_seqlens):
    """One initial state per sequence, as the caller passes it."""
    nseq = int(cu_seqlens.numel()) - 1
    return x["h0"].unsqueeze(0).expand(nseq, -1, -1, -1).contiguous()


def _two_kernel_path(x, cu_seqlens, ckpt=None):
    k_adj, kk = rwkv7_kk_pre(k=x["k"], k_k=x["k_k"], a=x["a"], k_a=x["k_a"])
    positions, offsets = ckpt if ckpt is not None else (None, None)
    o, ht, hc = fused_recurrent_rwkv7(
        x["r"].unsqueeze(0),
        x["w"].unsqueeze(0),
        k_adj.unsqueeze(0),
        x["v"].unsqueeze(0),
        kk.unsqueeze(0),
        x["a"].unsqueeze(0),
        initial_state=_initial_state(x, cu_seqlens),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        checkpoint_positions=positions,
        checkpoint_offsets=offsets,
        output_checkpoint_states=ckpt is not None,
    )
    return k_adj, kk, o, ht, hc


def _fused_path(
    x, cu_seqlens, ckpt=None, write_pre=True, k_adj_out=None, kk_out=None, want_corr=False
):
    positions, offsets = ckpt if ckpt is not None else (None, None)
    o, ht, hc, k_adj, kk, corr = rwkv7_kk_recurrent_fused(
        x["r"].unsqueeze(0),
        x["w"].unsqueeze(0),
        x["k"].unsqueeze(0),
        x["v"].unsqueeze(0),
        x["a"].unsqueeze(0),
        x["k_k"],
        x["k_a"],
        r_k=x["r_k"] if want_corr else None,
        initial_state=_initial_state(x, cu_seqlens),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        checkpoint_positions=positions,
        checkpoint_offsets=offsets,
        output_checkpoint_states=ckpt is not None,
        write_pre=write_pre,
        k_adj_out=k_adj_out,
        kk_out=kk_out,
    )
    return k_adj.squeeze(0), kk.squeeze(0), o, ht, hc, corr


class TestKKRecurrentFusedParity(unittest.TestCase):
    """The fused scan must be bit-identical to the two-kernel sequence."""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping RWKV7 tests")

    def _assert_identical(self, x, cu_seqlens, ckpt=None):
        base = _two_kernel_path(x, cu_seqlens, ckpt)
        fused = _fused_path(x, cu_seqlens, ckpt)[:5]
        names = ("k_adj", "kk", "output", "final_state", "checkpoint_states")
        for name, expected, actual in zip(names, base, fused):
            with self.subTest(tensor=name):
                if expected is None:
                    self.assertIsNone(actual, f"{name} unexpectedly produced")
                    continue
                self.assertIsNotNone(actual, f"{name} missing from the fused scan")
                self.assertEqual(expected.dtype, actual.dtype, name)
                self.assertTrue(
                    torch.equal(expected, actual),
                    f"{name} differs: max|d|="
                    f"{(expected.float() - actual.float()).abs().max().item()}",
                )


    def test_correction_scale_feeds_the_epilogue_exactly(self):
        """``corr_scale`` from the scan must reproduce the epilogue's own sum.

        The epilogue only uses ``r``/``k`` for ``sum(r * k * r_k)``; when the
        scan hands that scalar over, the whole epilogue output has to stay
        bit-identical, otherwise the prefill would change the last bits of every
        logit.
        """
        from vllm_ascend.models.rwkv7 import select_epilogue_rows
        from vllm_ascend.ops.triton.fla.rwkv7_epilogue import (
            rwkv7_lnx_rkvres_xg,
            rwkv7_lnx_rkvres_xg_with_corr,
        )

        T, H, D, V = 64, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        x = _inputs(T, H, D, V)
        k_adj, kk, o, ht, hc, corr = _fused_path(x, cu, want_corr=True)
        self.assertIsNotNone(corr)
        self.assertEqual(corr.numel(), T * H)

        nw = torch.randn(H * V, device="npu", dtype=torch.float32)
        nb = torch.randn(H * V, device="npu", dtype=torch.float32)
        gate = torch.randn(T, H * V, device="npu", dtype=torch.float32)
        v = x["v"]
        eps = 1e-6

        # The two-buffer path picks its row tiling from the shape; the corr
        # path is handed the same value so both tile identically.  (Matching
        # the compiler's contraction needs the scalar-row kernel: the row-tiled
        # variant moves the last fp32 bit on a handful of rows.)
        rows = select_epilogue_rows(T, H)
        expected = rwkv7_lnx_rkvres_xg(
            o.squeeze(0), x["r"].float(), k_adj, v, x["r_k"], nw, nb, gate,
            eps=eps, output_dtype=torch.bfloat16, rows=rows,
        )
        for corr_rows in (rows, 8):
            with self.subTest(rows=corr_rows):
                actual = rwkv7_lnx_rkvres_xg_with_corr(
                    o.squeeze(0), v, corr, nw, nb, gate,
                    eps=eps, output_dtype=torch.bfloat16, rows=corr_rows,
                )
                self.assertTrue(torch.equal(expected, actual))

    def test_single_sequence(self):
        T, H, D, V = 128, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu)

    def test_real_head_count(self):
        T, H, D, V = 96, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu)

    def test_fp32_key_dtype(self):
        T, H, D, V = 64, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V, torch.float32), cu)

    def test_checkpoint_states(self):
        T, H, D, V = 200, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu, _checkpoint_plan(T))

    def test_non_uniform_batch(self):
        # One varlen batch whose four requests have very different lengths.
        T, H, D, V = 250, 40, 64, 64
        cu = torch.tensor([0, 1, 7, 63, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu)

    def test_non_uniform_batch_with_checkpoints(self):
        T, H, D, V = 250, 40, 64, 64
        seqs = [0, 1, 7, 63, T]
        cu = torch.tensor(seqs, device="npu", dtype=torch.int32)
        # One checkpoint for each of the two short requests, none for the long
        # ones: every exported row must be written, or the comparison would
        # read uninitialised memory.
        positions = torch.tensor([0, 1], device="npu", dtype=torch.int32)
        offsets = torch.tensor([0, 1, 2, 2, 2], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu, (positions, offsets))

    def test_single_token_per_request(self):
        # Decode-shaped: one token per sequence, no scan step to amortise.
        T, H, D, V = 5, 40, 64, 64
        cu = torch.tensor([0, 1, 2, 3, 4, 5], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu)

    def test_boundary_token_counts(self):
        # Every rung the prefill graph captures near 1, plus odd/even tiles.
        for T in (1, 2, 3, 7, 16, 17, 64):
            with self.subTest(T=T):
                H, D, V = 40, 64, 64
                cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
                self._assert_identical(_inputs(T, H, D, V, seed=T), cu)

    def test_other_geometry(self):
        # The kernel is generic over head geometry; the call-site guard is what
        # restricts production to 64 lanes.
        T, H, D, V = 32, 4, 32, 48
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        self._assert_identical(_inputs(T, H, D, V), cu)

    def test_no_materialised_pre_outputs(self):
        # write_pre=False is the "epilogue has its own inputs" variant: the
        # outputs must still be identical, only k_adj/kk stay untouched.
        T, H, D, V = 64, 40, 64, 64
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        x = _inputs(T, H, D, V)
        k_adj_ref, kk_ref, o, ht, _ = _two_kernel_path(x, cu)

        k_adj = torch.full((1, T, H, D), -7.0, device="npu", dtype=torch.float32)
        kk = torch.full((1, T, H, D), -7.0, device="npu", dtype=torch.float32)
        _, _, fo, fht, _, _ = _fused_path(
            x, cu, write_pre=False, k_adj_out=k_adj, kk_out=kk
        )
        self.assertTrue(torch.equal(o, fo))
        self.assertTrue(torch.equal(ht, fht))
        # The supplied buffers are untouched: the epilogue owns its inputs.
        self.assertEqual(int((k_adj == -7.0).sum().item()), k_adj.numel())
        self.assertEqual(int((kk == -7.0).sum().item()), kk.numel())

        # ... and with write_pre=True they carry exactly the two-kernel outputs.
        fk, fkk, fo, fht, _, _ = _fused_path(
            x, cu, write_pre=True, k_adj_out=k_adj, kk_out=kk
        )
        self.assertTrue(torch.equal(fk, k_adj_ref))
        self.assertTrue(torch.equal(fkk, kk_ref))
        self.assertTrue(torch.equal(o, fo))
        self.assertTrue(torch.equal(ht, fht))


class TestRecurrentTwoKernelPathUnchanged(unittest.TestCase):
    """The fused entry point must not perturb the existing kernels."""

    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU not available, skipping RWKV7 tests")

    def test_kk_pre_still_matches_its_reference(self):
        # Decode keeps calling the standalone rwkv7_kk_pre; its output is what
        # the fused path claims to reproduce, so pin it down on its own.
        T, H, D = 64, 40, 64
        x = _inputs(T, H, D, D)
        k_adj, kk = rwkv7_kk_pre(k=x["k"], k_k=x["k_k"], a=x["a"], k_a=x["k_a"])
        # Mirror the kernel's contract: every input is upcast to fp32 first.
        # (A bf16 ``a - 1`` would round the subtraction, which the kernel -- and
        # therefore the model -- never does.)
        k32 = x["k"].float()
        ref_kk = torch.nn.functional.normalize(k32 * x["k_k"], dim=-1, p=2.0)
        ref_k = k32 * (1 + (x["a"].float() - 1) * x["k_a"])
        # Torch is a different compiler (it contracts the multiply-add and
        # reduces with its own tree), so the standalone op agrees with it to an
        # ulp; the bit-exact contract is between the two Triton forms above.
        torch.testing.assert_close(k_adj, ref_k.to(k_adj.dtype), atol=0.0, rtol=1e-6)
        torch.testing.assert_close(kk, ref_kk.to(kk.dtype), atol=0.0, rtol=1e-6)

    def test_single_token_scan_matches_reference(self):
        # T=1 decode-shaped input through the fused kernel: same state and
        # output as the untouched two-kernel path.
        T, H, D, V = 1, 8, 64, 64
        x = _inputs(T, H, D, V)
        cu = torch.tensor([0, T], device="npu", dtype=torch.int32)
        base = _two_kernel_path(x, cu)
        fused = _fused_path(x, cu)
        for expected, actual in zip(base, fused):
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertTrue(torch.equal(expected, actual))

class TestDispatchRule(unittest.TestCase):
    """Which shapes may be fused without changing a single bit."""

    def test_legacy_kk_pre_shapes_are_exact(self):
        from vllm_ascend.ops.triton.fla.rwkv7_kk_recurrent import (
            rwkv7_kk_recurrent_matches_kk_pre,
        )

        # TP1 (40 local heads) and the other TP splits that keep kk_pre on its
        # legacy one-row kernel.
        for heads in (40, 20, 10, 5):
            with self.subTest(heads=heads):
                self.assertTrue(
                    rwkv7_kk_recurrent_matches_kk_pre(4000, heads, 64)
                )

    def test_tiled_kk_pre_shapes_are_excluded(self):
        from vllm_ascend.ops.triton.fla.rwkv7_kk_recurrent import (
            rwkv7_kk_recurrent_matches_kk_pre,
        )

        # kk_pre takes its token-head tiled kernel here and rounds the L2 sum
        # differently, so the fused scan must not be used.
        for heads in (64, 32, 16, 8):
            with self.subTest(heads=heads):
                self.assertFalse(
                    rwkv7_kk_recurrent_matches_kk_pre(4000, heads, 64)
                )
        # ... unless the token count is below the tiled kernel's floor.
        self.assertTrue(rwkv7_kk_recurrent_matches_kk_pre(2, 8, 64))


if __name__ == "__main__":
    unittest.main()
