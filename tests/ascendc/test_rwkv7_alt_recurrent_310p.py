"""Numerical regression for the 310P AscendC recurrent operator.

Run on a 310P host with the vllm-ascend extension built:

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ascendc/test_rwkv7_alt_recurrent_310p.py

It checks three things the operator must guarantee:
  * output/state agree with the torch reference to better than 1e-5 relative;
  * repeated calls with identical inputs return identical results (the failure
    mode that took the longest to find was non-determinism, not bias);
  * the shape sweep covers batch, sequence and head counts.
"""
import sys

import torch
import torch_npu  # noqa: F401  (registers the NPU device)

import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)
from vllm_ascend.ops.triton.fla.fused_recurrent_rwkv7_ref import (
    rwkv7_recurrent_reference,
)

TOLERANCE = 1e-5
SHAPES = ((1, 1, 1), (1, 2, 1), (1, 1, 2), (1, 8, 2), (2, 4, 2))
HEAD_DIM = 64


def _inputs(batch: int, seq: int, heads: int, device: str):
    gen = torch.Generator(device="cpu").manual_seed(0)
    shape = (batch, seq, heads, HEAD_DIM)
    r = torch.randn(shape, generator=gen).to(device)
    w = (-torch.rand(shape, generator=gen) * 0.5).to(device)
    k = torch.randn(shape, generator=gen).to(device)
    v = torch.randn(shape, generator=gen).to(device)
    kk = torch.randn(shape, generator=gen).to(device)
    a = (torch.rand(shape, generator=gen) * 0.1).to(device)
    state = torch.randn(batch, heads, HEAD_DIM, HEAD_DIM, generator=gen).to(device)
    return r, w, k, v, kk, a, state


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max() / expected.abs().max())


def main() -> int:
    device = "npu:0"
    failures = 0
    for batch, seq, heads in SHAPES:
        r, w, k, v, kk, a, state = _inputs(batch, seq, heads, device)
        ref_out, ref_state = rwkv7_recurrent_reference(
            r, w, k, v, kk, a, initial_state=state, output_final_state=True
        )
        out, final_state = torch.ops._C_ascend.npu_rwkv7_alt_recurrent(r, w, k, v, kk, a, state)
        torch.npu.synchronize()

        out_err = _relative(out, ref_out)
        state_err = _relative(final_state, ref_state)
        repeat_out, repeat_state = torch.ops._C_ascend.npu_rwkv7_alt_recurrent(
            r, w, k, v, kk, a, state
        )
        torch.npu.synchronize()
        deterministic = torch.equal(out, repeat_out) and torch.equal(final_state, repeat_state)

        ok = out_err < TOLERANCE and state_err < TOLERANCE and deterministic
        failures += 0 if ok else 1
        print(
            "  B=%d T=%d H=%d out_err=%.2e state_err=%.2e deterministic=%s %s"
            % (batch, seq, heads, out_err, state_err, deterministic, "OK" if ok else "FAIL")
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
