"""Numerical + latency regression for the chunked RWKV-7 prefill scan (310P).

The chunked scan replaces the per-token recurrence with a WY-transform chunk
scan (see ``vllm_ascend/models/rwkv7_chunked_prefill.py``).  This test checks it
against the production per-token implementation ``batched_varlen_scan``:

  * out/state relative error < 1e-5 for single-sequence and ragged varlen calls;
  * repeated calls return identical tensors;
  * latency of both paths at the model shape (T=1700, H heads per rank).

Run on a 310P host:

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ascendc/test_rwkv7_chunked_scan_310p.py

Note: the first call pays the CANN per-shape JIT compile (tens of seconds to
minutes on 310P); every timed number below is measured after a warmup call.
"""

import sys
import time

import torch
import torch_npu  # noqa: F401  (registers the NPU device)

from vllm_ascend.models.rwkv7_batched_prefill import batched_varlen_scan
from vllm_ascend.models.rwkv7_chunked_prefill import chunked_varlen_scan, set_hi_lo

TOLERANCE = 1e-5
CHUNK = 64


def _inputs(lengths, heads, device="npu:0", seed=0):
    total = sum(lengths)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (total, heads, 64)

    def rnd(scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).to(device)

    r = rnd()
    w = (-torch.rand(shape, generator=gen) * 0.6065).to(device)
    k = rnd()
    v = rnd()
    kk = torch.nn.functional.normalize(rnd(), dim=-1)
    a = torch.rand(shape, generator=gen).to(device)
    state = torch.randn(len(lengths), heads, 64, 64, generator=gen).to(device)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return r, w, k, v, kk, a, state, cu


def _rel(actual, expected):
    actual = actual.float()
    expected = expected.float()
    return float((actual - expected).abs().max() / expected.abs().max())


def _bench(fn, iters=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def main() -> int:
    set_hi_lo(True)
    failures = 0
    cases = [
        ((64,), 1),
        ((256,), 10),
        ((1700,), 10),
        ((64, 128), 10),
        ((37, 50), 4),
    ]
    for lengths, heads in cases:
        r, w, k, v, kk, a, state, cu = _inputs(lengths, heads)
        ref_out, ref_state = batched_varlen_scan(r, w, k, v, kk, a, cu, initial_state=state)
        out, final_state = chunked_varlen_scan(r, w, k, v, kk, a, cu, initial_state=state, chunk_size=CHUNK)
        torch.npu.synchronize()
        again_out, again_state = chunked_varlen_scan(
            r, w, k, v, kk, a, cu, initial_state=state, chunk_size=CHUNK
        )
        torch.npu.synchronize()

        out_err = _rel(out, ref_out)
        state_err = _rel(final_state, ref_state)
        deterministic = torch.equal(out, again_out) and torch.equal(final_state, again_state)
        ok = out_err < TOLERANCE and state_err < TOLERANCE and deterministic
        failures += 0 if ok else 1
        del ref_out, ref_state, out, final_state, again_out, again_state
        print(
            "  lengths=%-10s H=%-2d out_err=%.2e state_err=%.2e deterministic=%s %s"
            % (lengths, heads, out_err, state_err, deterministic, "OK" if ok else "FAIL")
        )

    # latency at the deployment shape (TP=4 -> 10 local heads)
    r, w, k, v, kk, a, state, cu = _inputs((1700,), 10)
    t_chunk = _bench(lambda: chunked_varlen_scan(r, w, k, v, kk, a, cu, initial_state=state, chunk_size=CHUNK))
    t_ref = _bench(lambda: batched_varlen_scan(r, w, k, v, kk, a, cu, initial_state=state), iters=3, warmup=1)
    print("  latency T=1700 H=10: chunked=%.1f ms  token-loop=%.1f ms  speedup=%.2fx"
          % (t_chunk, t_ref, t_ref / t_chunk))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
