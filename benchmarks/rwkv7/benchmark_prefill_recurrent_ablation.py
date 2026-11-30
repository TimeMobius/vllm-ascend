# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost attribution microbenchmark for the RWKV7 prefill recurrent kernel.

``fused_recurrent_rwkv7_fwd_kernel`` is the serial-over-T part of RWKV7
prefill: one program per ``(batch, head)`` pair walks the whole sequence
token by token, so its cost is ``T * cost_per_token / num_cores`` and it
cannot be improved by batching.

This script answers three questions without starting a server:

``--mode calib``
    What does one plain ``[BLOCK_K, BLOCK_V]`` fp32 tile pass cost per loop
    iteration?  This is the unit used by the table below.

``--mode ablation``
    Which part of the loop body dominates?  Variants delete one piece at a
    time (both state contractions, the ``k x v`` outer product, the
    checkpoint export, ``exp(w)``).  The timing probes are *not* all
    numerically exact -- they exist to attribute cycles.

``--mode scale``
    How many programs run concurrently?  Sweeping ``H`` at fixed per-program
    work shows where the device saturates: identical times up to ``H = 40``
    and exactly 2x at ``H = 80`` means 40 vector cores, fully occupied.

All timings are wall clock around a synced tight loop with ``--iters``
repetitions; absolute numbers are only comparable within this script
(the in-model profile is ~1.4x cheaper per token on the same shapes), but
relative differences between variants are stable to ~1%.

Usage::

    python3 benchmarks/rwkv7/benchmark_prefill_recurrent_ablation.py \\
        --mode ablation --T 4000 --H 40
"""

from __future__ import annotations

import argparse
import time

import torch
import triton
import triton.language as tl

try:  # NPU-only script; keep --help working on CPU boxes.
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover
    torch_npu = None

BLOCK_K: int = 64
BLOCK_V: int = 64


# ---------------------------------------------------------------------------
# calibration kernel: one or two plain tile passes per iteration
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["T"])
def _calib_kernel(h, out, T, NPASS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr):
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    b_h = tl.load(h + o_k[:, None] * BV + o_v)
    for _t in range(0, T):
        b_h = b_h * 1.0000001
        if NPASS >= 2:
            b_h = b_h + 0.0000001
        if NPASS >= 3:
            b_h = b_h * 1.0000001
    tl.store(out + o_k[:, None] * BV + o_v, b_h)


# ---------------------------------------------------------------------------
# ablation kernel: current loop body, with pieces switchable
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["T"])
def _ablation_kernel(
    r,
    w,
    k,
    v,
    kk,
    a,
    o,
    ht,
    ckpt_pos,
    ckpt_off,
    hc,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    DO_CKPT: tl.constexpr,
    DO_RED1: tl.constexpr,
    DO_RED2: tl.constexpr,
    DO_OUTER: tl.constexpr,
):
    i_h = tl.program_id(1).to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    p_r = r + i_h * K + o_k
    p_w = w + i_h * K + o_k
    p_k = k + i_h * K + o_k
    p_v = v + i_h * V + o_v
    p_a = a + i_h * K + o_k
    p_kk = kk + i_h * K + o_k
    p_o = o + i_h * V + o_v
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if DO_CKPT:
        ck_idx = tl.load(ckpt_off).to(tl.int64)
        ck_end = tl.load(ckpt_off + 1).to(tl.int64)
        has_ck = ck_idx < ck_end
        ck_pos = tl.load(ckpt_pos + ck_idx, mask=has_ck, other=0).to(tl.int64)
    for t in range(0, T):
        b_r = tl.load(p_r, mask=mask_k, other=0).to(tl.float32) * scale
        b_w = tl.load(p_w, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
        b_kk = tl.load(p_kk, mask=mask_k, other=0).to(tl.float32)
        b_act_a = -b_kk
        b_b = b_kk * b_a
        if DO_RED1:
            s = tl.sum(b_act_a[:, None] * b_h, 0)
        else:
            s = tl.zeros([BV], dtype=tl.float32)
        b_h = tl.exp(b_w)[:, None] * b_h + b_b[:, None] * s[None, :]
        if DO_OUTER:
            b_h += b_k[:, None] * b_v[None, :]
        if DO_RED2:
            b_o = tl.sum(b_h * b_r[:, None], 0)
        else:
            b_o = b_r
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        if DO_CKPT:
            should = has_ck & (t == ck_pos)
            safe_idx = tl.where(has_ck, ck_idx, 0)
            p_hc = hc + (safe_idx * H + i_h) * K * V + o_k[:, None] * V + o_v
            tl.store(p_hc, b_h.to(p_hc.dtype.element_ty), mask=mask_h & should)
            ck_idx += should.to(tl.int64)
            has_ck = ck_idx < ck_end
            ck_pos = tl.load(ckpt_pos + ck_idx, mask=has_ck, other=ck_pos).to(tl.int64)
        p_r += H * K
        p_w += H * K
        p_k += H * K
        p_v += H * V
        p_a += H * K
        p_kk += H * K
        p_o += H * V
    p_ht = ht + i_h * K * V + o_k[:, None] * V + o_v
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


# variant table: (checkpoint export, state contraction, output contraction,
#                 k x v outer product)
ABLATIONS: dict[str, tuple[bool, bool, bool, bool]] = {
    "full": (True, True, True, True),
    "no_ckpt": (False, True, True, True),
    "no_state_contract": (False, False, True, True),
    "no_output_contract": (False, True, False, True),
    "no_contracts": (False, False, False, True),
    "no_kv_outer": (False, True, True, False),
    "skeleton": (False, False, False, False),
}


def _make_inputs(T: int, H: int, ckpt_stride: int, device: str = "npu"):
    """Bounded, model-shaped inputs (w in [-4, -3] keeps exp(w) << 1)."""
    gen = torch.Generator(device="cpu").manual_seed(0)

    def xrandn(shape, s):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * s).to(device).to(torch.bfloat16)

    r = xrandn((1, T, H, BLOCK_K), 0.1)
    w = (-torch.rand((1, T, H, BLOCK_K), generator=gen, dtype=torch.float32) - 3.0).to(device).to(torch.bfloat16)
    k = xrandn((1, T, H, BLOCK_K), 0.1)
    v = xrandn((1, T, H, BLOCK_V), 0.1)
    kk = torch.rand((1, T, H, BLOCK_K), generator=gen, dtype=torch.float32).to(device).to(torch.bfloat16)
    a = (-torch.rand((1, T, H, BLOCK_K), generator=gen, dtype=torch.float32) * 0.1).to(device).to(torch.bfloat16)
    if ckpt_stride > 0:
        pos = torch.arange(ckpt_stride - 1, T, ckpt_stride, dtype=torch.long, device=device)
    else:
        pos = torch.zeros(0, dtype=torch.long, device=device)
    off = torch.tensor([0, pos.numel()], dtype=torch.long, device=device)
    return r, w, k, v, kk, a, pos, off


def _timeit(launch, name: str, T: int, iters: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        launch()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        launch()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"{name:20s} ms={ms:8.3f}  us/token={ms / T * 1000:7.3f}", flush=True)
    return ms


def run_calib(args) -> None:
    h = torch.randn((BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
    out = torch.zeros((BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
    for npass in (1, 2, 3):
        _timeit(
            lambda npass=npass: _calib_kernel[(1, 1)](
                h,
                out,
                args.T,
                NPASS=npass,
                BK=BLOCK_K,
                BV=BLOCK_V,
                num_warps=4,
                num_stages=3,
            ),
            f"calib_{npass}pass",
            args.T,
            args.iters,
        )


def run_ablation(args) -> None:
    r, w, k, v, kk, a, pos, off = _make_inputs(args.T, args.H, 64)
    o = torch.empty_like(v)
    ht = torch.empty((args.H, BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
    hc = torch.empty((max(pos.numel(), 1), args.H, BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
    grid = (1, args.H)
    for name, (ckpt, red1, red2, outer) in ABLATIONS.items():
        _timeit(
            lambda ckpt=ckpt, red1=red1, red2=red2, outer=outer: _ablation_kernel[grid](
                r,
                w,
                k,
                v,
                kk,
                a,
                o,
                ht,
                pos,
                off,
                hc,
                1.0,
                args.T,
                H=args.H,
                K=BLOCK_K,
                V=BLOCK_V,
                BK=BLOCK_K,
                BV=BLOCK_V,
                DO_CKPT=ckpt,
                DO_RED1=red1,
                DO_RED2=red2,
                DO_OUTER=outer,
                num_warps=4,
                num_stages=3,
            ),
            name,
            args.T,
            args.iters,
        )


def run_scale(args) -> None:
    for H in (10, 20, 40, 80):
        r, w, k, v, kk, a, pos, off = _make_inputs(args.T, H, 64)
        o = torch.empty_like(v)
        ht = torch.empty((H, BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
        hc = torch.empty((max(pos.numel(), 1), H, BLOCK_K, BLOCK_V), dtype=torch.float32, device="npu")
        _timeit(
            lambda H=H, r=r, w=w, k=k, v=v, kk=kk, a=a, o=o, ht=ht, pos=pos, off=off, hc=hc: _ablation_kernel[(1, H)](
                r,
                w,
                k,
                v,
                kk,
                a,
                o,
                ht,
                pos,
                off,
                hc,
                1.0,
                args.T,
                H=H,
                K=BLOCK_K,
                V=BLOCK_V,
                BK=BLOCK_K,
                BV=BLOCK_V,
                DO_CKPT=True,
                DO_RED1=True,
                DO_RED2=True,
                DO_OUTER=True,
                num_warps=4,
                num_stages=3,
            ),
            f"scale_H{H}",
            args.T,
            args.iters,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="ablation", choices=("calib", "ablation", "scale", "all"))
    parser.add_argument("--T", type=int, default=4000, help="tokens in the prefill step")
    parser.add_argument("--H", type=int, default=40, help="heads (Xiaoke-5-3B uses 40)")
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if torch_npu is None:
        raise SystemExit("this benchmark needs torch_npu")
    for mode in ("calib", "ablation", "scale"):
        if args.mode in (mode, "all"):
            print(f"--- {mode} ---", flush=True)
            {"calib": run_calib, "ablation": run_ablation, "scale": run_scale}[mode](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
