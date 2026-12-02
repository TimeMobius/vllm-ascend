#!/usr/bin/env python3
"""Stage-1 microbench: bf16 vs int8-dynamic vs int8-static vs W4A8 GEMMs.

Runs only the GEMM kernel in the timed loop (activation already quantized,
per-token scale already computed), so the numbers are device-time dominated
instead of host-dispatch dominated.  The activation-quantization ops are timed
separately.

Shapes are the four linear families of RWKV7/XiaoKe-3B:

    (N, K) in {(2560, 2560)   attention r/k/v/o and 4 LoRA up/down pairs,
               (10240, 2560)  FFN key,
               (2560, 10240)  FFN value,
               (65536, 2560)  lm_head}
    M in {1, 8, 64, 128}
"""

from __future__ import annotations

import statistics
import sys

import torch
import torch_npu

torch.npu.set_device(0)
NZ = 29  # ACL_FORMAT_FRACTAL_NZ


def bench(fn, inner=30, iters=5, warmup=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        st = torch.npu.Event(enable_timing=True)
        en = torch.npu.Event(enable_timing=True)
        st.record()
        for _ in range(inner):
            fn()
        en.record()
        torch.npu.synchronize()
        ts.append(st.elapsed_time(en) / inner)
    return statistics.median(ts) * 1000.0  # us


def make_w8(N, K):
    """Symmetric per-output-channel int8 weight + bf16 scale, plus a static
    (per-tensor activation scale) dequant vector."""
    w = (torch.randn(N, K, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    amax = w.float().abs().amax(1)
    scale = (amax / 127.0).to(torch.bfloat16)
    scale = scale.float()  # quantize against the stored scale
    q = (w.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    w_bf16_nz = torch_npu.npu_format_cast(w.npu().t().contiguous(), NZ)
    w_nz = torch_npu.npu_format_cast(q.npu().t().contiguous(), NZ)
    w_scale_bf16 = scale.to(torch.bfloat16).npu()          # dynamic path (3rd arg)
    input_scale = torch.tensor(0.02, dtype=torch.float32)   # per-tensor act scale
    deq_scale = (scale * input_scale).to(torch.float32).npu()  # static path (3rd arg)
    return w_bf16_nz, w_nz, w_scale_bf16, input_scale, deq_scale


def make_w4(N, K):
    """int4 packed weight for the A8W4 grouped-matmul path (timing only)."""
    q = torch.randint(0, 16, (N // 2, K), dtype=torch.int8).npu()
    packed = torch_npu.npu_format_cast(q.t().unsqueeze(0).contiguous(), NZ).view(torch.int32)
    wscale_fp32 = (torch.rand(N, dtype=torch.float32) * 0.01 + 1e-4).npu()
    wscale_int64 = wscale_fp32.view(torch.int32).to(torch.int64)
    scale_bias = torch.randn(1, N, dtype=torch.float32).npu()
    return packed, wscale_int64, scale_bias


def run_shape(N, K, M, results):
    w_bf16, w_nz, w_scale, input_scale, deq_scale = make_w8(N, K)
    x = torch.randn(M, K, dtype=torch.bfloat16).npu()
    xq = torch.randint(-127, 127, (M, K), dtype=torch.int8).npu()
    xsc = (torch.rand(M, dtype=torch.float32) * 0.01 + 1e-3).npu()

    t_bf16 = bench(lambda: torch.matmul(x, w_bf16))
    t_dyn = bench(lambda: torch_npu.npu_quant_matmul(xq, w_nz, w_scale, pertoken_scale=xsc, output_dtype=torch.bfloat16))
    t_sta = bench(lambda: torch_npu.npu_quant_matmul(xq, w_nz, deq_scale, output_dtype=torch.bfloat16))
    # activation quantization cost (per call)
    t_dq = bench(lambda: torch_npu.npu_dynamic_quant(x, dst_type=torch.int8))
    t_sq = bench(lambda: torch_npu.npu_quantize(x, torch.tensor([0.02], device="npu"), torch.tensor([0], device="npu", dtype=torch.int8), torch.int8))

    row = dict(N=N, K=K, M=M, bf16=t_bf16, dyn=t_dyn, sta=t_sta, dynq=t_dq, staq=t_sq)
    results.append(row)
    print(
        f"N={N:5d} K={K:5d} M={M:3d} | bf16 {t_bf16:7.1f} | dyn {t_dyn:7.1f}"
        f" ({(t_dyn/t_bf16-1)*100:+5.1f}%) | sta {t_sta:7.1f} ({(t_sta/t_bf16-1)*100:+5.1f}%)"
        f" | q_dyn {t_dq:5.1f} q_sta {t_sq:5.1f}",
        flush=True,
    )
    return row


def run_w4(N, K, M):
    packed, wscale, sbias = make_w4(N, K)
    qx = torch.randint(-127, 127, (M, K), dtype=torch.int8).npu()
    xsc = (torch.rand(M, dtype=torch.float32) * 0.01 + 1e-3).npu()
    gl = torch.full((1,), M, dtype=torch.int64, device="npu")

    def call():
        return torch_npu.npu_grouped_matmul(
            x=[qx], weight=[packed], scale=[wscale.reshape(1, 1, -1)],
            bias=[sbias], per_token_scale=[xsc], group_list=gl,
            group_list_type=1, group_type=0, split_item=2,
            output_dtype=torch.bfloat16,
        )[0]

    try:
        t4 = bench(call)
        print(f"N={N:5d} K={K:5d} M={M:3d} | W4A8 {t4:7.1f} us", flush=True)
        return t4
    except Exception as exc:  # noqa: BLE001
        print(f"N={N:5d} K={K:5d} M={M:3d} | W4A8 failed: {repr(exc)[:160]}", flush=True)
        return None


if __name__ == "__main__":
    shapes = [(2560, 2560), (10240, 2560), (2560, 10240), (65536, 2560)]
    results = []
    for N, K in shapes:
        for M in (1, 8, 64, 128):
            run_shape(N, K, M, results)
    print("\n--- W4A8 (grouped_matmul A8W4) ---")
    for N, K in shapes:
        for M in (1, 8, 64, 128):
            run_w4(N, K, M)
