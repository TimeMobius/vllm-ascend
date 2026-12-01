# RWKV7 / XiaoKe-3B weight quantization on Ascend 910B3 — cost model and measured budget

This note records (a) what the bf16 decode step actually spends its time on, measured
with the Ascend profiler, and (b) what weight quantization can and cannot buy.

## 1. Weight inventory (Xiaoke-5-3B-2611, bf16)

Tensor shapes read from the safetensors headers; decode streams every 2-D weight once
per step (the embedding table is only gathered, not streamed).

| category | per layer | total (32 layers) | share of step weights |
|---|---:|---:|---:|
| FFN `key` (2560x10240) + `value` (10240x2560) | 104.9 MB | 3.355 GB | 60.1 % |
| attention `r/k/v/o_proj` (2560x2560 x4) | 52.4 MB | 1.678 GB | 30.1 % |
| `lm_head` (65536x2560) | — | 0.336 GB | 6.0 % |
| RWKV7 LoRAs (w/a/v/g, 4 x 2 tiny GEMMs) | 5.9 MB | 0.188 GB | 3.4 % |
| **step total** | **163 MB** | **5.557 GB** | 100 % |
| embedding table (not streamed per step) | — | 0.336 GB | — |

The 192 quantizable modules in this checkpoint are FFN + attention projections:
**5.033 GB bf16**, which become **2.517 GB int8** (+ 0.02 GB bf16 scales).

## 2. Measured bf16 decode budget at B=128 (26.33 ms/step)

`/mnt/data/Codes/quant_cwd/prof_base` — torch/msprof trace of 199 steady decode steps,
kernel time summed over the decode-only windows:

| block | ms/step | share | traffic | effective BW |
|---|---:|---:|---:|---:|
| weight GEMMs (FFN+attn+LoRA+lm_head) | 9.72 | 36.9 % | 5.557 GB | **571 GB/s** |
| recurrent state kernel (`rwkv7_recurrent_epilogue_fused`) | 7.73 | 29.4 % | 5.37 GB read+write (fp32 state 2.68 GB) | 695 GB/s |
| everything else (kk_pre, norms, gates, mix6, shift caches, sampler, …) | 8.88 | 33.7 % | — | — |
| **total** | **26.33** | 100 % | | |

So the step is *not* a pure weight-bandwidth problem: only ~37 % of it is spent
streaming weights. The state is pinned to fp32 by the model contract, so its 5.37 GB
of read+write traffic cannot be compressed.

## 3. What quantization can buy (roofline)

Assumption: quantized GEMM keeps the same effective bandwidth (571 GB/s) — i.e. time
scales with bytes. That is the *optimistic* case for this workload; int8tensor-core
compute is already far from the limit at M<=128.

| variant | step weights | weight time | B=128 step | speedup B=128 | B=64 step* | speedup B=64 |
|---|---:|---:|---:|---:|---:|---:|
| bf16 (baseline) | 5.557 GB | 9.72 ms | 26.33 ms | 1.00x | 18.04 ms | 1.00x |
| W8 main projections (FFN+attn) | 3.075 GB | 5.38 ms | 21.99 ms | **1.20x** | 13.70 ms | **1.32x** |
| W8 main + LoRA + lm_head | 3.075 → 2.70 GB | 4.7 ms | 21.3 ms | 1.24x | 13.0 ms | 1.39x |
| W4 main projections | 1.79 GB | 3.13 ms | 19.74 ms | **1.33x** | 11.45 ms | **1.58x** |
| W4 main+LoRA+lm_head | 1.52 GB | 2.66 ms | 19.3 ms | 1.36x | 10.98 ms | 1.64x |
| **zero-weight floor** (all weights free) | 0 | 0 | **16.61 ms** | **1.59x** | 8.32 ms | 2.17x |

\* B=64 decomposition from the same profile scaled by batch: state 3.87 ms, other 4.45 ms.

Key consequences:

1. **At B=128 no weight quantization can reach 1.5x**: the non-weight floor is 16.6 ms,
   i.e. 1.59x even if the weights were free. W8 projects to ~1.2x, W4 to ~1.35x.
2. **At B<=8 the weights are ~90 % of the step**, so W8 is expected to give ~1.8x and
   W4 ~1.9x there. Quantization moves the decode bottleneck from bandwidth to the
   fp32 recurrent state at high batch.
3. lm_head + LoRA add only 9.4 % of the weight bytes; quantizing them is worth
   ~0.6-0.7 ms at B=128 and needs model-side changes (RWKV7 builds `ParallelLMHead`
   without a quant config, and `compute_logits` casts to the *weight* dtype).

## 4. Measured result (filled in as runs complete)

See `results.md` for the W8A8_DYNAMIC / W8A16 tables (ITL, throughput, memory, quality).
