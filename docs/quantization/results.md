# RWKV7 / XiaoKe-3B quantization — measured results

Hardware: single Ascend 910B3, TP=1, `FULL_AND_PIECEWISE`, prefix caching on,
`max-num-seqs 128`, `max-num-batched-tokens 32768`. Baseline is the untouched
bf16 model on the same commit (`fix/rwkv7-api-compat`, `410f74f8a`).
ITL numbers are medians from `itl_precise.py` (160 generated tokens, 2 reps,
`temperature=0`, `ignore_eos`).

## 1. Decode latency

| variant | B=1 | B=8 | B=64 | B=128 | speedup @128 |
|---|---:|---:|---:|---:|---:|
| bf16 baseline (dev3) | 7.77 | 9.70 | 18.04 | 26.33 | 1.00x |
| W8A8 full (FFN+attn+o_proj) | 8.12 | 10.23 | 17.58 | 26.55 | 0.99x |
| W8A16 full (weight-only int8) | 7.07 | 9.06 | 17.99 | 34.22 | 0.77x |
| FFN-only W8A8 (v1 ckpt, dev4) | 7.46 | 9.32 | 17.12 | 24.53 | 1.07x |
| **FFN-only W8A8 (v2 ckpt, dev3)** | 7.49 | 9.31 | 17.43 | **24.85** | **1.06x** |
| FFN-only v2 + bf16 state | 7.46 | 9.27 | 16.97 | 24.38 | 1.08x |
| FFN-only v2 + bf16 state + shift-direct | 7.40 | 8.88 | 16.80 | 24.23 | 1.09x |

Run-to-run spread on the same server is +-0.3 ms at B=128; the v1/v2 rows are
different checkpoint revisions measured on different NPUs (dev4 vs dev3).
`bf16 state` and `shift-direct` are opt-in switches (default off); their A/B
deltas are discussed in §5 and §6.

## 2. Memory

| variant | model memory | mamba KV capacity |
|---|---:|---:|
| bf16 | 5.49 GiB | 35,913,728 tokens |
| W8A8 full | 3.15 GiB | 37,830,656 tokens |
| W8A8 FFN-only | 3.93 GiB | 37,191,680 tokens |
| bf16 + bf16 state | 5.49 GiB | **71,843,840 tokens (2.0x)** |

## 3. Quality (teacher-forced, 28 prompts, identical contexts)

`eval_quality.py score` feeds the bf16 continuation back into both models
through `prompt_logprobs`, so every position is scored on the same context
(greedy text comparison after the first near-tie is not meaningful).

| variant | top-1 agreement | KL(bf16‖quant) median / p90 / max (nats) | greedy text exact | same first 48 chars |
|---|---:|---|---:|---:|
| W8A8 FFN-only (v1) | **96.96 %** | **0.0251 / 0.0451 / 0.0692** | 35.7 % | 75.0 % |
| W8A8 FFN-only (v2) | **97.12 %** | **0.0210 / 0.0501 / 0.0708** | 35.7 % | 75.0 % |
| W8A8 full | 93.97 % | 0.0630 / 0.1034 / 0.1346 | 35.7 % | 57.1 % |
| bf16 state | **99.89 %** | **0.00005 / 0.00069 / 0.01670** | 100 % (qa8) | — |
| FFN-only + bf16 state | 96.96 % | 0.0235 / 0.0467 / 0.0709 | — | — |

Reading: per-token activation quantization doubles the (already small)
distribution shift; weight-only FFN quantization is nearly lossless. The
"greedy text exact 35.7 %" number is *not* a quality regression by itself:
RWKV7 greedy decoding flips at near-ties after ~55 characters on average,
and the same model flips tokens under different kernel configurations
(see `qa8` note in `DELIVERY.md`).

`qa8` (8 short prompts): bf16-state reproduces all 8 verbatim; full W8A8
reproduces 7/8 (`very good` → `very nice`); FFN-only reproduces 6/8 -- the
two differences are semantically equivalent paraphrases (`very good` →
`very nice`; the factorial answer adds a `n == 1` guard and a markdown
fence).  Greedy short answers are not a precise instrument; the
teacher-forced numbers above are.

## 4. Why full W8A8 does not help (profiler, B=128)

| kernel group | bf16 | W8A8 full |
|---|---:|---:|
| FFN GEMMs (10240x2560) | 4.45 ms (69.6 us/call) | **1.70 ms (26.6 us/call, 985 GB/s)** |
| attention r/k/v/o GEMMs (2560²) | 2.21 ms (27 us/call) | 3.84 ms (27-34 us/call) |
| LoRA GEMMs | 1.79 ms | 1.79 ms |
| lm_head | 0.38 ms | 0.38 ms |

The 2560² int8 GEMM has a ~25 us fixed cost and is *not* bandwidth-bound
(6.55 MB / 27 us ≈ 240 GB/s), so quantizing the attention projections loses
more than it gains. FFN quantization does hit 985 GB/s and is worth keeping.

## 5. Recurrent state kernel: not memory-bound

Claim under test: the 7.73 ms state kernel at B=128 moves 5.37 GB (fp32 state)
at only 695 GB/s and could be pushed to 900+ GB/s.

| experiment | result |
|---|---|
| state dtype → bf16 (halves state bytes) | kernel **8.29 ms**, step 25.50 ms (-3 % only) |
| isolated kernel, fp32 state, L2-resident | 218.7 us/layer = 7.00 ms/step |
| isolated kernel, bf16 state, L2-resident | 233.5 us/layer = 7.47 ms/step (slower) |
| pure state copy (same grid/shape) | 73.7 us/layer (2.36 ms/step) |
| state update without epilogue | 146.6 us/layer (4.69 ms/step) |

The kernel time does not scale with bytes: halving the state width leaves it
unchanged, and it is just as slow when the state is resident in L2. It is
bound by the per-program work (two 64x64 reductions, one for `sa`, one for the
epilogue fold) and the epilogue math, not by HBM. The "695 GB/s" is an
artifact of dividing bytes by a fixed execution time.

Quality of bf16 state is excellent (top-1 99.89 %, KL 5e-5 nats, cold-vs-hit
prefix cache bit-identical in `verify_bugs.py`) and it doubles mamba KV
capacity. Same-NPU A/B on the FFN-only checkpoint: 24.85 -> 24.38 ms at B=128
(-1.9 %) and 17.43 -> 16.97 ms at B=64 (-2.6 %), i.e. a memory feature with a
small latency side effect, not a decode accelerator.

## 5b. Cache-direct token-shift (VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT)

The decode path used to run three launches per layer for the two token-shift
states: `gather_ssm_states_pair` (0.73 ms/step), `rwkv7_delta` (0.28) and
`rwkv7_shift_addcmul` (0.32).  The direct path lets the delta/cmix kernels
read the cache row by slot id, so the gather and its temporaries disappear.
It is bit-identical (qa8 output unchanged; the delta/cmix arithmetic copies
the reference kernels' dtype rounding exactly).

Same-host A/B (dev3 vs dev4, three interleaved runs):
B=8 9.25 -> 8.88 ms (-3.5 %, one launch per layer is worth ~0.32 ms there);
B=128 24.02-24.33 -> 24.22-24.23 ms, i.e. inside the +-0.3 ms noise band.
Low-batch win only: at B=128 the step is not launch-bound.

## 6. Where the 26.33 ms actually goes (B=128)

| block | ms/step | share |
|---|---:|---:|
| weight GEMMs | 9.72 | 36.9 % |
| recurrent state + epilogue kernel | 7.73 | 29.4 % |
| everything else (kk_pre, norms, gates, mix6, shift IO, sampler, …) | 8.88 | 33.7 % |
| **zero-weight floor** (all weights free) | **16.61** | **= 1.59x max** |

No weight-only scheme can reach 1.5x at B=128: even a free weight stream
leaves 16.61 ms.
