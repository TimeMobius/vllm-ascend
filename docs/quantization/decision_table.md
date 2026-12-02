# RWKV7 module-level quantization decision table

Question: *can we calibrate-quantize every part of the model, not just the FFN?*
Answer: yes, but **calibration buys quality/memory, never latency**. On this
stack static (calibrated) W8A8 is both slower than bf16 and much less accurate
than per-token dynamic W8A8, so the only speed-positive quantization for
XiaoKe-3B on 910B is: **FFN (dynamic W8A8) + lm_head (dynamic W8A8)**.

All numbers on one 910B3, TP=1, `FULL_AND_PIECEWISE`, 160 generated tokens,
`temperature=0`, base commit `1b57e985e`.

## 1. Per-module decision

| module group | bf16 ms/step | dynamic int8 | static int8 | W4 | decision |
|---|---:|---|---|---|---|
| FFN `key`+`value` | 4.45 | **1.70 (985 GB/s) ✓** | same kernel family, no gain | no signal | **quantize (dynamic)** |
| attention `r/k/v/o` | 2.21 | 3.84 ✗ | ≈ dynamic ✗ | — | **do not** (speed); only for memory |
| LoRA (4 pairs) | 1.79 | not worth it | adds launches ✗ | — | **do not** |
| `lm_head` | 0.38 (profiler) | **−0.6 ms measured ✓** | — | — | **quantize (dynamic)** |

`lm_head` is the one "large-N" shape that benefits like the FFN: 65536x2560,
0.34 GB bf16 -> 0.17 GB int8.  Wiring it needed `ParallelLMHead(quant_config=...)`
and `compute_logits` feeding the activation dtype instead of the weight dtype.

## 2. End-to-end configurations

| config | B=8 | B=64 | B=128 | speedup @128 | top-1 | KL med | model mem | KV tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 8.99 | 17.13 | 25.27 | 1.00x | — | — | 5.49 GiB | 35.91 M |
| FFN-only dynamic W8A8 | 8.86 | 16.52 | 24.14 | 1.05x | 97.12 % | 0.0205 | 3.93 GiB | 37.19 M |
| **FFN + lm_head dynamic W8A8** | **8.58** | **16.18** | **23.53** | **1.07x** | **96.40 %** | **0.0227** | 3.78 GiB | 37.32 M |
| full dynamic W8A8 (attn+FFN) | 9.75 | 17.00 | 26.03 | 0.97x | 93.97 % | 0.0630 | 3.15 GiB | 37.81 M |
| full static W8A8 (calibrated, main) | 11.17 | 18.03 | 26.55 | 0.95x | 72.46 % | 0.8835 | 3.16 GiB | 37.81 M |
| + static LoRA (calibrated, main+lora) | 15.74 | 22.69 | 31.01 | 0.82x | — | — | 3.08 GiB | 37.90 M |
| + q99.9 clipping (main+lora) | — | — | 31.21 | 0.81x | degenerate | ≫1 | 3.08 GiB | 37.90 M |

Isolating LoRA: quantizing the 8 LoRA projections per layer adds 254 extra
`quantize`+GEMM launches and costs **+4.5 ms/step** (26.55 -> 31.01 ms) for
0.19 GB of weights.  That is the single worst module group to quantize.

Quality is teacher-forced: the bf16 continuation is re-scored by both models
through `prompt_logprobs`, so every position sees the same context
(`tools/rwkv7_quant/eval_quality.py`).

Reading: full-model quantization costs 2-5 % latency and buys 2.3 GiB of
weights; the calibrated static variant additionally loses 2.5x the accuracy of
full dynamic.  FFN + lm_head is the only combination that is faster than bf16.

## 3. Why attention static/dynamic quantization does not help

* 2560x2560 int8 GEMMs cost 27-34 us, bf16 costs 27 us.  Both static and
  dynamic run the same `QuantBatchMatmulV3` family; static only replaces
  `pertoken_scale` with a per-tensor `deq_scale`, so the ~25 us device-side
  fixed cost stays.
* Isolated microbench (host-dispatch subtracted): bf16 24.8 us, dynamic
  57.2 us, static 53.7 us per call; the per-call host dispatch is ~29 us
  (reverse-computed from the in-model 27-34 us), leaving static ≈ 24.7 us ≈
  bf16.  The microbench cannot be used for the large-N shapes: a 52 MB weight
  stays resident in L2 there (bf16 FFN measures 30 us vs 69.6 us cold).
* Static activation quantization is also *worse* on RWKV7: `k_proj` has
  absmax 8.38 but a 99.9th percentile of 0.364 (23x outlier ratio).  Minmax
  gives the bulk ~5 int8 levels; clipping at q99.9 clips the outliers 23x.
  That is why top-1 drops to 72 %.

## 4. Negative results

| attempt | outcome |
|---|---|
| W4A8 A8W4 grouped matmul | 88-91 us/call, flat across shapes -> host-dominated, device ≈ bf16 |
| synthetic W4A8 checkpoint | rejected by `aclnnGroupedMatmulWeightNz`: first `scale_bias` must be 16 columns for RowParallel, then "dtype or format inconsistent with OpDef" (int4 NZ packing); msmodelslim has no W4 config -> dropped per priority |
| static W8A8 vs dynamic | static adds one `torch.ops.vllm.quantize` launch per Linear -> 11.17 vs 9.75 ms at B=8 |
| q99.9 clipping | destroys quality (see §3) |
| msmodelslim `quant_model` session | loads the HF model and starts, but its Cython feature collector did not finish 1/5 samples in 11 min on this custom architecture (CPU-bound); fell back to forward hooks |

## 5. Toolchain path

msmodelslim 26.1.0 lives in the vllm32 env.  **CANN must be sourced before the
import**, otherwise torch_npu's backend autoload fails:

```bash
export PATH=/root/miniconda3/envs/vllm32/bin:$PATH
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export LD_LIBRARY_PATH=/root/miniconda3/envs/vllm32/lib:$LD_LIBRARY_PATH
```

Official session API (`tools/rwkv7_quant/calibrate_msmodelslim.py`):

```python
from msmodelslim.quant import W8A8QuantConfig, W8A8ProcessorConfig, SessionConfig, SaveProcessorConfig, quant_model
proc = W8A8ProcessorConfig(cfg=W8A8QuantConfig(act_method="minmax"), disable_names=["lm_head"])
save = SaveProcessorConfig(output_path=dst, save_type=["safe_tensor"])
sess = SessionConfig(processor_cfg_map={"w8a8": proc, "save": save},  # key is "w8a8", not "w8a8_static"
                     calib_data=calib, device="cpu")                   # calib items: dicts/lists of tensors
quant_model(model, sess)
```

Gotchas: the model must be moved to the NPU explicitly (`transformers`
`device_map` does not understand `"npu"`), and calibration tensors must be on
the same device as the model.

The path actually used here is the hook-based one, because it is ~100x faster
on this architecture:

```bash
python tools/rwkv7_quant/calibrate_hf_hooks.py --out /mnt/data/Codes/quant_out/calib_stats.json
python tools/rwkv7_quant/make_static_w8a8.py \
  --src /hikscale/models/XiaoKe/Xiaoke-5-3B-2611 \
  --dst /mnt/data/Codes/quant_out/xiaoke-3b-w8a8-static-main-minmax \
  --groups main --scales /mnt/data/Codes/quant_out/calib_stats.json --stat absmax
vllm serve <dst> --quantization ascend    # our loader reads quant_model_description.json
```

114 calibration samples (128-1024 tokens, Chinese/English/code/math, batched)
finish in ~2 minutes on one NPU.  The emitted checkpoint carries per-tensor
`input_scale`/`input_offset`, per-channel `weight_scale`/`weight_offset`,
`quant_bias` and `deq_scale`, which is exactly what
`vllm_ascend/quantization/configs/modelslim_config.py` expects for the
`W8A8` recipe.
