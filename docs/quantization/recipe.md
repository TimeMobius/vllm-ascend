# Recipe: W8A8 weight quantization for RWKV7 (XiaoKe-3B) on Ascend 910B

Everything below is reproducible from the `opt/w8a8-quant` branch. The
default path stays bf16: quantization is opt-in through the checkpoint
directory and `--quantization ascend`, and the bf16 state dtype is an
explicit env switch.

## 0. Environment

```bash
export PATH=/root/miniconda3/envs/vllm32/bin:$PATH
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export LD_LIBRARY_PATH=/root/miniconda3/envs/vllm32/lib:$LD_LIBRARY_PATH
mkdir -p /mnt/data/Codes/quant_cwd && cd /mnt/data/Codes/quant_cwd
```

## 1. Build the quantized checkpoint

Only the FFN projections are quantized in the recommended configuration:
the 2560x2560 attention projections have a ~25 us fixed cost in int8 and
lose more than they gain (see `results.md` §4).

```bash
python tools/rwkv7_quant/quantize_rwkv7.py \
  --src /hikscale/models/XiaoKe/Xiaoke-5-3B-2611 \
  --dst /mnt/data/Codes/quant_out/xiaoke-3b-w8a8-ffn-v2 \
  --method W8A8_DYNAMIC --modules ffn
```

* `--method W8A8_DYNAMIC` -- int8 weights + per-token dynamic int8 activations
  (`W8A16` uses the same int8 weights with bf16 activations; it is slower at
  B=128 on this CANN version).
* `--modules ffn|main|main+lora|all` -- which Linears to quantize. `main` adds
  the attention r/k/v/o projections, `all` also quantizes `lm_head` (the
  current model builds `ParallelLMHead` without a quant config, so it is not
  reachable yet).
* Scales are symmetric per output channel (`scale = max|w| / 127`, zero
  point 0), stored as bf16 `weight_scale` / `weight_offset` next to the int8
  `weight`, plus `quant_model_description.json` -- the Ascend ModelSlim
  format. A dry run (`--dry-run`) prints the byte budget.

Output for `--modules ffn`: 64 modules, 5.033 GB bf16 -> **1.716 GB int8**,
checkpoint 4.2 GB (the uncompressed embedding / lm_head / norms are copied
verbatim).

## 2. Serve

```bash
cd /mnt/data/Codes/quant_cwd
COMPILE_CFG='{"cudagraph_mode":"FULL_AND_PIECEWISE"}' DEVICES=3 \
PYTHONPATH=/mnt/data/Codes/wt_quant:/mnt/data/Codes/vllm \
bash /tmp/xk2608/ops/launch_replica.sh 3 8420 \
  /mnt/data/Codes/quant_out/xiaoke-3b-w8a8-ffn-v2 xk-w8a8-ffn \
  --quantization ascend
```

`--quantization ascend` selects the ModelSlim config; the same value is
auto-detected from `quant_model_description.json` when the flag is omitted.
Optional switches (both default off, `envs.py` documents them):

```bash
VLLM_ASCEND_RWKV7_STATE_DTYPE=bf16          # mamba state in bf16: 2x KV capacity, -1.9% decode @B128
VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT=1      # shift rows read from the cache: -3.5% @B8, ~0 @B128
```

## 3. Verify

```bash
# 8 short prompts: must reproduce the bf16 answers
python /tmp/xk2608/ops/qa8.py http://127.0.0.1:8420 xk-w8a8-ffn qa8.json

# prefix-cache cold-vs-hit consistency (only needed if the state dtype is changed)
python /tmp/xk2608/ops/verify_bugs.py http://127.0.0.1:8420 xk-w8a8-ffn

# teacher-forced quality vs the bf16 reference
python tools/rwkv7_quant/eval_quality.py collect http://127.0.0.1:8420 xk-base base.json
python tools/rwkv7_quant/eval_quality.py score   http://127.0.0.1:8420 xk-base base.json base.score.json
python tools/rwkv7_quant/eval_quality.py score   http://127.0.0.1:8420 xk-w8a8-ffn base.json w8a8.score.json
python tools/rwkv7_quant/eval_quality.py scorecompare base.score.json w8a8.score.json
```

Expected: top-1 agreement >= 96 %, KL(bf16||quant) median <= 0.03 nats.

## 4. Benchmark

```bash
python /tmp/xk2608/ops/itl_precise.py http://127.0.0.1:8420 xk-w8a8-ffn 1,8,64,128 160 2
```

Measured on 910B3: 7.46 / 9.32 / 17.12 / 24.53 ms versus 7.77 / 9.70 / 18.04 /
26.33 ms for bf16 (B=1/8/64/128), i.e. **1.07x at B=128**.

## 5. Notes / limits

* The recurrent state is never quantized. `VLLM_ASCEND_RWKV7_STATE_DTYPE`
  only changes its storage width (bf16), and the decode kernels still
  accumulate in fp32. It is a memory feature first (2x KV), not a decode
  accelerator.
* Do not quantize the attention projections with this CANN version: full
  W8A8 measures 26.55 ms at B=128 (0.99x) because the 2560^2 int8 GEMM keeps
  a ~25 us fixed cost.
* `W8A16` (`--method W8A16`) is numerically fine but `npu_weight_quant_batchmatmul`
  regresses B=128 to 34.22 ms (0.77x). Use `W8A8_DYNAMIC`.
* Startup with a quantized graph takes ~10 min on a cold static-kernel cache
  (`enable_static_kernel`); later starts reuse the torch.compile cache.
