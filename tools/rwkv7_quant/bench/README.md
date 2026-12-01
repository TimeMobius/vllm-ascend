# Microbenchmarks that back the numbers in `docs/quantization/results.md`

Run each on a free NPU (`ASCEND_RT_VISIBLE_DEVICES=<id>`, CANN env sourced):

| script | what it shows |
|---|---|
| `bench_state_kernel.py` | decomposes the recurrent+epilogue kernel: pure state copy 73.7 us/layer, update 146.6 us/layer, full 218.7 us/layer (fp32 and bf16 state are the same -> not HBM-bound) |
| `bench_grouped_gemm.py` | 3 x 2560^2 vs one grouped GEMM: 74.8 us vs 81.5 us -> grouping is a 0.92x regression (negative result) |
| `bench_shift_direct.py` | the cache-direct delta/cmix kernel is bit-identical to gather+delta+addcmul and ~1.6x faster in isolation |
| `weight_error.py` | per-tensor int8 dequant error of the FFN-only checkpoint (relative Frobenius ~1e-2, row-normalised max 0.0039) |

They are diagnostic scripts, not part of the serving path.
