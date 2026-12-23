# RWKV-7 chunked prefill on Ascend 310P — WY transform notes

Status: the chunked *torch* path is numerically correct but cannot beat the
AscendC scalar recurrent kernel on 310P; the math below is the input for a
scalar chunked kernel (and for a cube kernel later).

## 1. WY-form chunk scan

One chunk of `n` tokens, `S0` the chunk-start state, `L = cumsum(w)` inside the
chunk (`L_{i-1} = L_i - w_i`), `b_j = a_j * kk_j`:

```
A[i][j]  = (kk_i . b_j) * exp(L_{i-1} - L_j)          j < i
B[i][j]  = (kk_i . k_j) * exp(L_{i-1} - L_j)          j < i
U[i]     = (exp(L_{i-1}) * kk_i) . S0
sa       = -(I + A)^-1 (U + B V)
o        = (exp(L) * r) . S0 + P sa + Q V
P[i][j]  = (r_i . b_j) * exp(L_i - L_j)                j <= i
Q[i][j]  = (r_i . k_j) * exp(L_i - L_j)                j <= i
S_next   = exp(L_n) S0 + (exp(L_n - L) * b)^T sa + (exp(L_n - L) * k)^T V
```

All exponents are `<= 0` for the included `(i, j)` pairs, so every decay factor
is `<= 1`.  `w` is per-channel, so the decay cannot be pulled out of the dot
product: the matrix `A` is not `(kk kk^T) * dec[i][j]`.  A single 64-token chunk
needs reference points to keep the factorised operands inside fp16 range:
`exp(Lref - L_j)` with `Lref = L_{p0-1}` (row-block reference) is fine for
`j >= p0` but overflows for far columns; a per-(row-block, column-block)
reference at the **last token of the column block** keeps both factors `<= 1`
(this is only needed when the operands are fp16; scalar fp32 has enough range).

The triangular solve uses block forward substitution with
`(I+A16)^-1 = (I-A)(I+A^2)(I+A^4)(I+A^8)` for each 16x16 diagonal block
(nilpotent doubling, no row loop).  A scalar kernel can use plain forward
substitution instead.

## 2. Precision on 310P

* fp32 matmul: inputs are quantised to fp16 internally, measured relative error
  **3.5e-4** vs CPU float64 (fp16 single matmul ~3.7e-4, consistent).
* fp16 hi/lo split (`hi.hi + hi.lo + lo.hi`, all matmuls in fp32 dtype so the
  output stays fp32): measured **1.2e-7**.
* Chunked scan vs `rwkv7_recurrent_reference` / `batched_varlen_scan`:

  | chunk | hi/lo | out_err | state_err |
  |---|---|---|---|
  | 16 | on | 2.7e-6 | 1.5e-6 |
  | 32 | on | 2.1e-6 | 3.6e-6 |
  | 64 | on | 2.2e-6 | 3.6e-6 |
  | 64 | off | 4.5e-4 | 3.5e-4 |

  So the 1e-5 requirement forces hi/lo on **every** matmul, including the
  output side (P/Q, P sa, Q V): a single plain fp32 matmul already exceeds it.

## 3. Latency on 310P (torch implementation)

T=1700, chunked scan only, steady state after the first call (TP=4 => H=10):

| chunk | hi/lo | per layer |
|---|---|---|
| 16 | on | 373 ms |
| 64 | off | 41 ms |
| 64 | on | 134 ms |

The per-token production scan (`batched_varlen_scan`) is 837 ms/layer at H=40.
The AscendC scalar recurrent kernel is ~122 ms/layer in production.

**Conclusion**: the chunked algorithm is fast (41 ms with plain matmul), but the
precision requirement triples every matmul and the python/torch launch overhead
dominates at chunk=16.  A compiled kernel is required to get both.

## 4. 310P JIT-compile behaviour (important for deployment and benchmarking)

Every new op/shape triggers a TBE JIT compile on first use; the aclnn kernel
cache is also keyed by **storage offset**, so slicing `x[c]` in a loop compiles
one `te_asstrided` kernel per chunk index (100+ kernels, minutes).  Practical
rules:

* never slice a tensor in a hot loop; use `index_select` to get offset-0
  buffers (the chunked module does this);
* the first chunked call at T=1700/H=40 took **81.9 s** (~24 kernels, e.g.
  `te_gatherv2`, `te_pack`, `te_concatd`, `te_transpose`, `te_asstrided`);
* a deployment warmup must issue one dummy request per prompt-length class
  (e.g. 512/1700/3400) so the first real request does not pay the compile.

## 5. Next step: scalar chunked kernel

`rwkv7_alt_recurrent` currently spends per token: `sa` (K*V), two rank-1 state
updates (2*K*V) and `o` (K*V) = ~16k MAC (`K=V=64`).  The chunked form keeps the
`U`/`o_inter`/state-update products (3*K*V per token, unavoidable matrix-vector
products with the state) and replaces the per-token delta updates with an
`n x n` solve plus `n x n` matmuls (`~2k MAC/token` at n=16).  The expected
reduction is therefore ~20-30% in MACs, with the larger win coming from removing
the serial per-token dependency inside the chunk (block-level work has better
ILP) and from doing the triangular solve only once per chunk.
