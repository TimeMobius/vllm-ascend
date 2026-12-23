# RWKV-7 chunked scan as an AscendC kernel on 310P — design handover

Companion to `rwkv7-chunked-prefill-310p.md` (math, precision, measurements).
This file is the concrete plan for the compiled kernel; the working copy is
`csrc/moe/rwkv7_chunk_fwd_h/` (copied from `chunk_gated_delta_rule_fwd_h_vllm`,
renamed, arch22/arch35 removed, **not yet buildable**).

## Split of work

| stage | where | why |
|---|---|---|
| `L = cumsum(w)`, `w_wy = M^-1 (e^{L_prev} kk)`, `u_wy = -M^-1 (B V)` | torch, per layer | per-channel decay needs row-block references; fp32 range; ~10 batched matmuls |
| `kk' = a*kk`, `vdec = exp(L_n - L)*v` | torch, per layer | elementwise, one pass |
| state scan (per chunk: `sa = u - w h`; `h = e^{g_n} h + kk'^T sa_dec + k^T vdec`) | kernel | sequential over chunks, one launch |
| `o = (e^L r) h + P sa + Q V` | torch (batched) or a second kernel | one-shot, needs P/Q row-block matmuls |

## Kernel changes vs the GDN fwd_h

`rwkv7_chunk_fwd_h` keeps the Catlass `BlockMmadTla` skeleton, the chunk
scheduler and the four-stage pipeline.  Deltas:

1. `vBlockSize` 128 -> 64 (the GDN scheduler computes
   `vLoops = vHeadDim / vBlockSize`, so V=64 silently runs zero tasks today).
2. Two extra inputs: `kv` `[B,H,T,K]` (the v write key, i.e. `k`) and `vdec`
   `[B,H,T,V]` (already multiplied by `exp(L_n - L)`).  Input `k` becomes
   `kk' = a*kk`, `w` becomes `w_wy`, `u` becomes `u_wy`; `g` becomes `L`.
3. CUBE2 becomes two GEMMs: the existing `h_work1 = k^T sa_dec` plus
   `h_work2 = kv^T vdec` (`kv` viewed `ColumnMajor`, `vdec` `RowMajor`, same
   `BlockMmadKV` type, same `blockTokens x V x K` shape).
4. VEC2 (update epilogue) adds `h_work2` into the fp32 accumulator: read it into
   the already-free `calcUbTensor` after `h += exp(g_last) h` and one more
   `Add` — no extra UB buffer needed (per-subblock scratch is 32x64 fp32).
5. Tiling: append `hWork2WorkspaceOffset` to the host tiling struct and the
   kernel-side plain struct (same size as `hWorkspaceOffset`).

## Precision plan (two steps)

Step 1 (correctness): fp16 operands + fp32 accumulate as today; expected
out/state error ~1e-3.  Verify against `rwkv7_recurrent_reference` for
B in {1,2}, T in {64,256}, H in {1,10,40}.

Step 2 (the 1e-5 gate): hi/lo everywhere the state or output depends on:
* keep `h` in fp32 in GM, split into `h_hi + h_lo` (fp16) before CUBE1, and
  split `w_wy` too -> 3 GEMMs for `w h`;
* split `kk'`, `kv`, `sa_dec`, `vdec` -> 3 GEMMs per state-update term;
* the torch side stores `w_wy/u_wy/(a*kk)/k/vdec` as fp16 hi+lo pairs.
This triples the cube work, which is still cheap (272M MAC/layer -> <3 ms).

## Torch glue and expected cost

Per layer: WY prep ~10-20 ms (measured chunked torch WY without the scan loop),
kernel ~2-3 ms (cube), output ~5-10 ms -> ~20-35 ms/layer, i.e. TTFT ~2-2.5 s
with the current ~68 ms/layer of non-recurrent work.  The next big item after
this is the non-recurrent 68 ms, not the scan.

## Appendix: calling the aclnn op from Python without rebuilding torch

The operator can be exercised directly through its aclnn API with `ctypes`:

* link `libcust_opapi.so` from `vllm_ascend/_cann_ops_custom/vendors/*/op_api/lib`
  and set `ASCEND_CUSTOM_OPP_PATH` to the matching `vendors/<vendor>` dir;
* on this CANN build `aclCreateTensor` / `aclCreateIntArray` are exported by
  **`libnnopbase.so`**, not `libascendcl.so` (the latter only carries
  `aclrtMalloc` / `aclrtSynchronizeStream` / `aclrtFree`);
* the stream argument is the little-endian integer in
  `torch.npu.current_stream()._as_parameter_` (an 8-byte bytes object);
* pass tensors created by torch_npu through `data_ptr()`; the aclTensor
  view/storage dims are the torch shape and row-major element strides.

A worked example lives in `/tmp/xk_chunk/aclnn_harness.py` and
`/tmp/xk_chunk/validate_kernel.py` (not part of the repo).

## Pitfalls found while bringing the kernel up (310P)

These two cost the most time; both are generic to any 310P kernel that packs
several tensors into one input or casts fp32->fp16 on the way to GM.

### 1. Multi-segment packing changes the per-head stride

The RWKV7 scan needs six token-major tensors but only four are free after
mapping onto the GDN op's eight slots.  The v-decay and the v write key are
packed into `u` along the **token axis**: `u = [u_wy | vdec | kv]`, i.e. 3T rows
per (b, head).  The scheduler's `uvOffset` was written for a T-row layout:

    uvOffset = (b * HV + h) * T * V + t * V          # wrong after packing

so every head > 0 read another head's data.  The fix is to make the per-head
stride explicit (3T) and to address the extra segments as
`uvOffset + T*V` / `uvOffset + 2*T*V`.  Lesson: after any `cat` along a
dimension that appears in a GM offset formula, re-derive every offset from the
packed shape - the kernel's tensor layouts and the host tiling must agree.

### 2. `Cast` + `DataCopy` of the initial state shifted the state by one element

Copying the fp32 initial state into the fp16 `h` output produced
`h_flat[i] == S0_flat[i-1]` (a one-element shift, first values left at zero),
which made the first chunk's `sa` wrong by 38% even though the magnitudes
matched.  The vector `Cast(stateUb, hUb) + DataCopy(gmH, hUb)` path is the
suspect (CANN 9.2.1 prints "require processing for 32 padding size, with memory
allocation" on 310P).  Copying element-wise in scalar code is exact:

    for (off < K*V) gmH.SetValue(hOffset + off, (half)gmInitialState.GetValue(initialStateOffset + off));

If a vector copy is needed for performance, use `DataCopyPad` with explicit
32-byte-aligned lengths instead of relying on implicit padding.  The same rule
applies to the fp32->fp16 cast of the state before the cube GEMMs: verify the
fp16 copy against the fp32 source element-wise.
