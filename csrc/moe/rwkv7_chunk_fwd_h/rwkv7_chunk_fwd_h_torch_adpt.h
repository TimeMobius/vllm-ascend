/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef RWKV7_CHUNK_FWD_H_TORCH_ADPT_H
#define RWKV7_CHUNK_FWD_H_TORCH_ADPT_H

namespace vllm_ascend {

// RWKV7 chunked state scan (310P). k=kk'=a*kk, w=w_wy, u=[u_wy|vdec|kv] (3T),
// g=chunk-local log decay, returns the chunk-start states, the per-token sa and
// the final state.
std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_rwkv7_chunk_fwd_h(
    const at::Tensor& k,
    const at::Tensor& w,
    const at::Tensor& u,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& initial_state,
    bool output_final_state,
    int64_t chunk_size)
{
    TORCH_CHECK(k.device().type() == c10::DeviceType::PrivateUse1, "`k` must be a NPU tensor.");
    TORCH_CHECK(k.scalar_type() == at::ScalarType::Half, "`k` must have dtype float16.");
    TORCH_CHECK(k.dim() == 4 && w.dim() == 4 && u.dim() == 4, "k/w/u must be 4D BNSD tensors.");
    const int64_t batch = k.size(0);
    const int64_t heads = k.size(1);
    const int64_t seq = k.size(2);
    const int64_t kdim = k.size(3);
    TORCH_CHECK(kdim == 64, "head dim must be 64, got ", kdim, ".");
    TORCH_CHECK(u.size(0) == batch && u.size(1) == heads && u.size(2) == 4 * seq,
                "u must be [B, H, 4T, V] with the per-chunk [u_wy|vdec|kk'|kv] packing.");
    // The value epilogue always reads g, and the state update always reads the
    // per-channel decay from gk, so neither may be elided even though the op
    // declares both inputs optional.
    TORCH_CHECK(g.has_value() && g->defined(),
                "`g` is required (pass zeros): the v_new epilogue reads it per chunk.");
    TORCH_CHECK(gk.has_value() && gk->defined(),
                "`gk` is required: the state update scales by the per-channel exp(gk[last, :]).");
    TORCH_CHECK(g->dim() == 3 && g->size(0) == batch && g->size(1) == heads && g->size(2) == seq,
                "`g` must be [B, H, T].");
    TORCH_CHECK(gk->dim() == 4 && gk->size(0) == batch && gk->size(1) == heads &&
                gk->size(2) == seq && gk->size(3) == kdim,
                "`gk` must be [B, H, T, K].");
    TORCH_CHECK(g->scalar_type() == at::ScalarType::Float &&
                gk->scalar_type() == at::ScalarType::Float,
                "`g` and `gk` must be float32.");
    const int64_t chunks = (seq + chunk_size - 1) / chunk_size;
    auto h = at::zeros({batch, heads, chunks, kdim, kdim}, k.options());
    auto v_new = at::zeros({batch, heads, seq, kdim}, k.options());
    auto final_state = at::zeros({batch, heads, kdim, kdim}, k.options().dtype(at::ScalarType::Float));
    bool output_final_state_v = output_final_state;
    bool save_new_value_v = true;
    bool use_exp2_v = false;
    bool transpose_state_layout_v = false;
    c10::optional<at::IntArrayRef> cu_seqlens_v;
    c10::optional<at::IntArrayRef> chunk_indices_v;
    EXEC_NPU_CMD(aclnnRwkv7ChunkFwdH,
                 k,
                 w,
                 u,
                 g,
                 gk,
                 initial_state,
                 output_final_state_v,
                 chunk_size,
                 save_new_value_v,
                 cu_seqlens_v,
                 chunk_indices_v,
                 use_exp2_v,
                 transpose_state_layout_v,
                 h,
                 v_new,
                 final_state);
    return {h, v_new, final_state};
}

} // namespace vllm_ascend
#endif
