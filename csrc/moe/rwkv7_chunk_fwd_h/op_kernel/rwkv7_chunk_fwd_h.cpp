/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it.
 * \file rwkv7_chunk_fwd_h.cpp
 * \brief RWKV-7 chunked state scan entry for Ascend 310P (arch20).
 */

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
#include "arch20/compat_310p.h"
#include "arch20/gemm/kernel/rwkv7_fwd_h_kernel.hpp"

using namespace Catlass;

extern "C" __global__ __aicore__ void rwkv7_chunk_fwd_h(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g,
                                                        GM_ADDR gk, GM_ADDR inital_state, GM_ADDR cu_seqlens,
                                                        GM_ADDR chunk_indices,
                                                        GM_ADDR h, GM_ADDR v_new, GM_ADDR final_state,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    (void)gk;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    using Kernel = Catlass::Gemm::Kernel::Rwkv7FwdHKernel<half, float, float, float>;
    Kernel op;
    op.Init(k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices,
            h, v_new, final_state, tiling, user);
    op.Process();
}
#else
extern "C" __global__ __aicore__ void rwkv7_chunk_fwd_h(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g,
                                                        GM_ADDR gk, GM_ADDR inital_state, GM_ADDR cu_seqlens,
                                                        GM_ADDR chunk_indices,
                                                        GM_ADDR h, GM_ADDR v_new, GM_ADDR final_state,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    (void)k; (void)w; (void)u; (void)g; (void)gk; (void)inital_state; (void)cu_seqlens;
    (void)chunk_indices; (void)h; (void)v_new; (void)final_state;
    (void)workspace; (void)tiling;
}
#endif
