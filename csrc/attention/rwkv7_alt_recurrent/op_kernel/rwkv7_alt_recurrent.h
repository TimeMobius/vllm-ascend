/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it.
 * -------------------------------------------------------------------------
 * \file rwkv7_alt_recurrent.h
 * \brief 310P recurrent-step kernel (scalar reference implementation).
 *
 * The value dimension is processed in two 32-row halves so the recurrent state
 * (32 x 64 fp32 = 8 KiB) stays under the 310P 16000-byte stack-frame limit; a
 * full 64 x 64 state would need 16384 bytes on its own.
 *
 * Every operand is read and written with scalar global-memory accesses. There
 * is no unified buffer, no TQue/TPipe and therefore no cross-pipe handshakes to
 * get wrong, which makes this the correctness baseline that a vectorised
 * version has to match.
 * ------------------------------------------------------------------------- */
#ifndef RWKV7_ALT_RECURRENT_H
#define RWKV7_ALT_RECURRENT_H

#include "kernel_operator.h"
#include "rwkv7_alt_recurrent_tiling_data.h"

namespace RWKV7AltRecurrent {

using namespace AscendC;

constexpr int64_t kHeadDim = 64;
constexpr int64_t kStateRows = 32;
constexpr int64_t kStateBlocks = kHeadDim / kStateRows;

// exp(x) for x <= 0 without any device vector function: reduce by 256, evaluate a
// 5th-order Taylor series on the small argument, then square eight times. The
// relative error grows by the same 256x factor, staying around 1e-7, which is far
// below the tolerance this reference kernel targets.
__aicore__ inline float ScalarExpNonPositive(float x)
{
    const float reduced = x * (1.0f / 256.0f);
    float acc = 1.0f + reduced * (1.0f + reduced * (0.5f + reduced *
                (0.16666667f + reduced * (0.04166667f + reduced * 0.00833333f))));
    for (int32_t squaring = 0; squaring < 8; ++squaring) {
        acc *= acc;
    }
    return acc;
}

struct RWKV7AltInitParams {
    GM_ADDR r;
    GM_ADDR w;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR kk;
    GM_ADDR a;
    GM_ADDR initialState;
    GM_ADDR out;
    GM_ADDR finalState;
};

template <typename inType, typename stateType>
class RWKV7AltKernel {
public:
    __aicore__ inline RWKV7AltKernel(const RWKV7AltTilingData* tilingData)
    {
        batch_ = tilingData->batch;
        seqLen_ = tilingData->seqLen;
        numHeads_ = tilingData->numHeads;
        headDim_ = tilingData->headDim;
        hasInitialState_ = (tilingData->hasInitialState == 1);
    }

    __aicore__ inline void Init(const RWKV7AltInitParams& initParams, TPipe* pipe)
    {
        (void)pipe;
        blockIdx_ = GetBlockIdx();
        rGm_.SetGlobalBuffer((__gm__ inType*)initParams.r);
        wGm_.SetGlobalBuffer((__gm__ inType*)initParams.w);
        kGm_.SetGlobalBuffer((__gm__ inType*)initParams.k);
        vGm_.SetGlobalBuffer((__gm__ inType*)initParams.v);
        kkGm_.SetGlobalBuffer((__gm__ inType*)initParams.kk);
        aGm_.SetGlobalBuffer((__gm__ inType*)initParams.a);
        initStateGm_.SetGlobalBuffer((__gm__ stateType*)initParams.initialState);
        outGm_.SetGlobalBuffer((__gm__ float*)initParams.out);
        finalStateGm_.SetGlobalBuffer((__gm__ stateType*)initParams.finalState);
    }

    __aicore__ inline void Process()
    {
        const uint64_t taskUnits = static_cast<uint64_t>(batch_) * static_cast<uint64_t>(numHeads_);
        if (blockIdx_ >= taskUnits) {
            return;
        }
        const uint64_t batchIdx = blockIdx_ / numHeads_;
        const uint64_t headIdx = blockIdx_ % numHeads_;
        for (int64_t vBlock = 0; vBlock < kStateBlocks; ++vBlock) {
            ProcessStateBlock(batchIdx, headIdx, vBlock);
        }
    }

private:
    __aicore__ inline void ProcessStateBlock(uint64_t batchIdx, uint64_t headIdx, int64_t vBlock)
    {
        const int64_t vStart = vBlock * kStateRows;

        const uint64_t stateBase = ((batchIdx * numHeads_ + headIdx) * kHeadDim) * kHeadDim;

        float stateMatrix[kStateRows][kHeadDim];
        for (int64_t rowIdx = 0; rowIdx < kStateRows; ++rowIdx) {
            for (int64_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                if (hasInitialState_) {
                    stateMatrix[rowIdx][kIdx] = static_cast<float>(
                        initStateGm_.GetValue(stateBase + static_cast<uint64_t>(kIdx) * kHeadDim +
                                              static_cast<uint64_t>(vStart + rowIdx)));
                } else {
                    stateMatrix[rowIdx][kIdx] = 0.0f;
                }
            }
        }

        for (int64_t tokenIdx = 0; tokenIdx < seqLen_; ++tokenIdx) {
            const uint64_t base =
                (((batchIdx * seqLen_ + tokenIdx) * numHeads_ + headIdx) * kHeadDim);

            float expW[kHeadDim];
            float negKk[kHeadDim];
            float kkA[kHeadDim];
            float kVec[kHeadDim];
            float rVec[kHeadDim];
            for (int64_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                const uint64_t offset = base + static_cast<uint64_t>(kIdx);
                const float kkVal = static_cast<float>(kkGm_.GetValue(offset));
                expW[kIdx] = ScalarExpNonPositive(static_cast<float>(wGm_.GetValue(offset)));
                negKk[kIdx] = -kkVal;
                kkA[kIdx] = kkVal * static_cast<float>(aGm_.GetValue(offset));
                kVec[kIdx] = static_cast<float>(kGm_.GetValue(offset));
                rVec[kIdx] = static_cast<float>(rGm_.GetValue(offset));
            }

            for (int64_t rowIdx = 0; rowIdx < kStateRows; ++rowIdx) {
                const float vVal =
                    static_cast<float>(vGm_.GetValue(base + static_cast<uint64_t>(vStart + rowIdx)));
                float sa = 0.0f;
                for (int64_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                    sa += stateMatrix[rowIdx][kIdx] * negKk[kIdx];
                }
                float outVal = 0.0f;
                for (int64_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                    const float newState =
                        stateMatrix[rowIdx][kIdx] * expW[kIdx] + kkA[kIdx] * sa + kVec[kIdx] * vVal;
                    stateMatrix[rowIdx][kIdx] = newState;
                    outVal += newState * rVec[kIdx];
                }
                outGm_.SetValue(base + static_cast<uint64_t>(vStart + rowIdx), outVal);
            }
        }

        for (int64_t rowIdx = 0; rowIdx < kStateRows; ++rowIdx) {
            for (int64_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                finalStateGm_.SetValue(
                    stateBase + static_cast<uint64_t>(kIdx) * kHeadDim +
                        static_cast<uint64_t>(vStart + rowIdx),
                    static_cast<stateType>(stateMatrix[rowIdx][kIdx]));
            }
        }
    }

private:
    GlobalTensor<inType> rGm_;
    GlobalTensor<inType> wGm_;
    GlobalTensor<inType> kGm_;
    GlobalTensor<inType> vGm_;
    GlobalTensor<inType> kkGm_;
    GlobalTensor<inType> aGm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<float> outGm_;
    GlobalTensor<stateType> finalStateGm_;

    uint32_t batch_ = 0;
    uint32_t seqLen_ = 0;
    uint32_t numHeads_ = 0;
    uint32_t headDim_ = 0;
    uint64_t blockIdx_ = 0;
    bool hasInitialState_ = false;
};

} // namespace RWKV7AltRecurrent

#endif // RWKV7_ALT_RECURRENT_H
