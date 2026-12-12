/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it.
 * -------------------------------------------------------------------------
 * \file rwkv7_decode_step_310p.h
 * \brief 310P recurrent-step kernel (scalar reference implementation).
 *
 * The value dimension is split into vSplits slices by the host tiling (1, 2 or
 * 4; the choice targets roughly eight blocks per AI core), and each block owns
 * kHeadDim / vSplits rows of the recurrent state. The slice is stack-resident:
 * 32 rows x 64 fp32 = 8 KiB stays under the 310P 16000-byte stack-frame limit,
 * while a full 64 x 64 state would need 16384 bytes on its own.
 *
 * Every operand is read and written with scalar global-memory accesses. There
 * is no unified buffer, no TQue/TPipe and therefore no cross-pipe handshakes to
 * get wrong, which makes this the correctness baseline that a vectorised
 * version has to match.
 *
 * Note for triage: a TP=4 first-request hang is NOT this kernel failing to
 * return. In that failure CANN plog shows
 * ``rtsNotifyGetExportKey -> 207007 no event resource``, then an HCCL
 * AllGather transport-init failure (ret=15) and a PTA task-queue CAN_EXIT that
 * leaves the engine waiting forever; see the 310P event-resource runbook in
 * docs/source/developer_guide/Design_Documents/310p_ascendc_optimization.md.
 * ------------------------------------------------------------------------- */
#ifndef RWKV7_DECODE_STEP_310P_H
#define RWKV7_DECODE_STEP_310P_H

#include "kernel_operator.h"
#include "rwkv7_decode_step_310p_tiling_data.h"

namespace RWKV7DecodeStep310P {

using namespace AscendC;

constexpr int64_t kHeadDim = 64;
// Compile-time bound for the stack-resident state slice. The runtime split
// factor (vSplits, from tiling) decides how many rows each block owns; 32 keeps
// the frame at 8 KiB, under the 310P 16000-byte limit.
constexpr int64_t kMaxStateRows = 32;
constexpr int64_t kMaxStateSplits = 4;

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

struct RWKV7DecodeStepInitParams {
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
class RWKV7DecodeStepKernel {
public:
    __aicore__ inline RWKV7DecodeStepKernel(const RWKV7DecodeStepTilingData* tilingData)
    {
        batch_ = tilingData->batch;
        seqLen_ = tilingData->seqLen;
        numHeads_ = tilingData->numHeads;
        headDim_ = tilingData->headDim;
        hasInitialState_ = (tilingData->hasInitialState == 1);
        tilingVSplits_ = static_cast<int64_t>(tilingData->vSplits);
    }

    __aicore__ inline void Init(const RWKV7DecodeStepInitParams& initParams, TPipe* pipe)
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
        // One block handles one (batch, head, row-range) triple. The split factor
        // comes from tiling: 1 keeps the old shape for many-head launches, 4 fills
        // the cores when a TP rank only owns a few heads (TP=4 -> 10 heads).
        const int64_t vSplits = (tilingVSplits_ > 0) ? tilingVSplits_ : 1;
        const uint64_t tasks = static_cast<uint64_t>(batch_) * static_cast<uint64_t>(numHeads_) *
                               static_cast<uint64_t>(vSplits);
        if (blockIdx_ >= tasks) {
            return;
        }
        const uint64_t vBlock = blockIdx_ % static_cast<uint64_t>(vSplits);
        const uint64_t taskIdx = blockIdx_ / static_cast<uint64_t>(vSplits);
        const uint64_t batchIdx = taskIdx / numHeads_;
        const uint64_t headIdx = taskIdx % numHeads_;
        const int64_t rowsPerBlock = kHeadDim / vSplits;
        const int64_t vStartBase = static_cast<int64_t>(vBlock) * rowsPerBlock;
        for (int64_t offset = 0; offset < rowsPerBlock; offset += kMaxStateRows) {
            const int64_t rows = (rowsPerBlock - offset < kMaxStateRows) ? (rowsPerBlock - offset)
                                                                        : kMaxStateRows;
            ProcessStateBlock(batchIdx, headIdx, vStartBase + offset, rows);
        }
    }

private:
    __aicore__ inline void ProcessStateBlock(uint64_t batchIdx, uint64_t headIdx, int64_t vStart,
                                              int64_t rows)
    {

        const uint64_t stateBase = ((batchIdx * numHeads_ + headIdx) * kHeadDim) * kHeadDim;

        float stateMatrix[kMaxStateRows][kHeadDim];
        for (int64_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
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

            for (int64_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
                const float vVal =
                    static_cast<float>(vGm_.GetValue(base + static_cast<uint64_t>(vStart + rowIdx)));
                // Four independent accumulators: a single running sum is a 64-long
                // dependency chain and leaves the scalar pipeline idle, which is
                // what made the naive loop take ~1.1 s per layer.
                float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
                float sa4 = 0.0f, sa5 = 0.0f, sa6 = 0.0f, sa7 = 0.0f;
                for (int64_t kIdx = 0; kIdx < kHeadDim; kIdx += 8) {
                    sa0 += stateMatrix[rowIdx][kIdx] * negKk[kIdx];
                    sa1 += stateMatrix[rowIdx][kIdx + 1] * negKk[kIdx + 1];
                    sa2 += stateMatrix[rowIdx][kIdx + 2] * negKk[kIdx + 2];
                    sa3 += stateMatrix[rowIdx][kIdx + 3] * negKk[kIdx + 3];
                    sa4 += stateMatrix[rowIdx][kIdx + 4] * negKk[kIdx + 4];
                    sa5 += stateMatrix[rowIdx][kIdx + 5] * negKk[kIdx + 5];
                    sa6 += stateMatrix[rowIdx][kIdx + 6] * negKk[kIdx + 6];
                    sa7 += stateMatrix[rowIdx][kIdx + 7] * negKk[kIdx + 7];
                }
                const float sa = ((sa0 + sa1) + (sa2 + sa3)) + ((sa4 + sa5) + (sa6 + sa7));
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int64_t kIdx = 0; kIdx < kHeadDim; kIdx += 4) {
                    const float s0 = stateMatrix[rowIdx][kIdx] * expW[kIdx] + kkA[kIdx] * sa + kVec[kIdx] * vVal;
                    const float s1 = stateMatrix[rowIdx][kIdx + 1] * expW[kIdx + 1] + kkA[kIdx + 1] * sa + kVec[kIdx + 1] * vVal;
                    const float s2 = stateMatrix[rowIdx][kIdx + 2] * expW[kIdx + 2] + kkA[kIdx + 2] * sa + kVec[kIdx + 2] * vVal;
                    const float s3 = stateMatrix[rowIdx][kIdx + 3] * expW[kIdx + 3] + kkA[kIdx + 3] * sa + kVec[kIdx + 3] * vVal;
                    stateMatrix[rowIdx][kIdx] = s0;
                    stateMatrix[rowIdx][kIdx + 1] = s1;
                    stateMatrix[rowIdx][kIdx + 2] = s2;
                    stateMatrix[rowIdx][kIdx + 3] = s3;
                    o0 += s0 * rVec[kIdx];
                    o1 += s1 * rVec[kIdx + 1];
                    o2 += s2 * rVec[kIdx + 2];
                    o3 += s3 * rVec[kIdx + 3];
                }
                outGm_.SetValue(base + static_cast<uint64_t>(vStart + rowIdx), (o0 + o1) + (o2 + o3));
            }
        }

        for (int64_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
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
    int64_t tilingVSplits_ = 1;
    bool hasInitialState_ = false;
};

} // namespace RWKV7DecodeStep310P

#endif // RWKV7_DECODE_STEP_310P_H
