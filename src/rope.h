// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "elementwise.h"
#include "inference-context.h"

namespace mlkl
{

class RopeKernel : public KernelBase
{
public:
    RopeKernel(
        InferencingContext* context,
        ElementType elementType,
        SinkExprImpl outputSink);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

private:
    void queueExecuteImpl(
        InferencingTask& task,
        TensorView output,
        TensorView input,
        uint32_t seqLen,
        uint32_t headDim,
        uint32_t numHeads,
        float ropeTheta,
        uint32_t seqLenY,
        uint32_t axisDim0,
        uint32_t axisDim1,
        uint32_t axisDim2,
        uint32_t axisDim3,
        bool useInterleaved,
        ConstArrayView<float> uniformConstants,
        uint32_t srcSeqOffset,
        uint32_t srcSeqStride,
        float coordScaleX,
        float coordScaleY,
        float tCoord);

    InferencingContext* context = nullptr;
    ElementType elementType = ElementType::Float32;
    SinkExprImpl outputSink;
    Slang::ComPtr<rhi::IComputePipeline> pipeline;
};

} // namespace mlkl
