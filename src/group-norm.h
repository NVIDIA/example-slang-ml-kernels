// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"
#include "kernel-base.h"
#include "reduce.h"

namespace mlkl
{

// GroupNorm Kernel
// - Input/Output layout: [BatchSize, Height, Width, Channels] (NHWC)
// - Gamma/Beta layout: [Channels]
//
// For each (batch, group), normalizes across (Height, Width, ChannelsPerGroup)
// then applies per-channel scale (gamma) and bias (beta).
//
// CONSTRUCTOR PARAMETER ORDER:
//   GroupNormKernel(ctx, numChannels, numGroups)
//   NOTE: numChannels FIRST, numGroups SECOND (easy to confuse!)
//
// COMMON MISTAKES:
// - Swapping numChannels and numGroups - causes "channels don't match" error
class GroupNormKernel : public KernelBase
{
private:
    RefPtr<ReduceKernel> reduceKernel;               // Pass 1: compute sum/sumSq
    ComPtr<rhi::IComputePipeline> normalizePipeline; // Pass 2: normalize elements
    InferencingContext* context;
    ElementType elementType;
    ElementType storageElementType;

    ProgramNode inputProgram;
    SinkExprImpl sinkExpr;

    void queueExecuteImpl(InferencingTask& task, TensorView output, const EvalContext& ctx);

public:
    int numChannels;
    int numGroups;
    float epsilon;

    ComPtr<rhi::IBuffer> gammaBuffer;
    ComPtr<rhi::IBuffer> betaBuffer;

    GroupNormKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl inputExpr,
        SinkExprImpl sinkExpr,
        int numChannels,
        int numGroups,
        float epsilon);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterInfo(uint32_t index, ParameterInfo* outInfo) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadParams(
        IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadParamFromTensorView(
        const WeightTensorViewBinding* bindings, uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }
};

} // namespace mlkl
