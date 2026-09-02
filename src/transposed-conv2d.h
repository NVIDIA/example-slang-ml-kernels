// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "elementwise.h"
#include "kernel-base.h"

namespace mlkl
{

// Transposed Conv2D Kernel
// Weights layout: [InChannels, KernelSize, KernelSize, OutChannels]
// Input/Output layout: [BatchSize, Height, Width, Channels]
class TransposedConv2DKernel : public KernelBase
{
public:
    ComPtr<rhi::IBuffer> weightsBuffer, biasesBuffer;

private:
    ComPtr<rhi::IComputePipeline> pipeline;
    ComPtr<rhi::IComputePipeline> flatPipeline;
    InferencingContext* context;
    ProgramNode inputProgram;
    ProgramNode outputProgram;
    SinkExprImpl sinkExpr;
    ElementType elementType;

    void queueExecuteImpl(InferencingTask& task, EvalContext& ctx, TensorView output, int padding);

public:
    int tileSize;
    int kernelSize;
    int inChannels;
    int outChannels;
    int stride;
    int padding;
    String name;

    TransposedConv2DKernel(
        InferencingContext* context,
        ElementType elementType,
        int tileSize,
        int kernelSize,
        int stride,
        int inChannels,
        int outChannels,
        ExprImpl inputExpr,
        ExprImpl outputExpr,
        SinkExprImpl sinkExpr,
        String name);

    // -- COM IKernel overrides --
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
};

} // namespace mlkl
