// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"
#include "kernel-base.h"
#include "reduce.h"

namespace mlkl
{

// LayerNorm Kernel
// - Input/Output layout: [NumRows, NumFeatures] (2D tensor)
// - Gamma/Beta layout: [NumFeatures]
//
// Normalizes across the last dimension (features) for each row,
// then applies per-feature scale (gamma) and bias (beta).
class LayerNormKernel : public KernelBase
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
    int numFeatures;
    float epsilon;

    ComPtr<rhi::IBuffer> gammaBuffer;
    ComPtr<rhi::IBuffer> betaBuffer;

    LayerNormKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl inputExpr,
        SinkExprImpl sinkExpr,
        int numFeatures,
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
