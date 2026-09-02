// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"
#include "kernel-base.h"

namespace mlkl
{

// Given an input tensor of shape [Rows, Cols], compute the softmax along each row.
// Resulting a tensor of shape [Rows, Cols] where each row sums to 1.0.
class SoftmaxKernel : public KernelBase
{
private:
    ComPtr<rhi::IComputePipeline> pipeline;
    InferencingContext* context;
    ElementType elementType;
    ElementType storageElementType;

    ProgramNode inputProgram;
    SinkExprImpl sinkExpr;

    void queueExecuteImpl(InferencingTask& task, TensorView output, const EvalContext& ctx);

public:
    SoftmaxKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl inputExpr,
        SinkExprImpl sinkExpr);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }
};

} // namespace mlkl
