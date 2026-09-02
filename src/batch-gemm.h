// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"
#include "kernel-base.h"

namespace mlkl
{

// Compute batched matrix multiply: alpha*A[i]*B[i] + beta*C[i], where i = 0..batchSize-1
// Input layout:
// - A: [BatchSize M K]
// - B: [BatchSize K N]
// - C: [BatchSize M N]
// Output: [BatchSize M N]
//
// USAGE PATTERNS:
//
// 1. Simple matrix multiply (no bias):
//    Use constant(0.0f) for C expression and beta=0:
//      BatchGemmKernel(ctx, bufA, bufB, constant(0.0f), bufferSink(), kernelOutput())
//      kernel.queueExecute(task, out, alpha, 0.0f, {inputA, inputB})
//
// 2. Fused transpose (e.g., for Q @ K^T):
//    Use transpose() in the B expression:
//      auto kExpr = buffer();
//      BatchGemmKernel(ctx, qExpr, transpose(kExpr, 1, 2), constant(0.0f), ...)
//
// 3. With initializer_list inputs (order matches buffer() order in expressions):
//    kernel.queueExecute(task, out, alpha, beta, {tensorA, tensorB})
//
// See testBatchGemm and testFusedBatchGemm for complete examples.
//
// COMMON MISTAKES:
// - Using buffer() for C but not binding it - use constant(0.0f) with beta=0 instead
// - Using permute() instead of transpose() - transpose(expr, dim1, dim2) is cleaner
class BatchGemmKernel : public KernelBase
{
    ComPtr<rhi::IComputePipeline> pipeline;
    InferencingContext* context;
    ElementType elementType;
    ElementType storageElementType;

    ProgramNode programA;
    ProgramNode programB;
    ProgramNode programC;
    ProgramNode programOut;
    SinkExprImpl sinkExpr;

public:
    BatchGemmKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl A,
        ExprImpl B,
        ExprImpl C,
        SinkExprImpl sinkExpr,
        ExprImpl outExpr);

    ElementType getElementType() const { return elementType; }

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
        float alpha,
        float beta,
        EvalContext& ctx);
};

} // namespace mlkl
