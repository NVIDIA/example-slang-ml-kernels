// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kernel-base.h"

namespace mlkl
{

class SafeTensorsReader;

// Computes raw sinusoidal positional embedding on GPU.
// Output: [batchSize, embeddingDim] where first half is cos, second half is sin
// (or sin/cos depending on flipSinToCos).
class SinusoidalEmbeddingKernel : public KernelBase
{
public:
    SinusoidalEmbeddingKernel(
        InferencingContext* context,
        ElementType elementType,
        int embeddingDim,
        float maxPeriod,
        bool flipSinToCos);

    // COM IKernel override
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

private:
    void queueExecuteImpl(InferencingTask& task, TensorView output, float timestep, int batchSize);

    InferencingContext* context;
    ElementType elementType;
    int embeddingDim;
    float maxPeriod;
    bool flipSinToCos;
    ComPtr<rhi::IComputePipeline> pipeline;
};

} // namespace mlkl
