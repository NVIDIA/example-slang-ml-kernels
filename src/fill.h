// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "external/slang-rhi/include/slang-rhi.h"
#include "slang-com-ptr.h"
#include "tensor.h"

#include <unordered_map>

namespace mlkl
{

class InferencingContext;
class InferencingTask;

class FillKernel : public Slang::RefObject
{
public:
    explicit FillKernel(InferencingContext* context);

    // Fill every element of dest with a constant value.
    void fill(InferencingTask& task, TensorView dest, float value);

    // Fill dest with Gaussian random noise (mean, stddev) using the given seed.
    void fillRandom(
        InferencingTask& task,
        TensorView dest,
        uint32_t seed,
        float mean = 0.0f,
        float stddev = 1.0f);

private:
    InferencingContext* context = nullptr;
    std::unordered_map<uint64_t, Slang::ComPtr<rhi::IComputePipeline>> fillPipelineCache;
    std::unordered_map<uint64_t, Slang::ComPtr<rhi::IComputePipeline>> fillRandomPipelineCache;

    Slang::ComPtr<rhi::IComputePipeline> getFillPipeline(ElementType elementType);
    Slang::ComPtr<rhi::IComputePipeline> getFillRandomPipeline(ElementType elementType);
};

} // namespace mlkl
