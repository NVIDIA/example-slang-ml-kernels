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

class BlitKernel : public Slang::RefObject
{
public:
    explicit BlitKernel(InferencingContext* context);
    void queueExecute(
        InferencingTask& task,
        TensorView dest,
        Slang::ConstArrayView<int> destOffset,
        TensorView source,
        Slang::ConstArrayView<int> sourceOffset,
        const Shape& sourceSize,
        Slang::ConstArrayView<int> permutation,
        bool preserveOutOfBounds = false);

private:
    InferencingContext* context = nullptr;
    std::unordered_map<uint64_t, Slang::ComPtr<rhi::IComputePipeline>> pipelineCache;

    Slang::ComPtr<rhi::IComputePipeline> getPipeline(
        ElementType sourceType,
        ElementType targetType);
};

} // namespace mlkl
