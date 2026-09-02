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

class TypeConversionKernel : public Slang::RefObject
{
public:
    explicit TypeConversionKernel(InferencingContext* context);
    void queueExecute(InferencingTask& task, TensorView dest, TensorView source);

private:
    InferencingContext* context = nullptr;
    std::unordered_map<uint64_t, Slang::ComPtr<rhi::IComputePipeline>> pipelineCache;

    Slang::ComPtr<rhi::IComputePipeline> getPipeline(
        ElementType sourceType,
        ElementType targetType);
};

} // namespace mlkl
