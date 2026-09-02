// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "type-conversion.h"

#include "elementwise.h"
#include "exceptions.h"
#include "inference-context.h"

namespace mlkl
{

using namespace Slang;

TypeConversionKernel::TypeConversionKernel(InferencingContext* context)
    : context(context)
{
}

ComPtr<rhi::IComputePipeline> TypeConversionKernel::getPipeline(
    ElementType sourceType,
    ElementType targetType)
{
    uint64_t key = (uint64_t(sourceType) << 32) | uint64_t(targetType);
    if (auto found = pipelineCache.find(key); found != pipelineCache.end())
        return found->second;

    String specArgs[] = {
        String(getSlangElementTypeName(sourceType)),
        String(getSlangElementTypeName(targetType)),
    };
    auto pipeline =
        context->createComputePipeline("convertElementType", makeConstArrayView(specArgs));
    pipelineCache.emplace(key, pipeline);
    return pipeline;
}

void TypeConversionKernel::queueExecute(InferencingTask& task, TensorView dest, TensorView source)
{
    if (!dest || !source)
        throw KernelValidationException("TypeConversionKernel: source/dest must be valid tensors.");

    size_t srcCount = source.shape.getElementCount();
    size_t dstCount = dest.shape.getElementCount();
    if (srcCount != dstCount)
        throw ShapeMismatchException("TypeConversionKernel: element count mismatch.");

    auto pipeline = getPipeline(source.elementType, dest.elementType);
    if (!pipeline)
        throw RuntimeErrorException("TypeConversionKernel: failed to create pipeline.");

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();
    writer.writePointer(rhi::DeviceAddress(source.getDeviceAddress()));
    writer.writePointer(rhi::DeviceAddress(dest.getDeviceAddress()));
    writer.write<uint32_t>((uint32_t)srcCount);
    writer.endStruct();

    uint32_t threads = 256;
    uint32_t groups = (uint32_t)((srcCount + threads - 1) / threads);
    task.dispatchKernel(pipeline, groups, 1, 1, paramData);
}

} // namespace mlkl
