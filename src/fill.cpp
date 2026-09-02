// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "fill.h"

#include "elementwise.h"
#include "exceptions.h"
#include "inference-context.h"

namespace mlkl
{

using namespace Slang;

FillKernel::FillKernel(InferencingContext* context)
    : context(context)
{
}

ComPtr<rhi::IComputePipeline> FillKernel::getFillPipeline(ElementType elementType)
{
    uint64_t key = (uint64_t)elementType;
    if (auto found = fillPipelineCache.find(key); found != fillPipelineCache.end())
        return found->second;

    String specArgs[] = {String(getSlangElementTypeName(elementType))};
    auto pipeline = context->createComputePipeline("fillKernel", makeConstArrayView(specArgs));
    fillPipelineCache.emplace(key, pipeline);
    return pipeline;
}

ComPtr<rhi::IComputePipeline> FillKernel::getFillRandomPipeline(ElementType elementType)
{
    uint64_t key = (uint64_t)elementType;
    if (auto found = fillRandomPipelineCache.find(key); found != fillRandomPipelineCache.end())
        return found->second;

    String specArgs[] = {String(getSlangElementTypeName(elementType))};
    auto pipeline =
        context->createComputePipeline("fillRandomKernel", makeConstArrayView(specArgs));
    fillRandomPipelineCache.emplace(key, pipeline);
    return pipeline;
}

void FillKernel::fill(InferencingTask& task, TensorView dest, float value)
{
    if (!dest)
        throw KernelValidationException("FillKernel::fill: dest must be a valid tensor.");

    auto pipeline = getFillPipeline(dest.elementType);
    if (!pipeline)
        throw RuntimeErrorException("FillKernel::fill: failed to create pipeline.");

    uint32_t elementCount = (uint32_t)dest.shape.getElementCount();

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();
    writer.writePointer(rhi::DeviceAddress(dest.getDeviceAddress()));
    writer.write<uint32_t>(elementCount);
    writer.write<float>(value);
    writer.endStruct();

    uint32_t groups = (elementCount + 255) / 256;
    task.dispatchKernel(pipeline, groups, 1, 1, paramData);
}

void FillKernel::fillRandom(
    InferencingTask& task,
    TensorView dest,
    uint32_t seed,
    float mean,
    float stddev)
{
    if (!dest)
        throw KernelValidationException("FillKernel::fillRandom: dest must be a valid tensor.");

    auto pipeline = getFillRandomPipeline(dest.elementType);
    if (!pipeline)
        throw RuntimeErrorException("FillKernel::fillRandom: failed to create pipeline.");

    uint32_t elementCount = (uint32_t)dest.shape.getElementCount();

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();
    writer.writePointer(rhi::DeviceAddress(dest.getDeviceAddress()));
    writer.write<uint32_t>(elementCount);
    writer.write<uint32_t>(seed);
    writer.write<float>(mean);
    writer.write<float>(stddev);
    writer.endStruct();

    uint32_t groups = (elementCount + 255) / 256;
    task.dispatchKernel(pipeline, groups, 1, 1, paramData);
}

} // namespace mlkl
