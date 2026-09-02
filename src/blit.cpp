// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "blit.h"

#include "elementwise.h"
#include "exceptions.h"
#include "inference-context.h"

namespace mlkl
{

using namespace Slang;

BlitKernel::BlitKernel(InferencingContext* context)
    : context(context)
{
}

ComPtr<rhi::IComputePipeline> BlitKernel::getPipeline(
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
    auto pipeline = context->createComputePipeline("blitKernel", makeConstArrayView(specArgs));
    pipelineCache.emplace(key, pipeline);
    return pipeline;
}

void BlitKernel::queueExecute(
    InferencingTask& task,
    TensorView dest,
    Slang::ConstArrayView<int> destOffset,
    TensorView source,
    Slang::ConstArrayView<int> sourceOffset,
    const Shape& sourceSize,
    Slang::ConstArrayView<int> permutation,
    bool preserveOutOfBounds)
{
    if (!dest || !source)
        throw KernelValidationException("BlitKernel: source/dest must be valid tensors.");

    int rank = dest.shape.getRank();
    if (rank != source.shape.getRank() || rank != sourceSize.getRank())
        throw ShapeMismatchException("BlitKernel: rank mismatch.");
    if (rank <= 0 || rank > 8)
        throw ShapeMismatchException("BlitKernel: rank must be 1..8.");

    auto pipeline = getPipeline(source.elementType, dest.elementType);
    if (!pipeline)
        throw RuntimeErrorException("BlitKernel: failed to create pipeline.");

    Array<uint32_t, 8> sourceStrides = computeDenseStrides(source.shape);
    Array<uint32_t, 8> destStrides = computeDenseStrides(dest.shape);

    int srcStride[8] = {};
    int dstStride[8] = {};
    int srcSize[8] = {};
    int dstShape[8] = {};
    int srcOffset[8] = {};
    int dstOffset[8] = {};
    int perm[8] = {};
    int srcShape[8] = {};

    for (int d = 0; d < rank; ++d)
    {
        srcStride[d] = (int)sourceStrides[d];
        dstStride[d] = (int)destStrides[d];
        srcSize[d] = sourceSize[d];
        dstShape[d] = dest.shape[d];
        srcOffset[d] = (sourceOffset.getCount() > 0) ? sourceOffset[d] : 0;
        dstOffset[d] = (destOffset.getCount() > 0) ? destOffset[d] : 0;
        perm[d] = (permutation.getCount() > 0) ? permutation[d] : d;
        srcShape[d] = source.shape[d];
    }

    uint32_t destCount = (uint32_t)dest.shape.getElementCount();
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();
    writer.writePointer(rhi::DeviceAddress(source.getDeviceAddress()));
    writer.writePointer(rhi::DeviceAddress(dest.getDeviceAddress()));
    for (int d = 0; d < 8; ++d)
        writer.write<int>(srcStride[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(srcSize[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(srcOffset[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(dstStride[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(dstShape[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(dstOffset[d]);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(perm[d]);
    writer.write<int>(rank);
    writer.write<uint32_t>(destCount);
    writer.write<int>(preserveOutOfBounds ? 1 : 0);
    for (int d = 0; d < 8; ++d)
        writer.write<int>(srcShape[d]);
    writer.endStruct();

    uint32_t threads = 256;
    uint32_t groups = (destCount + threads - 1) / threads;
    task.dispatchKernel(pipeline, groups, 1, 1, paramData);
}

} // namespace mlkl
