// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "time-embed.h"

#include "kernel-com-bridge.h"
#include "safetensors-reader.h"

namespace mlkl
{

// ============================================================================
// SinusoidalEmbeddingKernel
// ============================================================================

SinusoidalEmbeddingKernel::SinusoidalEmbeddingKernel(
    InferencingContext* context,
    ElementType elementType,
    int embeddingDim,
    float maxPeriod,
    bool flipSinToCos)
    : context(context)
    , elementType(elementType)
    , embeddingDim(embeddingDim)
    , maxPeriod(maxPeriod)
    , flipSinToCos(flipSinToCos)
{
    String specArgs[] = {String(getSlangElementTypeName(elementType))};
    pipeline =
        context->createComputePipeline("computeSinusoidalEmbedding", makeConstArrayView(specArgs));
}

struct SinusoidalEmbedKernelParams
{
    rhi::DeviceAddress output;
    float timestep;
    uint32_t embeddingDim;
    float maxPeriod;
    uint32_t batchSize;
    uint32_t flipSinToCos;
};

void SinusoidalEmbeddingKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    float timestep,
    int batchSize)
{
    SinusoidalEmbedKernelParams params = {};
    params.output = output.getDeviceAddress();
    params.timestep = timestep;
    params.embeddingDim = (uint32_t)embeddingDim;
    params.maxPeriod = maxPeriod;
    params.batchSize = (uint32_t)batchSize;
    params.flipSinToCos = flipSinToCos ? 1 : 0;

    uint32_t totalElements = (uint32_t)(batchSize * embeddingDim);
    uint32_t threads = 256;
    uint32_t groups = (totalElements + threads - 1) / threads;
    task.dispatchKernel(pipeline, groups, 1, 1, params);
}

SlangResult SinusoidalEmbeddingKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* /*inputs*/,
    uint32_t /*inputCount*/,
    const float* /*uniformConstants*/,
    uint32_t /*uniformConstantCount*/,
    const void* dynamicParams)
{
    if (!task || !output || !dynamicParams)
        return SLANG_E_INVALID_ARG;
    auto* header = static_cast<const DynParamHeader*>(dynamicParams);
    if (header->structType != DynParamType::SinusoidalEmbedding)
        return SLANG_E_INVALID_ARG;
    auto* params = static_cast<const SinusoidalEmbeddingDynParams*>(dynamicParams);
    try
    {
        queueExecuteImpl(*asTask(task), *output, params->timestep, (int)params->batchSize);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        setLastError(context, e.what());
        return SLANG_FAIL;
    }
}

} // namespace mlkl
