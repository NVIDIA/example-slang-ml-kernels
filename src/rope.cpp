// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "rope.h"

#include "elementwise.h"
#include "inference-context.h"
#include "kernel-com-bridge.h"

namespace mlkl
{

using namespace Slang;

RopeKernel::RopeKernel(InferencingContext* context, ElementType elementType, SinkExprImpl outputSink)
    : context(context), elementType(elementType), outputSink(outputSink)
{
    if (!this->outputSink.node)
        this->outputSink = bufferSink(elementType);

    String sinkTypeName = this->outputSink.node->getSlangTypeName(elementType, 4);
    String specArgs[] = {String(getSlangElementTypeName(elementType)), sinkTypeName};
    pipeline = context->createComputePipeline("applyRoPE", makeConstArrayView(specArgs));
}

void RopeKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    TensorView input,
    uint32_t seqLen,
    uint32_t headDim,
    uint32_t numHeads,
    float ropeTheta,
    uint32_t seqLenY,
    uint32_t axisDim0,
    uint32_t axisDim1,
    uint32_t axisDim2,
    uint32_t axisDim3,
    bool useInterleaved,
    ConstArrayView<float> uniformConstants,
    uint32_t srcSeqOffset,
    uint32_t srcSeqStride,
    float coordScaleX,
    float coordScaleY,
    float tCoord)
{
    if (!output || !input)
        throw WeightNotExistException("RopeKernel: input/output must be valid tensors.");
    if (input.elementType != elementType)
        throw TypeMismatchException(
            "RopeKernel: input element type does not match kernel element type.");
    if (output.elementType != elementType)
        throw TypeMismatchException(
            "RopeKernel: output element type does not match kernel element type.");
    if (headDim == 0 || (headDim & 1) != 0)
        throw KernelValidationException("RopeKernel: headDim must be even and non-zero.");
    if (seqLenY == 0)
        throw KernelValidationException("RopeKernel: seqLenY must be non-zero.");
    if (seqLen == 0)
        throw KernelValidationException("RopeKernel: seqLen must be non-zero.");
    if (numHeads == 0)
        throw KernelValidationException("RopeKernel: numHeads must be non-zero.");

    // Normalize to multi-axis form when no explicit axis dims are provided.
    if (axisDim0 == 0 && axisDim1 == 0 && axisDim2 == 0 && axisDim3 == 0)
    {
        if (seqLenY > 1)
        {
            axisDim1 = headDim / 2;
            axisDim2 = headDim / 2;
        }
        else
        {
            axisDim3 = headDim;
        }
    }

    // Validate multi-axis configuration.
    uint32_t sum = axisDim0 + axisDim1 + axisDim2 + axisDim3;
    if (sum != headDim)
        throw ShapeMismatchException("RopeKernel: axis dims must sum to headDim.");
    if ((axisDim0 & 1) || (axisDim1 & 1) || (axisDim2 & 1) || (axisDim3 & 1))
        throw KernelValidationException("RopeKernel: axis dims must be even.");
    if (seqLenY > 1 && (axisDim1 == 0 || axisDim2 == 0))
        throw KernelValidationException(
            "RopeKernel: 2D RoPE requires non-zero axis dims for Y (axis 1) and X (axis 2).");
    if (seqLenY <= 1 && axisDim3 == 0)
        throw KernelValidationException(
            "RopeKernel: 1D RoPE requires non-zero axis dim for token positions (axis 3).");

    // Compute the actual element count for the portion being processed.
    // When processing a sub-region of a combined tensor (via srcSeqOffset/srcSeqStride),
    // only dispatch threads for the seqLen*seqLenY positions, not the full tensor.
    // The full tensor shape is [B, H, totalSeq, D] or [B, totalSeq, H, D];
    // we compute B*H from the total and the sequence stride.
    uint32_t processedSeqLen = (seqLenY > 1) ? (seqLen * seqLenY) : seqLen;
    uint32_t totalInputElements = (uint32_t)input.shape.getElementCount();
    uint32_t effectiveStride = (srcSeqStride > 0) ? srcSeqStride : processedSeqLen;
    uint32_t numBH = totalInputElements / (effectiveStride * headDim);
    uint32_t elementCount = numBH * processedSeqLen * headDim;

    // Pack parameters
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Input pointer
    writer.writePointer(rhi::DeviceAddress(input.getDeviceAddress()));

    // Output sink
    SinkExprEvalContext sinkCtx;
    sinkCtx.outputBuffer = output;
    sinkCtx.logicalShape = output.shape;
    sinkCtx.uniformConstants = uniformConstants;
    outputSink.node->pack(writer, sinkCtx);

    // Scalar params
    writer.write<uint32_t>(elementCount);
    writer.write<uint32_t>(seqLen);
    writer.write<uint32_t>(seqLenY);
    writer.write<uint32_t>(headDim);
    writer.write<uint32_t>(numHeads);
    writer.write<float>(ropeTheta);
    writer.write<uint32_t>(axisDim0);
    writer.write<uint32_t>(axisDim1);
    writer.write<uint32_t>(axisDim2);
    writer.write<uint32_t>(axisDim3);
    writer.write<uint32_t>(useInterleaved ? 1 : 0);
    writer.write<uint32_t>(srcSeqOffset);
    writer.write<uint32_t>(srcSeqStride);
    writer.write<float>(coordScaleX);
    writer.write<float>(coordScaleY);
    writer.write<float>(tCoord);
    writer.endStruct();

    uint32_t threads = 256;
    uint32_t groups = (elementCount + threads - 1) / threads;
    task.dispatchKernel(pipeline, groups, 1, 1, paramData);
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult RopeKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = 1; // Direct input (not expression-based).
    return SLANG_OK;
}

SlangResult RopeKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = 0; // RopeKernel uses DynParams, not uniform constants.
    return SLANG_OK;
}

SlangResult RopeKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output || !inputs || inputCount < 1 || !dynamicParams)
        return SLANG_E_INVALID_ARG;
    auto* header = static_cast<const DynParamHeader*>(dynamicParams);
    if (header->structType != DynParamType::Rope)
        return SLANG_E_INVALID_ARG;
    auto* params = static_cast<const RopeDynParams*>(dynamicParams);
    try
    {
        queueExecuteImpl(
            *asTask(task), *output, inputs[0],
            params->seqLen, params->headDim, params->numHeads, params->theta,
            params->seqLenY,
            params->axisDim0, params->axisDim1, params->axisDim2, params->axisDim3,
            params->useInterleaved, ConstArrayView<float>(uniformConstants, uniformConstantCount),
            params->startPos, params->srcSeqStride,
            params->coordScaleX, params->coordScaleY, params->tCoord);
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
