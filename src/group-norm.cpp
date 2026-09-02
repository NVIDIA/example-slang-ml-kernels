// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "group-norm.h"

#include "exceptions.h"
#include "fastdiv.h"
#include "kernel-com-bridge.h"

namespace mlkl
{

GroupNormKernel::GroupNormKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl inputExpr,
    SinkExprImpl sinkExpr,
    int numChannels,
    int numGroups,
    float epsilon)
    : context(ctx)
    , elementType(elementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, elementType))
    , sinkExpr(sinkExpr)
    , numChannels(numChannels)
    , numGroups(numGroups)
    , epsilon(epsilon)
{
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, 4);
    inputProgram.name = "groupNorm.inputProgram";

    String elemTypeName = getSlangElementTypeName(elementType);

    // Pass 1: Reduce kernel using the generic ReduceKernel with GroupNormLayout
    reduceKernel = new ReduceKernel(ctx, elementType, inputExpr, ReductionLayoutType::GroupNorm, 4);

    // Pass 2: Normalize kernel
    String normalizeArgs[] = {
        elemTypeName,
        inputProgram.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, inputProgram.outputRank)};
    normalizePipeline =
        context->createComputePipeline("groupNormNormalize", makeArrayView(normalizeArgs));
}


void GroupNormKernel::queueExecuteImpl(InferencingTask& task, TensorView output, const EvalContext& ctx)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "GroupNormKernel");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input", elementType, "GroupNormKernel");

    // Resolve input shape - expecting NHWC layout
    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
    {
        throw ShapeMismatchException("GroupNormKernel: Input must be a rank 4 tensor (NHWC).");
    }

    int batchSize = inputShape[0];
    int height = inputShape[1];
    int width = inputShape[2];
    int channels = inputShape[3];

    if (channels != numChannels)
    {
        throw ShapeMismatchException(
            "GroupNormKernel: Input channels don't match configured channels.");
    }

    int channelsPerGroup = channels / numGroups;
    int totalGroups = batchSize * numGroups;

    // =========================================================================
    // Pass 1: Reduce - compute sum and sumSq per (batch, group)
    // =========================================================================
    auto statsBuffer = reduceKernel->allocateStatsBuffer(totalGroups);

    GroupNormLayoutParams layoutParams;
    layoutParams.batchSize = batchSize;
    layoutParams.height = height;
    layoutParams.width = width;
    layoutParams.numGroups = numGroups;
    layoutParams.channelsPerGroup = channelsPerGroup;

    // Pass the full EvalContext to reduce kernel (supports multi-input expressions)
    reduceKernel->queueExecuteImpl(task, statsBuffer, ctx, layoutParams);

    // =========================================================================
    // Pass 2: Normalize - apply normalization to each element
    // =========================================================================
    {
        List<uint8_t> paramData;
        ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
        writer.beginStruct();

        // Pack input expression
        inputProgram.pack(writer, ctx);

        // Pack sink expression
        SinkExprEvalContext sinkCtx;
        sinkCtx.outputBuffer = output;
        sinkCtx.logicalShape = Shape{batchSize, height, width, channels};
        sinkExpr.node->pack(writer, sinkCtx);

        // Pack scalar parameters
        writer.write<uint32_t>(batchSize);
        writer.write<uint32_t>(height);
        writer.write<uint32_t>(width);
        writer.write<uint32_t>(channels);
        writer.write<uint32_t>(numGroups);
        writer.write<uint32_t>(channelsPerGroup);
        uint32_t channelsMp = 0;
        uint32_t channelsL = 0;
        uint32_t widthMp = 0;
        uint32_t widthL = 0;
        uint32_t heightMp = 0;
        uint32_t heightL = 0;
        uint32_t channelsPerGroupMp = 0;
        uint32_t channelsPerGroupL = 0;
        computeFastDiv((uint32_t)channels, channelsMp, channelsL);
        computeFastDiv((uint32_t)width, widthMp, widthL);
        computeFastDiv((uint32_t)height, heightMp, heightL);
        computeFastDiv((uint32_t)channelsPerGroup, channelsPerGroupMp, channelsPerGroupL);
        writer.write<uint32_t>(channelsMp);
        writer.write<uint32_t>(channelsL);
        writer.write<uint32_t>(widthMp);
        writer.write<uint32_t>(widthL);
        writer.write<uint32_t>(heightMp);
        writer.write<uint32_t>(heightL);
        writer.write<uint32_t>(channelsPerGroupMp);
        writer.write<uint32_t>(channelsPerGroupL);
        writer.write<float>(epsilon);

        // Pack buffer addresses
        writer.writePointer(statsBuffer.getDeviceAddress());
        writer.writePointer(gammaBuffer->getDeviceAddress());
        writer.writePointer(betaBuffer->getDeviceAddress());
        writer.endStruct();

        // Dispatch: one thread per element, grouped into thread groups of 256
        uint32_t totalElements = batchSize * height * width * channels;
        uint32_t numNormalizeGroups = (totalElements + 255) / 256;
        task.dispatchKernel(normalizePipeline, numNormalizeGroups, 1, 1, paramData);
    }
}

// ============================================================================
// IKernel overrides
// ============================================================================

static const ParameterInfo kGroupNormParams[] = {
    { ParameterName::Gamma, true, ".weight" },
    { ParameterName::Beta,  true, ".bias" },
};
static const uint32_t kGroupNormParamCount = sizeof(kGroupNormParams) / sizeof(kGroupNormParams[0]);

SlangResult GroupNormKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramInputSlots(inputProgram);
    return SLANG_OK;
}

SlangResult GroupNormKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramUniformConstantSlots(inputProgram);
    return SLANG_OK;
}

SlangResult GroupNormKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = kGroupNormParamCount;
    return SLANG_OK;
}

SlangResult GroupNormKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    if (index >= kGroupNormParamCount)
        return SLANG_E_INVALID_ARG;
    *outInfo = kGroupNormParams[index];
    return SLANG_OK;
}

SlangResult GroupNormKernel::loadParams(
    IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount)
{
    if (!file || !bindings) return SLANG_E_INVALID_ARG;
    try
    {
        String error;
        SLANG_RETURN_ON_FAIL(validateBindingRoles(
            bindings, bindingCount, kGroupNormParams, kGroupNormParamCount, "GroupNormKernel", error));

        const char* gammaName = findBinding(bindings, bindingCount, ParameterName::Gamma);
        const char* betaName = findBinding(bindings, bindingCount, ParameterName::Beta);
        if (!gammaName || !betaName) return SLANG_E_INVALID_ARG;

        auto* reader = getReader(file);

        logInfo("Loading GroupNorm from SafeTensors: channels=%d, groups=%d\n", numChannels, numGroups);

        List<uint8_t> gammaData;
        SLANG_RETURN_ON_FAIL(reader->readTensor(UnownedStringSlice(gammaName), ElementType::Float32, gammaData));
        gammaBuffer = context->createPersistentBuffer(gammaData.getBuffer(), gammaData.getCount());

        List<uint8_t> betaData;
        SLANG_RETURN_ON_FAIL(reader->readTensor(UnownedStringSlice(betaName), ElementType::Float32, betaData));
        betaBuffer = context->createPersistentBuffer(betaData.getBuffer(), betaData.getCount());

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

SlangResult GroupNormKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output)
        return SLANG_E_INVALID_ARG;
    try
    {
        EvalContext ctx;
        ctx.bufferInputs = ConstArrayView<TensorView>(inputs, inputCount);
        ctx.uniformConstants = ConstArrayView<float>(uniformConstants, uniformConstantCount);
        queueExecuteImpl(*asTask(task), *output, ctx);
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

SlangResult GroupNormKernel::loadParamFromTensorView(
    const WeightTensorViewBinding* bindings, uint32_t bindingCount)
{
    if (!bindings) return SLANG_E_INVALID_ARG;
    for (uint32_t i = 0; i < bindingCount; i++)
    {
        switch (bindings[i].role)
        {
        case ParameterName::Gamma:
            gammaBuffer = bindings[i].view.bufferView.buffer;
            break;
        case ParameterName::Beta:
            betaBuffer = bindings[i].view.bufferView.buffer;
            break;
        default:
            return SLANG_E_INVALID_ARG;
        }
    }
    return SLANG_OK;
}

} // namespace mlkl
