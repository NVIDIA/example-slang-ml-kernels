// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "rms-norm.h"

#include "exceptions.h"
#include "fastdiv.h"
#include "kernel-com-bridge.h"

namespace mlkl
{

RMSNormKernel::RMSNormKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl inputExpr,
    SinkExprImpl sinkExpr,
    int numFeatures,
    float epsilon)
    : context(ctx)
    , elementType(elementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, elementType))
    , sinkExpr(sinkExpr)
    , numFeatures(numFeatures)
    , epsilon(epsilon)
{
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, 2);
    inputProgram.name = "rmsNorm.inputProgram";

    String elemTypeName = getSlangElementTypeName(elementType);

    // Pass 1: Reduce kernel using LastDimLayout (reduce last dimension)
    reduceKernel = new ReduceKernel(ctx, elementType, inputExpr, ReductionLayoutType::LastDim, 2);

    // Pass 2: Normalize kernel
    String normalizeArgs[] = {
        elemTypeName,
        inputProgram.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, inputProgram.outputRank)};
    normalizePipeline =
        context->createComputePipeline("rmsNormNormalize", makeArrayView(normalizeArgs));
}


void RMSNormKernel::queueExecuteImpl(InferencingTask& task, TensorView output, const EvalContext& ctx)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "RMSNormKernel");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input", elementType, "RMSNormKernel");

    // Resolve input shape - expecting 2D [NumRows, NumFeatures]
    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 2)
    {
        throw ShapeMismatchException(
            "RMSNormKernel: Input must be a rank 2 tensor [NumRows, NumFeatures].");
    }

    int numRows = inputShape[0];
    int features = inputShape[1];

    if (features != numFeatures)
    {
        throw ShapeMismatchException(
            "RMSNormKernel: Input features don't match configured features.");
    }

    // Get input tensor from context
    TensorView inputTensor;
    if (inputProgram.bufferNodes.getCount() > 0)
        inputTensor = ctx.getBufferInput(inputProgram.bufferNodes[0]->sequenceNumber);

    // =========================================================================
    // Pass 1: Reduce - compute sum and sumSq per row
    // =========================================================================
    auto statsBuffer = reduceKernel->allocateStatsBuffer(numRows);

    LastDimLayoutParams layoutParams;
    layoutParams.numRows = numRows;
    layoutParams.numCols = numFeatures;

    reduceKernel->queueExecuteImpl(task, statsBuffer, inputTensor, layoutParams);

    // =========================================================================
    // Pass 2: Normalize - apply RMS normalization to each element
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
        sinkCtx.logicalShape = Shape{numRows, numFeatures};
        sinkExpr.node->pack(writer, sinkCtx);

        // Pack scalar parameters
        writer.write<uint32_t>(numRows);
        writer.write<uint32_t>(numFeatures);
        uint32_t numFeaturesMp = 0;
        uint32_t numFeaturesL = 0;
        computeFastDiv((uint32_t)numFeatures, numFeaturesMp, numFeaturesL);
        writer.write<uint32_t>(numFeaturesMp);
        writer.write<uint32_t>(numFeaturesL);
        writer.write<float>(epsilon);

        // Pack buffer addresses
        writer.writePointer(statsBuffer.getDeviceAddress());
        writer.writePointer(gammaBuffer->getDeviceAddress());
        writer.endStruct();

        // Dispatch: one thread per element
        uint32_t totalElements = numRows * numFeatures;
        uint32_t numDispatchGroups = (totalElements + 255) / 256;
        task.dispatchKernel(normalizePipeline, numDispatchGroups, 1, 1, paramData);
    }
}

// ============================================================================
// IKernel overrides
// ============================================================================

static const ParameterInfo kRMSNormParams[] = {
    { ParameterName::Gamma, true, ".weight" },
};
static const uint32_t kRMSNormParamCount = sizeof(kRMSNormParams) / sizeof(kRMSNormParams[0]);

SlangResult RMSNormKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramInputSlots(inputProgram);
    return SLANG_OK;
}

SlangResult RMSNormKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramUniformConstantSlots(inputProgram);
    return SLANG_OK;
}

SlangResult RMSNormKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = kRMSNormParamCount;
    return SLANG_OK;
}

SlangResult RMSNormKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    if (index >= kRMSNormParamCount)
        return SLANG_E_INVALID_ARG;
    *outInfo = kRMSNormParams[index];
    return SLANG_OK;
}

SlangResult RMSNormKernel::loadParams(
    IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount)
{
    if (!file || !bindings) return SLANG_E_INVALID_ARG;
    try
    {
        String error;
        SLANG_RETURN_ON_FAIL(validateBindingRoles(
            bindings, bindingCount, kRMSNormParams, kRMSNormParamCount, "RMSNormKernel", error));

        const char* gammaName = findBinding(bindings, bindingCount, ParameterName::Gamma);
        if (!gammaName) return SLANG_E_INVALID_ARG;

        auto* reader = getReader(file);

        logInfo("Loading RMSNorm from SafeTensors: features=%d\n", numFeatures);

        List<uint8_t> gammaData;
        SLANG_RETURN_ON_FAIL(reader->readTensor(UnownedStringSlice(gammaName), ElementType::Float32, gammaData));
        gammaBuffer = context->createPersistentBuffer(gammaData.getBuffer(), gammaData.getCount());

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

SlangResult RMSNormKernel::queueExecute(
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

SlangResult RMSNormKernel::loadParamFromTensorView(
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
        default:
            return SLANG_E_INVALID_ARG;
        }
    }
    return SLANG_OK;
}

} // namespace mlkl