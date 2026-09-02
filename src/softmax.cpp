// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "softmax.h"

#include "exceptions.h"
#include "kernel-com-bridge.h"

namespace mlkl
{

SoftmaxKernel::SoftmaxKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl inputExpr,
    SinkExprImpl sinkExpr)
    : context(ctx)
    , elementType(elementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, elementType))
    , sinkExpr(sinkExpr)
{
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, 2);
    inputProgram.name = "softmax.inputProgram";

    String elemTypeName = getSlangElementTypeName(elementType);
    String specArgs[] = {
        elemTypeName,
        inputProgram.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, inputProgram.outputRank)};
    pipeline = context->createComputePipeline("softmax", makeArrayView(specArgs));
}


void SoftmaxKernel::queueExecuteImpl(InferencingTask& task, TensorView output, const EvalContext& ctx)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "SoftmaxKernel");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input", elementType, "SoftmaxKernel");

    // Resolve input shape
    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 2)
    {
        throw ShapeMismatchException("SoftmaxKernel: Input must be a rank 2 tensor.");
    }

    int rows = inputShape[0];
    int cols = inputShape[1];

    // Build parameter buffer
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input expression
    inputProgram.pack(writer, ctx);

    // Pack sink expression
    SinkExprEvalContext sinkCtx;
    sinkCtx.outputBuffer = output;
    sinkCtx.logicalShape = Shape{rows, cols};
    sinkExpr.node->pack(writer, sinkCtx);

    // Pack scalar parameters
    writer.write<uint32_t>(cols); // stride
    writer.write<uint32_t>(rows); // rowCount
    writer.endStruct();

    // Dispatch
    uint32_t groupX = (rows + 255) / 256;
    task.dispatchKernel(pipeline, groupX, 1, 1, paramData);
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult SoftmaxKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramInputSlots(inputProgram);
    return SLANG_OK;
}

SlangResult SoftmaxKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramUniformConstantSlots(inputProgram);
    return SLANG_OK;
}

SlangResult SoftmaxKernel::queueExecute(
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

} // namespace mlkl
