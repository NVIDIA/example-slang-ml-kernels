// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "batch-gemm.h"

#include "kernel-com-bridge.h"

namespace mlkl
{

BatchGemmKernel::BatchGemmKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl A,
    ExprImpl B,
    ExprImpl C,
    SinkExprImpl sinkExpr,
    ExprImpl Out)
    : context(ctx)
    , elementType(elementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, elementType))
    , sinkExpr(sinkExpr)
{
    int globalRegCounter = 0;

    // Compile all four expressions
    programA = compileExprToInputProgram(A, &globalRegCounter, 3);
    programB = compileExprToInputProgram(B, &globalRegCounter, 3);
    programC = compileExprToInputProgram(C, &globalRegCounter, 3);
    programOut = compileExprToOutputProgram(Out, &globalRegCounter, 3);
    programA.name = "batchGemm.programA";
    programB.name = "batchGemm.programB";
    programC.name = "batchGemm.programC";
    programOut.name = "batchGemm.outputProgram";

    String elemTypeName = getSlangElementTypeName(elementType);
    String typeArgs[] = {
        elemTypeName,
        programA.getSlangTypeName(elementType),
        programB.getSlangTypeName(elementType),
        programC.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, programOut.outputRank),
        programOut.getSlangTypeName(elementType)};
    pipeline = ctx->createComputePipeline("batchGemm", makeArrayView(typeArgs));
}


void BatchGemmKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    float alpha,
    float beta,
    EvalContext& ctx)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "BatchGemmKernel");
    for (auto bufferNode : programA.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input A", elementType, "BatchGemmKernel");
    for (auto bufferNode : programB.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input B", elementType, "BatchGemmKernel");
    for (auto bufferNode : programC.bufferNodes)
        validateTensorElementType(ctx.getBufferInput(bufferNode->sequenceNumber), "input C", elementType, "BatchGemmKernel");

    auto shapeA = this->programA.resolveShape(ctx);
    auto shapeB = this->programB.resolveShape(ctx);
    auto shapeC = this->programC.resolveShape(ctx);
    if (shapeA.getRank() != 3)
        throw ShapeMismatchException("Input A to BatchGemm must be 3 (B, M, K).");
    if (shapeB.getRank() != 3)
        throw ShapeMismatchException("Input B to BatchGemm must be 3 (B, K, N).");
    int M = shapeA[1];
    int K = shapeA[2];
    int N = shapeB[2];
    if (shapeB[1] != K)
        throw ShapeMismatchException("Input B to BatchGemm inner dimension does not match A.");
    if (shapeB[0] != shapeA[0])
        throw ShapeMismatchException("Input B to BatchGemm batch dimension does not match A.");
    if (beta != 0.0f && !shapeC.isCompatibleWith(Shape(shapeA[0], M, N)))
    {
        throw ShapeMismatchException("Input C to BatchGemm shape does not match A and B.");
    }
    int batchSize = shapeA[0];

    SinkExprEvalContext sinkExprCtx;
    sinkExprCtx.outputBuffer = output;
    sinkExprCtx.logicalShape = Shape(batchSize, M, N);
    sinkExprCtx.bufferInputs = ctx.bufferInputs;
    sinkExprCtx.uniformConstants = ctx.uniformConstants;

    // Create context for output expression with kernel output shape
    // This is needed for broadcast(x, kernelOutput()) to resolve correctly
    EvalContext outCtx = ctx;
    outCtx.kernelOutputShape = Shape(batchSize, M, N);

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack in order: A, B, C, FOut, M, N, K, alpha, beta, output
    programA.pack(writer, ctx);
    programB.pack(writer, ctx);
    programC.pack(writer, ctx);
    sinkExpr.node->pack(writer, sinkExprCtx);
    programOut.pack(writer, outCtx);
    writer.write<uint32_t>((uint32_t)M);
    writer.write<uint32_t>((uint32_t)N);
    writer.write<uint32_t>((uint32_t)K);
    writer.write(alpha);
    writer.write(beta);

    writer.endStruct();

    uint32_t groupX = (N + 15) / 16;
    uint32_t groupY = (M + 15) / 16;

    task.dispatchKernel(
        pipeline,
        groupX,
        groupY,
        batchSize,
        paramData.getBuffer(),
        (uint32_t)paramData.getCount());
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult BatchGemmKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    uint32_t slots = countProgramInputSlots(programA);
    slots = mergeSlotCount(slots, countProgramInputSlots(programB));
    slots = mergeSlotCount(slots, countProgramInputSlots(programC));
    slots = mergeSlotCount(slots, countProgramInputSlots(programOut));
    *outCount = slots;
    return SLANG_OK;
}

SlangResult BatchGemmKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    uint32_t slots = countProgramUniformConstantSlots(programA);
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(programB));
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(programC));
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(programOut));
    *outCount = slots;
    return SLANG_OK;
}

SlangResult BatchGemmKernel::queueExecute(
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
    float alpha = 1.0f;
    float beta = 0.0f;
    if (dynamicParams)
    {
        auto* header = static_cast<const DynParamHeader*>(dynamicParams);
        if (header->structType == DynParamType::BatchGemm)
        {
            auto* params = static_cast<const BatchGemmDynParams*>(dynamicParams);
            alpha = params->alpha;
            beta = params->beta;
        }
    }
    try
    {
        EvalContext ctx;
        ctx.bufferInputs = ConstArrayView<TensorView>(inputs, inputCount);
        ctx.uniformConstants = ConstArrayView<float>(uniformConstants, uniformConstantCount);
        queueExecuteImpl(*asTask(task), *output, alpha, beta, ctx);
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
