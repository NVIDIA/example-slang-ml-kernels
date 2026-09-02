// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "reduce.h"

#include "fastdiv.h"
#include "kernel-com-bridge.h"

namespace mlkl
{

static const char* getLayoutTypeName(ReductionLayoutType type)
{
    switch (type)
    {
    case ReductionLayoutType::LastDim:
        return "LastDimLayout";
    case ReductionLayoutType::GroupNorm:
        return "GroupNormLayout";
    case ReductionLayoutType::Axis:
        return "AxisLayout";
    default:
        return "LastDimLayout";
    }
}

ReduceKernel::ReduceKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl inputExpr,
    ReductionLayoutType layoutType,
    int rank)
    : context(ctx), elementType(elementType), layoutType(layoutType), rank(rank)
{
    if (layoutType == ReductionLayoutType::GroupNorm && rank != 4)
    {
        throw ShapeMismatchException("ReduceKernel: GroupNorm layout requires rank 4 input.");
    }
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, rank);
    inputProgram.name = "reduce.inputProgram";

    String elemTypeName = getSlangElementTypeName(elementType);
    String specArgs[] = {
        elemTypeName,
        inputProgram.getSlangTypeName(elementType),
        getLayoutTypeName(layoutType)};
    pipeline = context->createComputePipeline("reduce", makeArrayView(specArgs));
}

BufferView ReduceKernel::allocateStatsBuffer(int numGroups)
{
    int statsSize = numGroups * 2 * int(sizeof(float));
    return context->allocScratchBuffer(statsSize, "reduce_stats");
}

void ReduceKernel::queueExecuteImpl(
    InferencingTask& task,
    BufferView statsOutput,
    TensorView input,
    const LastDimLayoutParams& layout)
{
    if (layoutType != ReductionLayoutType::LastDim)
    {
        throw KernelValidationException("ReduceKernel: Layout type mismatch (expected LastDim)");
    }

    TensorView inputs[] = {input};
    EvalContext ctx;
    ctx.bufferInputs = makeConstArrayView(inputs, 1);

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input expression
    inputProgram.pack(writer, ctx);

    // Pack LastDimLayout fields
    writer.beginStruct();
    writer.write<uint32_t>(layout.numRows);
    writer.write<uint32_t>(layout.numCols);
    writer.endStruct();

    // Pack numGroups
    writer.write<uint32_t>(layout.numRows);

    // Pack stats buffer address
    writer.writePointer(statsOutput.getDeviceAddress());
    writer.endStruct();

    // Dispatch: one thread group per row
    task.dispatchKernel(pipeline, layout.numRows, 1, 1, paramData);
}

void ReduceKernel::queueExecuteImpl(
    InferencingTask& task,
    BufferView statsOutput,
    const EvalContext& ctx,
    const GroupNormLayoutParams& layout)
{
    if (layoutType != ReductionLayoutType::GroupNorm)
    {
        throw KernelValidationException("ReduceKernel: Layout type mismatch (expected GroupNorm)");
    }

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input expression
    inputProgram.pack(writer, ctx);

    // Pack GroupNormLayout fields
    writer.beginStruct();
    writer.write<uint32_t>(layout.batchSize);
    writer.write<uint32_t>(layout.height);
    writer.write<uint32_t>(layout.width);
    writer.write<uint32_t>(layout.numGroups);
    writer.write<uint32_t>(layout.channelsPerGroup);
    uint32_t numGroupsMp = 0;
    uint32_t numGroupsL = 0;
    uint32_t channelsPerGroupMp = 0;
    uint32_t channelsPerGroupL = 0;
    uint32_t widthMp = 0;
    uint32_t widthL = 0;
    computeFastDiv((uint32_t)layout.numGroups, numGroupsMp, numGroupsL);
    computeFastDiv((uint32_t)layout.channelsPerGroup, channelsPerGroupMp, channelsPerGroupL);
    computeFastDiv((uint32_t)layout.width, widthMp, widthL);
    writer.write<uint32_t>(numGroupsMp);
    writer.write<uint32_t>(numGroupsL);
    writer.write<uint32_t>(channelsPerGroupMp);
    writer.write<uint32_t>(channelsPerGroupL);
    writer.write<uint32_t>(widthMp);
    writer.write<uint32_t>(widthL);
    writer.endStruct();

    // Pack numGroups
    int numGroups = layout.batchSize * layout.numGroups;
    writer.write<uint32_t>(numGroups);

    // Pack stats buffer address
    writer.writePointer(statsOutput.getDeviceAddress());
    writer.endStruct();

    // Dispatch: one thread group per (batch, group) pair
    task.dispatchKernel(pipeline, numGroups, 1, 1, paramData);
}

void ReduceKernel::queueExecuteImpl(
    InferencingTask& task,
    BufferView statsOutput,
    TensorView input,
    const AxisLayoutParams& layout)
{
    if (layoutType != ReductionLayoutType::Axis)
    {
        throw KernelValidationException("ReduceKernel: Layout type mismatch (expected Axis)");
    }

    TensorView inputs[] = {input};
    EvalContext ctx;
    ctx.bufferInputs = makeConstArrayView(inputs, 1);

    // Compute numGroups (product of non-reduced dimensions)
    int rank = layout.shape.getRank();
    if (rank > 4)
    {
        throw ShapeMismatchException("ReduceKernel: Axis layout supports rank up to 4.");
    }
    int numGroups = 1;
    for (int d = 0; d < rank; d++)
    {
        if (d != layout.axis)
            numGroups *= layout.shape[d];
    }

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input expression
    inputProgram.pack(writer, ctx);

    // Pack AxisLayout fields (4 shape values, padded with 1s)
    writer.beginStruct();
    uint32_t shapeMp[4] = {};
    uint32_t shapeL[4] = {};
    for (int d = 0; d < 4; d++)
    {
        uint32_t dim = (uint32_t)(d < rank ? layout.shape[d] : 1);
        writer.write<uint32_t>(dim);
        computeFastDiv(dim, shapeMp[d], shapeL[d]);
    }
    for (int d = 0; d < 4; d++)
        writer.write<uint32_t>(shapeMp[d]);
    for (int d = 0; d < 4; d++)
        writer.write<uint32_t>(shapeL[d]);
    writer.write<uint32_t>(rank);
    writer.write<uint32_t>(layout.axis);
    writer.write<uint32_t>(layout.elementsPerGroup);
    writer.endStruct();

    // Pack numGroups
    writer.write<uint32_t>(numGroups);

    // Pack stats buffer address
    writer.writePointer(statsOutput.getDeviceAddress());
    writer.endStruct();

    // Dispatch
    task.dispatchKernel(pipeline, numGroups, 1, 1, paramData);
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult ReduceKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramInputSlots(inputProgram);
    return SLANG_OK;
}

SlangResult ReduceKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramUniformConstantSlots(inputProgram);
    return SLANG_OK;
}

SlangResult ReduceKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    // ReduceKernel outputs to BufferView (not TensorView) and requires
    // layout parameters not expressible through the generic IKernel interface.
    // It is used internally by norm kernels. Direct COM dispatch is not supported.
    SLANG_UNUSED(task);
    SLANG_UNUSED(output);
    SLANG_UNUSED(inputs);
    SLANG_UNUSED(inputCount);
    SLANG_UNUSED(uniformConstants);
    SLANG_UNUSED(uniformConstantCount);
    SLANG_UNUSED(dynamicParams);
    return SLANG_E_NOT_IMPLEMENTED;
}

} // namespace mlkl
