// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "transposed-conv2d.h"

#include "exceptions.h"
#include "kernel-com-bridge.h"
#include "safetensors-reader.h"

namespace mlkl
{

TransposedConv2DKernel::TransposedConv2DKernel(
    InferencingContext* context,
    ElementType elementType,
    int tileSize,
    int kernelSize,
    int stride,
    int inChannels,
    int outChannels,
    ExprImpl inputExpr,
    ExprImpl outputExpr,
    SinkExprImpl sinkExpr,
    String name)
    : context(context)
    , elementType(elementType)
    , tileSize(tileSize)
    , stride(stride)
    , padding(0)
    , kernelSize(kernelSize)
    , inChannels(inChannels)
    , outChannels(outChannels)
    , sinkExpr(sinkExpr)
    , name(name)
{
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, 4);
    outputProgram = compileExprToOutputProgram(outputExpr, &globalRegCounter, 4);
    inputProgram.name = name + ".inputProgram";
    outputProgram.name = name + ".outputProgram";

    String specArgs[] = {
        String(tileSize),
        String(kernelSize),
        String(stride),
        String(inChannels),
        String(outChannels),
        getSlangElementTypeName(elementType),
        inputProgram.getSlangTypeName(elementType),
        outputProgram.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, outputProgram.outputRank)};
    pipeline =
        context->createComputePipeline("tiledTransposedConvolution", makeArrayView(specArgs));

    // Create Flat Pipeline
    String flatArgs[] = {
        String(kernelSize),
        String(stride),
        String(inChannels),
        String(outChannels),
        getSlangElementTypeName(elementType),
        inputProgram.getSlangTypeName(elementType),
        outputProgram.getSlangTypeName(elementType),
        sinkExpr.node->getSlangTypeName(elementType, outputProgram.outputRank)};
    // Note: tileSize is NOT needed for flat kernel generic
    flatPipeline =
        context->createComputePipeline("flatTransposedConvolution", makeArrayView(flatArgs));
}

// Permutation for TransposedConv2D weight layout
// PyTorch ConvTranspose2d: [InCh, OutCh, Ky, Kx] -> Engine: [InCh, Ky, Kx, OutCh]
static const int kTransposedConv2DWeightPermutation[] = {0, 2, 3, 1};


struct TransposedConv2DKernelParams
{
    rhi::DeviceAddress weights;
    rhi::DeviceAddress biases;
    rhi::DeviceAddress inputImage;
    rhi::DeviceAddress outputImage;
    int inputImageWidth;
    int inputImageHeight;
    int outputImageWidth;
    int outputImageHeight;
    int stride;
    int padding;
    int batchSize;
};


void TransposedConv2DKernel::queueExecuteImpl(
    InferencingTask& task,
    EvalContext& ctx,
    TensorView output,
    int padding)
{
    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("TransposedConv2DKernel: Input rank must be 4.");
    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int inputChannels = inputShape[3];
    if (inputChannels != inChannels)
    {
        throw ShapeMismatchException("TransposedConv2DKernel: Input channel count mismatch.");
    }
    int outputWidth = (inputWidth - 1) * stride - 2 * padding + kernelSize;
    int outputHeight = (inputHeight - 1) * stride - 2 * padding + kernelSize;

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();
    inputProgram.pack(writer, ctx);
    outputProgram.pack(writer, ctx);

    SinkExprEvalContext sinkContext;
    sinkContext.outputBuffer = output;
    sinkContext.logicalShape = Shape(batchSize, outputHeight, outputWidth, outChannels);
    sinkExpr.node->pack(writer, sinkContext);

    writer.writePointer(weightsBuffer->getDeviceAddress());
    writer.writePointer(biasesBuffer->getDeviceAddress());
    writer.write<int>(inputWidth);
    writer.write<int>(inputHeight);
    writer.write<int>(outputWidth);
    writer.write<int>(outputHeight);
    writer.write<int>(stride);
    writer.write<int>(padding);
    writer.write<int>(batchSize); // Set Batch Size
    writer.endStruct();

    if (outputWidth * outputHeight <= 1024)
    {
        // Dispatch 1D Grid (Flat Kernel)
        // Global Index covers Batch * H * W * C
        int totalElementsPerImage = outputWidth * outputHeight * outChannels;
        int totalElements = totalElementsPerImage * batchSize;

        int groupSize = 256;
        int numGroups = (totalElements + groupSize - 1) / groupSize;

        task.dispatchKernel(flatPipeline, numGroups, 1, 1, paramData);
    }
    else
    {
        // Dispatch 3D Grid (Tiled Kernel)
        // Z Dimension covers (ChannelGroups * Batch)
        static const int batchOutChannels = 32;
        int zBlocksPerImage = (outChannels + batchOutChannels - 1) / batchOutChannels;
        int totalZBlocks = zBlocksPerImage * batchSize;

        task.dispatchKernel(
            pipeline,
            (outputWidth + tileSize - 1) / tileSize,
            (outputHeight + tileSize - 1) / tileSize,
            totalZBlocks,
            paramData);
    }
}


// ============================================================================
// COM IKernel overrides
// ============================================================================

static const ParameterInfo kTransposedConv2DParams[] = {
    { ParameterName::Weight, true,  ".weight" },
    { ParameterName::Bias,   false, ".bias" },
};
static constexpr uint32_t kTransposedConv2DParamCount =
    SLANG_COUNT_OF(kTransposedConv2DParams);

SlangResult TransposedConv2DKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = mergeSlotCount(
        countProgramInputSlots(inputProgram),
        countProgramInputSlots(outputProgram));
    return SLANG_OK;
}

SlangResult TransposedConv2DKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = mergeSlotCount(
        countProgramUniformConstantSlots(inputProgram),
        countProgramUniformConstantSlots(outputProgram));
    return SLANG_OK;
}

SlangResult TransposedConv2DKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = kTransposedConv2DParamCount;
    return SLANG_OK;
}

SlangResult TransposedConv2DKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    if (index >= kTransposedConv2DParamCount)
        return SLANG_E_INVALID_ARG;
    *outInfo = kTransposedConv2DParams[index];
    return SLANG_OK;
}

SlangResult TransposedConv2DKernel::loadParams(
    IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount)
{
    if (!file || !bindings) return SLANG_E_INVALID_ARG;
    try
    {
        String error;
        SLANG_RETURN_ON_FAIL(validateBindingRoles(
            bindings, bindingCount, kTransposedConv2DParams, kTransposedConv2DParamCount,
            "TransposedConv2DKernel", error));

        const char* weightName = findBinding(bindings, bindingCount, ParameterName::Weight);
        const char* biasName = findBinding(bindings, bindingCount, ParameterName::Bias);
        if (!weightName) return SLANG_E_INVALID_ARG;

        auto* reader = getReader(file);

        logInfo(
            "Loading TransposedConv2D from SafeTensors: inChannels=%d, outChannels=%d, "
            "kernelSize=%d\n",
            inChannels,
            outChannels,
            kernelSize);

        // Read and permute weights from [InCh, OutCh, K, K] to [InCh, K, K, OutCh]
        List<uint8_t> weightsData;
        SLANG_RETURN_ON_FAIL(reader->readTensor(
            UnownedStringSlice(weightName),
            elementType,
            weightsData,
            makeConstArrayView(kTransposedConv2DWeightPermutation)));

        weightsBuffer =
            context->createPersistentBuffer(weightsData.getBuffer(), weightsData.getCount());
        if (!weightsBuffer)
            return SLANG_FAIL;

        // Read bias
        List<uint8_t> biasData;
        UnownedStringSlice biasSlice =
            biasName ? UnownedStringSlice(biasName) : UnownedStringSlice();
        if (biasSlice.getLength() > 0 && reader->hasTensor(biasSlice))
        {
            SLANG_RETURN_ON_FAIL(reader->readTensor(biasSlice, elementType, biasData));
        }
        else
        {
            size_t biasSize = outChannels * getElementTypeSize(elementType);
            biasData.setCount(biasSize);
            memset(biasData.getBuffer(), 0, biasSize);
        }

        biasesBuffer =
            context->createPersistentBuffer(biasData.getBuffer(), biasData.getCount());
        if (!biasesBuffer)
            return SLANG_FAIL;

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

SlangResult TransposedConv2DKernel::loadParamFromTensorView(
    const WeightTensorViewBinding* bindings, uint32_t bindingCount)
{
    if (!bindings) return SLANG_E_INVALID_ARG;
    for (uint32_t i = 0; i < bindingCount; i++)
    {
        switch (bindings[i].role)
        {
        case ParameterName::Weight:
            weightsBuffer = bindings[i].view.bufferView.buffer;
            break;
        case ParameterName::Bias:
            biasesBuffer = bindings[i].view.bufferView.buffer;
            break;
        default:
            return SLANG_E_INVALID_ARG;
        }
    }
    return SLANG_OK;
}

SlangResult TransposedConv2DKernel::queueExecute(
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
        queueExecuteImpl(*asTask(task), ctx, *output, this->padding);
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
