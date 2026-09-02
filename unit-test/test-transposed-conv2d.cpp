// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "kernels.h"
#include "test-framework.h"
#include "test-kernels.h"

using namespace mlkl;
MLKL_TEST(TransposedConv2D)
{
    auto* ctx = testCtx->inferencingCtx;
    float inputData[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
                         14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    float convWeights[9] = {0.1, 0.5, 0.2, 0.5, 1.0, 0.5, 0.2, 0.5, 0.4};
    float convBiases[] = {1000.0f};
    auto readInput = [&](int x, int y) { return inputData[y * 5 + x]; };
    auto inputBuffer = ctx->createTensor(
        ElementType::Float32,
        Shape(1, 5, 5, 1),
        5 * 5 * sizeof(float),
        inputData);

    auto weightsTensor = ctx->createTensor(
        ElementType::Float32, Shape(9), 9 * sizeof(float), convWeights);
    auto biasTensor = ctx->createTensor(
        ElementType::Float32, Shape(1), 1 * sizeof(float), convBiases);

    TransposedConv2DKernel transposedConvKernel(
        ctx,
        ElementType::Float32,
        4,
        3,
        1,
        1,
        1,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        bufferSink(),
        "transposedConv2d");
    transposedConvKernel.padding = 1;

    WeightTensorViewBinding bindings[] = {
        {ParameterName::Weight, weightsTensor->getView(), 0.0f},
        {ParameterName::Bias, biasTensor->getView(), 0.0f},
    };
    transposedConvKernel.loadParamFromTensorView(bindings, 2);

    auto outputBuffer =
        ctx->allocScratchTensor(ElementType::Float32, Shape(1, 5, 5, 1), "tconv_output");
    auto task = ctx->createTask();
    queueExecuteCom(transposedConvKernel, task, outputBuffer, inputBuffer->getView());
    auto readWeight = [&](int x, int y) { return convWeights[y * 3 + x]; };
    task.execute();
    auto outputData = ctx->readBuffer<float>(outputBuffer);
    float v0 = outputData[0];
    float expectedV0 = readInput(1, 0) * readWeight(1, 1) + readInput(0, 1) * readWeight(1, 0) +
                       readInput(1, 1) * readWeight(0, 0) + convBiases[0];
    TEST_CHECK("simpleTransposedConvolution", fabs(v0 - expectedV0) < 1e-3f);
    return SLANG_OK;
}

MLKL_TEST(TransposedConv2DHalf)
{
    auto* ctx = testCtx->inferencingCtx;
    float inputData[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
                         14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
    float convWeights[9] = {0.1f, 0.5f, 0.2f, 0.5f, 1.0f, 0.5f, 0.2f, 0.5f, 0.4f};
    float convBiases[] = {1000.0f};
    auto readInput = [&](int x, int y) { return inputData[y * 5 + x]; };

    // Convert input to half
    List<float> inputList;
    inputList.addRange(inputData, 25);
    List<uint16_t> inputHalf;
    floatToHalf(inputList, inputHalf);

    auto inputBuffer = ctx->createTensor(
        ElementType::Float16,
        Shape(1, 5, 5, 1),
        inputHalf.getCount() * sizeof(uint16_t),
        inputHalf.getBuffer());

    // Convert weights and biases to half precision
    List<float> weightsList;
    weightsList.addRange(convWeights, 9);
    List<uint16_t> weightsHalf;
    floatToHalf(weightsList, weightsHalf);

    List<float> biasesList;
    biasesList.addRange(convBiases, 1);
    List<uint16_t> biasesHalf;
    floatToHalf(biasesList, biasesHalf);

    auto weightsTensor = ctx->createTensor(
        ElementType::Float16, Shape(9),
        weightsHalf.getCount() * sizeof(uint16_t), weightsHalf.getBuffer());
    auto biasTensor = ctx->createTensor(
        ElementType::Float16, Shape(1),
        biasesHalf.getCount() * sizeof(uint16_t), biasesHalf.getBuffer());

    TransposedConv2DKernel transposedConvKernel(
        ctx,
        ElementType::Float16,
        4,
        3,
        1,
        1,
        1,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        bufferSink(),
        "transposedConv2dHalf");
    transposedConvKernel.padding = 1;

    WeightTensorViewBinding bindings[] = {
        {ParameterName::Weight, weightsTensor->getView(), 0.0f},
        {ParameterName::Bias, biasTensor->getView(), 0.0f},
    };
    transposedConvKernel.loadParamFromTensorView(bindings, 2);

    auto outputBuffer =
        ctx->allocScratchTensor(ElementType::Float16, Shape(1, 5, 5, 1), "tconv_half_output");
    auto task = ctx->createTask();
    queueExecuteCom(transposedConvKernel, task, outputBuffer, inputBuffer->getView());
    auto readWeight = [&](int x, int y) { return convWeights[y * 3 + x]; };
    task.execute();

    // Read output as half and convert to float
    auto outputDataHalf = ctx->readBuffer<uint16_t>(outputBuffer.getBufferView());
    List<float> outputData;
    halfToFloat(outputDataHalf, outputData);

    float v0 = outputData[0];
    float expectedV0 = readInput(1, 0) * readWeight(1, 1) + readInput(0, 1) * readWeight(1, 0) +
                       readInput(1, 1) * readWeight(0, 0) + convBiases[0];

    // Use larger tolerance for half precision
    TEST_CHECK("simpleTransposedConvolutionHalf", fabs(v0 - expectedV0) < 1.0f);
    return SLANG_OK;
}
