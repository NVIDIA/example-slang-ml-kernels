// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "simple-unet.h"

#include <cmath>
#include <cstring>
#include <cassert>

using namespace mlkl;

// ============================================================================
// Kernel helpers -- named wrappers around common expression patterns
// ============================================================================

/// Sinusoidal positional embedding (matches PyTorch SinusoidalPositionEmbeddings).
/// Input 0 is a shape-reference tensor [B, dim].  Uniform constant 0 is the timestep.
/// Output: [B, dim] with concat(sin(freq), cos(freq)).
Kernel makeSinusoidalEmbeddingKernel(Context& ctx, int dim)
{
    int halfDim = dim / 2;
    auto buf       = ctx.exprBuffer(0);
    auto halfBuf   = slice(buf, 1, 0, halfDim);
    auto idx       = index(halfBuf, 1);
    auto timestep  = ctx.exprUniformConstant(0);
    auto logFreq   = idx * (-std::log(10000.0f) / (float)(halfDim - 1));
    auto angle     = timestep * exp(logFreq);
    return ctx.elementwise(concat(sin(angle), cos(angle), 1), 2).build();
}

/// Concatenation along an axis (thin wrapper over elementwise concat expr).
Kernel makeConcatKernel(Context& ctx, int axis, int rank)
{
    auto a = ctx.exprBuffer(0);
    auto b = ctx.exprBuffer(1);
    return ctx.elementwise(concat(a, b, axis), rank)
              .type(ElementType::Float32)
              .build();
}

/// Broadcast-add: a + broadcast(b, a).
/// Input 0 = full-rank tensor, Input 1 = lower-rank tensor to broadcast.
Kernel makeBroadcastAddKernel(Context& ctx, int rank)
{
    auto a = ctx.exprBuffer(0);
    auto b = ctx.exprBuffer(1);
    return ctx.elementwise(a + broadcast(b, a), rank)
              .type(ElementType::Float32)
              .build();
}

// ============================================================================
// UNetBlock
// ============================================================================

UNetBlock::UNetBlock(
    Context& ctx,
    UNetBlockKind kind,
    int inChannels,
    int outChannels)
    : ctx(ctx), inChannels(inChannels), outChannels(outChannels), isDown(kind == UNetBlockKind::Down)
{
    int conv1InChannels = (kind == UNetBlockKind::Down) ? inChannels : 2 * inChannels;

    // conv1: 3x3, stride 1, padding 1, with ReLU (BN folded at export time)
    // Spatial dimensions (n, h, w) are inferred from the input tensor at runtime.
    conv1 = ctx.conv2d(ElementType::Float32, conv1InChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .layout(TensorLayout::NHWC)
                .outputExpr(relu(ctx.exprKernelOutput()))
                .build();

    // conv2: 3x3, stride 1, padding 1, with ReLU (BN folded at export time)
    conv2 = ctx.conv2d(ElementType::Float32, outChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .layout(TensorLayout::NHWC)
                .outputExpr(relu(ctx.exprKernelOutput()))
                .build();

    if (kind == UNetBlockKind::Down)
    {
        // downTransform: 4x4, stride 2, padding 1 (halves spatial dims)
        downTransform = ctx.conv2d(ElementType::Float32, outChannels, outChannels)
                            .kernel(4).stride(2).padding(1)
                            .layout(TensorLayout::NHWC)
                            .build();
    }
    else
    {
        // upTransform: transposed 4x4, stride 2, padding 1 (doubles spatial dims)
        upTransform = ctx.transposedConv2d(ElementType::Float32, outChannels, outChannels)
                          .kernel(4).stride(2).padding(1).tileSize(16)
                          .build();
    }

    // timeEmbedTransform: Linear + ReLU
    timeEmbedTransform = ctx.linear(ElementType::Float32, ElementType::Float32)
                             .outputExpr(relu(ctx.exprKernelOutput()))
                             .build();

    // broadcastAdd: a + broadcast(b, a) where a=[B,H,W,C], b=[B,1,1,C]
    broadcastAdd = makeBroadcastAddKernel(ctx, 4);
}

void UNetBlock::loadParams(const WeightFile& weights, const char* prefix)
{
    char buf[256];

    snprintf(buf, sizeof(buf), "%s.time_mlp", prefix);
    timeEmbedTransform.loadTorchParams(weights, buf);

    snprintf(buf, sizeof(buf), "%s.conv1", prefix);
    conv1.loadTorchParams(weights, buf);

    snprintf(buf, sizeof(buf), "%s.conv2", prefix);
    conv2.loadTorchParams(weights, buf);

    snprintf(buf, sizeof(buf), "%s.transform", prefix);
    if (isDown)
        downTransform.loadTorchParams(weights, buf);
    else
        upTransform.loadTorchParams(weights, buf);
}

TensorView UNetBlock::allocOutput(
    ElementType elementType,
    int inputWidth,
    int inputHeight,
    int batchSize)
{
    if (isDown)
    {
        // Stride-2 conv with kernel 4, padding 1: output = input / 2
        int outH = inputHeight / 2;
        int outW = inputWidth / 2;
        return ctx.allocScratchTensor(
            elementType, Shape(batchSize, outH, outW, outChannels), "downBlock_out");
    }
    else
    {
        // Transposed conv: output = input * 2
        int outH = inputHeight * 2;
        int outW = inputWidth * 2;
        return ctx.allocScratchTensor(
            elementType, Shape(batchSize, outH, outW, outChannels), "upBlock_out");
    }
}

void UNetBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView inputImage,
    TensorView timeEmbedding)
{
    Context::ScratchScope scope(ctx);

    assert(inputImage.shape.getRank() == 4);

    int batchSize = inputImage.shape[0];
    int inputHeight = inputImage.shape[1];
    int inputWidth = inputImage.shape[2];

    // Time embedding linear transform: [B, timeEmbedDim] -> [B, outChannels]
    auto transformedTimeEmb = ctx.allocScratchTensor(
        output.elementType, Shape(batchSize, outChannels), "timeEmb_xform");
    timeEmbedTransform.queueExecute(task, transformedTimeEmb, timeEmbedding);

    // Conv1 + ReLU (BN already folded into weights)
    auto convResult = ctx.allocScratchTensor(
        output.elementType, Shape(batchSize, inputHeight, inputWidth, outChannels), "conv1_out");
    conv1.queueExecute(task, convResult, inputImage);

    // Broadcast add: conv1_out + reshape(timeEmb, [B,1,1,C])
    auto reshapedTimeEmb = transformedTimeEmb.reshape(Shape(batchSize, 1, 1, outChannels));
    auto added = ctx.allocScratchTensor(
        output.elementType, Shape(batchSize, inputHeight, inputWidth, outChannels), "add_out");
    broadcastAdd.queueExecute(task, added, {convResult, reshapedTimeEmb});

    // Conv2 + ReLU (BN already folded into weights)
    conv2.queueExecute(task, convResult, added);

    // Down/up transform
    if (isDown)
    {
        downTransform.queueExecute(task, output, convResult);
    }
    else
    {
        upTransform.queueExecute(task, output, convResult);
    }
}

// ============================================================================
// UNetModel
// ============================================================================

UNetModel::UNetModel(
    Context& ctx,
    int inputChannels,
    int outputChannels)
    : ctx(ctx)
{
    // Sinusoidal positional embedding: timestep -> [B, timeEmbedDim]
    sinusoidalKernel = makeSinusoidalEmbeddingKernel(ctx, timeEmbedDim);

    // Time embedding linear: [B, dim] -> [B, dim], with ReLU
    timeEmbedLinear = ctx.linear(ElementType::Float32, ElementType::Float32)
                          .outputExpr(relu(ctx.exprKernelOutput()))
                          .build();

    // Initial conv: inputChannels -> 64, 3x3
    int channelSizes[] = {64, 128, 256, 512, 1024};
    initialConv = ctx.conv2d(ElementType::Float32, inputChannels, channelSizes[0])
                      .kernel(3).stride(1).padding(1)
                      .layout(TensorLayout::NHWC)
                      .build();

    // Final conv: 64 -> outputChannels, 1x1
    finalConv = ctx.conv2d(ElementType::Float32, channelSizes[0], outputChannels)
                    .kernel(1).stride(1).padding(0)
                    .layout(TensorLayout::NHWC)
                    .build();

    // Concat kernel: concat(buffer0, buffer1, axis=3) for skip connections
    concatKernel = makeConcatKernel(ctx, /*axis=*/3, /*rank=*/4);

    // Down blocks
    constexpr int numBlocks = 4;  // sizeof(channelSizes)/sizeof(int) - 1
    for (int i = 0; i < numBlocks; i++)
    {
        downBlocks.emplace_back(
            ctx,
            UNetBlockKind::Down,
            channelSizes[i],
            channelSizes[i + 1]);
        upBlocks.emplace_back(
            ctx,
            UNetBlockKind::Up,
            channelSizes[numBlocks - i],
            channelSizes[numBlocks - 1 - i]);
    }
}

void UNetModel::loadParams(const WeightFile& weights)
{
    // time_mlp.1 = nn.Linear(time_emb_dim, time_emb_dim)
    timeEmbedLinear.loadTorchParams(weights, "time_mlp.1");

    // conv0 = nn.Conv2d(image_channels, 64, 3, padding=1)
    initialConv.loadTorchParams(weights, "conv0");

    char buf[256];
    for (size_t i = 0; i < downBlocks.size(); i++)
    {
        snprintf(buf, sizeof(buf), "downs.%d", (int)i);
        downBlocks[i].loadParams(weights, buf);
    }
    for (size_t i = 0; i < upBlocks.size(); i++)
    {
        snprintf(buf, sizeof(buf), "ups.%d", (int)i);
        upBlocks[i].loadParams(weights, buf);
    }

    // output = nn.Conv2d(64, out_dim, 1)
    finalConv.loadTorchParams(weights, "output");
}

void UNetModel::queueExecute(
    Task& task,
    TensorView outputImage,
    TensorView inputImage,
    int timeStep)
{
    Context::ScratchScope scope(ctx);

    assert(inputImage.shape.getRank() == 4);

    int batchSize = outputImage.shape[0];
    int inputHeight = inputImage.shape[1];
    int inputWidth = inputImage.shape[2];

    // Sinusoidal embedding: timestep -> [B, timeEmbedDim]
    auto sinusoidalOut = ctx.allocScratchTensor(
        ElementType::Float32, Shape(batchSize, timeEmbedDim), "sinusoidal_out");
    sinusoidalKernel.queueExecute(task, sinusoidalOut, {sinusoidalOut}, {(float)timeStep});

    // Time embedding linear + ReLU
    auto timeEmbedding = ctx.allocScratchTensor(
        ElementType::Float32, Shape(batchSize, timeEmbedDim), "time_embed");
    timeEmbedLinear.queueExecute(task, timeEmbedding, sinusoidalOut);

    // Initial conv
    auto x = ctx.allocScratchTensor(
        ElementType::Float32, Shape(batchSize, inputHeight, inputWidth, 64), "initial_conv_out");
    initialConv.queueExecute(task, x, inputImage);

    // Down blocks
    std::vector<TensorView> skipConnections;
    int curW = inputWidth;
    int curH = inputHeight;
    for (auto& block : downBlocks)
    {
        auto x1 = block.allocOutput(outputImage.elementType, curW, curH, batchSize);
        block.queueExecute(task, x1, x, timeEmbedding);
        skipConnections.push_back(x1);
        x = x1;
        curW /= 2;
        curH /= 2;
    }

    // Up blocks
    for (size_t i = 0; i < upBlocks.size(); i++)
    {
        auto& block = upBlocks[i];

        // Concat skip connection
        auto skipConnection = skipConnections[skipConnections.size() - 1 - i];
        Shape singleShape = {batchSize, curH, curW, block.inChannels};
        int concatChannels = block.inChannels * 2;
        auto concated = ctx.allocScratchTensor(
            outputImage.elementType,
            Shape(batchSize, curH, curW, concatChannels),
            "concat_out");
        concatKernel.queueExecute(task, concated, {x, skipConnection});

        // Up block
        auto upsampled = block.allocOutput(outputImage.elementType, curW, curH, batchSize);
        block.queueExecute(task, upsampled, concated, timeEmbedding);
        x = upsampled;
        curW *= 2;
        curH *= 2;
    }

    // Final conv
    finalConv.queueExecute(task, outputImage, x);
}
