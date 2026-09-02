// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "vae-decoder.h"

#include <stdexcept>

using namespace mlkl;
static void setVaeActivationShapeOrThrow(
    TensorView& v,
    int B,
    int h,
    int w,
    int c,
    size_t capElements)
{
    size_t needed = (size_t)B * (size_t)h * (size_t)w * (size_t)c;
    if (needed > capElements)
    {
        throw std::runtime_error(
            "VAEDecoder: activation ping-pong capacity too small for requested view.");
    }
    v.shape = Shape(B, h, w, c);
}

// ============================================================================
// VAEResNetBlock
// ============================================================================

VAEResNetBlock::VAEResNetBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    int numGroups)
    : ctx(ctx), elementType(elementType), inChannels(inChannels), outChannels(outChannels)
{
    norm1 = ctx.groupNorm(elementType, numGroups, inChannels).build();

    conv1 = ctx.conv2d(elementType, inChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .shape(batchSize, height, width)
                .layout(TensorLayout::NHWC)
                .inputExpr(silu(ctx.exprBuffer(0)))
                .build();

    norm2 = ctx.groupNorm(elementType, numGroups, outChannels).build();

    conv2 = ctx.conv2d(elementType, outChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .shape(batchSize, height, width)
                .layout(TensorLayout::NHWC)
                .inputExpr(silu(ctx.exprBuffer(0)))
                .build();

    if (inChannels != outChannels)
    {
        skipConv = ctx.conv2d(elementType, inChannels, outChannels)
                       .kernel(1).stride(1).padding(0)
                       .shape(batchSize, height, width)
                       .layout(TensorLayout::NHWC)
                       .build();
    }

    {
        auto a = ctx.exprBuffer(0);
        auto b = ctx.exprBuffer(1);
        residualAdd = ctx.elementwise(a + b, 4).type(elementType).build();
    }
}

void VAEResNetBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    norm1.loadTorchParams(weights, (prefix + "norm1").getBuffer());
    conv1.loadTorchParams(weights, (prefix + "conv1").getBuffer());
    norm2.loadTorchParams(weights, (prefix + "norm2").getBuffer());
    conv2.loadTorchParams(weights, (prefix + "conv2").getBuffer());
    if (skipConv)
    {
        skipConv.loadTorchParams(weights, (prefix + "conv_shortcut").getBuffer());
    }
}

TensorView VAEResNetBlock::allocateResultBuffer(
    ElementType elementType,
    int height,
    int width,
    int batchSize)
{
    return ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
}

void VAEResNetBlock::queueExecute(Task& task, TensorView output, TensorView input)
{
    Context::ScratchScope scope(ctx);

    auto shape = input.shape;
    int B = shape[0], H = shape[1], W = shape[2];

    if (inChannels == outChannels)
    {
        auto bufA = ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));
        auto bufB = ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));
        norm1.queueExecute(task, bufA, input);
        conv1.queueExecute(task, bufB, bufA);
        norm2.queueExecute(task, bufA, bufB);
        conv2.queueExecute(task, bufB, bufA);
        if (skipConv)
        {
            skipConv.queueExecute(task, output, input);
            residualAdd.queueExecute(task, output, {bufB, output});
        }
        else
        {
            residualAdd.queueExecute(task, output, {bufB, input});
        }
        return;
    }

    auto norm1Out = ctx.allocScratchTensor(elementType, Shape(B, H, W, inChannels));
    auto bufA = ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));
    // Reuse norm1Out's memory for bufB — norm1Out is dead after conv1 consumes it,
    // and its buffer (inChannels >= outChannels) is large enough.
    TensorView bufB = norm1Out;
    bufB.shape = Shape(B, H, W, outChannels);
    norm1.queueExecute(task, norm1Out, input);
    conv1.queueExecute(task, bufA, norm1Out);
    norm2.queueExecute(task, bufB, bufA);
    conv2.queueExecute(task, bufA, bufB);
    if (skipConv)
    {
        skipConv.queueExecute(task, output, input);
        residualAdd.queueExecute(task, output, {bufA, output});
    }
    else
    {
        residualAdd.queueExecute(task, output, {bufA, input});
    }
}

// ============================================================================
// VAEAttentionBlock
// ============================================================================

VAEAttentionBlock::VAEAttentionBlock(
    Context& ctx,
    ElementType elementType,
    int channels,
    int numHeads)
    : ctx(ctx), elementType(elementType), channels(channels)
{
    (void)numHeads;
    groupNorm = ctx.groupNorm(elementType, 32, channels).build();

    projQ = ctx.linear(elementType, elementType).build();
    projK = ctx.linear(elementType, elementType).build();
    projV = ctx.linear(elementType, elementType).build();
    projOut = ctx.linear(elementType, elementType).build();

    qkGemm = ctx.batchGemm(elementType, 0, 0, 0).transposeB().build();
    softmax = ctx.softmax(elementType).build();
    attnVGemm = ctx.batchGemm(elementType, 0, 0, 0).build();

    {
        auto a = ctx.exprBuffer(0);
        auto b = ctx.exprBuffer(1);
        residualAdd = ctx.elementwise(a + b, 4).type(elementType).build();
    }
}

void VAEAttentionBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    groupNorm.loadTorchParams(weights, (prefix + "group_norm").getBuffer());
    projQ.loadTorchParams(weights, (prefix + "to_q").getBuffer());
    projK.loadTorchParams(weights, (prefix + "to_k").getBuffer());
    projV.loadTorchParams(weights, (prefix + "to_v").getBuffer());
    projOut.loadTorchParams(weights, (prefix + "to_out.0").getBuffer());
}

TensorView VAEAttentionBlock::allocateResultBuffer(
    ElementType elementType,
    int height,
    int width,
    int batchSize)
{
    return ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, channels));
}

void VAEAttentionBlock::queueExecute(Task& task, TensorView output, TensorView input)
{
    Context::ScratchScope scope(ctx);

    auto shape = input.shape;
    int B = shape[0], H = shape[1], W = shape[2], C = shape[3];
    int seqLen = H * W;
    int totalTokens = B * seqLen;

    auto normed = ctx.allocScratchTensor(elementType, shape);
    groupNorm.queueExecute(task, normed, input);

    TensorView normedFlat = normed;
    normedFlat.shape = Shape(totalTokens, C);

    auto qOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, C));
    auto kOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, C));
    auto vOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, C));
    projQ.queueExecute(task, qOut, normedFlat);
    projK.queueExecute(task, kOut, normedFlat);
    projV.queueExecute(task, vOut, normedFlat);

    TensorView qBatch = qOut;
    TensorView kBatch = kOut;
    TensorView vBatch = vOut;
    qBatch.shape = Shape(B, seqLen, C);
    kBatch.shape = Shape(B, seqLen, C);
    vBatch.shape = Shape(B, seqLen, C);

    auto scores = ctx.allocScratchTensor(elementType, Shape(B, seqLen, seqLen));
    float scale = 1.0f / sqrtf((float)C);
    BatchGemmDynParams qkParams;
    qkParams.alpha = scale;
    qkParams.beta = 0.0f;
    TensorView qkInputs[] = {qBatch, kBatch, qBatch};
    qkGemm.queueExecute(task, scores, qkInputs, 3, nullptr, 0, &qkParams);

    TensorView scoresFlat = scores;
    scoresFlat.shape = Shape(B * seqLen, seqLen);
    softmax.queueExecute(task, scoresFlat, scoresFlat);

    TensorView attnWeightsBatch = scores;
    attnWeightsBatch.shape = Shape(B, seqLen, seqLen);

    auto attnOut = ctx.allocScratchTensor(elementType, Shape(B, seqLen, C));
    BatchGemmDynParams avParams;
    avParams.alpha = 1.0f;
    avParams.beta = 0.0f;
    TensorView avInputs[] = {attnWeightsBatch, vBatch, attnWeightsBatch};
    attnVGemm.queueExecute(task, attnOut, avInputs, 3, nullptr, 0, &avParams);

    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, C);
    auto projOutResult = ctx.allocScratchTensor(elementType, Shape(totalTokens, C));
    projOut.queueExecute(task, projOutResult, attnOutFlat);

    TensorView projOutReshaped = projOutResult;
    projOutReshaped.shape = Shape(B, H, W, C);
    residualAdd.queueExecute(task, output, {projOutReshaped, input});
}

// ============================================================================
// VAEUpBlock
// ============================================================================

VAEUpBlock::VAEUpBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    bool hasUpsample,
    int numResBlocks,
    int numGroups)
    : ctx(ctx), elementType(elementType), hasUpsample(hasUpsample), outChannels(outChannels)
{
    for (int i = 0; i < numResBlocks; i++)
    {
        int blockIn = (i == 0) ? inChannels : outChannels;
        resnets.add(new VAEResNetBlock(
            ctx,
            elementType,
            blockIn,
            outChannels,
            batchSize,
            height,
            width,
            numGroups));
    }

    if (hasUpsample)
    {
        upsampleConv = ctx.conv2d(elementType, outChannels, outChannels)
                           .kernel(3).stride(1).padding(1)
                           .shape(batchSize, height * 2, width * 2)
                           .layout(TensorLayout::NHWC)
                           .inputExpr(upsample2x(ctx.exprBuffer(0)))
                           .build();
    }
}

void VAEUpBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    for (Index i = 0; i < resnets.getCount(); i++)
    {
        String resPrefix = prefix + "resnets." + String(i) + ".";
        resnets[i]->loadParams(weights, resPrefix);
    }
    if (hasUpsample)
    {
        upsampleConv.loadTorchParams(weights,
            (prefix + "upsamplers.0.conv").getBuffer());
    }
}

TensorView VAEUpBlock::allocateResultBuffer(
    ElementType elementType,
    int height,
    int width,
    int batchSize)
{
    int outH = hasUpsample ? height * 2 : height;
    int outW = hasUpsample ? width * 2 : width;
    return ctx.allocScratchTensor(elementType, Shape(batchSize, outH, outW, outChannels));
}

void VAEUpBlock::queueExecute(Task& task, TensorView output, TensorView input)
{
    auto shape = input.shape;
    int B = shape[0], H = shape[1], W = shape[2];

    TensorView current = input;

    // Reinterpret the input buffer at outChannels — the caller's outer buffer has enough
    // capacity (capC >= outChannels at this resolution), so we can safely reuse it after
    // ResNet 0 has consumed the original input data.
    TensorView inputBuf = input;
    inputBuf.shape = Shape(B, H, W, outChannels);

    if (hasUpsample)
    {
        // Upsample path: allocate ONE scratch buffer at input resolution.
        // ResNets alternate between scratch and the reinterpreted input buffer.
        // The upsampleConv then reads from the last ResNet's output and writes to
        // the output buffer at 2× resolution — no aliasing because they differ.
        Context::ScratchScope scope(ctx);
        TensorView scratch =
            ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));

        for (Index i = 0; i < resnets.getCount(); i++)
        {
            TensorView out = (i % 2 == 0) ? scratch : inputBuf;
            resnets[i]->queueExecute(task, out, current);
            current = out;
        }

        upsampleConv.queueExecute(task, output, current);
    }
    else
    {
        // Non-upsample path: allocate ONE scratch for ping-pong.
        // First N-1 ResNets alternate between scratch and output;
        // the last ResNet always targets output (in-place when current == output).
        Context::ScratchScope scope(ctx);
        TensorView scratch =
            ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));

        for (Index i = 0; i < resnets.getCount() - 1; i++)
        {
            TensorView out = (i % 2 == 0) ? scratch : output;
            resnets[i]->queueExecute(task, out, current);
            current = out;
        }

        if (resnets.getCount() > 0)
            resnets[resnets.getCount() - 1]->queueExecute(task, output, current);
    }
}

// ============================================================================
// VAEDecoder
// ============================================================================

VAEDecoder::VAEDecoder(
    Context& ctx,
    const VAEDecoderConfig& config,
    ElementType elementType,
    int batchSize,
    int latentHeight,
    int latentWidth)
    : ctx(ctx), elementType(elementType), config(config)
{
    int lc = config.latentChannels;
    int mc = config.midChannels;

    // Post-quant conv: latentChannels -> latentChannels (1x1)
    if (config.usePostQuantConv)
    {
        postQuantConv = ctx.conv2d(elementType, lc, lc)
                            .kernel(1).stride(1).padding(0)
                            .shape(batchSize, latentHeight, latentWidth)
                            .layout(TensorLayout::NHWC)
                            .build();
    }

    // Conv in: latentChannels -> midChannels (3x3)
    convIn = ctx.conv2d(elementType, lc, mc)
                 .kernel(3).stride(1).padding(1)
                 .shape(batchSize, latentHeight, latentWidth)
                 .layout(TensorLayout::NHWC)
                 .build();

    // Mid block
    midResnet1 = new VAEResNetBlock(
        ctx, elementType, mc, mc,
        batchSize, latentHeight, latentWidth, config.numGroups);
    if (config.useMidAttention)
        midAttn = new VAEAttentionBlock(ctx, elementType, mc, 1);
    midResnet2 = new VAEResNetBlock(
        ctx, elementType, mc, mc,
        batchSize, latentHeight, latentWidth, config.numGroups);

    // Up blocks
    int currentH = latentHeight;
    int currentW = latentWidth;
    for (int i = 0; i < config.numUpBlocks; i++)
    {
        int inC = (i == 0) ? mc : config.blockChannels[i - 1];
        int outC = config.blockChannels[i];
        bool upsample = (i < config.numUpBlocks - 1);
        upBlocks.add(new VAEUpBlock(
            ctx, elementType, inC, outC,
            batchSize, currentH, currentW,
            upsample, config.numResBlocksPerUp, config.numGroups));
        if (upsample)
        {
            currentH *= 2;
            currentW *= 2;
        }
    }

    // Output
    int lastC = config.blockChannels[config.numUpBlocks - 1];
    normOut = ctx.groupNorm(elementType, config.numGroups, lastC).build();

    convOut = ctx.conv2d(elementType, lastC, config.outputChannels)
                  .kernel(3).stride(1).padding(1)
                  .shape(batchSize, currentH, currentW)
                  .layout(TensorLayout::NHWC)
                  .inputExpr(silu(ctx.exprBuffer(0)))
                  .build();
}

// Convenience constructor with SD 1.5 defaults
VAEDecoder::VAEDecoder(
    Context& ctx,
    ElementType elementType,
    int batchSize,
    int latentHeight,
    int latentWidth)
    : VAEDecoder(ctx, VAEDecoderConfig{}, elementType, batchSize, latentHeight, latentWidth)
{
}

void VAEDecoder::loadParams(const WeightFile& weights)
{
    if (postQuantConv)
    {
        postQuantConv.loadTorchParams(weights, "post_quant_conv");
    }

    convIn.loadTorchParams(weights, "decoder.conv_in");

    midResnet1->loadParams(weights, "decoder.mid_block.resnets.0.");
    if (midAttn)
        midAttn->loadParams(weights, "decoder.mid_block.attentions.0.");
    midResnet2->loadParams(weights, "decoder.mid_block.resnets.1.");

    for (Index i = 0; i < upBlocks.getCount(); i++)
    {
        String prefix = "decoder.up_blocks." + String(i) + ".";
        upBlocks[i]->loadParams(weights, prefix);
    }

    normOut.loadTorchParams(weights, "decoder.conv_norm_out");
    convOut.loadTorchParams(weights, "decoder.conv_out");
}

TensorView VAEDecoder::allocateResultBuffer(
    ElementType elementType,
    int latentHeight,
    int latentWidth,
    int batchSize)
{
    return ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, latentHeight * 8, latentWidth * 8, config.outputChannels));
}

void VAEDecoder::queueExecute(Task& task, TensorView output, TensorView latentInput)
{
    auto shape = latentInput.shape;
    int B = shape[0], H = shape[1], W = shape[2];

    Context::ScratchScope scope(ctx);
    int outH = H * 8;
    int outW = W * 8;

    // Compute capC: the single activation buffer must fit the largest intermediate.
    // Buffer shape is [B, outH, outW, capC]; stages reinterpret it at their own resolution.
    size_t outPixels = (size_t)outH * outW;
    int capC = 0;
    {
        size_t midElements = (size_t)H * W * config.midChannels;
        capC = (int)((midElements + outPixels - 1) / outPixels);

        int sH = H, sW = W;
        for (int i = 0; i < config.numUpBlocks; i++)
        {
            bool upsample = (i < config.numUpBlocks - 1);
            int oH = upsample ? sH * 2 : sH;
            int oW = upsample ? sW * 2 : sW;
            size_t stageElements = (size_t)oH * oW * config.blockChannels[i];
            int needed = (int)((stageElements + outPixels - 1) / outPixels);
            if (needed > capC)
                capC = needed;
            if (upsample)
            {
                sH *= 2;
                sW *= 2;
            }
        }
    }

    // Single activation buffer.  Every stage either has a residual connection
    // (ResNet, Attention) and can write back in-place, or uses a small scratch
    // for non-residual operations (convIn, upsample, normOut).
    TensorView act =
        ctx.allocScratchTensor(elementType, Shape(B, outH, outW, capC), "vae_act");
    size_t capElements = (size_t)B * (size_t)outH * (size_t)outW * (size_t)capC;

    // Initial convolutions (no residual connection) — use a small scratch so
    // that convIn reads from scratch and writes to act without aliasing.
    {
        Context::ScratchScope initScope(ctx);
        TensorView convInInput;
        if (postQuantConv)
        {
            auto pqBuf = ctx.allocScratchTensor(
                elementType, Shape(B, H, W, config.latentChannels));
            postQuantConv.queueExecute(task, pqBuf, latentInput);
            convInInput = pqBuf;
        }
        else
        {
            convInInput = latentInput;
        }
        setVaeActivationShapeOrThrow(act, B, H, W, config.midChannels, capElements);
        convIn.queueExecute(task, act, convInInput);
    }

    // Mid block — in-place on act (all stages have residual connections).
    midResnet1->queueExecute(task, act, act);

    if (midAttn)
        midAttn->queueExecute(task, act, act);

    midResnet2->queueExecute(task, act, act);

    // Up blocks — each block reads from act and writes back to act.
    // Internally they allocate one scratch buffer for inter-ResNet ping-pong.
    int currentH = H, currentW = W;
    int currentC = config.midChannels;
    for (Index i = 0; i < upBlocks.getCount(); i++)
    {
        int nextH = currentH;
        int nextW = currentW;
        if (upBlocks[i]->hasUpsample)
        {
            nextH *= 2;
            nextW *= 2;
        }
        int nextC = upBlocks[i]->outChannels;

        setVaeActivationShapeOrThrow(act, B, currentH, currentW, currentC, capElements);
        TensorView inputView = act;

        TensorView outputView = act;
        setVaeActivationShapeOrThrow(outputView, B, nextH, nextW, nextC, capElements);

        upBlocks[i]->queueExecute(task, outputView, inputView);

        currentC = nextC;
        if (upBlocks[i]->hasUpsample)
        {
            currentH *= 2;
            currentW *= 2;
        }
    }

    // Output: GroupNorm → Conv.
    // GroupNorm cannot operate in-place; use a scratch buffer.
    {
        Context::ScratchScope outScope(ctx);
        int lastChannels = config.blockChannels[config.numUpBlocks - 1];
        setVaeActivationShapeOrThrow(act, B, currentH, currentW, lastChannels, capElements);
        auto normBuf = ctx.allocScratchTensor(
            elementType, Shape(B, currentH, currentW, lastChannels));
        normOut.queueExecute(task, normBuf, act);
        convOut.queueExecute(task, output, normBuf);
    }
}
