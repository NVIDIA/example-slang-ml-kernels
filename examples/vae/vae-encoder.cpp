// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "vae-encoder.h"

#include <stdexcept>
#include <utility>

using namespace mlkl;

// ============================================================================
// VAEDownBlock
// ============================================================================

VAEDownBlock::VAEDownBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    bool hasDownsample,
    int numResBlocks,
    int numGroups)
    : ctx(ctx), elementType(elementType), hasDownsample(hasDownsample), outChannels(outChannels)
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

    if (hasDownsample)
    {
        // HF diffusers VAE encoder uses asymmetric padding for downsample:
        //   F.pad(x, (0, 1, 0, 1), mode="constant", value=0) then conv(stride=2, padding=0)
        // This pads right and bottom by 1 pixel. We handle this by creating a
        // padded input tensor in queueExecute, so the conv uses padding=0 on the
        // already-padded input of size (H+1, W+1).
        downsampleConv = ctx.conv2d(elementType, outChannels, outChannels)
                             .kernel(3)
                             .stride(2)
                             .padding(0)
                             .shape(batchSize, height + 1, width + 1)
                             .layout(TensorLayout::NHWC)
                             .build();
    }
}

SlangResult VAEDownBlock::loadParams(const WeightFile& file, const String& prefix)
{
    for (Index i = 0; i < resnets.getCount(); i++)
    {
        String resPrefix = prefix + "resnets." + String(i) + ".";
        resnets[i]->loadParams(file, resPrefix);
    }
    if (hasDownsample)
    {
        downsampleConv.loadTorchParams(file, (prefix + "downsamplers.0.conv").getBuffer());
    }
    return SLANG_OK;
}

void VAEDownBlock::queueExecute(Task& task, TensorView output, TensorView input)
{
    Context::ScratchScope scope(ctx);

    auto shape = input.shape;
    int B = shape[0], H = shape[1], W = shape[2];

    TensorView current = input;
    TensorView ping, pong;
    if (resnets.getCount() > 0)
    {
        ping = ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));
        pong = ctx.allocScratchTensor(elementType, Shape(B, H, W, outChannels));
    }

    for (Index i = 0; i < resnets.getCount(); i++)
    {
        bool isLast = (i == resnets.getCount() - 1);
        if (!hasDownsample && isLast)
        {
            resnets[i]->queueExecute(task, output, current);
            current = output;
        }
        else
        {
            TensorView outBuf = (i & 1) ? pong : ping;
            resnets[i]->queueExecute(task, outBuf, current);
            current = outBuf;
        }
    }

    if (hasDownsample)
    {
        // Asymmetric padding: pad right and bottom by 1 (matching HF diffusers VAE encoder).
        auto padded = ctx.allocScratchTensor(
            elementType,
            Shape(B, H + 1, W + 1, outChannels),
            "vae_enc_ds_padded");
        ctx.fill(task, padded, 0.0f);
        ctx.blit(
            task,
            padded,
            {0, 0, 0, 0},
            current,
            {0, 0, 0, 0},
            current.shape,
            {},
            true);
        downsampleConv.queueExecute(task, output, padded);
    }
    else
    {
        if (current.getDeviceAddress() != output.getDeviceAddress())
        {
            ctx.copyTensor(task, output, current);
        }
    }
}

// ============================================================================
// VAEEncoder
// ============================================================================

VAEEncoder::VAEEncoder(
    Context& ctx,
    const VAEEncoderConfig& config,
    ElementType elementType,
    int batchSize,
    int inputHeight,
    int inputWidth)
    : ctx(ctx), elementType(elementType), config(config)
{
    int firstC = config.blockChannels[0]; // 128 for Flux
    int mc = config.midChannels;          // 512

    // Conv in: inputChannels -> first block channels (3x3)
    convIn = ctx.conv2d(elementType, config.inputChannels, firstC)
                 .kernel(3)
                 .stride(1)
                 .padding(1)
                 .shape(batchSize, inputHeight, inputWidth)
                 .layout(TensorLayout::NHWC)
                 .build();

    // Down blocks
    int currentH = inputHeight;
    int currentW = inputWidth;
    for (int i = 0; i < config.numDownBlocks; i++)
    {
        int inC = (i == 0) ? firstC : config.blockChannels[i - 1];
        int outC = config.blockChannels[i];
        bool downsample = (i < config.numDownBlocks - 1);
        downBlocks.add(new VAEDownBlock(
            ctx,
            elementType,
            inC,
            outC,
            batchSize,
            currentH,
            currentW,
            downsample,
            config.numResBlocksPerDown,
            config.numGroups));
        if (downsample)
        {
            currentH /= 2;
            currentW /= 2;
        }
    }

    // Mid block (at latent resolution = inputHeight/8 x inputWidth/8)
    midResnet1 = new VAEResNetBlock(
        ctx, elementType, mc, mc, batchSize, currentH, currentW, config.numGroups);
    if (config.useMidAttention)
        midAttn = new VAEAttentionBlock(ctx, elementType, mc, 1);
    midResnet2 = new VAEResNetBlock(
        ctx, elementType, mc, mc, batchSize, currentH, currentW, config.numGroups);

    // Output norm + conv
    normOut = ctx.groupNorm(elementType, config.numGroups, mc).build();

    int outC = 2 * config.latentChannels; // mean + logvar
    convOut = ctx.conv2d(elementType, mc, outC)
                  .kernel(3)
                  .stride(1)
                  .padding(1)
                  .shape(batchSize, currentH, currentW)
                  .layout(TensorLayout::NHWC)
                  .inputExpr(silu(ctx.exprBuffer(0)))
                  .build();

    // Quant conv: 2*latentChannels -> 2*latentChannels (1x1)
    if (config.useQuantConv)
    {
        quantConv = ctx.conv2d(elementType, outC, outC)
                        .kernel(1)
                        .stride(1)
                        .padding(0)
                        .shape(batchSize, currentH, currentW)
                        .layout(TensorLayout::NHWC)
                        .build();
    }
}

SlangResult VAEEncoder::loadParams(const WeightFile& file)
{
    convIn.loadTorchParams(file, "encoder.conv_in");

    for (Index i = 0; i < downBlocks.getCount(); i++)
    {
        String prefix = "encoder.down_blocks." + String(i) + ".";
        SLANG_RETURN_ON_FAIL(downBlocks[i]->loadParams(file, prefix));
    }

    midResnet1->loadParams(file, "encoder.mid_block.resnets.0.");
    if (midAttn)
        midAttn->loadParams(file, "encoder.mid_block.attentions.0.");
    midResnet2->loadParams(file, "encoder.mid_block.resnets.1.");

    normOut.loadTorchParams(file, "encoder.conv_norm_out");
    convOut.loadTorchParams(file, "encoder.conv_out");

    if (quantConv)
    {
        quantConv.loadTorchParams(file, "quant_conv");
    }

    return SLANG_OK;
}

void VAEEncoder::queueExecute(Task& task, TensorView output, TensorView input)
{
    auto shape = input.shape;
    int B = shape[0], H = shape[1], W = shape[2];

    Context::ScratchScope scope(ctx);

    int mc = config.midChannels;
    int latentH = H / 8;
    int latentW = W / 8;
    int outC = 2 * config.latentChannels;

    // Compute capacity for ping-pong buffers: must fit the largest intermediate activation.
    size_t maxElements = 0;
    {
        size_t convInElements = (size_t)B * H * W * config.blockChannels[0];
        if (convInElements > maxElements)
            maxElements = convInElements;

        int sH = H, sW = W;
        for (int i = 0; i < config.numDownBlocks; i++)
        {
            bool downsample = (i < config.numDownBlocks - 1);
            int oH = downsample ? sH / 2 : sH;
            int oW = downsample ? sW / 2 : sW;
            size_t stageElements = (size_t)B * oH * oW * config.blockChannels[i];
            if (stageElements > maxElements)
                maxElements = stageElements;
            if (downsample)
            {
                sH /= 2;
                sW /= 2;
            }
        }

        size_t midElements = (size_t)B * latentH * latentW * mc;
        if (midElements > maxElements)
            maxElements = midElements;

        size_t convOutElements = (size_t)B * latentH * latentW * outC;
        if (convOutElements > maxElements)
            maxElements = convOutElements;
    }

    int nomH = H, nomW = W;
    int nomC = (int)((maxElements + (size_t)B * nomH * nomW - 1) / ((size_t)B * nomH * nomW));

    TensorView current =
        ctx.allocScratchTensor(elementType, Shape(B, nomH, nomW, nomC), "vae_enc_act_0");
    TensorView next =
        ctx.allocScratchTensor(elementType, Shape(B, nomH, nomW, nomC), "vae_enc_act_1");

    auto reshapeView = [&](TensorView& v, int b, int h, int w, int c)
    {
        size_t needed = (size_t)b * h * w * c;
        if (needed > maxElements)
            throw std::runtime_error(
                "VAEEncoder: activation ping-pong capacity too small for requested view.");
        v.shape = Shape(b, h, w, c);
    };

    // Conv in
    reshapeView(current, B, H, W, config.blockChannels[0]);
    convIn.queueExecute(task, current, input);

    // Down blocks
    int currentH = H, currentW = W;
    for (Index i = 0; i < downBlocks.getCount(); i++)
    {
        int nextH = currentH;
        int nextW = currentW;
        if (downBlocks[i]->hasDownsample)
        {
            nextH /= 2;
            nextW /= 2;
        }
        int nextC = downBlocks[i]->outChannels;
        reshapeView(next, B, nextH, nextW, nextC);
        downBlocks[i]->queueExecute(task, next, current);
        std::swap(current, next);
        if (downBlocks[i]->hasDownsample)
        {
            currentH /= 2;
            currentW /= 2;
        }
    }

    // Mid block
    reshapeView(next, B, currentH, currentW, mc);
    midResnet1->queueExecute(task, next, current);
    std::swap(current, next);

    if (midAttn)
    {
        reshapeView(next, B, currentH, currentW, mc);
        midAttn->queueExecute(task, next, current);
        std::swap(current, next);
    }

    reshapeView(next, B, currentH, currentW, mc);
    midResnet2->queueExecute(task, next, current);
    std::swap(current, next);

    // Norm + conv out
    reshapeView(next, B, currentH, currentW, mc);
    normOut.queueExecute(task, next, current);
    std::swap(current, next);

    reshapeView(next, B, currentH, currentW, outC);
    convOut.queueExecute(task, next, current);
    std::swap(current, next);

    // Quant conv (optional)
    if (quantConv)
    {
        reshapeView(next, B, currentH, currentW, outC);
        quantConv.queueExecute(task, next, current);
        std::swap(current, next);
    }

    // Extract mean (first latentChannels of the 2*latentChannels output).
    ctx.blit(
        task,
        output,
        {0, 0, 0, 0},
        current,
        {0, 0, 0, 0},
        Shape(B, latentH, latentW, config.latentChannels),
        {});
}
