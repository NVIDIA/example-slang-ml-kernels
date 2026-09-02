// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include "vae-decoder.h" // Reuse VAEResNetBlock, VAEAttentionBlock

using namespace Slang;
using namespace mlkl;

// ============================================================================
// VAE Encoder (mirrors VAEDecoder with downsampling)
// ============================================================================
// Architecture:
// 1. encoder.conv_in: Conv2D inputChannels -> blockChannels[last] (3x3)
// 2. encoder.down_blocks[0..N]: ResNet blocks + optional downsample (stride-2)
// 3. encoder.mid_block: ResNet + Attention + ResNet
// 4. encoder.conv_norm_out: GroupNorm
// 5. encoder.conv_out: Conv2D -> 2*latentChannels (3x3, outputs mean+logvar)
// 6. quant_conv: Conv2D 2*latentChannels -> 2*latentChannels (1x1, optional)
//
// Flux2: inputChannels=3, latentChannels=32, blockChannels={128,256,512,512}
// ============================================================================

struct VAEEncoderConfig
{
    int inputChannels = 3;
    int latentChannels = 4;
    int midChannels = 512;
    int blockChannels[4] = {128, 256, 512, 512};
    int numDownBlocks = 4;
    int numResBlocksPerDown = 2;
    int numGroups = 32;
    bool useQuantConv = true;
    bool useMidAttention = true;
};

// Down-sampling block (N ResNet blocks + optional stride-2 downsample)
class VAEDownBlock : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    List<RefPtr<VAEResNetBlock>> resnets;
    Kernel downsampleConv;

    bool hasDownsample;
    int outChannels;

public:
    VAEDownBlock(
        Context& ctx,
        ElementType elementType,
        int inChannels,
        int outChannels,
        int batchSize,
        int height,
        int width,
        bool hasDownsample,
        int numResBlocks = 2,
        int numGroups = 32);

    SlangResult loadParams(const WeightFile& file, const String& prefix);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

// Complete VAE Encoder
class VAEEncoder : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    VAEEncoderConfig config;

    Kernel convIn;
    List<RefPtr<VAEDownBlock>> downBlocks;
    RefPtr<VAEResNetBlock> midResnet1;
    RefPtr<VAEAttentionBlock> midAttn;
    RefPtr<VAEResNetBlock> midResnet2;
    Kernel normOut;
    Kernel convOut;
    Kernel quantConv;

public:
    VAEEncoder(
        Context& ctx,
        const VAEEncoderConfig& config,
        ElementType elementType,
        int batchSize,
        int inputHeight,
        int inputWidth);

    SlangResult loadParams(const WeightFile& file);

    // Encode an image to latent space.
    // input: [B, H, W, inputChannels] (RGB in [-1, 1])
    // output: [B, H/8, W/8, latentChannels] (deterministic mode = mean only)
    void queueExecute(Task& task, TensorView output, TensorView input);
};
