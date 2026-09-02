// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// VAE Decoder (shared by SD 1.5 and Flux2)
// ============================================================================
// Architecture:
// 1. post_quant_conv: Conv2D latentChannels -> latentChannels (1x1)
// 2. decoder.conv_in: Conv2D latentChannels -> midChannels (3x3)
// 3. decoder.mid_block: ResNet + Attention + ResNet
// 4. decoder.up_blocks[0..N]: ResNet blocks + optional upsample
// 5. decoder.conv_norm_out: GroupNorm
// 6. decoder.conv_out: Conv2D -> outputChannels (3x3)
//
// SD 1.5:  latentChannels=4,  blockChannels={512,512,256,128}, Float32
// Flux2:   latentChannels=32, blockChannels={512,512,256,128}, BFloat16
// ============================================================================

struct VAEDecoderConfig
{
    int latentChannels = 4;
    int outputChannels = 3;
    int midChannels = 512;
    int blockChannels[4] = {512, 512, 256, 128};
    int numUpBlocks = 4;
    int numResBlocksPerUp = 3;
    int numGroups = 32;
    bool usePostQuantConv = true;
    bool useMidAttention = true;
};

// ResNet block used in VAE decoder
class VAEResNetBlock : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel norm1;
    Kernel conv1;
    Kernel norm2;
    Kernel conv2;
    Kernel skipConv;
    Kernel residualAdd;

    int inChannels;
    int outChannels;

public:
    VAEResNetBlock(
        Context& ctx,
        ElementType elementType,
        int inChannels,
        int outChannels,
        int batchSize,
        int height,
        int width,
        int numGroups = 32);

    void loadParams(const WeightFile& weights, const String& prefix);

    TensorView allocateResultBuffer(ElementType elementType, int height, int width, int batchSize);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

// Self-attention block for VAE mid-block
class VAEAttentionBlock : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel groupNorm;
    Kernel projQ;
    Kernel projK;
    Kernel projV;
    Kernel projOut;
    Kernel qkGemm;
    Kernel softmax;
    Kernel attnVGemm;
    Kernel residualAdd;

    int channels;

public:
    VAEAttentionBlock(
        Context& ctx,
        ElementType elementType,
        int channels,
        int numHeads = 1);

    void loadParams(const WeightFile& weights, const String& prefix);

    TensorView allocateResultBuffer(ElementType elementType, int height, int width, int batchSize);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

// Up-sampling block (N ResNet blocks + optional upsample)
class VAEUpBlock : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    List<RefPtr<VAEResNetBlock>> resnets;
    Kernel upsampleConv;

    bool hasUpsample;
    int outChannels;

public:
    VAEUpBlock(
        Context& ctx,
        ElementType elementType,
        int inChannels,
        int outChannels,
        int batchSize,
        int height,
        int width,
        bool hasUpsample,
        int numResBlocks = 3,
        int numGroups = 32);

    void loadParams(const WeightFile& weights, const String& prefix);

    TensorView allocateResultBuffer(ElementType elementType, int height, int width, int batchSize);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

// Complete VAE Decoder
class VAEDecoder : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    VAEDecoderConfig config;

    Kernel postQuantConv;
    Kernel convIn;
    RefPtr<VAEResNetBlock> midResnet1;
    RefPtr<VAEAttentionBlock> midAttn;
    RefPtr<VAEResNetBlock> midResnet2;
    List<RefPtr<VAEUpBlock>> upBlocks;
    Kernel normOut;
    Kernel convOut;

public:
    VAEDecoder(
        Context& ctx,
        const VAEDecoderConfig& config,
        ElementType elementType,
        int batchSize,
        int latentHeight,
        int latentWidth);

    // Convenience constructor with SD 1.5 defaults
    VAEDecoder(
        Context& ctx,
        ElementType elementType = ElementType::Float32,
        int batchSize = 1,
        int latentHeight = 64,
        int latentWidth = 64);

    void loadParams(const WeightFile& weights);

    TensorView allocateResultBuffer(
        ElementType elementType,
        int latentHeight,
        int latentWidth,
        int batchSize);

    void queueExecute(Task& task, TensorView output, TensorView latentInput);
};
