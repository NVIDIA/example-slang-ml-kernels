// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include <vector>

// ============================================================================
// Kernel helpers -- named wrappers around common expression patterns
// ============================================================================

/// Sinusoidal positional embedding (matches PyTorch SinusoidalPositionEmbeddings).
/// Input 0 is a shape-reference tensor [B, dim].  Uniform constant 0 is the timestep.
/// Output: [B, dim] with concat(sin(freq), cos(freq)).
mlkl::Kernel makeSinusoidalEmbeddingKernel(mlkl::Context& ctx, int dim);

/// Concatenation along an axis (thin wrapper over elementwise concat expr).
mlkl::Kernel makeConcatKernel(mlkl::Context& ctx, int axis, int rank);

/// Broadcast-add: a + broadcast(b, a).
/// Input 0 = full-rank tensor, Input 1 = lower-rank tensor to broadcast.
mlkl::Kernel makeBroadcastAddKernel(mlkl::Context& ctx, int rank);

// ============================================================================

enum class UNetBlockKind
{
    Down,
    Up
};

class UNetBlock
{
public:
    mlkl::Context& ctx;
    mlkl::Kernel conv1, conv2;
    mlkl::Kernel downTransform;        // Conv2D (stride 2) for down blocks
    mlkl::Kernel upTransform;          // TransposedConv2D for up blocks
    mlkl::Kernel timeEmbedTransform;   // Linear + ReLU
    mlkl::Kernel broadcastAdd;         // Elementwise: a + broadcast(b, a)

    int inChannels;
    int outChannels;
    bool isDown;

    UNetBlock(
        mlkl::Context& ctx,
        UNetBlockKind kind,
        int inChannels,
        int outChannels);

    void loadParams(const mlkl::WeightFile& weights, const char* prefix);

    mlkl::TensorView allocOutput(
        mlkl::ElementType elementType,
        int inputWidth,
        int inputHeight,
        int batchSize);

    void queueExecute(
        mlkl::Task& task,
        mlkl::TensorView output,
        mlkl::TensorView inputImage,
        mlkl::TensorView timeEmbedding);
};

class UNetModel
{
public:
    mlkl::Context& ctx;
    mlkl::Kernel sinusoidalKernel;  // Elementwise: sin/cos embedding
    mlkl::Kernel timeEmbedLinear;   // Linear + ReLU
    mlkl::Kernel initialConv;
    mlkl::Kernel finalConv;
    mlkl::Kernel concatKernel;      // Elementwise concat

    std::vector<UNetBlock> downBlocks;
    std::vector<UNetBlock> upBlocks;

    static const int timeEmbedDim = 32;

    UNetModel(
        mlkl::Context& ctx,
        int inputChannels,
        int outputChannels);

    void loadParams(const mlkl::WeightFile& weights);

    void queueExecute(
        mlkl::Task& task,
        mlkl::TensorView outputImage,
        mlkl::TensorView inputImage,
        int timeStep);
};
