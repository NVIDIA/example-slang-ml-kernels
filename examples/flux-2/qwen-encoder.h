// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include "fp8-weight-utils.h"
#include "shared/diffusion_model_api.h"

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// Backward-compatible alias for code that still uses the old name.
using Qwen3WeightPrecision = WeightPrecision;

struct Qwen3EncoderConfig
{
    int vocabSize = 0;
    int hiddenSize = 0;
    int intermediateSize = 0;
    int numHeads = 0;
    int numKeyValueHeads = 0;
    int headDim = 0;
    int numLayers = 0;
    int maxSeqLen = 0;
    float rmsNormEps = 1e-6f;
    float ropeTheta = 10000.0f;
};

SlangResult loadQwen3EncoderConfig(const String& path, Qwen3EncoderConfig& outConfig);

struct Qwen3HiddenStateCapture
{
    List<int> layers;
    List<TensorView> outputs;
};

class Qwen3MLP
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel gateProj;
    Kernel upProj;
    Kernel downProj;
    Kernel siluMulKernel;

    int hiddenSize = 0;
    int intermediateSize = 0;

public:
    Qwen3MLP(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int intermediateSize);

    SlangResult loadParams(const WeightFile& file, const char* prefix);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

class Qwen3SelfAttention
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel qProj;
    Kernel kProjLinear;
    Kernel vProjLinear;
    Kernel outProj;

    Kernel flashAttn;
    Kernel ropeKernel;
    Kernel qNorm;
    Kernel kNorm;

    int hiddenSize = 0;
    int numHeads = 0;
    int numKeyValueHeads = 0;
    int headDim = 0;
    int qkvHiddenSize = 0;
    float ropeTheta = 10000.0f;
    float rmsNormEps = 1e-6f;

public:
    Qwen3SelfAttention(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int numHeads,
        int numKeyValueHeads,
        int headDim,
        float rmsNormEps,
        float ropeTheta);

    SlangResult loadParams(const WeightFile& file, const char* prefix);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView input,
        int seqLen,
        int batchSize);
};

class Qwen3TransformerBlock
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel inputNorm;
    Qwen3SelfAttention selfAttn;
    Kernel postAttnNorm;
    Qwen3MLP mlp;

    Kernel residualAdd1;
    Kernel residualAdd2;

    int hiddenSize = 0;

public:
    Qwen3TransformerBlock(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int numHeads,
        int numKeyValueHeads,
        int headDim,
        int intermediateSize,
        float rmsNormEps,
        float ropeTheta);

    SlangResult loadParams(const WeightFile& file, const char* prefix);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView input,
        int seqLen,
        int batchSize);
};

class Qwen3Encoder
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    Qwen3WeightPrecision precision = Qwen3WeightPrecision::Auto;
    int maxLayers = -1;

    Kernel embedKernel;
    Tensor tokenEmbeddingWeights;

    List<std::unique_ptr<Qwen3TransformerBlock>> layers;
    Kernel finalNorm;

    Qwen3EncoderConfig config;

public:
    Qwen3Encoder(
        Context& ctx,
        const Qwen3EncoderConfig& config,
        ElementType elementType = ElementType::Float32,
        int maxLayers = -1,
        Qwen3WeightPrecision precision = Qwen3WeightPrecision::Auto);

    SlangResult loadParams(const WeightFile& file, const DiffusionCallbacks* callbacks = nullptr);

    TensorView allocateResultBuffer(ElementType elementType, int seqLen, int batchSize);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView tokenIds,
        int seqLen,
        int batchSize,
        int maxLayers = -1,
        bool applyFinalNorm = true,
        const Qwen3HiddenStateCapture* capture = nullptr);
};
