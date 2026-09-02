// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// CLIP Text Encoder (SD 1.5 uses CLIP ViT-L/14)
// ============================================================================
// Input:  [B, 77] token IDs (int32 or float with integer values)
// Output: [B, 77, 768] text embeddings for UNet cross-attention
//
// Architecture:
// 1. Token embedding (49408 vocab -> 768 dim)
// 2. Positional embedding (77 positions -> 768 dim)
// 3. 12x Transformer blocks (LayerNorm -> Attn -> LayerNorm -> MLP)
// 4. Final LayerNorm
//
// Configuration for SD 1.5:
//   - vocab_size: 49408
//   - hidden_size: 768
//   - num_heads: 12
//   - head_dim: 64
//   - num_layers: 12
//   - max_position_embeddings: 77
//   - intermediate_size: 3072 (4x hidden)

// MLP block: Linear -> QuickGELU -> Linear
class CLIPMLP : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel fc1; // hidden_size -> intermediate_size (with fused QuickGELU)
    Kernel fc2; // intermediate_size -> hidden_size

    int hiddenSize;
    int intermediateSize;

public:
    CLIPMLP(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int intermediateSize);

    void loadParams(const WeightFile& weights, const String& prefix);

    void queueExecute(Task& task, TensorView output, TensorView input);
};

// Self-attention block with causal masking
class CLIPSelfAttention : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    // Q, K, V projections
    Kernel qProj;
    Kernel kProj;
    Kernel vProj;
    Kernel outProj;

    // Flash attention
    Kernel flashAttn;

    int hiddenSize;
    int numHeads;
    int headDim;

public:
    CLIPSelfAttention(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int numHeads);

    void loadParams(const WeightFile& weights, const String& prefix);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView input,
        int seqLen,
        int batchSize);
};

// Transformer block: LayerNorm -> Attn -> Residual -> LayerNorm -> MLP -> Residual
class CLIPTransformerBlock : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    Kernel layerNorm1;
    RefPtr<CLIPSelfAttention> selfAttn;
    Kernel layerNorm2;
    RefPtr<CLIPMLP> mlp;

    // Residual additions (fused)
    Kernel residualAdd1;
    Kernel residualAdd2;

    int hiddenSize;

public:
    CLIPTransformerBlock(
        Context& ctx,
        ElementType elementType,
        int hiddenSize,
        int numHeads,
        int intermediateSize);

    void loadParams(const WeightFile& weights, const String& prefix);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView input,
        int seqLen,
        int batchSize);
};

// Full CLIP Text Encoder
class CLIPTextEncoder : public RefObject
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;

    // Fused embedding kernel: gather(tokenTable, tokenIds) + gather(posTable, posIds)
    Kernel fusedEmbedKernel;

    // Embedding weight tensors (for fused gather)
    Tensor tokenEmbeddingWeights;    // [vocab_size, hidden_size]
    Tensor positionEmbeddingWeights; // [max_seq_len, hidden_size]

    // Transformer layers
    List<RefPtr<CLIPTransformerBlock>> layers;

    // Final layer norm
    Kernel finalLayerNorm;

    // Configuration
    int vocabSize;
    int hiddenSize;
    int numHeads;
    int numLayers;
    int maxSeqLen;
    int intermediateSize;

public:
    CLIPTextEncoder(
        Context& ctx,
        ElementType elementType = ElementType::Float32,
        int vocabSize = 49408,
        int hiddenSize = 768,
        int numHeads = 12,
        int numLayers = 12,
        int maxSeqLen = 77,
        int intermediateSize = 3072);

    void loadParams(const WeightFile& weights, const String& prefix = "text_model.");

    TensorView allocateResultBuffer(ElementType elementType, int seqLen, int batchSize);

    // Encode token IDs to embeddings
    // tokenIds: [B, seqLen] tensor with int32 token IDs
    // output: [B, seqLen, hiddenSize] text embeddings
    void queueExecute(
        Task& task,
        TensorView output,
        TensorView tokenIds,
        int seqLen,
        int batchSize);
};
