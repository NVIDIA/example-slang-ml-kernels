// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "clip-encoder.h"

#include <cmath>
#include <stdexcept>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// CLIPMLP
// ============================================================================

CLIPMLP::CLIPMLP(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int intermediateSize)
    : ctx(ctx), elementType(elementType), hiddenSize(hiddenSize), intermediateSize(intermediateSize)
{
    // fc1: hidden_size -> intermediate_size with fused QuickGELU
    fc1 = ctx.linear(elementType, elementType)
              .outputExpr(quickGelu(ctx.exprKernelOutput()))
              .inputVectorLength(hiddenSize)
              .outputVectorLength(intermediateSize)
              .build();

    // fc2: intermediate_size -> hidden_size
    fc2 = ctx.linear(elementType, elementType)
              .inputVectorLength(intermediateSize)
              .outputVectorLength(hiddenSize)
              .build();
}

void CLIPMLP::loadParams(const WeightFile& weights, const String& prefix)
{
    fc1.loadTorchParams(weights, (prefix + "fc1").getBuffer());
    fc2.loadTorchParams(weights, (prefix + "fc2").getBuffer());
}

void CLIPMLP::queueExecute(Task& task, TensorView output, TensorView input)
{
    Context::ScratchScope scope(ctx);

    auto fc1Out = ctx.allocScratchTensor(elementType, Shape(input.shape[0], intermediateSize));
    fc1.queueExecute(task, fc1Out, input); // fc1 with fused QuickGELU
    fc2.queueExecute(task, output, fc1Out);
}

// ============================================================================
// CLIPSelfAttention
// ============================================================================

CLIPSelfAttention::CLIPSelfAttention(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int numHeads)
    : ctx(ctx), elementType(elementType), hiddenSize(hiddenSize), numHeads(numHeads)
{
    headDim = hiddenSize / numHeads; // 768/12 = 64

    // Q, K, V projections (permute fused into sink)
    // Each: buffer(0) = input, buffer(1) = shape reference for reshape
    // sink: reshape(permute(bufferSink, {0,2,1,3}), shapeRef, 4)
    {
        int32_t permDims[] = {0, 2, 1, 3};
        auto qSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(), permDims, 4),
            ctx.exprBuffer(1), 4, false);
        qProj = ctx.linear(elementType, elementType)
                    .inputExpr(ctx.exprBuffer(0))
                    .sinkExpr(qSink)
                    .inputVectorLength(hiddenSize)
                    .outputVectorLength(hiddenSize)
                    .build();
    }
    {
        int32_t permDims[] = {0, 2, 1, 3};
        auto kSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(), permDims, 4),
            ctx.exprBuffer(1), 4, false);
        kProj = ctx.linear(elementType, elementType)
                    .inputExpr(ctx.exprBuffer(0))
                    .sinkExpr(kSink)
                    .inputVectorLength(hiddenSize)
                    .outputVectorLength(hiddenSize)
                    .build();
    }
    {
        int32_t permDims[] = {0, 2, 1, 3};
        auto vSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(), permDims, 4),
            ctx.exprBuffer(1), 4, false);
        vProj = ctx.linear(elementType, elementType)
                    .inputExpr(ctx.exprBuffer(0))
                    .sinkExpr(vSink)
                    .inputVectorLength(hiddenSize)
                    .outputVectorLength(hiddenSize)
                    .build();
    }

    outProj = ctx.linear(elementType, elementType)
                  .inputVectorLength(hiddenSize)
                  .outputVectorLength(hiddenSize)
                  .build();

    // FlashAttention: Q=input[0], K=input[1], V=input[2] (default COM mapping)
    // Output needs to go back to [B, S, H, D], fuse into sink
    int32_t outPermDims[] = {0, 2, 1, 3};
    auto outSink = ctx.sinkPermute(ctx.sinkBuffer(), outPermDims, 4);

    flashAttn = ctx.flashAttention(elementType, headDim, numHeads)
                    .causal(true)
                    .sinkExpr(outSink)
                    .build();
}

void CLIPSelfAttention::loadParams(const WeightFile& weights, const String& prefix)
{
    // CLIP uses q_proj, k_proj, v_proj, out_proj naming
    qProj.loadTorchParams(weights, (prefix + "q_proj").getBuffer());
    kProj.loadTorchParams(weights, (prefix + "k_proj").getBuffer());
    vProj.loadTorchParams(weights, (prefix + "v_proj").getBuffer());
    outProj.loadTorchParams(weights, (prefix + "out_proj").getBuffer());
}

void CLIPSelfAttention::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    int seqLen,
    int batchSize)
{
    Context::ScratchScope scope(ctx);

    int totalTokens = batchSize * seqLen;

    TensorView inputFlat = input;
    inputFlat.shape = Shape(totalTokens, hiddenSize);

    // Q, K, V projections (output already permuted to [B, H, S, D])
    auto qOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));
    auto kOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));
    auto vOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));

    TensorView qShapeView = qOut;
    TensorView kShapeView = kOut;
    TensorView vShapeView = vOut;
    qShapeView.shape = Shape(batchSize, seqLen, numHeads, headDim);
    kShapeView.shape = Shape(batchSize, seqLen, numHeads, headDim);
    vShapeView.shape = Shape(batchSize, seqLen, numHeads, headDim);

    // input[0] = flat input, input[1] = shape reference
    qProj.queueExecute(task, qOut, {inputFlat, qShapeView});
    kProj.queueExecute(task, kOut, {inputFlat, kShapeView});
    vProj.queueExecute(task, vOut, {inputFlat, vShapeView});

    // Flash attention with causal mask
    auto attnOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, numHeads, headDim));

    float scale = 1.0f / sqrtf((float)headDim);
    FlashAttentionDynParams attnParams{};
    attnParams.seqLenQ = seqLen;
    attnParams.seqLenKV = seqLen;
    attnParams.numHeadsQ = numHeads;
    attnParams.numHeadsKV = numHeads;
    attnParams.batchSize = batchSize;
    attnParams.scale = scale;
    attnParams.isCausal = true;
    TensorView faInputs[] = {qOut, kOut, vOut};
    flashAttn.queueExecute(task, attnOut, faInputs, 3, nullptr, 0, &attnParams);

    // Output projection
    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, hiddenSize);
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, hiddenSize);
    outProj.queueExecute(task, outputFlat, attnOutFlat);
}

// ============================================================================
// CLIPTransformerBlock
// ============================================================================

CLIPTransformerBlock::CLIPTransformerBlock(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int numHeads,
    int intermediateSize)
    : ctx(ctx), elementType(elementType), hiddenSize(hiddenSize)
{
    // LayerNorm before attention
    layerNorm1 = ctx.layerNorm(elementType, hiddenSize).build();

    // Self-attention
    selfAttn = new CLIPSelfAttention(ctx, elementType, hiddenSize, numHeads);

    // LayerNorm before MLP
    layerNorm2 = ctx.layerNorm(elementType, hiddenSize).build();

    // MLP
    mlp = new CLIPMLP(ctx, elementType, hiddenSize, intermediateSize);

    // Residual additions: buffer(0) + buffer(1)
    {
        auto a = ctx.exprBuffer(0);
        auto b = ctx.exprBuffer(1);
        residualAdd1 = ctx.elementwise(a + b, 2).type(elementType).build();
    }
    {
        auto a = ctx.exprBuffer(0);
        auto b = ctx.exprBuffer(1);
        residualAdd2 = ctx.elementwise(a + b, 2).type(elementType).build();
    }
}

void CLIPTransformerBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    layerNorm1.loadTorchParams(weights, (prefix + "layer_norm1").getBuffer());
    selfAttn->loadParams(weights, prefix + "self_attn.");
    layerNorm2.loadTorchParams(weights, (prefix + "layer_norm2").getBuffer());
    mlp->loadParams(weights, prefix + "mlp.");
}

void CLIPTransformerBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    int seqLen,
    int batchSize)
{
    Context::ScratchScope scope(ctx);

    int totalTokens = batchSize * seqLen;

    // LayerNorm1
    TensorView inputFlat = input;
    inputFlat.shape = Shape(totalTokens, hiddenSize);

    auto normed1 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    layerNorm1.queueExecute(task, normed1, inputFlat);

    // Self-attention
    TensorView normed1_3d = normed1;
    normed1_3d.shape = Shape(batchSize, seqLen, hiddenSize);

    auto attnOut = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, hiddenSize));
    selfAttn->queueExecute(task, attnOut, normed1_3d, seqLen, batchSize);

    // Residual 1
    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, hiddenSize);
    auto residual1 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    residualAdd1.queueExecute(task, residual1, {inputFlat, attnOutFlat});

    // LayerNorm2
    auto normed2 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    layerNorm2.queueExecute(task, normed2, residual1);

    // MLP
    auto mlpOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    mlp->queueExecute(task, mlpOut, normed2);

    // Residual 2
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, hiddenSize);
    residualAdd2.queueExecute(task, outputFlat, {residual1, mlpOut});
}

// ============================================================================
// CLIPTextEncoder
// ============================================================================

CLIPTextEncoder::CLIPTextEncoder(
    Context& ctx,
    ElementType elementType,
    int vocabSize,
    int hiddenSize,
    int numHeads,
    int numLayers,
    int maxSeqLen,
    int intermediateSize)
    : ctx(ctx)
    , elementType(elementType)
    , vocabSize(vocabSize)
    , hiddenSize(hiddenSize)
    , numHeads(numHeads)
    , numLayers(numLayers)
    , maxSeqLen(maxSeqLen)
    , intermediateSize(intermediateSize)
{
    // Fused embedding kernel: gather(tokenTable, tokenIds) + gather(posTable, posIds)
    // buffer(0) = tokenTable, buffer(1) = tokenIndices, buffer(2) = posTable
    auto tokenTableExpr = ctx.exprBuffer(0);
    auto tokenIndicesExpr = ctx.exprBuffer(1);
    auto posTableExpr = ctx.exprBuffer(2);
    fusedEmbedKernel = ctx.elementwise(
        gather(tokenTableExpr, tokenIndicesExpr, ElementType::Int32) +
            gather(posTableExpr, index(tokenIndicesExpr), ElementType::Int32),
        2).type(elementType).build();

    // Transformer layers
    for (int i = 0; i < numLayers; i++)
    {
        layers.add(
            new CLIPTransformerBlock(ctx, elementType, hiddenSize, numHeads, intermediateSize));
    }

    // Final layer norm
    finalLayerNorm = ctx.layerNorm(elementType, hiddenSize).build();
}

void CLIPTextEncoder::loadParams(const WeightFile& weights, const String& prefix)
{
    // Embeddings - load weights into tensors for fused gather
    // (loadWeightAsTensor handles type conversion if file type != model type)
    tokenEmbeddingWeights = ctx.loadWeightAsTensor(
        weights, (prefix + "embeddings.token_embedding.weight").getBuffer(),
        elementType, "TokenEmbeddingWeights");
    positionEmbeddingWeights = ctx.loadWeightAsTensor(
        weights, (prefix + "embeddings.position_embedding.weight").getBuffer(),
        elementType, "PositionEmbeddingWeights");

    // Transformer layers
    for (Index i = 0; i < layers.getCount(); i++)
    {
        String layerPrefix = prefix + "encoder.layers." + String(i) + ".";
        layers[i]->loadParams(weights, layerPrefix);
    }

    // Final layer norm
    finalLayerNorm.loadTorchParams(weights, (prefix + "final_layer_norm").getBuffer());
}

TensorView CLIPTextEncoder::allocateResultBuffer(ElementType elementType, int seqLen, int batchSize)
{
    return ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, hiddenSize));
}

void CLIPTextEncoder::queueExecute(
    Task& task,
    TensorView output,
    TensorView tokenIds,
    int seqLen,
    int batchSize)
{
    Context::ScratchScope scope(ctx);

    int totalTokens = batchSize * seqLen;

    // ========================================================================
    // PRE-ALLOCATE ALL BUFFERS before queuing any commands
    // ========================================================================

    auto hidden = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));

    List<TensorView> layerOuts;
    for (Index i = 0; i < layers.getCount(); i++)
    {
        layerOuts.add(ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, hiddenSize)));
    }

    // ========================================================================
    // QUEUE ALL COMMANDS
    // ========================================================================

    if (batchSize != 1)
    {
        throw std::runtime_error("CLIPTextEncoder: batchSize > 1 not yet supported");
    }
    if (tokenIds.elementType != ElementType::Int32)
    {
        throw std::runtime_error("CLIPTextEncoder: tokenIds must be Int32.");
    }

    TensorView tokenIdsFlat = tokenIds;
    tokenIdsFlat.shape = Shape(totalTokens);
    // input[0] = tokenTable, input[1] = tokenIndices, input[2] = posTable
    fusedEmbedKernel.queueExecute(
        task, hidden,
        {tokenEmbeddingWeights.getView(), tokenIdsFlat, positionEmbeddingWeights.getView()});

    // Transformer layers
    TensorView current = hidden;
    current.shape = Shape(batchSize, seqLen, hiddenSize);

    for (Index i = 0; i < layers.getCount(); i++)
    {
        layers[i]->queueExecute(task, layerOuts[i], current, seqLen, batchSize);
        current = layerOuts[i];
    }

    // Final layer norm
    TensorView currentFlat = current;
    currentFlat.shape = Shape(totalTokens, hiddenSize);
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, hiddenSize);
    finalLayerNorm.queueExecute(task, outputFlat, currentFlat);
}
