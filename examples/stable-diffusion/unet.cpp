// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "unet.h"

#include <cmath>
#include <stdexcept>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Utility: Sinusoidal Time Embedding
// ============================================================================

// ============================================================================
// SDResNetBlock
// ============================================================================

SDResNetBlock::SDResNetBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    int timeEmbedDim)
    : SDResNetBlock(
          ctx,
          elementType,
          inChannels,
          outChannels,
          batchSize,
          height,
          width,
          timeEmbedDim,
          false)
{
}

SDResNetBlock::SDResNetBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    int timeEmbedDim,
    bool fuseConcatInput)
    : ctx(ctx)
    , elementType(elementType)
    , inChannels(inChannels)
    , outChannels(outChannels)
    , timeEmbedDim(timeEmbedDim)
    , hasResidualConv(inChannels != outChannels)
    , hasFusedConcat(fuseConcatInput)
{
    // norm1: optionally with fused concat for up blocks
    if (fuseConcatInput)
    {
        // norm1 with fused concat: norm(concat(current, skip, axis=3))
        // Buffer(0) = current [B, H, W, C1], Buffer(1) = skip [B, H, W, C2]
        auto concatExpr = concat(ctx.exprBuffer(0), ctx.exprBuffer(1), 3);
        norm1 = ctx.groupNorm(elementType, 32, inChannels)
                    .inputExpr(concatExpr)
                    .build();
    }
    else
    {
        norm1 = ctx.groupNorm(elementType, 32, inChannels).build();
    }

    // GroupNorm → SiLU → Conv3x3
    conv1 = ctx.conv2d(elementType, inChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .shape(batchSize, height, width)
                .layout(TensorLayout::NHWC)
                .inputExpr(silu(ctx.exprBuffer(0)))
                .build();

    // Time embedding projection: SiLU → Linear (diffusers applies silu to time emb first)
    timeProj = ctx.linear(elementType, elementType)
                   .inputExpr(silu(ctx.exprBuffer(0)))
                   .inputVectorLength(timeEmbedDim)
                   .outputVectorLength(outChannels)
                   .build();

    // GroupNorm with fused time embedding add: norm(conv1_out + broadcast(time_proj))
    // Buffer(0) = conv1 output [B, H, W, C], Buffer(1) = time projection [B, 1, 1, C]
    {
        auto buf0 = ctx.exprBuffer(0); // conv1 output
        auto buf1 = ctx.exprBuffer(1); // time projection (broadcast)
        auto timeAddExpr = buf0 + broadcast(buf1, buf0);
        norm2 = ctx.groupNorm(elementType, 32, outChannels)
                    .inputExpr(timeAddExpr)
                    .build();
    }

    // SiLU → Conv3x3 with fused residual addition
    // inputExpr: silu(buffer(0)), outputExpr: kernelOutput() + buffer(1)
    conv2 = ctx.conv2d(elementType, outChannels, outChannels)
                .kernel(3).stride(1).padding(1)
                .shape(batchSize, height, width)
                .layout(TensorLayout::NHWC)
                .inputExpr(silu(ctx.exprBuffer(0)))
                .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
                .build();

    // Residual projection if channel mismatch
    if (hasResidualConv)
    {
        if (fuseConcatInput)
        {
            // residualConv with fused concat: conv(concat(current, skip))
            auto resConcatExpr = concat(ctx.exprBuffer(0), ctx.exprBuffer(1), 3);
            residualConv = ctx.conv2d(elementType, inChannels, outChannels)
                               .kernel(1).stride(1).padding(0)
                               .shape(batchSize, height, width)
                               .layout(TensorLayout::NHWC)
                               .inputExpr(resConcatExpr)
                               .build();
        }
        else
        {
            residualConv = ctx.conv2d(elementType, inChannels, outChannels)
                               .kernel(1).stride(1).padding(0)
                               .shape(batchSize, height, width)
                               .layout(TensorLayout::NHWC)
                               .build();
        }
    }
}

void SDResNetBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    norm1.loadTorchParams(weights, (prefix + "norm1").getBuffer());
    conv1.loadTorchParams(weights, (prefix + "conv1").getBuffer());
    timeProj.loadTorchParams(weights, (prefix + "time_emb_proj").getBuffer());
    norm2.loadTorchParams(weights, (prefix + "norm2").getBuffer());
    conv2.loadTorchParams(weights, (prefix + "conv2").getBuffer());

    if (hasResidualConv)
    {
        residualConv.loadTorchParams(weights, (prefix + "conv_shortcut").getBuffer());
    }
}

void SDResNetBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView timeEmbed)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];
    int height = input.shape[1];
    int width = input.shape[2];

    // norm1 → silu → conv1
    auto normed1 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, inChannels));
    norm1.queueExecute(task, normed1, input);

    auto afterConv1 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
    conv1.queueExecute(task, afterConv1, normed1);

    // Time embedding projection: [B, timeEmbedDim] → [B, outChannels]
    auto timeProj_out = ctx.allocScratchTensor(elementType, Shape(batchSize, outChannels));
    timeProj.queueExecute(task, timeProj_out, timeEmbed);

    // Reshape for broadcast: [B, outChannels] → [B, 1, 1, outChannels]
    TensorView timeProjReshaped = timeProj_out;
    timeProjReshaped.shape = Shape(batchSize, 1, 1, outChannels);

    // norm2 with fused time embedding add: norm(conv1 + broadcast(time))
    // Inputs: {buf0=afterConv1, buf1=timeProjReshaped}
    auto normed2 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
    norm2.queueExecute(task, normed2, {afterConv1, timeProjReshaped});

    if (hasResidualConv)
    {
        // Residual needs channel projection first
        auto residual =
            ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
        residualConv.queueExecute(task, residual, input);
        // conv2: input(0)=normed2, output adds buffer(1)=residual
        conv2.queueExecute(task, output, {normed2, residual});
    }
    else
    {
        // Input is the residual directly
        conv2.queueExecute(task, output, {normed2, input});
    }
}

void SDResNetBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView current,
    TensorView skip,
    TensorView timeEmbed)
{
    if (!hasFusedConcat)
    {
        throw std::runtime_error(
            "SDResNetBlock: Two-input queueExecute requires fuseConcatInput=true");
    }

    Context::ScratchScope scope(ctx);

    int batchSize = current.shape[0];
    int height = current.shape[1];
    int width = current.shape[2];

    // norm1 with fused concat: norm(concat(current, skip))
    // Inputs: {buf0=current, buf1=skip}
    auto normed1 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, inChannels));
    norm1.queueExecute(task, normed1, {current, skip});

    auto afterConv1 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
    conv1.queueExecute(task, afterConv1, normed1);

    // Time embedding projection: [B, timeEmbedDim] → [B, outChannels]
    auto timeProj_out = ctx.allocScratchTensor(elementType, Shape(batchSize, outChannels));
    timeProj.queueExecute(task, timeProj_out, timeEmbed);

    // Reshape for broadcast: [B, outChannels] → [B, 1, 1, outChannels]
    TensorView timeProjReshaped = timeProj_out;
    timeProjReshaped.shape = Shape(batchSize, 1, 1, outChannels);

    // norm2 with fused time embedding add
    auto normed2 =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
    norm2.queueExecute(task, normed2, {afterConv1, timeProjReshaped});

    // For fused concat case, residualConv also has fused concat in its inputExpr
    if (hasResidualConv)
    {
        // residualConv with fused concat: inputs {buf0=current, buf1=skip}
        auto residual =
            ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
        residualConv.queueExecute(task, residual, {current, skip});
        conv2.queueExecute(task, output, {normed2, residual});
    }
    else
    {
        // No residual conv means inChannels == outChannels
        // But with concat, inChannels = currentCh + skipCh, outChannels = some fixed value
        // This case shouldn't happen for up blocks since they always have channel changes
        throw std::runtime_error(
            "SDResNetBlock: Fused concat without residual conv not supported");
    }
}

// ============================================================================
// SDSelfAttention
// ============================================================================

SDSelfAttention::SDSelfAttention(
    Context& ctx,
    ElementType elementType,
    int dim,
    int numHeads)
    : ctx(ctx), elementType(elementType), dim(dim), numHeads(numHeads), headDim(dim / numHeads)
{
    // QKV parallel linear: buffer(0) = input, buffer(1) = shape reference
    // Sink: reshape(permute(bufferSink, {0,1,3,2,4}), shapeRef, 5)
    int32_t permDims[] = {0, 1, 3, 2, 4};
    auto qkvSink = ctx.sinkReshape(
        ctx.sinkPermute(ctx.sinkBuffer(), permDims, 5),
        ctx.exprBuffer(1), 5, false);

    toQKV = ctx.parallelLinear(elementType, elementType, 3)
                .inputExpr(ctx.exprBuffer(0))
                .outputExpr(ctx.exprKernelOutput())
                .sinkExpr(qkvSink)
                .inFeatures(dim)
                .outFeatures(dim)
                .build();

    // toOut with fused residual addition: output = linear(attn) + residual
    // buffer(0) = attention output, buffer(1) = residual
    toOut = ctx.linear(elementType, elementType)
                .inputExpr(ctx.exprBuffer(0))
                .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
                .inputVectorLength(dim)
                .outputVectorLength(dim)
                .build();

    // FlashAttention: Q=input[0], K=input[1], V=input[2] (default COM mapping)
    // Output comes as [B, H, S, D], permute back to [B, S, H, D]
    int32_t outPermDims[] = {0, 2, 1, 3};
    auto outSink = ctx.sinkPermute(ctx.sinkBuffer(), outPermDims, 4);

    flashAttn = ctx.flashAttention(elementType, headDim, numHeads)
                    .sinkExpr(outSink)
                    .build();
}

void SDSelfAttention::loadParams(const WeightFile& weights, const String& prefix)
{
    // SD 1.5 UNet attention has NO biases for Q/K/V projections
    // ParallelLinear needs explicit bindings since weight names are non-numeric
    String qName = prefix + "to_q.weight";
    String kName = prefix + "to_k.weight";
    String vName = prefix + "to_v.weight";
    WeightBinding qkvBindings[] = {
        {ParameterName::Weight, qName.getBuffer()},
        {ParameterName::Weight, kName.getBuffer()},
        {ParameterName::Weight, vName.getBuffer()},
    };
    toQKV.loadParams(weights, qkvBindings, 3);

    // to_out does have bias
    toOut.loadTorchParams(weights, (prefix + "to_out.0").getBuffer());
}

void SDSelfAttention::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView residual)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];
    int seqLen = input.shape[1];
    int totalTokens = batchSize * seqLen;

    // Flatten for linear layers: [B, S, D] → [B*S, D]
    TensorView inputFlat = input;
    inputFlat.shape = Shape(totalTokens, dim);

    // Q, K, V projections fused into a single dispatch.
    // input[0] = inputFlat, input[1] = shape reference
    auto qkvShape = Shape(3, batchSize, numHeads, seqLen, headDim);
    auto qkvOut = ctx.allocScratchTensor(elementType, qkvShape);
    auto qkvShapeBeforePermute =
        Shape(3, batchSize, seqLen, numHeads, headDim);
    TensorView qkvTensorViewBeforePermute = qkvOut;
    qkvTensorViewBeforePermute.shape = qkvShapeBeforePermute;
    toQKV.queueExecute(task, qkvOut, {inputFlat, qkvTensorViewBeforePermute});

    TensorView qOut = qkvOut.slice(0, 1).squeezeFront(1);
    TensorView kOut = qkvOut.slice(1, 1).squeezeFront(1);
    TensorView vOut = qkvOut.slice(2, 1).squeezeFront(1);

    // Flash attention (handles transpose and scaling internally)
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
    TensorView selfAttnInputs[] = {qOut, kOut, vOut};
    flashAttn.queueExecute(task, attnOut, selfAttnInputs, 3, nullptr, 0, &attnParams);

    // Reshape back: [B, S, H, headDim] → [B*S, D]
    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, dim);

    // Flatten residual for toOut
    TensorView residualFlat = residual;
    residualFlat.shape = Shape(totalTokens, dim);

    // Output projection with fused residual: toOut(attn) + residual
    // input[0] = attnOutFlat, input[1] = residualFlat
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, dim);
    toOut.queueExecute(task, outputFlat, {attnOutFlat, residualFlat});
}

// ============================================================================
// SDCrossAttention
// ============================================================================

SDCrossAttention::SDCrossAttention(
    Context& ctx,
    ElementType elementType,
    int queryDim,
    int contextDim,
    int numHeads)
    : ctx(ctx)
    , elementType(elementType)
    , queryDim(queryDim)
    , contextDim(contextDim)
    , numHeads(numHeads)
    , headDim(queryDim / numHeads)
{
    // toQ: buffer(0) = query input, sink reshapes to [B, H, S, D] via permute
    // qSink: reshape(permute(bufferSink, {0,2,1,3}), shapeRef, 4)
    {
        int32_t qPermDims[] = {0, 2, 1, 3};
        auto qSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(), qPermDims, 4),
            ctx.exprBuffer(1), 4, false);

        toQ = ctx.linear(elementType, elementType)
                  .inputExpr(ctx.exprBuffer(0))
                  .sinkExpr(qSink)
                  .inputVectorLength(queryDim)
                  .outputVectorLength(queryDim)
                  .build();
    }

    // toKV: buffer(0) = context input, buffer(1) = shape reference
    // kvSink: reshape(permute(bufferSink, {0,1,3,2,4}), shapeRef, 5)
    {
        int32_t kvPermDims[] = {0, 1, 3, 2, 4};
        auto kvSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(), kvPermDims, 5),
            ctx.exprBuffer(1), 5, false);

        toKV = ctx.parallelLinear(elementType, elementType, 2)
                   .inputExpr(ctx.exprBuffer(0))
                   .outputExpr(ctx.exprKernelOutput())
                   .sinkExpr(kvSink)
                   .inFeatures(contextDim)
                   .outFeatures(queryDim)
                   .build();
    }

    // toOut with fused residual addition: output = linear(attn) + residual
    // buffer(0) = attention output, buffer(1) = residual
    toOut = ctx.linear(elementType, elementType)
                .inputExpr(ctx.exprBuffer(0))
                .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
                .inputVectorLength(queryDim)
                .outputVectorLength(queryDim)
                .build();

    // FlashAttention: Q=input[0], K=input[1], V=input[2] (default COM mapping)
    // Output comes as [B, H, S, D], permute back to [B, S, H, D]
    int32_t outPermDims[] = {0, 2, 1, 3};
    auto outSink = ctx.sinkPermute(ctx.sinkBuffer(), outPermDims, 4);

    flashAttn = ctx.flashAttention(elementType, headDim, numHeads)
                    .sinkExpr(outSink)
                    .build();
}

void SDCrossAttention::loadParams(const WeightFile& weights, const String& prefix)
{
    // SD 1.5 UNet attention has NO biases for Q/K/V projections
    // toQ: only weight, no bias
    {
        String wName = prefix + "to_q.weight";
        WeightBinding bindings[] = {{ParameterName::Weight, wName.getBuffer()}};
        toQ.loadParams(weights, bindings, 1);
    }

    // toKV: K and V weights
    {
        String kName = prefix + "to_k.weight";
        String vName = prefix + "to_v.weight";
        WeightBinding kvBindings[] = {
            {ParameterName::Weight, kName.getBuffer()},
            {ParameterName::Weight, vName.getBuffer()},
        };
        toKV.loadParams(weights, kvBindings, 2);
    }

    // to_out does have bias
    toOut.loadTorchParams(weights, (prefix + "to_out.0").getBuffer());
}

void SDCrossAttention::queueExecute(
    Task& task,
    TensorView output,
    TensorView query,
    TensorView context,
    TensorView residual)
{
    Context::ScratchScope scope(ctx);

    int batchSize = query.shape[0];
    int querySeqLen = query.shape[1];
    int contextSeqLen = context.shape[1];
    int totalQueryTokens = batchSize * querySeqLen;
    int totalContextTokens = batchSize * contextSeqLen;

    // Flatten for linear layers
    TensorView queryFlat = query;
    queryFlat.shape = Shape(totalQueryTokens, queryDim);
    TensorView contextFlat = context;
    contextFlat.shape = Shape(totalContextTokens, contextDim);

    // Q from query (output already [B, H, S, D] via sink permute)
    auto qOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, querySeqLen, headDim));
    {
        TensorView qShapeView = qOut;
        qShapeView.shape = Shape(batchSize, querySeqLen, numHeads, headDim);
        toQ.queueExecute(task, qOut, {queryFlat, qShapeView});
    }

    // K, V from context (output [numPartitions, B, H, S, D] via sink permute)
    auto kvShape = Shape(2, batchSize, numHeads, contextSeqLen, headDim);
    auto kvOut = ctx.allocScratchTensor(elementType, kvShape);
    {
        auto kvShapeBeforePermute =
            Shape(2, batchSize, contextSeqLen, numHeads, headDim);
        TensorView kvTensorViewBeforePermute = kvOut;
        kvTensorViewBeforePermute.shape = kvShapeBeforePermute;
        toKV.queueExecute(task, kvOut, {contextFlat, kvTensorViewBeforePermute});
    }

    TensorView kOut = kvOut.slice(0, 1).squeezeFront(1);
    TensorView vOut = kvOut.slice(1, 1).squeezeFront(1);

    // Flash attention (handles transpose and scaling internally)
    auto attnOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize, querySeqLen, numHeads, headDim));

    float scale = 1.0f / sqrtf((float)headDim);
    FlashAttentionDynParams attnParams{};
    attnParams.seqLenQ = querySeqLen;
    attnParams.seqLenKV = contextSeqLen;
    attnParams.numHeadsQ = numHeads;
    attnParams.numHeadsKV = numHeads;
    attnParams.batchSize = batchSize;
    attnParams.scale = scale;
    TensorView crossAttnInputs[] = {qOut, kOut, vOut};
    flashAttn.queueExecute(task, attnOut, crossAttnInputs, 3, nullptr, 0, &attnParams);

    // Reshape back and output projection: [B, S, H, headDim] → [B*S, D]
    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalQueryTokens, queryDim);

    // Flatten residual for toOut
    TensorView residualFlat = residual;
    residualFlat.shape = Shape(totalQueryTokens, queryDim);

    // Output projection with fused residual: toOut(attn) + residual
    // input[0] = attnOutFlat, input[1] = residualFlat
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalQueryTokens, queryDim);
    toOut.queueExecute(task, outputFlat, {attnOutFlat, residualFlat});
}

// ============================================================================
// SDFeedForward
// ============================================================================

SDFeedForward::SDFeedForward(
    Context& ctx,
    ElementType elementType,
    int dim,
    int mult)
    : ctx(ctx), elementType(elementType), dim(dim), innerDim(dim * mult)
{
    // GEGLU: proj1 outputs 2x innerDim, split and gate
    proj1 = ctx.linear(elementType, elementType)
                .inputVectorLength(dim)
                .outputVectorLength(innerDim * 2)
                .build();

    // GEGLU layer: remain standalone kernel since fusing it into proj2 inputExpr
    // resulted in slower overall performance.
    {
        auto proj1OutBuf = ctx.exprBuffer(0); // [totalTokens, innerDim * 2]
        auto hiddenStates = sliceLastDim(proj1OutBuf, 0, innerDim);
        auto gate = sliceLastDim(proj1OutBuf, innerDim, innerDim);
        auto gegluExpr = hiddenStates * gelu(gate);
        gegluKernel = ctx.elementwise(gegluExpr, 2).type(elementType).build();
    }

    // outputExpr: kernelOutput() + buffer(1) - adds residual (second input buffer)
    proj2 = ctx.linear(elementType, elementType)
                .inputExpr(ctx.exprBuffer(0))
                .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
                .inputVectorLength(innerDim)
                .outputVectorLength(dim)
                .build();
}

void SDFeedForward::loadParams(const WeightFile& weights, const String& prefix)
{
    proj1.loadTorchParams(weights, (prefix + "net.0.proj").getBuffer());
    proj2.loadTorchParams(weights, (prefix + "net.2").getBuffer());
}

void SDFeedForward::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView residual)
{
    Context::ScratchScope scope(ctx);

    int totalTokens = input.shape[0] * input.shape[1];

    TensorView inputFlat = input;
    inputFlat.shape = Shape(totalTokens, dim);

    // proj1 → [totalTokens, innerDim * 2]
    auto proj1Out = ctx.allocScratchTensor(elementType, Shape(totalTokens, innerDim * 2));
    proj1.queueExecute(task, proj1Out, inputFlat);

    // GEGLU → [totalTokens, innerDim]
    auto gegluOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, innerDim));
    gegluKernel.queueExecute(task, gegluOut, proj1Out);

    // Flatten residual
    TensorView residualFlat = residual;
    residualFlat.shape = Shape(totalTokens, dim);

    // proj2 with fully fused GEGLU + residual:
    // input[0] = gegluOut, input[1] = residualFlat
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, dim);
    proj2.queueExecute(task, outputFlat, {gegluOut, residualFlat});
}

// ============================================================================
// SDBasicTransformerBlock
// ============================================================================

SDBasicTransformerBlock::SDBasicTransformerBlock(
    Context& ctx,
    ElementType elementType,
    int dim,
    int contextDim,
    int numHeads)
    : ctx(ctx), elementType(elementType), dim(dim), contextDim(contextDim), numHeads(numHeads)
{
    norm1 = ctx.layerNorm(elementType, dim).build();
    selfAttn = new SDSelfAttention(ctx, elementType, dim, numHeads);
    norm2 = ctx.layerNorm(elementType, dim).build();
    crossAttn = new SDCrossAttention(ctx, elementType, dim, contextDim, numHeads);
    norm3 = ctx.layerNorm(elementType, dim).build();
    ff = new SDFeedForward(ctx, elementType, dim);
}

void SDBasicTransformerBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    norm1.loadTorchParams(weights, (prefix + "norm1").getBuffer());
    selfAttn->loadParams(weights, prefix + "attn1.");
    norm2.loadTorchParams(weights, (prefix + "norm2").getBuffer());
    crossAttn->loadParams(weights, prefix + "attn2.");
    norm3.loadTorchParams(weights, (prefix + "norm3").getBuffer());
    ff->loadParams(weights, prefix + "ff.");
}

void SDBasicTransformerBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView context)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];
    int seqLen = input.shape[1];
    int totalTokens = batchSize * seqLen;

    // Self-attention with fused residual: output = selfAttn(norm(input)) + input
    TensorView inputFlat = input;
    inputFlat.shape = Shape(totalTokens, dim);

    auto normed1 = ctx.allocScratchTensor(elementType, Shape(totalTokens, dim));
    norm1.queueExecute(task, normed1, inputFlat);

    TensorView normed1_3d = normed1;
    normed1_3d.shape = Shape(batchSize, seqLen, dim);

    auto residual1 = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, dim));
    selfAttn->queueExecute(task, residual1, normed1_3d, input); // fused: selfAttn + input

    // Cross-attention with fused residual: output = crossAttn(norm(residual1)) + residual1
    TensorView residual1Flat = residual1;
    residual1Flat.shape = Shape(totalTokens, dim);

    auto normed2 = ctx.allocScratchTensor(elementType, Shape(totalTokens, dim));
    norm2.queueExecute(task, normed2, residual1Flat);

    TensorView normed2_3d = normed2;
    normed2_3d.shape = Shape(batchSize, seqLen, dim);

    auto residual2 = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, dim));
    crossAttn->queueExecute(
        task,
        residual2,
        normed2_3d,
        context,
        residual1); // fused: crossAttn + residual1

    // Feed-forward with fused residual: output = ff(norm(residual2)) + residual2
    TensorView residual2Flat = residual2;
    residual2Flat.shape = Shape(totalTokens, dim);

    auto normed3 = ctx.allocScratchTensor(elementType, Shape(totalTokens, dim));
    norm3.queueExecute(task, normed3, residual2Flat);

    TensorView normed3_3d = normed3;
    normed3_3d.shape = Shape(batchSize, seqLen, dim);

    ff->queueExecute(task, output, normed3_3d, residual2); // fused: ff + residual2
}

// ============================================================================
// SDSpatialTransformer
// ============================================================================

SDSpatialTransformer::SDSpatialTransformer(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int batchSize,
    int height,
    int width,
    int numHeads,
    int contextDim,
    int numLayers)
    : ctx(ctx)
    , elementType(elementType)
    , inChannels(inChannels)
    , numHeads(numHeads)
    , contextDim(contextDim)
    , numLayers(numLayers)
{
    norm = ctx.groupNorm(elementType, 32, inChannels).build();

    projIn = ctx.conv2d(elementType, inChannels, inChannels)
                 .kernel(1).stride(1).padding(0)
                 .shape(batchSize, height, width)
                 .layout(TensorLayout::NHWC)
                 .build();

    for (int i = 0; i < numLayers; i++)
    {
        blocks.add(new SDBasicTransformerBlock(ctx, elementType, inChannels, contextDim, numHeads));
    }

    // projOut with fused residual addition: conv_output + residual
    // buffer(0) = input, outputExpr: kernelOutput() + buffer(1)
    projOut = ctx.conv2d(elementType, inChannels, inChannels)
                  .kernel(1).stride(1).padding(0)
                  .shape(batchSize, height, width)
                  .layout(TensorLayout::NHWC)
                  .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
                  .build();
}

void SDSpatialTransformer::loadParams(const WeightFile& weights, const String& prefix)
{
    norm.loadTorchParams(weights, (prefix + "norm").getBuffer());
    projIn.loadTorchParams(weights, (prefix + "proj_in").getBuffer());

    for (Index i = 0; i < blocks.getCount(); i++)
    {
        String blockPrefix = prefix + "transformer_blocks." + String(i) + ".";
        blocks[i]->loadParams(weights, blockPrefix);
    }

    projOut.loadTorchParams(weights, (prefix + "proj_out").getBuffer());
}

void SDSpatialTransformer::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView context)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];
    int height = input.shape[1];
    int width = input.shape[2];
    int seqLen = height * width;

    // GroupNorm
    auto normed = ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, inChannels));
    norm.queueExecute(task, normed, input);

    // proj_in (1x1 conv)
    auto projected =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, inChannels));
    projIn.queueExecute(task, projected, normed);

    // Reshape to sequence: [B, H, W, C] → [B, H*W, C]
    TensorView projectedSeq = projected;
    projectedSeq.shape = Shape(batchSize, seqLen, inChannels);

    // Transformer blocks
    TensorView current = projectedSeq;
    for (Index i = 0; i < blocks.getCount(); i++)
    {
        auto blockOut = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, inChannels));
        blocks[i]->queueExecute(task, blockOut, current, context);
        current = blockOut;
    }

    // Reshape back: [B, H*W, C] → [B, H, W, C]
    TensorView currentSpatial = current;
    currentSpatial.shape = Shape(batchSize, height, width, inChannels);

    // proj_out with fused residual: {currentSpatial, input} → output
    // input[0] = currentSpatial, input[1] = residual (original input)
    projOut.queueExecute(task, output, {currentSpatial, input});
}

// ============================================================================
// SDDownBlock
// ============================================================================

SDDownBlock::SDDownBlock(
    Context& ctx,
    ElementType elementType,
    int inChannels,
    int outChannels,
    int batchSize,
    int height,
    int width,
    int timeEmbedDim,
    bool hasAttention,
    bool hasDownsample,
    int numHeads,
    int contextDim,
    int numLayers)
    : ctx(ctx)
    , elementType(elementType)
    , inChannels(inChannels)
    , outChannels(outChannels)
    , timeEmbedDim(timeEmbedDim)
    , hasAttention(hasAttention)
    , hasDownsample(hasDownsample)
    , numLayers(numLayers)
{
    // First ResNet takes inChannels, rest take outChannels
    resnets.add(new SDResNetBlock(
        ctx,
        elementType,
        inChannels,
        outChannels,
        batchSize,
        height,
        width,
        timeEmbedDim));
    for (int i = 1; i < numLayers; i++)
    {
        resnets.add(new SDResNetBlock(
            ctx,
            elementType,
            outChannels,
            outChannels,
            batchSize,
            height,
            width,
            timeEmbedDim));
    }

    if (hasAttention)
    {
        for (int i = 0; i < numLayers; i++)
        {
            transformers.add(new SDSpatialTransformer(
                ctx,
                elementType,
                outChannels,
                batchSize,
                height,
                width,
                numHeads,
                contextDim));
        }
    }

    if (hasDownsample)
    {
        downsample = ctx.conv2d(elementType, outChannels, outChannels)
                         .kernel(3).stride(2).padding(1)
                         .shape(batchSize, height, width)
                         .layout(TensorLayout::NHWC)
                         .build();
    }
}

void SDDownBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    for (Index i = 0; i < resnets.getCount(); i++)
    {
        String resnetPrefix = prefix + "resnets." + String(i) + ".";
        resnets[i]->loadParams(weights, resnetPrefix);
    }

    if (hasAttention)
    {
        for (Index i = 0; i < transformers.getCount(); i++)
        {
            String attnPrefix = prefix + "attentions." + String(i) + ".";
            transformers[i]->loadParams(weights, attnPrefix);
        }
    }

    if (hasDownsample)
    {
        downsample.loadTorchParams(weights, (prefix + "downsamplers.0.conv").getBuffer());
    }
}

void SDDownBlock::queueExecute(
    Task& task,
    List<TensorView>& hiddenStates,
    TensorView input,
    TensorView timeEmbed,
    TensorView context)
{
    int batchSize = input.shape[0];
    int height = input.shape[1];
    int width = input.shape[2];

    TensorView current = input;

    for (Index i = 0; i < resnets.getCount(); i++)
    {
        int nextHeight = current.shape[1];
        int nextWidth = current.shape[2];

        auto resnetOut = ctx.allocScratchTensor(
            elementType,
            Shape(batchSize, nextHeight, nextWidth, outChannels));
        resnets[i]->queueExecute(task, resnetOut, current, timeEmbed);
        current = resnetOut;

        if (hasAttention && i < transformers.getCount())
        {
            auto attnOut = ctx.allocScratchTensor(
                elementType,
                Shape(batchSize, nextHeight, nextWidth, outChannels));
            transformers[i]->queueExecute(task, attnOut, current, context);
            current = attnOut;
        }

        // Save for skip connection
        hiddenStates.add(current);
    }

    if (hasDownsample)
    {
        int newHeight = current.shape[1] / 2;
        int newWidth = current.shape[2] / 2;
        auto downsampled = ctx.allocScratchTensor(
            elementType,
            Shape(batchSize, newHeight, newWidth, outChannels));
        downsample.queueExecute(task, downsampled, current);
        hiddenStates.add(downsampled);
    }
}

// ============================================================================
// SDMidBlock
// ============================================================================

SDMidBlock::SDMidBlock(
    Context& ctx,
    ElementType elementType,
    int channels,
    int batchSize,
    int height,
    int width,
    int timeEmbedDim,
    int numHeads,
    int contextDim)
    : ctx(ctx), elementType(elementType), channels(channels), timeEmbedDim(timeEmbedDim)
{
    resnet1 = new SDResNetBlock(
        ctx,
        elementType,
        channels,
        channels,
        batchSize,
        height,
        width,
        timeEmbedDim);
    transformer = new SDSpatialTransformer(
        ctx,
        elementType,
        channels,
        batchSize,
        height,
        width,
        numHeads,
        contextDim);
    resnet2 = new SDResNetBlock(
        ctx,
        elementType,
        channels,
        channels,
        batchSize,
        height,
        width,
        timeEmbedDim);
}

void SDMidBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    resnet1->loadParams(weights, prefix + "resnets.0.");
    transformer->loadParams(weights, prefix + "attentions.0.");
    resnet2->loadParams(weights, prefix + "resnets.1.");
}

void SDMidBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    TensorView timeEmbed,
    TensorView context)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];
    int height = input.shape[1];
    int width = input.shape[2];

    auto resnet1Out =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, channels));
    resnet1->queueExecute(task, resnet1Out, input, timeEmbed);

    auto attnOut = ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, channels));
    transformer->queueExecute(task, attnOut, resnet1Out, context);

    resnet2->queueExecute(task, output, attnOut, timeEmbed);
}

// ============================================================================
// SDUpBlock
// ============================================================================

SDUpBlock::SDUpBlock(
    Context& ctx,
    ElementType elementType,
    int outChannels,
    int prevChannels,
    List<int> skipChannels,
    int batchSize,
    int height,
    int width,
    int timeEmbedDim,
    bool hasAttention,
    bool hasUpsample,
    int numHeads,
    int contextDim)
    : ctx(ctx)
    , elementType(elementType)
    , outChannels(outChannels)
    , prevChannels(prevChannels)
    , timeEmbedDim(timeEmbedDim)
    , hasAttention(hasAttention)
    , hasUpsample(hasUpsample)
    , skipChannelsList(skipChannels)
{
    // ResNets take concatenated input (skip connection + current)
    // Each resnet may have different skip channel count
    // Use fused concat to eliminate separate ConcatKernel
    int numLayers = (int)skipChannels.getCount();
    for (int i = 0; i < numLayers; i++)
    {
        int currentChannels = (i == 0) ? prevChannels : outChannels;
        int skipCh = skipChannels[i];
        // fuseConcatInput=true: norm1 and residualConv will have fused concat
        resnets.add(new SDResNetBlock(
            ctx,
            elementType,
            currentChannels + skipCh,
            outChannels,
            batchSize,
            height,
            width,
            timeEmbedDim,
            true));
    }

    if (hasAttention)
    {
        for (int i = 0; i < numLayers; i++)
        {
            transformers.add(new SDSpatialTransformer(
                ctx,
                elementType,
                outChannels,
                batchSize,
                height,
                width,
                numHeads,
                contextDim));
        }
    }

    if (hasUpsample)
    {
        // Fuse nearest-neighbor 2x upsample into conv input expression
        upsample = ctx.conv2d(elementType, outChannels, outChannels)
                       .kernel(3).stride(1).padding(1)
                       .shape(batchSize, height * 2, width * 2)
                       .layout(TensorLayout::NHWC)
                       .inputExpr(upsample2x(ctx.exprBuffer(0)))
                       .build();
    }
}

void SDUpBlock::loadParams(const WeightFile& weights, const String& prefix)
{
    for (Index i = 0; i < resnets.getCount(); i++)
    {
        String resnetPrefix = prefix + "resnets." + String(i) + ".";
        resnets[i]->loadParams(weights, resnetPrefix);
    }

    if (hasAttention)
    {
        for (Index i = 0; i < transformers.getCount(); i++)
        {
            String attnPrefix = prefix + "attentions." + String(i) + ".";
            transformers[i]->loadParams(weights, attnPrefix);
        }
    }

    if (hasUpsample)
    {
        upsample.loadTorchParams(weights, (prefix + "upsamplers.0.conv").getBuffer());
    }
}

void SDUpBlock::queueExecute(
    Task& task,
    TensorView output,
    TensorView input,
    List<TensorView>& skipConnections,
    TensorView timeEmbed,
    TensorView context)
{
    Context::ScratchScope scope(ctx);

    int batchSize = input.shape[0];

    TensorView current = input;
    Index numResnets = resnets.getCount();

    for (Index i = 0; i < numResnets; i++)
    {
        // Pop skip connection from back
        TensorView skip = skipConnections[skipConnections.getCount() - 1];
        skipConnections.removeLast();

        int currentHeight = current.shape[1];
        int currentWidth = current.shape[2];

        bool isLastIteration = (i == numResnets - 1);
        bool hasTransformerThisIteration = hasAttention && i < transformers.getCount();
        bool resnetWritesToOutput = isLastIteration && !hasUpsample && !hasTransformerThisIteration;

        TensorView resnetDest =
            resnetWritesToOutput ? output
                                 : ctx.allocScratchTensor(
                                       elementType,
                                       Shape(batchSize, currentHeight, currentWidth, outChannels));

        // Use two-input queueExecute with fused concat (current, skip)
        resnets[i]->queueExecute(task, resnetDest, current, skip, timeEmbed);
        current = resnetDest;

        if (hasTransformerThisIteration)
        {
            bool transformerWritesToOutput = isLastIteration && !hasUpsample;
            TensorView attnDest =
                transformerWritesToOutput
                    ? output
                    : ctx.allocScratchTensor(
                          elementType,
                          Shape(batchSize, currentHeight, currentWidth, outChannels));
            transformers[i]->queueExecute(task, attnDest, current, context);
            current = attnDest;
        }
    }

    if (hasUpsample)
    {
        // Conv with fused nearest-neighbor 2x upsample writes directly to output
        upsample.queueExecute(task, output, current);
    }
    // else: last resnet/transformer already wrote to output
}

// ============================================================================
// SDUNet
// ============================================================================

SDUNet::SDUNet(
    Context& ctx,
    ElementType elementType,
    int batchSize,
    int height,
    int width)
    : ctx(ctx), elementType(elementType)
{
    // Channel progression: 320, 640, 1280, 1280
    channelMult.add(320);
    channelMult.add(640);
    channelMult.add(1280);
    channelMult.add(1280);

    // Time embedding: sinusoidal (320) → Linear → SiLU → Linear (1280)
    // Compute on GPU with automatic type conversion to elementType.
    sinEmbedKernel = ctx.sinusoidalEmbedding(ElementType::Float32, 320)
                         .flipSinToCos(true)
                         .build();

    // Use broadcast to handle batch dimension (same timestep for all batch elements)
    // Fuse SiLU into timeProj1 output expression
    // buffer(0) = actual input [1, 320], buffer(1) = shape reference [batchSize, 320]
    timeProj1 = ctx.linear(elementType, elementType)
                    .inputExpr(broadcast(ctx.exprBuffer(0), ctx.exprBuffer(1)))
                    .outputExpr(silu(ctx.exprKernelOutput()))
                    .inputVectorLength(320)
                    .outputVectorLength(timeEmbedDim)
                    .build();

    timeProj2 = ctx.linear(elementType, elementType)
                    .inputVectorLength(timeEmbedDim)
                    .outputVectorLength(timeEmbedDim)
                    .build();

    // Input conv
    convIn = ctx.conv2d(elementType, inChannels, channelMult[0])
                 .kernel(3).stride(1).padding(1)
                 .shape(batchSize, height, width)
                 .layout(TensorLayout::NHWC)
                 .build();

    int currentH = height;
    int currentW = width;

    // Down blocks (SD 1.5: CrossAttnDownBlock2D x3, then DownBlock2D)
    // Block 0: 320 → 320, HAS attention, downsample
    downBlocks.add(new SDDownBlock(
        ctx,
        elementType,
        channelMult[0],
        channelMult[0],
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        true,
        8,
        contextDim,
        2));
    currentH /= 2;
    currentW /= 2;
    // Block 1: 320 → 640, HAS attention, downsample
    downBlocks.add(new SDDownBlock(
        ctx,
        elementType,
        channelMult[0],
        channelMult[1],
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        true,
        8,
        contextDim,
        2));
    currentH /= 2;
    currentW /= 2;
    // Block 2: 640 → 1280, HAS attention, downsample
    downBlocks.add(new SDDownBlock(
        ctx,
        elementType,
        channelMult[1],
        channelMult[2],
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        true,
        8,
        contextDim,
        2));
    currentH /= 2;
    currentW /= 2;
    // Block 3: 1280 → 1280, NO attention, NO downsample
    downBlocks.add(new SDDownBlock(
        ctx,
        elementType,
        channelMult[2],
        channelMult[3],
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        false,
        false,
        8,
        contextDim,
        2));

    // Mid block
    midBlock = new SDMidBlock(
        ctx,
        elementType,
        channelMult[3],
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        8,
        contextDim);

    // Up blocks (SD 1.5: UpBlock2D, then CrossAttnUpBlock2D x3)
    // Skip channels are consumed in reverse order from down blocks
    // Total skips: 11 (down[0,1,2] produce 3 each, down[3] produces 2)
    //
    // Skip list (in order stored):
    //   [0-2]: down[0] = 320,320,320
    //   [3-5]: down[1] = 640,640,640
    //   [6-8]: down[2] = 1280,1280,1280
    //   [9-10]: down[3] = 1280,1280
    //
    // Consumption (from back):
    //   up[0]: 3 skips (10,9,8) = 1280,1280,1280
    //   up[1]: 3 skips (7,6,5) = 1280,1280,640
    //   up[2]: 3 skips (4,3,2) = 640,640,320
    //   up[3]: 2 skips (1,0) = 320,320

    // Block 0: consumes skips 10,9,8 (down[3].res1, down[3].res0, down[2].downsample)
    upBlocks.add(new SDUpBlock(
        ctx,
        elementType,
        channelMult[3],
        channelMult[3],
        List<int>({1280, 1280, 1280}),
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        false,
        true,
        8,
        contextDim));
    currentH *= 2;
    currentW *= 2;
    // Block 1: consumes skips 7,6,5 (down[2].res1, down[2].res0, down[1].downsample)
    upBlocks.add(new SDUpBlock(
        ctx,
        elementType,
        channelMult[2],
        channelMult[3],
        List<int>({1280, 1280, 640}),
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        true,
        8,
        contextDim));
    currentH *= 2;
    currentW *= 2;
    // Block 2: consumes skips 4,3,2 (down[1].res1, down[1].res0, down[0].downsample)
    upBlocks.add(new SDUpBlock(
        ctx,
        elementType,
        channelMult[1],
        channelMult[2],
        List<int>({640, 640, 320}),
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        true,
        8,
        contextDim));
    currentH *= 2;
    currentW *= 2;
    // Block 3: consumes skips 2,1,0 (down[0].res1, down[0].res0, conv_in)
    upBlocks.add(new SDUpBlock(
        ctx,
        elementType,
        channelMult[0],
        channelMult[1],
        List<int>({320, 320, 320}),
        batchSize,
        currentH,
        currentW,
        timeEmbedDim,
        true,
        false,
        8,
        contextDim));

    // Output
    normOut = ctx.groupNorm(elementType, 32, channelMult[0]).build();
    convOut = ctx.conv2d(elementType, channelMult[0], outChannels)
                  .kernel(3).stride(1).padding(1)
                  .shape(batchSize, currentH, currentW)
                  .layout(TensorLayout::NHWC)
                  .inputExpr(silu(ctx.exprBuffer(0)))
                  .build();
}

void SDUNet::loadParams(const WeightFile& weights, const String& prefix)
{
    // Time embedding
    timeProj1.loadTorchParams(weights, (prefix + "time_embedding.linear_1").getBuffer());
    timeProj2.loadTorchParams(weights, (prefix + "time_embedding.linear_2").getBuffer());

    // Input conv
    convIn.loadTorchParams(weights, (prefix + "conv_in").getBuffer());

    // Down blocks
    for (Index i = 0; i < downBlocks.getCount(); i++)
    {
        String blockPrefix = prefix + "down_blocks." + String(i) + ".";
        downBlocks[i]->loadParams(weights, blockPrefix);
    }

    // Mid block
    midBlock->loadParams(weights, prefix + "mid_block.");

    // Up blocks
    for (Index i = 0; i < upBlocks.getCount(); i++)
    {
        String blockPrefix = prefix + "up_blocks." + String(i) + ".";
        upBlocks[i]->loadParams(weights, blockPrefix);
    }

    // Output
    normOut.loadTorchParams(weights, (prefix + "conv_norm_out").getBuffer());
    convOut.loadTorchParams(weights, (prefix + "conv_out").getBuffer());
}

TensorView SDUNet::allocateResultBuffer(
    ElementType elementType,
    int height,
    int width,
    int batchSize)
{
    return ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, outChannels));
}

void SDUNet::queueExecute(
    Task& task,
    TensorView output,
    TensorView latent,
    int timestep,
    TensorView context)
{
    int batchSize = latent.shape[0];
    int height = latent.shape[1];
    int width = latent.shape[2];

    // ========================================================================
    // PRE-ALLOCATE key buffers
    // ========================================================================

    // Time embedding: sinusoidal → MLP
    // Compute sinusoidal embedding in Float32, then convert to model elementType if needed.
    TensorView sinEmbedView;
    {
        auto sinEmbedF32 = ctx.allocScratchTensor(ElementType::Float32, Shape(1, 320));
        SinusoidalEmbeddingDynParams dynParams;
        dynParams.timestep = (float)timestep;
        dynParams.batchSize = 1;
        sinEmbedKernel.queueExecute(task, sinEmbedF32, nullptr, 0, nullptr, 0, &dynParams);

        if (elementType == ElementType::Float32)
        {
            sinEmbedView = sinEmbedF32;
        }
        else
        {
            sinEmbedView = ctx.allocScratchTensor(elementType, Shape(1, 320));
            ctx.copyTensor(task, sinEmbedView, sinEmbedF32);
        }
    }

    auto timeEmbed1 = ctx.allocScratchTensor(elementType, Shape(batchSize, timeEmbedDim));
    {
        // input[0] = actual data [1, 320], input[1] = shape reference [batchSize, 320]
        TensorView shapeRef = sinEmbedView;
        shapeRef.shape = Shape(batchSize, 320); // Logical shape for broadcast target
        timeProj1.queueExecute(task, timeEmbed1, {sinEmbedView, shapeRef});
    }

    auto timeEmbed = ctx.allocScratchTensor(elementType, Shape(batchSize, timeEmbedDim));
    timeProj2.queueExecute(task, timeEmbed, timeEmbed1);

    // Input conv
    auto hidden =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, channelMult[0]));
    convIn.queueExecute(task, hidden, latent);

    // Down blocks - collect skip connections
    List<TensorView> skipConnections;
    skipConnections.add(hidden); // Initial hidden state

    TensorView current = hidden;
    for (Index i = 0; i < downBlocks.getCount(); i++)
    {
        List<TensorView> blockSkips;
        downBlocks[i]->queueExecute(task, blockSkips, current, timeEmbed, context);

        // Add all skip connections
        for (Index j = 0; j < blockSkips.getCount(); j++)
        {
            skipConnections.add(blockSkips[j]);
        }

        // Last one is the output for next block
        current = skipConnections[skipConnections.getCount() - 1];
    }

    // Mid block
    int midHeight = current.shape[1];
    int midWidth = current.shape[2];
    auto midOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize, midHeight, midWidth, channelMult[3]));
    midBlock->queueExecute(task, midOut, current, timeEmbed, context);
    current = midOut;

    // Up blocks - consume skip connections
    for (Index i = 0; i < upBlocks.getCount(); i++)
    {
        int upOutChannels = upBlocks[i]->outChannels;
        int upHeight = current.shape[1];
        int upWidth = current.shape[2];

        if (upBlocks[i]->hasUpsample)
        {
            upHeight *= 2;
            upWidth *= 2;
        }

        auto upOut =
            ctx.allocScratchTensor(elementType, Shape(batchSize, upHeight, upWidth, upOutChannels));
        upBlocks[i]->queueExecute(task, upOut, current, skipConnections, timeEmbed, context);
        current = upOut;
    }

    // Output: GroupNorm → SiLU → Conv
    auto normed =
        ctx.allocScratchTensor(elementType, Shape(batchSize, height, width, channelMult[0]));
    normOut.queueExecute(task, normed, current);

    convOut.queueExecute(task, output, normed);
}
