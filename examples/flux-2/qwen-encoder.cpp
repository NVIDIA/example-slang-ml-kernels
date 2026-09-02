// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "qwen-encoder.h"

#include "core/slang-io.h"
#include "json.h"

#include <cmath>

using namespace mlkl;

// ============================================================================
// Config loading helpers
// ============================================================================

static JSONValue findObjectValue(JSONContainer* container, JSONValue obj, const char* key)
{
    if (!obj.isValid() || obj.getKind() != JSONValue::Kind::Object)
        return JSONValue();
    for (const auto& kv : container->getObject(obj))
    {
        if (container->getStringFromKey(kv.key) == key)
            return kv.value;
    }
    return JSONValue();
}

static bool tryGetInt(JSONContainer* container, JSONValue root, const char* key, int& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid())
        return false;
    out = (int)container->asInteger(v);
    return true;
}

static bool tryGetFloat(JSONContainer* container, JSONValue root, const char* key, float& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid())
        return false;
    out = (float)container->asFloat(v);
    return true;
}

SlangResult loadQwen3EncoderConfig(const String& path, Qwen3EncoderConfig& outConfig)
{
    if (!File::exists(path))
        return SLANG_E_NOT_FOUND;

    String configText;
    SLANG_RETURN_ON_FAIL(File::readAllText(path, configText));

    auto parsed = parseJson(configText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
        return SLANG_FAIL;

    JSONContainer* container = parsed->container.get();
    JSONValue root = parsed->rootValue;

    Qwen3EncoderConfig cfg = {};
    if (!tryGetInt(container, root, "vocab_size", cfg.vocabSize))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "hidden_size", cfg.hiddenSize))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "num_attention_heads", cfg.numHeads))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "num_hidden_layers", cfg.numLayers))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "max_position_embeddings", cfg.maxSeqLen))
        cfg.maxSeqLen = 0;

    if (!tryGetInt(container, root, "num_key_value_heads", cfg.numKeyValueHeads))
        cfg.numKeyValueHeads = cfg.numHeads;

    if (!tryGetInt(container, root, "head_dim", cfg.headDim))
        cfg.headDim = 0;

    if (!tryGetInt(container, root, "intermediate_size", cfg.intermediateSize))
    {
        // Some configs use "ffn_hidden_size"
        if (!tryGetInt(container, root, "ffn_hidden_size", cfg.intermediateSize))
            return SLANG_FAIL;
    }

    if (!tryGetFloat(container, root, "rms_norm_eps", cfg.rmsNormEps))
        cfg.rmsNormEps = 1e-6f;
    if (!tryGetFloat(container, root, "rope_theta", cfg.ropeTheta))
        cfg.ropeTheta = 10000.0f;

    if (cfg.headDim <= 0)
    {
        if (cfg.numHeads <= 0 || cfg.hiddenSize <= 0 || (cfg.hiddenSize % cfg.numHeads) != 0)
            return SLANG_FAIL;
        cfg.headDim = cfg.hiddenSize / cfg.numHeads;
    }

    outConfig = cfg;
    return SLANG_OK;
}

static String detectQwen3WeightPrefix(const WeightFile& file)
{
    const char* candidates[] = {"model.", "text_encoder.model.", "text_encoder.", ""};
    for (const char* prefix : candidates)
    {
        String name = String(prefix) + "embed_tokens.weight";
        if (file.hasTensor(name.getBuffer()))
            return String(prefix);
    }
    return "";
}

static bool checkWeightExists(const WeightFile& file, const String& name, const char* context)
{
    if (!file.hasTensor(name.getBuffer()))
    {
        printf("  MISSING weight: '%s' (context: %s)\n", name.getBuffer(), context);
        return false;
    }
    return true;
}


// ============================================================================
// Qwen3MLP
// ============================================================================

Qwen3MLP::Qwen3MLP(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int intermediateSize)
    : ctx(ctx), elementType(elementType), hiddenSize(hiddenSize), intermediateSize(intermediateSize)
{
    auto gateExpr = ctx.exprBuffer(0);
    auto upExpr = ctx.exprBuffer(1);
    siluMulKernel = ctx.elementwise(silu(gateExpr) * upExpr, 2).type(elementType).build();
}

SlangResult Qwen3MLP::loadParams(const WeightFile& file, const char* prefix)
{
    char gateName[512], upName[512], downName[512];
    snprintf(gateName, sizeof(gateName), "%sgate_proj.weight", prefix);
    snprintf(upName, sizeof(upName), "%sup_proj.weight", prefix);
    snprintf(downName, sizeof(downName), "%sdown_proj.weight", prefix);
    if (!checkWeightExists(file, gateName, "mlp.gate_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, upName, "mlp.up_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, downName, "mlp.down_proj"))
        return SLANG_FAIL;

    ElementType wt = getWeightElementType(file, gateName, elementType);
    bool useScales = isFp8ElementType(wt);

    gateProj = ctx.linear(elementType, wt)
                   .inputVectorLength(hiddenSize)
                   .outputVectorLength(intermediateSize)
                   .useScales(useScales)
                   .build();
    upProj = ctx.linear(elementType, wt)
                 .inputVectorLength(hiddenSize)
                 .outputVectorLength(intermediateSize)
                 .useScales(useScales)
                 .build();
    downProj = ctx.linear(elementType, wt)
                   .inputVectorLength(intermediateSize)
                   .outputVectorLength(hiddenSize)
                   .useScales(useScales)
                   .build();

    char gatePrefix[512], upPrefix[512], downPrefix[512];
    snprintf(gatePrefix, sizeof(gatePrefix), "%sgate_proj", prefix);
    snprintf(upPrefix, sizeof(upPrefix), "%sup_proj", prefix);
    snprintf(downPrefix, sizeof(downPrefix), "%sdown_proj", prefix);

    gateProj.loadTorchParams(file, gatePrefix);
    upProj.loadTorchParams(file, upPrefix);
    downProj.loadTorchParams(file, downPrefix);
    return SLANG_OK;
}

void Qwen3MLP::queueExecute(Task& task, TensorView output, TensorView input)
{
    Context::ScratchScope scope(ctx);

    auto gateOut = ctx.allocScratchTensor(elementType, Shape(input.shape[0], intermediateSize));
    auto upOut = ctx.allocScratchTensor(elementType, Shape(input.shape[0], intermediateSize));
    gateProj.queueExecute(task, gateOut, input);
    upProj.queueExecute(task, upOut, input);

    auto gated = ctx.allocScratchTensor(elementType, Shape(input.shape[0], intermediateSize));
    siluMulKernel.queueExecute(task, gated, {gateOut, upOut});

    downProj.queueExecute(task, output, gated);
}

// ============================================================================
// Qwen3SelfAttention
// ============================================================================

Qwen3SelfAttention::Qwen3SelfAttention(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int numHeads,
    int numKeyValueHeads,
    int headDim,
    float rmsNormEps,
    float ropeTheta)
    : ctx(ctx)
    , elementType(elementType)
    , hiddenSize(hiddenSize)
    , numHeads(numHeads)
    , numKeyValueHeads(numKeyValueHeads)
    , headDim(headDim)
    , rmsNormEps(rmsNormEps)
    , ropeTheta(ropeTheta)
{
    if (numHeads <= 0 || numKeyValueHeads <= 0)
        throw Error(SLANG_E_INVALID_ARG, "Qwen3SelfAttention: invalid head counts.");
    if (headDim <= 0)
        throw Error(SLANG_E_INVALID_ARG, "Qwen3SelfAttention: invalid headDim.");
    qkvHiddenSize = numHeads * headDim;

    if (numHeads % numKeyValueHeads != 0)
        throw Error(SLANG_E_INVALID_ARG,
            "Qwen3SelfAttention: numHeads must be multiple of numKeyValueHeads.");

    // FlashAttention: output permuted from [B, H, S, D] → [B, S, H, D]
    int32_t outPermDims[] = {0, 2, 1, 3};
    auto outSink = ctx.sinkPermute(ctx.sinkBuffer(), outPermDims, 4);

    flashAttn = ctx.flashAttention(elementType, headDim, numHeads)
                    .causal(true)
                    .sinkExpr(outSink)
                    .build();
    ropeKernel = ctx.rope(elementType, headDim).theta(ropeTheta).build();
    qNorm = ctx.rmsNorm(elementType, headDim).epsilon(rmsNormEps).build();
    kNorm = ctx.rmsNorm(elementType, headDim).epsilon(rmsNormEps).build();
}

SlangResult Qwen3SelfAttention::loadParams(const WeightFile& file, const char* prefix)
{
    char qName[512], kName[512], vName[512], oName[512], qNormName[512], kNormName[512];
    snprintf(qName, sizeof(qName), "%sq_proj.weight", prefix);
    snprintf(kName, sizeof(kName), "%sk_proj.weight", prefix);
    snprintf(vName, sizeof(vName), "%sv_proj.weight", prefix);
    snprintf(oName, sizeof(oName), "%so_proj.weight", prefix);
    snprintf(qNormName, sizeof(qNormName), "%sq_norm.weight", prefix);
    snprintf(kNormName, sizeof(kNormName), "%sk_norm.weight", prefix);
    if (!checkWeightExists(file, qName, "self_attn.q_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, kName, "self_attn.k_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, vName, "self_attn.v_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, oName, "self_attn.o_proj"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, qNormName, "self_attn.q_norm"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, kNormName, "self_attn.k_norm"))
        return SLANG_FAIL;

    ElementType wt = getWeightElementType(file, qName, elementType);
    bool useScales = isFp8ElementType(wt);

    // Build linear kernels with appropriate sinks for reshaping Q and KV projections.
    // Q: [B*S, qkvHidden] → reshape+permute to [B, H, S, D]
    {
        int32_t permDims[] = {0, 2, 1, 3};
        auto qSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(elementType), permDims, 4),
            ctx.exprBuffer(1), 4, false);

        qProj = ctx.linear(elementType, wt)
                    .inputExpr(ctx.exprBuffer(0))
                    .sinkExpr(qSink)
                    .inputVectorLength(hiddenSize)
                    .outputVectorLength(qkvHiddenSize)
                    .useScales(useScales)
                    .build();
    }

    // K and V projections: [B*S, kvHidden] → reshape+permute to [B, KVH, S, D]
    {
        int32_t kvPermDims[] = {0, 2, 1, 3};
        auto kvSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(elementType), kvPermDims, 4),
            ctx.exprBuffer(1), 4, false);

        kProjLinear = ctx.linear(elementType, wt)
                         .inputExpr(ctx.exprBuffer(0))
                         .sinkExpr(kvSink)
                         .inputVectorLength(hiddenSize)
                         .outputVectorLength(numKeyValueHeads * headDim)
                         .useScales(useScales)
                         .build();
        vProjLinear = ctx.linear(elementType, wt)
                         .inputExpr(ctx.exprBuffer(0))
                         .sinkExpr(kvSink)
                         .inputVectorLength(hiddenSize)
                         .outputVectorLength(numKeyValueHeads * headDim)
                         .useScales(useScales)
                         .build();
    }

    outProj = ctx.linear(elementType, wt)
                  .inputVectorLength(qkvHiddenSize)
                  .outputVectorLength(hiddenSize)
                  .useScales(useScales)
                  .build();

    char qPrefix[512], oPrefix[512], qNormPrefix[512], kNormPrefix[512];
    snprintf(qPrefix, sizeof(qPrefix), "%sq_proj", prefix);
    snprintf(oPrefix, sizeof(oPrefix), "%so_proj", prefix);
    snprintf(qNormPrefix, sizeof(qNormPrefix), "%sq_norm", prefix);
    snprintf(kNormPrefix, sizeof(kNormPrefix), "%sk_norm", prefix);

    qProj.loadTorchParams(file, qPrefix);

    char kPrefix[512], vPrefix[512];
    snprintf(kPrefix, sizeof(kPrefix), "%sk_proj", prefix);
    snprintf(vPrefix, sizeof(vPrefix), "%sv_proj", prefix);
    kProjLinear.loadTorchParams(file, kPrefix);
    vProjLinear.loadTorchParams(file, vPrefix);

    outProj.loadTorchParams(file, oPrefix);
    qNorm.loadTorchParams(file, qNormPrefix);
    kNorm.loadTorchParams(file, kNormPrefix);
    return SLANG_OK;
}

void Qwen3SelfAttention::queueExecute(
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

    auto qOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));
    auto kOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numKeyValueHeads, seqLen, headDim));
    auto vOut = ctx.allocScratchTensor(elementType, Shape(batchSize, numKeyValueHeads, seqLen, headDim));

    // Q projection with reshape sink
    TensorView qShapeView = qOut;
    qShapeView.shape = Shape(batchSize, seqLen, numHeads, headDim);
    TensorView qInputs[] = { inputFlat, qShapeView };
    qProj.queueExecute(task, qOut, qInputs, 2);

    // K projection with reshape sink
    TensorView kShapeView = kOut;
    kShapeView.shape = Shape(batchSize, seqLen, numKeyValueHeads, headDim);
    TensorView kInputs[] = { inputFlat, kShapeView };
    kProjLinear.queueExecute(task, kOut, kInputs, 2);

    // V projection with reshape sink
    TensorView vShapeView = vOut;
    vShapeView.shape = Shape(batchSize, seqLen, numKeyValueHeads, headDim);
    TensorView vInputs[] = { inputFlat, vShapeView };
    vProjLinear.queueExecute(task, vOut, vInputs, 2);

    // QK norm
    auto qNormed = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));
    auto kNormed = ctx.allocScratchTensor(elementType, Shape(batchSize, numKeyValueHeads, seqLen, headDim));

    TensorView qOutFlat = qOut;
    qOutFlat.shape = Shape(batchSize * numHeads * seqLen, headDim);
    TensorView kOutFlat = kOut;
    kOutFlat.shape = Shape(batchSize * numKeyValueHeads * seqLen, headDim);
    TensorView qNormFlat = qNormed;
    qNormFlat.shape = Shape(batchSize * numHeads * seqLen, headDim);
    TensorView kNormFlat = kNormed;
    kNormFlat.shape = Shape(batchSize * numKeyValueHeads * seqLen, headDim);

    qNorm.queueExecute(task, qNormFlat, qOutFlat);
    kNorm.queueExecute(task, kNormFlat, kOutFlat);

    // RoPE
    auto qRot = ctx.allocScratchTensor(elementType, Shape(batchSize, numHeads, seqLen, headDim));
    auto kRot = ctx.allocScratchTensor(elementType, Shape(batchSize, numKeyValueHeads, seqLen, headDim));
    RopeDynParams ropeParams{};
    ropeParams.seqLen = seqLen;
    ropeParams.headDim = headDim;
    ropeParams.numHeads = numHeads;
    ropeParams.theta = ropeTheta;
    ropeKernel.queueExecute(task, qRot, &qNormed, 1, nullptr, 0, &ropeParams);

    ropeKernel.queueExecute(task, kRot, &kNormed, 1, nullptr, 0, &ropeParams);

    // Flash attention
    auto attnOut = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, numHeads, headDim));
    float scale = 1.0f / sqrtf((float)headDim);
    FlashAttentionDynParams attnParams{};
    attnParams.seqLenQ = seqLen;
    attnParams.seqLenKV = seqLen;
    attnParams.numHeadsQ = numHeads;
    attnParams.numHeadsKV = numKeyValueHeads;
    attnParams.batchSize = batchSize;
    attnParams.scale = scale;
    TensorView faInputs[] = { qRot, kRot, vOut };
    flashAttn.queueExecute(task, attnOut, faInputs, 3, nullptr, 0, &attnParams);

    // Output projection
    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, qkvHiddenSize);
    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, hiddenSize);
    outProj.queueExecute(task, outputFlat, attnOutFlat);
}

// ============================================================================
// Qwen3TransformerBlock
// ============================================================================

Qwen3TransformerBlock::Qwen3TransformerBlock(
    Context& ctx,
    ElementType elementType,
    int hiddenSize,
    int numHeads,
    int numKeyValueHeads,
    int headDim,
    int intermediateSize,
    float rmsNormEps,
    float ropeTheta)
    : ctx(ctx), elementType(elementType), hiddenSize(hiddenSize)
    , selfAttn(ctx, elementType, hiddenSize, numHeads, numKeyValueHeads, headDim, rmsNormEps, ropeTheta)
    , mlp(ctx, elementType, hiddenSize, intermediateSize)
{
    inputNorm = ctx.rmsNorm(elementType, hiddenSize).epsilon(rmsNormEps).build();
    postAttnNorm = ctx.rmsNorm(elementType, hiddenSize).epsilon(rmsNormEps).build();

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

SlangResult Qwen3TransformerBlock::loadParams(const WeightFile& file, const char* prefix)
{
    char inputNormName[512], postNormName[512], selfAttnPrefix[512], mlpPrefix[512];
    snprintf(inputNormName, sizeof(inputNormName), "%sinput_layernorm", prefix);
    snprintf(postNormName, sizeof(postNormName), "%spost_attention_layernorm", prefix);
    snprintf(selfAttnPrefix, sizeof(selfAttnPrefix), "%sself_attn.", prefix);
    snprintf(mlpPrefix, sizeof(mlpPrefix), "%smlp.", prefix);

    inputNorm.loadTorchParams(file, inputNormName);
    SLANG_RETURN_ON_FAIL(selfAttn.loadParams(file, selfAttnPrefix));
    postAttnNorm.loadTorchParams(file, postNormName);
    SLANG_RETURN_ON_FAIL(mlp.loadParams(file, mlpPrefix));
    return SLANG_OK;
}

void Qwen3TransformerBlock::queueExecute(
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

    auto normed1 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    inputNorm.queueExecute(task, normed1, inputFlat);

    TensorView normed1_3d = normed1;
    normed1_3d.shape = Shape(batchSize, seqLen, hiddenSize);
    auto attnOut = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, hiddenSize));
    selfAttn.queueExecute(task, attnOut, normed1_3d, seqLen, batchSize);

    TensorView attnOutFlat = attnOut;
    attnOutFlat.shape = Shape(totalTokens, hiddenSize);
    auto residual1 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    residualAdd1.queueExecute(task, residual1, {inputFlat, attnOutFlat});

    auto normed2 = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    postAttnNorm.queueExecute(task, normed2, residual1);

    auto mlpOut = ctx.allocScratchTensor(elementType, Shape(totalTokens, hiddenSize));
    mlp.queueExecute(task, mlpOut, normed2);

    TensorView outputFlat = output;
    outputFlat.shape = Shape(totalTokens, hiddenSize);
    residualAdd2.queueExecute(task, outputFlat, {residual1, mlpOut});
}

// ============================================================================
// Qwen3Encoder
// ============================================================================

Qwen3Encoder::Qwen3Encoder(
    Context& ctx,
    const Qwen3EncoderConfig& config,
    ElementType elementType,
    int maxLayers,
    Qwen3WeightPrecision precision)
    : ctx(ctx), elementType(elementType), precision(precision), maxLayers(maxLayers), config(config)
{
    auto tokenTableExpr = ctx.exprBuffer(0);
    auto tokenIndicesExpr = ctx.exprBuffer(1);
    embedKernel = ctx.elementwise(
        gather(tokenTableExpr, tokenIndicesExpr, ElementType::Int32), 2)
        .type(elementType)
        .build();

    int layerCount = config.numLayers;
    if (maxLayers >= 0 && maxLayers < layerCount)
        layerCount = maxLayers;
    for (int i = 0; i < layerCount; i++)
    {
        layers.add(std::make_unique<Qwen3TransformerBlock>(
            ctx,
            elementType,
            config.hiddenSize,
            config.numHeads,
            config.numKeyValueHeads,
            config.headDim,
            config.intermediateSize,
            config.rmsNormEps,
            config.ropeTheta));
    }

    finalNorm = ctx.rmsNorm(elementType, config.hiddenSize)
                    .epsilon(config.rmsNormEps)
                    .build();
}

SlangResult Qwen3Encoder::loadParams(const WeightFile& file, const DiffusionCallbacks* callbacks)
{
    String prefix = detectQwen3WeightPrefix(file);
    printf("  Qwen3Encoder: using weight prefix '%s'\n", prefix.getBuffer());

    String embedNameStr = prefix + "embed_tokens.weight";
    tokenEmbeddingWeights = ctx.loadWeightAsTensor(
        file, embedNameStr.getBuffer(), elementType, "Qwen3TokenEmbeddingWeights");

    for (Index i = 0; i < layers.getCount(); i++)
    {
        char layerPrefix[512];
        snprintf(layerPrefix, sizeof(layerPrefix), "%slayers.%lld.", prefix.getBuffer(), (long long)i);
        if (callbacks)
            callbacks->reportProgress((int)(i + 1), (int)layers.getCount());
        SLANG_RETURN_ON_FAIL(layers[i]->loadParams(file, layerPrefix));
    }

    char finalNormPrefix[512];
    snprintf(finalNormPrefix, sizeof(finalNormPrefix), "%snorm", prefix.getBuffer());
    finalNorm.loadTorchParams(file, finalNormPrefix);

    return SLANG_OK;
}

TensorView Qwen3Encoder::allocateResultBuffer(ElementType elementType, int seqLen, int batchSize)
{
    return ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, config.hiddenSize));
}

void Qwen3Encoder::queueExecute(
    Task& task,
    TensorView output,
    TensorView tokenIds,
    int seqLen,
    int batchSize,
    int maxLayers,
    bool applyFinalNorm,
    const Qwen3HiddenStateCapture* capture)
{
    Context::ScratchScope scope(ctx);

    if (batchSize <= 0 || seqLen <= 0)
        throw Error(SLANG_E_INVALID_ARG, "Qwen3Encoder: invalid batchSize/seqLen.");
    if (tokenIds.elementType != ElementType::Int32)
        throw Error(SLANG_E_INVALID_ARG, "Qwen3Encoder: tokenIds must be Int32.");

    int totalTokens = batchSize * seqLen;

    auto hidden = ctx.allocScratchTensor(elementType, Shape(totalTokens, config.hiddenSize));

    TensorView tokenIdsFlat = tokenIds;
    tokenIdsFlat.shape = Shape(totalTokens);

    TensorView embedInputs[] = { tokenEmbeddingWeights.getView(), tokenIdsFlat };
    embedKernel.queueExecute(task, hidden, embedInputs, 2);

    TensorView current = hidden;
    current.shape = Shape(batchSize, seqLen, config.hiddenSize);

    auto layerA = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, config.hiddenSize));
    auto layerB = ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, config.hiddenSize));

    Index layerCount = layers.getCount();
    Index layersToRun = layerCount;
    if (maxLayers >= 0 && maxLayers < (int)layerCount)
        layersToRun = maxLayers;

    for (Index layerIndex = 0; layerIndex < layersToRun; layerIndex++)
    {
        TensorView next = (layerIndex % 2 == 0) ? layerA : layerB;
        layers[layerIndex]->queueExecute(task, next, current, seqLen, batchSize);
        current = next;
        if (capture && capture->layers.getCount() == capture->outputs.getCount())
        {
            for (Index i = 0; i < capture->layers.getCount(); i++)
            {
                if (capture->layers[i] == (int)layerIndex)
                {
                    ctx.blit(task, capture->outputs[i], {}, current, {}, current.shape, {});
                }
            }
        }
    }

    if (applyFinalNorm)
    {
        TensorView currentFlat = current;
        currentFlat.shape = Shape(totalTokens, config.hiddenSize);
        TensorView outputFlat = output;
        outputFlat.shape = Shape(totalTokens, config.hiddenSize);
        finalNorm.queueExecute(task, outputFlat, currentFlat);
    }
    else
    {
        ctx.copyTensor(task, output, current);
    }
}
