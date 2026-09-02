// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "flux-denoiser.h"

#include "core/slang-io.h"
#include "fp8-weight-utils.h"
#include "json.h"

#include <math.h>
#include <string.h>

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
    if (v.getKind() == JSONValue::Kind::Null)
        return false;
    out = (int)container->asInteger(v);
    return true;
}

static bool tryGetFloat(JSONContainer* container, JSONValue root, const char* key, float& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid())
        return false;
    if (v.getKind() == JSONValue::Kind::Null)
        return false;
    out = (float)container->asFloat(v);
    return true;
}

static bool tryGetIntArray(
    JSONContainer* container,
    JSONValue root,
    const char* key,
    List<int>& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid() || v.getKind() != JSONValue::Kind::Array)
        return false;
    out.clear();
    for (const auto& elem : container->getArray(v))
    {
        out.add((int)container->asInteger(elem));
    }
    return out.getCount() > 0;
}

SlangResult loadFlux2DenoiserConfig(const String& path, Flux2DenoiserConfig& outConfig)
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

    Flux2DenoiserConfig cfg = {};
    if (!tryGetInt(container, root, "in_channels", cfg.inChannels))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "num_layers", cfg.numLayers))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "num_single_layers", cfg.numSingleLayers))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "num_attention_heads", cfg.numHeads))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "attention_head_dim", cfg.headDim))
        return SLANG_FAIL;
    if (!tryGetInt(container, root, "joint_attention_dim", cfg.jointAttentionDim))
        return SLANG_FAIL;

    if (!tryGetInt(container, root, "out_channels", cfg.outChannels))
        cfg.outChannels = cfg.inChannels;

    if (!tryGetFloat(container, root, "mlp_ratio", cfg.mlpRatio))
        cfg.mlpRatio = 3.0f;
    if (!tryGetFloat(container, root, "eps", cfg.rmsNormEps))
        cfg.rmsNormEps = 1e-6f;
    if (!tryGetFloat(container, root, "rope_theta", cfg.ropeTheta))
        cfg.ropeTheta = 2000.0f;
    if (!tryGetInt(container, root, "timestep_guidance_channels", cfg.timestepChannels))
        cfg.timestepChannels = 256;

    // RoPE coordinate rescaling reference (optional, 0 = disabled).
    if (!tryGetInt(container, root, "rope_coord_reference_seq_len", cfg.ropeCoordReferenceSeqLen))
        cfg.ropeCoordReferenceSeqLen = 0;

    List<int> ropeAxes;
    if (tryGetIntArray(container, root, "axes_dims_rope", ropeAxes) && ropeAxes.getCount() == 4)
    {
        int sum = 0;
        for (Index i = 0; i < 4; ++i)
        {
            cfg.ropeAxesDims[i] = ropeAxes[i];
            sum += ropeAxes[i];
        }
        if (sum != cfg.headDim)
        {
            cfg.ropeAxesDims[0] = cfg.ropeAxesDims[1] = cfg.ropeAxesDims[2] = cfg.ropeAxesDims[3] =
                0;
        }
    }
    else if ((cfg.headDim % 4) == 0)
    {
        int axisDim = cfg.headDim / 4;
        cfg.ropeAxesDims[0] = axisDim;
        cfg.ropeAxesDims[1] = axisDim;
        cfg.ropeAxesDims[2] = axisDim;
        cfg.ropeAxesDims[3] = axisDim;
    }

    cfg.innerDim = cfg.numHeads * cfg.headDim;
    outConfig = cfg;
    return SLANG_OK;
}

// ============================================================================
// Internal helpers
// ============================================================================

namespace
{

static void initLayerNormNoAffine(Context& ctx, Kernel& norm, int numFeatures)
{
    List<float> gamma;
    gamma.setCount(numFeatures);
    List<float> beta;
    beta.setCount(numFeatures);
    for (int i = 0; i < numFeatures; ++i)
    {
        gamma[i] = 1.0f;
        beta[i] = 0.0f;
    }
    auto gammaTensor = ctx.createTensor(
        ElementType::Float32, Shape(numFeatures),
        gamma.getBuffer(), numFeatures * sizeof(float), "layernorm_gamma");
    auto betaTensor = ctx.createTensor(
        ElementType::Float32, Shape(numFeatures),
        beta.getBuffer(), numFeatures * sizeof(float), "layernorm_beta");

    WeightTensorViewBinding bindings[] = {
        {ParameterName::Gamma, gammaTensor.getView(), 0.0f},
        {ParameterName::Beta, betaTensor.getView(), 0.0f},
    };
    norm.loadParamFromTensorView(bindings, 2);
}

static void readFp8Scales(
    const WeightFile& file,
    const char* weightName,
    float& inputScale,
    float& weightScale)
{
    inputScale = 1.0f;
    weightScale = 1.0f;
    String base(weightName);
    Index lastDot = base.lastIndexOf('.');
    if (lastDot < 0)
        return;
    String prefix = base.subString(0, lastDot);
    inputScale  = file.readScalar<float>((prefix + ".input_scale").getBuffer(), 1.0f);
    weightScale = file.readScalar<float>((prefix + ".weight_scale").getBuffer(), 1.0f);
}

static SlangResult loadParallelWeightsFromFused(
    Context& ctx,
    Kernel& kernel,
    const WeightFile& file,
    ElementType weightElementType,
    int inputVectorLength,
    int outputVectorLength,
    int numPartitions,
    const char* weightName,
    const char* label)
{
    WeightInfo info;
    if (!file.getWeightInfo(weightName, &info))
        return SLANG_E_NOT_FOUND;
    if (info.shape.getRank() != 2 || info.shape[1] != inputVectorLength ||
        info.shape[0] != outputVectorLength * numPartitions)
    {
        return SLANG_E_INVALID_ARG;
    }

    // Upload fused weights to GPU
    auto fusedGpu = ctx.createTensor(
        info.elementType, info.shape, info.data, info.dataSize, "fused_src");

    // Destination: [inputVectorLength, outputVectorLength * numPartitions] (transposed layout)
    Shape destShape(inputVectorLength, outputVectorLength * numPartitions);
    auto destGpu = ctx.createTensor(weightElementType, destShape, nullptr, 0, label);

    auto task = ctx.createTask();
    for (int i = 0; i < numPartitions; ++i)
    {
        ctx.blit(
            task,
            destGpu,
            {0, i * outputVectorLength},
            fusedGpu,
            {i * outputVectorLength, 0},
            Shape(outputVectorLength, inputVectorLength),
            {1, 0},
            true);
    }
    task.execute();

    // Build bindings: weight + optional FP8 scales
    List<WeightTensorViewBinding> bindings;
    bindings.add({ParameterName::Weight, destGpu.getView(), 0.0f});

    if (isFp8ElementType(weightElementType))
    {
        float inputScale, weightScale;
        readFp8Scales(file, weightName, inputScale, weightScale);
        WeightTensorViewBinding isBinding;
        isBinding.role = ParameterName::InputScale;
        isBinding.view = {};
        isBinding.constantValue = inputScale;
        bindings.add(isBinding);
        WeightTensorViewBinding wsBinding;
        wsBinding.role = ParameterName::WeightScale;
        wsBinding.view = {};
        wsBinding.constantValue = weightScale;
        bindings.add(wsBinding);
    }

    kernel.loadParamFromTensorView(bindings.getBuffer(), (uint32_t)bindings.getCount());
    return SLANG_OK;
}

static SlangResult loadSingleBlockLinear1(
    Context& ctx,
    const WeightFile& file,
    ElementType weightElementType,
    int innerDim,
    int mlpHiddenDim,
    Kernel& qkvKernel,
    Kernel& mlpKernel,
    const char* weightName)
{
    WeightInfo info;
    if (!file.getWeightInfo(weightName, &info))
        return SLANG_E_NOT_FOUND;
    if (info.shape.getRank() != 2 || info.shape[1] != innerDim ||
        info.shape[0] != innerDim * 9)
    {
        return SLANG_E_INVALID_ARG;
    }

    // Upload entire fused weight to GPU
    auto fusedGpu =
        ctx.createTensor(info.elementType, info.shape, info.data, info.dataSize, "single_fused");

    // QKV: rows [0, 3*innerDim), 3 partitions of innerDim each
    Shape qkvDestShape(innerDim, innerDim * 3);
    auto qkvDest = ctx.createTensor(weightElementType, qkvDestShape, nullptr, 0, "single_qkv");

    auto task = ctx.createTask();
    for (int i = 0; i < 3; ++i)
    {
        ctx.blit(
            task,
            qkvDest,
            {0, i * innerDim},
            fusedGpu,
            {i * innerDim, 0},
            Shape(innerDim, innerDim),
            {1, 0},
            true);
    }

    // MLP: rows [3*innerDim, 9*innerDim), 2 partitions of mlpHiddenDim each
    Shape mlpDestShape(innerDim, mlpHiddenDim * 2);
    auto mlpDest = ctx.createTensor(weightElementType, mlpDestShape, nullptr, 0, "single_mlp");
    for (int i = 0; i < 2; ++i)
    {
        ctx.blit(
            task,
            mlpDest,
            {0, i * mlpHiddenDim},
            fusedGpu,
            {3 * innerDim + i * mlpHiddenDim, 0},
            Shape(mlpHiddenDim, innerDim),
            {1, 0},
            true);
    }
    task.execute();

    // Bind to kernels
    List<WeightTensorViewBinding> qkvBindings;
    qkvBindings.add({ParameterName::Weight, qkvDest.getView(), 0.0f});
    List<WeightTensorViewBinding> mlpBindings;
    mlpBindings.add({ParameterName::Weight, mlpDest.getView(), 0.0f});

    if (isFp8ElementType(weightElementType))
    {
        float inputScale, weightScale;
        readFp8Scales(file, weightName, inputScale, weightScale);
        WeightTensorViewBinding isBinding;
        isBinding.role = ParameterName::InputScale;
        isBinding.view = {};
        isBinding.constantValue = inputScale;
        WeightTensorViewBinding wsBinding;
        wsBinding.role = ParameterName::WeightScale;
        wsBinding.view = {};
        wsBinding.constantValue = weightScale;
        qkvBindings.add(isBinding);
        qkvBindings.add(wsBinding);
        mlpBindings.add(isBinding);
        mlpBindings.add(wsBinding);
    }

    qkvKernel.loadParamFromTensorView(qkvBindings.getBuffer(), (uint32_t)qkvBindings.getCount());
    mlpKernel.loadParamFromTensorView(mlpBindings.getBuffer(), (uint32_t)mlpBindings.getCount());

    return SLANG_OK;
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

static float computeEndpointPreservingRopeScale(int seqLenAxis, int referenceSeqLen)
{
    if (seqLenAxis <= 1 || referenceSeqLen <= 1)
        return 1.0f;

    // Disable scaling when the axis dimension is half or less of the reference
    // (e.g. 512x512 at ref 1024).  The ~2x coordinate stretch degrades quality
    // more than raw integer positions at these lower resolutions.
    if (seqLenAxis * 2 <= referenceSeqLen)
        return 1.0f;

    // Map [0, seqLenAxis-1] -> [0, referenceSeqLen-1].
    return (float)(referenceSeqLen - 1) / (float)(seqLenAxis - 1);
}

} // namespace

// ============================================================================
// Flux2JointAttention
// ============================================================================

Flux2JointAttention::Flux2JointAttention(
    Context& ctx,
    ElementType elementType,
    int numHeads,
    int headDim,
    Kernel* flashAttn,
    Expr attnQExpr,
    Expr attnKExpr,
    Expr attnVExpr,
    float ropeTheta,
    const int ropeAxesDims[4],
    int ropeCoordReferenceSeqLen)
    : ctx(ctx)
    , elementType(elementType)
    , numHeads(numHeads)
    , headDim(headDim)
    , flashAttn(flashAttn)
    , attnQExpr(attnQExpr)
    , attnKExpr(attnKExpr)
    , attnVExpr(attnVExpr)
    , ropeTheta(ropeTheta)
    , ropeCoordReferenceSeqLen(ropeCoordReferenceSeqLen)
{
    for (int i = 0; i < 4; ++i)
        this->ropeAxesDims[i] = ropeAxesDims[i];

    // Create RoPE kernel with OffsetSink so it can write directly into combined Q/K tensors.
    // The offset value is a uniformConstant bound per queueExecute call.
    ropeOffsetExpr = ctx.exprUniformConstant(0);
    auto baseSink = ctx.sinkBuffer(elementType);
    auto oSink = ctx.sinkOffset(baseSink, /*dimIndex=*/2, ropeOffsetExpr, 0);
    ropeKernel = ctx.rope(elementType, headDim).sinkExpr(oSink).build();
}

void Flux2JointAttention::queueExecute(
    Task& task,
    TensorView combinedAttnOut,
    TensorView combinedQ,
    TensorView combinedK,
    TensorView combinedV,
    int txtSeqLen,
    int imgSeqLenX,
    int imgSeqLenY,
    int refSeqLenX,
    int refSeqLenY,
    float refTCoord)
{
    int batchSize = combinedQ.shape[0];
    int totalSeq = combinedQ.shape[2];
    int imgSeqLen = totalSeq - txtSeqLen;
    int outputImgSeqLen = imgSeqLenX * imgSeqLenY;
    int refSeqLen = (refSeqLenX > 0 && refSeqLenY > 0) ? refSeqLenX * refSeqLenY : 0;

    // Allocate combined Q/K tensors for post-RoPE output [B, H, totalSeq, headDim]
    auto qCombined = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "ja_q_combined");
    auto kCombined = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "ja_k_combined");

    // Compute RoPE coordinate scales for 2D image tokens.
    float ropeScaleX = 1.0f;
    float ropeScaleY = 1.0f;
    if (ropeCoordReferenceSeqLen > 0)
    {
        ropeScaleX = computeEndpointPreservingRopeScale(imgSeqLenX, ropeCoordReferenceSeqLen);
        ropeScaleY = computeEndpointPreservingRopeScale(imgSeqLenY, ropeCoordReferenceSeqLen);
    }

    // Compute RoPE coordinate scales for reference image tokens.
    float refRopeScaleX = 1.0f;
    float refRopeScaleY = 1.0f;
    if (ropeCoordReferenceSeqLen > 0 && refSeqLen > 0)
    {
        refRopeScaleX = computeEndpointPreservingRopeScale(refSeqLenX, ropeCoordReferenceSeqLen);
        refRopeScaleY = computeEndpointPreservingRopeScale(refSeqLenY, ropeCoordReferenceSeqLen);
    }

    auto runRope = [&](TensorView destCombined,
                       TensorView srcCombined,
                       uint32_t seqLenX,
                       uint32_t seqLenY,
                       int seqOffset,
                       float tCoord = 0.0f,
                       float scaleXOverride = -1.0f,
                       float scaleYOverride = -1.0f)
    {
        float scaleX = (scaleXOverride >= 0.0f) ? scaleXOverride
                        : (seqLenY > 1)         ? ropeScaleX
                                                 : 1.0f;
        float scaleY = (scaleYOverride >= 0.0f) ? scaleYOverride
                        : (seqLenY > 1)         ? ropeScaleY
                                                 : 1.0f;

        // NTK-aware theta adjustment: when coordinate scaling stretches inter-token
        // spacing, increase theta so that high-frequency RoPE components (which encode
        // local detail) remain close to their training-time values.  Low-frequency
        // components (global structure) are still mapped to the full training range
        // via the coordinate scale.
        // Formula: theta_eff = theta * avgScale^(d/(d-2)), where d is the per-axis
        // RoPE dimension.  At the highest-frequency pair this almost exactly cancels
        // the coordinate scale, preserving adjacent-token angular distance.
        float effectiveTheta = ropeTheta;
        if (seqLenY > 1 && ropeCoordReferenceSeqLen > 0 && ropeAxesDims[1] > 2)
        {
            float avgScale = sqrtf(scaleX * scaleY);
            float d = (float)ropeAxesDims[1];
            effectiveTheta = ropeTheta * powf(avgScale, d / (d - 2.0f));
        }

        float uniformConsts[] = {(float)seqOffset};
        RopeDynParams params{};
        params.seqLen = seqLenX;
        params.headDim = headDim;
        params.numHeads = numHeads;
        params.theta = effectiveTheta;
        params.seqLenY = seqLenY;
        params.axisDim0 = ropeAxesDims[0];
        params.axisDim1 = ropeAxesDims[1];
        params.axisDim2 = ropeAxesDims[2];
        params.axisDim3 = ropeAxesDims[3];
        params.useInterleaved = true;
        params.startPos = seqOffset;
        params.srcSeqStride = totalSeq;
        params.coordScaleX = scaleX;
        params.coordScaleY = scaleY;
        params.tCoord = tCoord;
        TensorView inputs[] = {srcCombined};
        ropeKernel.queueExecute(task, destCombined, inputs, 1, uniformConsts, 1, &params);
    };

    // Text tokens (1D RoPE, T=0)
    runRope(qCombined, combinedQ, txtSeqLen, 1, 0);
    runRope(kCombined, combinedK, txtSeqLen, 1, 0);
    // Output image tokens (2D RoPE, T=0)
    runRope(qCombined, combinedQ, imgSeqLenX, imgSeqLenY, txtSeqLen);
    runRope(kCombined, combinedK, imgSeqLenX, imgSeqLenY, txtSeqLen);
    // Reference image tokens (2D RoPE, T=refTCoord)
    if (refSeqLen > 0)
    {
        int refOffset = txtSeqLen + outputImgSeqLen;
        runRope(
            qCombined,
            combinedQ,
            refSeqLenX,
            refSeqLenY,
            refOffset,
            refTCoord,
            refRopeScaleX,
            refRopeScaleY);
        runRope(
            kCombined,
            combinedK,
            refSeqLenX,
            refSeqLenY,
            refOffset,
            refTCoord,
            refRopeScaleX,
            refRopeScaleY);
    }

    // Flash attention writes directly into combinedAttnOut.
    int innerDim = numHeads * headDim;
    float scale = 1.0f / sqrtf((float)headDim);
    TensorView attnOutView = combinedAttnOut;
    if (combinedAttnOut.shape.getRank() != 4)
        attnOutView.shape = Shape(batchSize, totalSeq, numHeads, headDim);
    {
        FlashAttentionDynParams attnParams{};
        attnParams.seqLenQ = totalSeq;
        attnParams.seqLenKV = totalSeq;
        attnParams.numHeadsQ = numHeads;
        attnParams.numHeadsKV = numHeads;
        attnParams.batchSize = batchSize;
        attnParams.scale = scale;
        attnParams.isCausal = false;
        TensorView faInputs[] = {qCombined, kCombined, combinedV};
        flashAttn->queueExecute(task, attnOutView, faInputs, 3, nullptr, 0, &attnParams);
    }

    // Capture split portions for debugging (using buffer-offset views, no extra blits).
    TensorView txtAttnView = combinedAttnOut;
    txtAttnView.shape = Shape(batchSize, txtSeqLen, numHeads, headDim);

    TensorView imgAttnView = combinedAttnOut;
    imgAttnView.shape = Shape(batchSize, imgSeqLen, numHeads, headDim);
    imgAttnView.bufferView.offset +=
        (size_t)txtSeqLen * (size_t)innerDim * getElementTypeSize(elementType);
}

void Flux2JointAttention::queueExecuteSplit(
    Task& task,
    TensorView combinedAttnOut,
    TensorView imgQ,
    TensorView imgK,
    TensorView imgV,
    TensorView txtQ,
    TensorView txtK,
    TensorView txtV,
    int imgSeqLenX,
    int imgSeqLenY,
    int refSeqLenX,
    int refSeqLenY,
    float refTCoord)
{
    int batchSize = imgQ.shape[0];
    int imgSeqLen = imgQ.shape[2];
    int txtSeqLen = txtQ.shape[2];
    int totalSeq = txtSeqLen + imgSeqLen;
    int outputImgSeqLen = imgSeqLenX * imgSeqLenY;
    int refSeqLen = (refSeqLenX > 0 && refSeqLenY > 0) ? refSeqLenX * refSeqLenY : 0;

    // --- RoPE: read from separate img/txt Q/K, write to combined post-RoPE Q/K ---
    auto qCombined = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "ja_q_combined");
    auto kCombined = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "ja_k_combined");

    // Compute RoPE coordinate scales for 2D image tokens.
    float ropeScaleX = 1.0f;
    float ropeScaleY = 1.0f;
    if (ropeCoordReferenceSeqLen > 0)
    {
        ropeScaleX = computeEndpointPreservingRopeScale(imgSeqLenX, ropeCoordReferenceSeqLen);
        ropeScaleY = computeEndpointPreservingRopeScale(imgSeqLenY, ropeCoordReferenceSeqLen);
    }

    // Compute RoPE coordinate scales for reference image tokens.
    float refRopeScaleX = 1.0f;
    float refRopeScaleY = 1.0f;
    if (ropeCoordReferenceSeqLen > 0 && refSeqLen > 0)
    {
        refRopeScaleX = computeEndpointPreservingRopeScale(refSeqLenX, ropeCoordReferenceSeqLen);
        refRopeScaleY = computeEndpointPreservingRopeScale(refSeqLenY, ropeCoordReferenceSeqLen);
    }

    auto runRopeSplit = [&](TensorView destCombined,
                            TensorView src,
                            uint32_t seqLenX,
                            uint32_t seqLenY,
                            int destSeqOffset,
                            int srcSeqOffset = 0,
                            int srcSeqStride = 0,
                            float tCoord = 0.0f,
                            float scaleXOverride = -1.0f,
                            float scaleYOverride = -1.0f)
    {
        float scaleX = (scaleXOverride >= 0.0f) ? scaleXOverride
                        : (seqLenY > 1)         ? ropeScaleX
                                                 : 1.0f;
        float scaleY = (scaleYOverride >= 0.0f) ? scaleYOverride
                        : (seqLenY > 1)         ? ropeScaleY
                                                 : 1.0f;

        // NTK-aware theta adjustment (see runRope above for explanation).
        float effectiveTheta = ropeTheta;
        if (seqLenY > 1 && ropeCoordReferenceSeqLen > 0 && ropeAxesDims[1] > 2)
        {
            float avgScale = sqrtf(scaleX * scaleY);
            float d = (float)ropeAxesDims[1];
            effectiveTheta = ropeTheta * powf(avgScale, d / (d - 2.0f));
        }

        float uniformConsts[] = {(float)destSeqOffset};
        RopeDynParams params{};
        params.seqLen = seqLenX;
        params.headDim = headDim;
        params.numHeads = numHeads;
        params.theta = effectiveTheta;
        params.seqLenY = seqLenY;
        params.axisDim0 = ropeAxesDims[0];
        params.axisDim1 = ropeAxesDims[1];
        params.axisDim2 = ropeAxesDims[2];
        params.axisDim3 = ropeAxesDims[3];
        params.useInterleaved = true;
        params.startPos = srcSeqOffset;
        params.srcSeqStride = srcSeqStride;
        params.coordScaleX = scaleX;
        params.coordScaleY = scaleY;
        params.tCoord = tCoord;
        TensorView inputs[] = {src};
        ropeKernel.queueExecute(task, destCombined, inputs, 1, uniformConsts, 1, &params);
    };

    // Q: txt (1D RoPE, T=0) then output img (2D RoPE, T=0)
    // When ref tokens are present, imgQ contains [output | ref] tokens, so we must
    // pass the full imgSeqLen as srcSeqStride so the kernel computes correct offsets.
    int imgStride = (refSeqLen > 0) ? imgSeqLen : 0; // 0 = auto (= processedSeqLen)
    runRopeSplit(qCombined, txtQ, txtSeqLen, 1, 0);
    runRopeSplit(qCombined, imgQ, imgSeqLenX, imgSeqLenY, txtSeqLen, 0, imgStride);
    // K: txt (1D RoPE, T=0) then output img (2D RoPE, T=0)
    runRopeSplit(kCombined, txtK, txtSeqLen, 1, 0);
    runRopeSplit(kCombined, imgK, imgSeqLenX, imgSeqLenY, txtSeqLen, 0, imgStride);

    // Reference image tokens (2D RoPE, T=refTCoord) — read from imgQ/K at offset
    if (refSeqLen > 0)
    {
        int destOffset = txtSeqLen + outputImgSeqLen;
        runRopeSplit(
            qCombined,
            imgQ,
            refSeqLenX,
            refSeqLenY,
            destOffset,
            outputImgSeqLen,
            imgSeqLen, // srcSeqStride: full img tensor stride
            refTCoord,
            refRopeScaleX,
            refRopeScaleY);
        runRopeSplit(
            kCombined,
            imgK,
            refSeqLenX,
            refSeqLenY,
            destOffset,
            outputImgSeqLen,
            imgSeqLen, // srcSeqStride: full img tensor stride
            refTCoord,
            refRopeScaleX,
            refRopeScaleY);
    }

    // --- V: combine via blit (flash attention needs contiguous combined V) ---
    auto combinedV = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "ja_split_v");

    ctx.blit(task, combinedV, {0, 0, 0, 0}, txtV, {0, 0, 0, 0}, txtV.shape, {}, true);
    ctx.blit(
        task,
        combinedV,
        {0, 0, txtSeqLen, 0},
        imgV,
        {0, 0, 0, 0},
        imgV.shape,
        {},
        true);

    // --- Flash attention on combined post-RoPE Q/K and combined V ---
    int innerDim = numHeads * headDim;
    float scale = 1.0f / sqrtf((float)headDim);
    TensorView attnOutView = combinedAttnOut;
    attnOutView.shape = Shape(batchSize, totalSeq, numHeads, headDim);
    {
        FlashAttentionDynParams attnParams{};
        attnParams.seqLenQ = totalSeq;
        attnParams.seqLenKV = totalSeq;
        attnParams.numHeadsQ = numHeads;
        attnParams.numHeadsKV = numHeads;
        attnParams.batchSize = batchSize;
        attnParams.scale = scale;
        attnParams.isCausal = false;
        TensorView faInputs[] = {qCombined, kCombined, combinedV};
        flashAttn->queueExecute(task, attnOutView, faInputs, 3, nullptr, 0, &attnParams);
    }
}

// ============================================================================
// Flux2DoubleBlock
// ============================================================================

Flux2DoubleBlock::Flux2DoubleBlock(
    Context& ctx,
    ElementType elementType,
    int innerDim,
    int numHeads,
    int headDim,
    int mlpHiddenDim,
    float eps)
    : ctx(ctx)
    , elementType(elementType)
    , innerDim(innerDim)
    , numHeads(numHeads)
    , headDim(headDim)
    , mlpHiddenDim(mlpHiddenDim)
    , imgQkNorm(ctx, elementType, headDim, eps)
    , txtQkNorm(ctx, elementType, headDim, eps)
{
    imgNorm1 = ctx.layerNorm(elementType, innerDim).epsilon(eps).build();
    imgNorm2 = ctx.layerNorm(elementType, innerDim).epsilon(eps).build();
    txtNorm1 = ctx.layerNorm(elementType, innerDim).epsilon(eps).build();
    txtNorm2 = ctx.layerNorm(elementType, innerDim).epsilon(eps).build();
    initLayerNormNoAffine(ctx, imgNorm1, innerDim);
    initLayerNormNoAffine(ctx, imgNorm2, innerDim);
    initLayerNormNoAffine(ctx, txtNorm1, innerDim);
    initLayerNormNoAffine(ctx, txtNorm2, innerDim);
}

void Flux2DoubleBlock::createLinearLayers(const WeightFile& file, const char* prefix)
{
    char imgQkvName[512], imgProjName[512], imgMlp1Name[512], imgMlp2Name[512];
    char txtQkvName[512], txtProjName[512], txtMlp1Name[512], txtMlp2Name[512];
    snprintf(imgQkvName, sizeof(imgQkvName), "%simg_attn.qkv.weight", prefix);
    snprintf(imgProjName, sizeof(imgProjName), "%simg_attn.proj.weight", prefix);
    snprintf(imgMlp1Name, sizeof(imgMlp1Name), "%simg_mlp.0.weight", prefix);
    snprintf(imgMlp2Name, sizeof(imgMlp2Name), "%simg_mlp.2.weight", prefix);
    snprintf(txtQkvName, sizeof(txtQkvName), "%stxt_attn.qkv.weight", prefix);
    snprintf(txtProjName, sizeof(txtProjName), "%stxt_attn.proj.weight", prefix);
    snprintf(txtMlp1Name, sizeof(txtMlp1Name), "%stxt_mlp.0.weight", prefix);
    snprintf(txtMlp2Name, sizeof(txtMlp2Name), "%stxt_mlp.2.weight", prefix);

    ElementType wt = getWeightElementType(file, imgQkvName, elementType);
    bool useScales = isFp8ElementType(wt);

    // --- Img stream ---
    {
        imgQkvInputExpr = ctx.exprBuffer(0);
        imgQkvShapeExpr = ctx.exprBuffer(1);
        int32_t permDims[] = {0, 1, 3, 2, 4};
        auto imgQkvSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(elementType), permDims, 5),
            imgQkvShapeExpr,
            5,
            false);
        imgQkv = ctx.parallelLinear(elementType, wt, 3)
                     .inputExpr(imgQkvInputExpr)
                     .sinkExpr(imgQkvSink)
                     .inFeatures(innerDim)
                     .outFeatures(innerDim)
                     .useScales(useScales)
                     .build();
    }

    imgProj = ctx.linear(elementType, wt)
                  .inputVectorLength(innerDim)
                  .outputVectorLength(innerDim)
                  .useScales(useScales)
                  .build();

    {
        imgMlpInputExpr = ctx.exprBuffer(0);
        imgMlpShapeExpr = ctx.exprBuffer(1);
        auto imgMlpSink =
            ctx.sinkReshape(ctx.sinkBuffer(elementType), imgMlpShapeExpr, 4, false);
        imgMlp1 = ctx.parallelLinear(elementType, wt, 2)
                      .inputExpr(imgMlpInputExpr)
                      .sinkExpr(imgMlpSink)
                      .inFeatures(innerDim)
                      .outFeatures(mlpHiddenDim)
                      .useScales(useScales)
                      .build();
    }

    imgMlp2 = ctx.linear(elementType, wt)
                  .inputVectorLength(mlpHiddenDim)
                  .outputVectorLength(innerDim)
                  .useScales(useScales)
                  .build();

    // --- Txt stream ---
    {
        txtQkvInputExpr = ctx.exprBuffer(0);
        txtQkvShapeExpr = ctx.exprBuffer(1);
        int32_t permDims[] = {0, 1, 3, 2, 4};
        auto txtQkvSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(elementType), permDims, 5),
            txtQkvShapeExpr,
            5,
            false);
        txtQkv = ctx.parallelLinear(elementType, wt, 3)
                     .inputExpr(txtQkvInputExpr)
                     .sinkExpr(txtQkvSink)
                     .inFeatures(innerDim)
                     .outFeatures(innerDim)
                     .useScales(useScales)
                     .build();
    }

    txtProj = ctx.linear(elementType, wt)
                  .inputVectorLength(innerDim)
                  .outputVectorLength(innerDim)
                  .useScales(useScales)
                  .build();

    {
        txtMlpInputExpr = ctx.exprBuffer(0);
        txtMlpShapeExpr = ctx.exprBuffer(1);
        auto txtMlpSink =
            ctx.sinkReshape(ctx.sinkBuffer(elementType), txtMlpShapeExpr, 4, false);
        txtMlp1 = ctx.parallelLinear(elementType, wt, 2)
                      .inputExpr(txtMlpInputExpr)
                      .sinkExpr(txtMlpSink)
                      .inFeatures(innerDim)
                      .outFeatures(mlpHiddenDim)
                      .useScales(useScales)
                      .build();
    }

    txtMlp2 = ctx.linear(elementType, wt)
                  .inputVectorLength(mlpHiddenDim)
                  .outputVectorLength(innerDim)
                  .useScales(useScales)
                  .build();
}

SlangResult Flux2DoubleBlock::loadParams(const WeightFile& file, const char* prefix)
{
    char imgQkvName[512], imgProjName[512], imgQNormName[512], imgKNormName[512];
    char imgMlp1Name[512], imgMlp2Name[512];
    char txtQkvName[512], txtProjName[512], txtQNormName[512], txtKNormName[512];
    char txtMlp1Name[512], txtMlp2Name[512];

    snprintf(imgQkvName, sizeof(imgQkvName), "%simg_attn.qkv.weight", prefix);
    snprintf(imgProjName, sizeof(imgProjName), "%simg_attn.proj.weight", prefix);
    snprintf(imgQNormName, sizeof(imgQNormName), "%simg_attn.norm.query_norm.scale", prefix);
    snprintf(imgKNormName, sizeof(imgKNormName), "%simg_attn.norm.key_norm.scale", prefix);
    snprintf(imgMlp1Name, sizeof(imgMlp1Name), "%simg_mlp.0.weight", prefix);
    snprintf(imgMlp2Name, sizeof(imgMlp2Name), "%simg_mlp.2.weight", prefix);

    snprintf(txtQkvName, sizeof(txtQkvName), "%stxt_attn.qkv.weight", prefix);
    snprintf(txtProjName, sizeof(txtProjName), "%stxt_attn.proj.weight", prefix);
    snprintf(txtQNormName, sizeof(txtQNormName), "%stxt_attn.norm.query_norm.scale", prefix);
    snprintf(txtKNormName, sizeof(txtKNormName), "%stxt_attn.norm.key_norm.scale", prefix);
    snprintf(txtMlp1Name, sizeof(txtMlp1Name), "%stxt_mlp.0.weight", prefix);
    snprintf(txtMlp2Name, sizeof(txtMlp2Name), "%stxt_mlp.2.weight", prefix);

    createLinearLayers(file, prefix);

    ElementType wt = getWeightElementType(file, imgQkvName, elementType);

    SLANG_RETURN_ON_FAIL(loadParallelWeightsFromFused(
        ctx, imgQkv, file, wt, innerDim, innerDim, 3, imgQkvName, "double_img_qkv"));

    char imgProjPrefix[512];
    snprintf(imgProjPrefix, sizeof(imgProjPrefix), "%simg_attn.proj", prefix);
    imgProj.loadTorchParams(file, imgProjPrefix);

    imgQkNorm.loadParams(file, imgQNormName, imgKNormName);

    SLANG_RETURN_ON_FAIL(loadParallelWeightsFromFused(
        ctx, imgMlp1, file, wt, innerDim, mlpHiddenDim, 2, imgMlp1Name, "double_img_mlp1"));

    char imgMlp2Prefix[512];
    snprintf(imgMlp2Prefix, sizeof(imgMlp2Prefix), "%simg_mlp.2", prefix);
    imgMlp2.loadTorchParams(file, imgMlp2Prefix);

    SLANG_RETURN_ON_FAIL(loadParallelWeightsFromFused(
        ctx, txtQkv, file, wt, innerDim, innerDim, 3, txtQkvName, "double_txt_qkv"));

    char txtProjPrefix[512];
    snprintf(txtProjPrefix, sizeof(txtProjPrefix), "%stxt_attn.proj", prefix);
    txtProj.loadTorchParams(file, txtProjPrefix);

    txtQkNorm.loadParams(file, txtQNormName, txtKNormName);

    SLANG_RETURN_ON_FAIL(loadParallelWeightsFromFused(
        ctx, txtMlp1, file, wt, innerDim, mlpHiddenDim, 2, txtMlp1Name, "double_txt_mlp1"));

    char txtMlp2Prefix[512];
    snprintf(txtMlp2Prefix, sizeof(txtMlp2Prefix), "%stxt_mlp.2", prefix);
    txtMlp2.loadTorchParams(file, txtMlp2Prefix);

    return SLANG_OK;
}

void Flux2DoubleBlock::queueExecute(
    Task& task,
    TensorView imgOut,
    TensorView txtOut,
    TensorView imgIn,
    TensorView txtIn,
    TensorView imgMod,
    TensorView txtMod,
    Flux2JointAttention* jointAttn,
    Flux2SharedKernels& shared,
    int imgSeqLenX,
    int imgSeqLenY,
    int refSeqLenX,
    int refSeqLenY,
    float refTCoord)
{
    Context::ScratchScope scope(ctx);

    int batchSize = imgIn.shape[0];
    int imgSeqLen = imgIn.shape[1];
    int txtSeqLen = txtIn.shape[1];

    // Extract modulation slices: [shift, scale, gate_msa, shift_mlp, scale_mlp, gate_mlp]
    auto expandMod = [&](TensorView v)
    {
        v.shape = Shape(batchSize, 1, innerDim);
        return v;
    };
    TensorView imgShiftMsa = expandMod(imgMod.slice(0, 1).squeezeFront(1));
    TensorView imgScaleMsa = expandMod(imgMod.slice(1, 1).squeezeFront(1));
    TensorView imgGateMsa = expandMod(imgMod.slice(2, 1).squeezeFront(1));
    TensorView imgShiftMlp = expandMod(imgMod.slice(3, 1).squeezeFront(1));
    TensorView imgScaleMlp = expandMod(imgMod.slice(4, 1).squeezeFront(1));
    TensorView imgGateMlp = expandMod(imgMod.slice(5, 1).squeezeFront(1));

    TensorView txtShiftMsa = expandMod(txtMod.slice(0, 1).squeezeFront(1));
    TensorView txtScaleMsa = expandMod(txtMod.slice(1, 1).squeezeFront(1));
    TensorView txtGateMsa = expandMod(txtMod.slice(2, 1).squeezeFront(1));
    TensorView txtShiftMlp = expandMod(txtMod.slice(3, 1).squeezeFront(1));
    TensorView txtScaleMlp = expandMod(txtMod.slice(4, 1).squeezeFront(1));
    TensorView txtGateMlp = expandMod(txtMod.slice(5, 1).squeezeFront(1));

    // --- Norm + modulation ---
    TensorView imgFlat = imgIn;
    imgFlat.shape = Shape(batchSize * imgSeqLen, innerDim);
    auto imgNormOut = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize * imgSeqLen, innerDim),
        "db_img_norm1");
    imgNorm1.queueExecute(task, imgNormOut, imgFlat);
    TensorView imgNorm3 = imgNormOut;
    imgNorm3.shape = Shape(batchSize, imgSeqLen, innerDim);
    auto imgMsaIn = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, imgSeqLen, innerDim),
        "db_img_msa_in");
    {
        TensorView ins[] = {imgNorm3, imgScaleMsa, imgShiftMsa};
        shared.modKernel.queueExecute(task, imgMsaIn, ins, 3);
    }

    TensorView txtFlat = txtIn;
    txtFlat.shape = Shape(batchSize * txtSeqLen, innerDim);
    auto txtNormOut = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize * txtSeqLen, innerDim),
        "db_txt_norm1");
    txtNorm1.queueExecute(task, txtNormOut, txtFlat);
    TensorView txtNorm3 = txtNormOut;
    txtNorm3.shape = Shape(batchSize, txtSeqLen, innerDim);
    auto txtMsaIn = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, txtSeqLen, innerDim),
        "db_txt_msa_in");
    {
        TensorView ins[] = {txtNorm3, txtScaleMsa, txtShiftMsa};
        shared.modKernel.queueExecute(task, txtMsaIn, ins, 3);
    }

    // --- QKV projections ---
    TensorView imgMsaFlat = imgMsaIn;
    imgMsaFlat.shape = Shape(batchSize * imgSeqLen, innerDim);
    auto imgQkvOut = ctx.allocScratchTensor(
        elementType,
        Shape(3, batchSize, numHeads, imgSeqLen, headDim),
        "db_img_qkv");
    TensorView imgQkvShape = imgQkvOut;
    imgQkvShape.shape = Shape(3, batchSize, imgSeqLen, numHeads, headDim);
    {
        TensorView ins[] = {imgMsaFlat, imgQkvShape};
        imgQkv.queueExecute(task, imgQkvOut, ins, 2);
    }
    TensorView imgQ = imgQkvOut.slice(0, 1).squeezeFront(1);
    TensorView imgK = imgQkvOut.slice(1, 1).squeezeFront(1);
    TensorView imgV = imgQkvOut.slice(2, 1).squeezeFront(1);

    TensorView txtMsaFlat = txtMsaIn;
    txtMsaFlat.shape = Shape(batchSize * txtSeqLen, innerDim);
    auto txtQkvOut = ctx.allocScratchTensor(
        elementType,
        Shape(3, batchSize, numHeads, txtSeqLen, headDim),
        "db_txt_qkv");
    TensorView txtQkvShape = txtQkvOut;
    txtQkvShape.shape = Shape(3, batchSize, txtSeqLen, numHeads, headDim);
    {
        TensorView ins[] = {txtMsaFlat, txtQkvShape};
        txtQkv.queueExecute(task, txtQkvOut, ins, 2);
    }
    TensorView txtQ = txtQkvOut.slice(0, 1).squeezeFront(1);
    TensorView txtK = txtQkvOut.slice(1, 1).squeezeFront(1);
    TensorView txtV = txtQkvOut.slice(2, 1).squeezeFront(1);

    // --- QK Norm ---
    auto imgQNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, imgSeqLen, headDim),
        "db_img_qnorm");
    auto imgKNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, imgSeqLen, headDim),
        "db_img_knorm");
    imgQkNorm.queueExecute(task, imgQNorm, imgKNorm, imgQ, imgK, batchSize, numHeads, imgSeqLen);

    auto txtQNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, txtSeqLen, headDim),
        "db_txt_qnorm");
    auto txtKNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, txtSeqLen, headDim),
        "db_txt_knorm");
    txtQkNorm.queueExecute(task, txtQNorm, txtKNorm, txtQ, txtK, batchSize, numHeads, txtSeqLen);

    // --- Joint attention (RoPE + combine + flash attn) ---
    int totalSeq = txtSeqLen + imgSeqLen;
    auto combinedAttn = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, totalSeq, innerDim),
        "db_combined_attn");
    jointAttn->queueExecuteSplit(
        task,
        combinedAttn,
        imgQNorm,
        imgKNorm,
        imgV,
        txtQNorm,
        txtKNorm,
        txtV,
        imgSeqLenX,
        imgSeqLenY,
        refSeqLenX,
        refSeqLenY,
        refTCoord);

    // --- Split combined attention output for separate img/txt projections ---
    TensorView txtAttnRaw = combinedAttn;
    txtAttnRaw.shape = Shape(batchSize, txtSeqLen, innerDim);

    TensorView imgAttnRaw = combinedAttn;
    imgAttnRaw.shape = Shape(batchSize, imgSeqLen, innerDim);
    imgAttnRaw.bufferView.offset +=
        (size_t)txtSeqLen * (size_t)innerDim * getElementTypeSize(elementType);

    // --- Attention output projection ---
    TensorView imgAttnFlat = imgAttnRaw;
    imgAttnFlat.shape = Shape(batchSize * imgSeqLen, innerDim);
    auto imgProjOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize * imgSeqLen, innerDim), "db_img_proj");
    imgProj.queueExecute(task, imgProjOut, imgAttnFlat);
    TensorView imgProjOut3 = imgProjOut;
    imgProjOut3.shape = Shape(batchSize, imgSeqLen, innerDim);

    TensorView txtAttnFlat = txtAttnRaw;
    txtAttnFlat.shape = Shape(batchSize * txtSeqLen, innerDim);
    auto txtProjOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize * txtSeqLen, innerDim), "db_txt_proj");
    txtProj.queueExecute(task, txtProjOut, txtAttnFlat);
    TensorView txtProjOut3 = txtProjOut;
    txtProjOut3.shape = Shape(batchSize, txtSeqLen, innerDim);

    // --- Gate + residual for attention ---
    auto imgAfterAttn = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, imgSeqLen, innerDim),
        "db_img_after_attn");
    {
        TensorView ins[] = {imgIn, imgProjOut3, imgGateMsa};
        shared.gateAddKernel.queueExecute(task, imgAfterAttn, ins, 3);
    }

    auto txtAfterAttn = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, txtSeqLen, innerDim),
        "db_txt_after_attn");
    {
        TensorView ins[] = {txtIn, txtProjOut3, txtGateMsa};
        shared.gateAddKernel.queueExecute(task, txtAfterAttn, ins, 3);
    }

    // --- MLP: norm + modulate + linear1 + geglu + linear2 + gate ---
    auto runMlp = [&](TensorView afterAttn,
                      TensorView out,
                      int seqLen,
                      TensorView scaleMlp,
                      TensorView shiftMlp,
                      TensorView gateMlp,
                      Kernel& norm2,
                      Kernel& mlp1Linear,
                      Kernel& mlp2Linear,
                      Expr& mlpInputExpr,
                      Expr& mlpShapeExpr,
                      const char* streamName)
    {
        TensorView aaFlat = afterAttn;
        aaFlat.shape = Shape(batchSize * seqLen, innerDim);
        auto n2 =
            ctx.allocScratchTensor(elementType, Shape(batchSize * seqLen, innerDim), "db_norm2");
        norm2.queueExecute(task, n2, aaFlat);
        TensorView n2_3 = n2;
        n2_3.shape = Shape(batchSize, seqLen, innerDim);

        auto mlpIn =
            ctx.allocScratchTensor(elementType, Shape(batchSize, seqLen, innerDim), "db_mlp_in");
        {
            TensorView ins[] = {n2_3, scaleMlp, shiftMlp};
            shared.modKernel.queueExecute(task, mlpIn, ins, 3);
        }

        TensorView mlpInFlat = mlpIn;
        mlpInFlat.shape = Shape(batchSize * seqLen, innerDim);
        auto mlp1Out = ctx.allocScratchTensor(
            elementType,
            Shape(2, batchSize, seqLen, mlpHiddenDim),
            "db_mlp1");
        TensorView mlp1Shape = mlp1Out;
        mlp1Shape.shape = Shape(2, batchSize, seqLen, mlpHiddenDim);
        {
            TensorView ins[] = {mlpInFlat, mlp1Shape};
            mlp1Linear.queueExecute(task, mlp1Out, ins, 2);
        }
        TensorView gate = mlp1Out.slice(0, 1).squeezeFront(1);
        TensorView up = mlp1Out.slice(1, 1).squeezeFront(1);

        auto hidden = ctx.allocScratchTensor(
            elementType,
            Shape(batchSize, seqLen, mlpHiddenDim),
            "db_mlp_hidden");
        {
            TensorView ins[] = {up, gate};
            shared.gegluKernel.queueExecute(task, hidden, ins, 2);
        }

        TensorView hiddenFlat = hidden;
        hiddenFlat.shape = Shape(batchSize * seqLen, mlpHiddenDim);
        auto mlp2Out =
            ctx.allocScratchTensor(elementType, Shape(batchSize * seqLen, innerDim), "db_mlp2");
        mlp2Linear.queueExecute(task, mlp2Out, hiddenFlat);
        TensorView mlp2Out3 = mlp2Out;
        mlp2Out3.shape = Shape(batchSize, seqLen, innerDim);

        {
            TensorView ins[] = {afterAttn, mlp2Out3, gateMlp};
            shared.gateAddKernel.queueExecute(task, out, ins, 3);
        }
    };

    runMlp(
        imgAfterAttn, imgOut, imgSeqLen,
        imgScaleMlp, imgShiftMlp, imgGateMlp,
        imgNorm2, imgMlp1, imgMlp2,
        imgMlpInputExpr, imgMlpShapeExpr, "img");
    runMlp(
        txtAfterAttn, txtOut, txtSeqLen,
        txtScaleMlp, txtShiftMlp, txtGateMlp,
        txtNorm2, txtMlp1, txtMlp2,
        txtMlpInputExpr, txtMlpShapeExpr, "txt");
}

// ============================================================================
// Flux2SingleBlock
// ============================================================================

Flux2SingleBlock::Flux2SingleBlock(
    Context& ctx,
    ElementType elementType,
    int innerDim,
    int numHeads,
    int headDim,
    int mlpHiddenDim,
    float eps)
    : ctx(ctx)
    , elementType(elementType)
    , innerDim(innerDim)
    , numHeads(numHeads)
    , headDim(headDim)
    , mlpHiddenDim(mlpHiddenDim)
    , qkNorm(ctx, elementType, headDim, eps)
{
    norm = ctx.layerNorm(elementType, innerDim).epsilon(eps).build();
    initLayerNormNoAffine(ctx, norm, innerDim);
}

void Flux2SingleBlock::createLinearLayers(const WeightFile& file, const char* prefix)
{
    char linear1Name[512], linear2Name[512];
    snprintf(linear1Name, sizeof(linear1Name), "%slinear1.weight", prefix);
    snprintf(linear2Name, sizeof(linear2Name), "%slinear2.weight", prefix);

    ElementType linear1Wt = getWeightElementType(file, linear1Name, elementType);
    bool linear1UseScales = isFp8ElementType(linear1Wt);

    ElementType linear2Wt = getWeightElementType(file, linear2Name, elementType);
    bool linear2UseScales = isFp8ElementType(linear2Wt);

    {
        qkvInputExpr = ctx.exprBuffer(0);
        qkvShapeExpr = ctx.exprBuffer(1);
        int32_t permDims[] = {0, 1, 3, 2, 4};
        auto qkvSink = ctx.sinkReshape(
            ctx.sinkPermute(ctx.sinkBuffer(elementType), permDims, 5),
            qkvShapeExpr,
            5,
            false);
        qkv = ctx.parallelLinear(elementType, linear1Wt, 3)
                  .inputExpr(qkvInputExpr)
                  .sinkExpr(qkvSink)
                  .inFeatures(innerDim)
                  .outFeatures(innerDim)
                  .useScales(linear1UseScales)
                  .build();
    }

    {
        mlpInputExpr = ctx.exprBuffer(0);
        mlpShapeExpr = ctx.exprBuffer(1);
        auto mlpSink = ctx.sinkReshape(ctx.sinkBuffer(elementType), mlpShapeExpr, 4, false);
        mlp1 = ctx.parallelLinear(elementType, linear1Wt, 2)
                   .inputExpr(mlpInputExpr)
                   .sinkExpr(mlpSink)
                   .inFeatures(innerDim)
                   .outFeatures(mlpHiddenDim)
                   .useScales(linear1UseScales)
                   .build();
    }

    projOut = ctx.linear(elementType, linear2Wt)
                 .inputVectorLength(innerDim + mlpHiddenDim)
                 .outputVectorLength(innerDim)
                 .useScales(linear2UseScales)
                 .build();
}

SlangResult Flux2SingleBlock::loadParams(const WeightFile& file, const char* prefix)
{
    char linear1Name[512], linear2Name[512], qNormName[512], kNormName[512];
    snprintf(linear1Name, sizeof(linear1Name), "%slinear1.weight", prefix);
    snprintf(linear2Name, sizeof(linear2Name), "%slinear2.weight", prefix);
    snprintf(qNormName, sizeof(qNormName), "%snorm.query_norm.scale", prefix);
    snprintf(kNormName, sizeof(kNormName), "%snorm.key_norm.scale", prefix);

    createLinearLayers(file, prefix);

    ElementType linear1Wt = getWeightElementType(file, linear1Name, elementType);

    SLANG_RETURN_ON_FAIL(loadSingleBlockLinear1(
        ctx, file, linear1Wt, innerDim, mlpHiddenDim, qkv, mlp1, linear1Name));

    char linear2Prefix[512];
    snprintf(linear2Prefix, sizeof(linear2Prefix), "%slinear2", prefix);
    projOut.loadTorchParams(file, linear2Prefix);

    qkNorm.loadParams(file, qNormName, kNormName);
    return SLANG_OK;
}

void Flux2SingleBlock::queueExecute(
    Task& task,
    TensorView combinedOut,
    TensorView combinedIn,
    TensorView mod,
    int txtSeqLen,
    Flux2JointAttention* jointAttn,
    Flux2SharedKernels& shared,
    int imgSeqLenX,
    int imgSeqLenY,
    int refSeqLenX,
    int refSeqLenY,
    float refTCoord)
{
    Context::ScratchScope scope(ctx);

    int batchSize = combinedIn.shape[0];
    int totalSeq = combinedIn.shape[1];
    int imgSeqLen = totalSeq - txtSeqLen;

    auto expandMod = [&](TensorView v)
    {
        v.shape = Shape(batchSize, 1, innerDim);
        return v;
    };
    TensorView shiftMsa = expandMod(mod.slice(0, 1).squeezeFront(1));
    TensorView scaleMsa = expandMod(mod.slice(1, 1).squeezeFront(1));
    TensorView gateMsa = expandMod(mod.slice(2, 1).squeezeFront(1));

    // Norm + modulation
    TensorView combinedFlat = combinedIn;
    combinedFlat.shape = Shape(batchSize * totalSeq, innerDim);
    auto normOut =
        ctx.allocScratchTensor(elementType, Shape(batchSize * totalSeq, innerDim), "sb_norm");
    norm.queueExecute(task, normOut, combinedFlat);
    TensorView normOut3 = normOut;
    normOut3.shape = Shape(batchSize, totalSeq, innerDim);

    auto msaIn =
        ctx.allocScratchTensor(elementType, Shape(batchSize, totalSeq, innerDim), "sb_msa_in");
    {
        TensorView ins[] = {normOut3, scaleMsa, shiftMsa};
        shared.modKernel.queueExecute(task, msaIn, ins, 3);
    }

    // QKV + MLP projections (fused linear1)
    TensorView msaFlat = msaIn;
    msaFlat.shape = Shape(batchSize * totalSeq, innerDim);
    auto qkvOut = ctx.allocScratchTensor(
        elementType,
        Shape(3, batchSize, numHeads, totalSeq, headDim),
        "sb_qkv");
    TensorView qkvShape = qkvOut;
    qkvShape.shape = Shape(3, batchSize, totalSeq, numHeads, headDim);
    {
        TensorView ins[] = {msaFlat, qkvShape};
        qkv.queueExecute(task, qkvOut, ins, 2);
    }
    TensorView qCombined = qkvOut.slice(0, 1).squeezeFront(1);
    TensorView kCombined = qkvOut.slice(1, 1).squeezeFront(1);
    TensorView vCombined = qkvOut.slice(2, 1).squeezeFront(1);

    auto mlpOut = ctx.allocScratchTensor(
        elementType,
        Shape(2, batchSize, totalSeq, mlpHiddenDim),
        "sb_mlp1");
    TensorView mlpShape = mlpOut;
    mlpShape.shape = Shape(2, batchSize, totalSeq, mlpHiddenDim);
    {
        TensorView ins[] = {msaFlat, mlpShape};
        mlp1.queueExecute(task, mlpOut, ins, 2);
    }

    // QK norm
    auto qNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "sb_qnorm");
    auto kNorm = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, numHeads, totalSeq, headDim),
        "sb_knorm");
    qkNorm.queueExecute(task, qNorm, kNorm, qCombined, kCombined, batchSize, numHeads, totalSeq);

    // Pre-allocate combined buffer for attn + MLP output.
    auto attnCombined = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, totalSeq, innerDim + mlpHiddenDim),
        "sb_attn_combined");

    // Joint attention: writes directly to attnCombined columns [0, innerDim).
    {
        int combinedLastDim = innerDim + mlpHiddenDim;
        TensorView attnDest = attnCombined;
        attnDest.shape = Shape(batchSize, totalSeq, combinedLastDim / headDim, headDim);
        jointAttn->queueExecute(
            task,
            attnDest,
            qNorm,
            kNorm,
            vCombined,
            txtSeqLen,
            imgSeqLenX,
            imgSeqLenY,
            refSeqLenX,
            refSeqLenY,
            refTCoord);
    }

    // MLP activation: GeGLU writes directly to attnCombined columns [innerDim, total).
    TensorView mlpGate = mlpOut.slice(0, 1).squeezeFront(1);
    TensorView mlpUp = mlpOut.slice(1, 1).squeezeFront(1);
    {
        TensorView mlpDest = attnCombined.offsetLastDim(innerDim);
        TensorView ins[] = {mlpUp, mlpGate};
        shared.gegluSinkKernel.queueExecute(task, mlpDest, ins, 2);
    }

    TensorView attnCombinedFlat = attnCombined;
    attnCombinedFlat.shape = Shape(batchSize * totalSeq, innerDim + mlpHiddenDim);
    auto proj =
        ctx.allocScratchTensor(elementType, Shape(batchSize * totalSeq, innerDim), "sb_proj");
    projOut.queueExecute(task, proj, attnCombinedFlat);
    TensorView proj3 = proj;
    proj3.shape = Shape(batchSize, totalSeq, innerDim);

    // Gate + residual -> write directly to caller's combinedOut
    {
        TensorView ins[] = {combinedIn, proj3, gateMsa};
        shared.gateAddKernel.queueExecute(task, combinedOut, ins, 3);
    }
}

// ============================================================================
// Flux2Denoiser
// ============================================================================

Flux2Denoiser::Flux2Denoiser(
    Context& ctx,
    const Flux2DenoiserConfig& config,
    ElementType elementType,
    WeightPrecision precision)
    : ctx(ctx), externalElementType(elementType), precision(precision), config(config)
{
    // Internal activation type.
    this->elementType = elementType;
    elementType = this->elementType;
    if (config.innerDim <= 0)
        this->config.innerDim = config.numHeads * config.headDim;

    int innerDim = this->config.innerDim;
    int mlpHiddenDim = (int)roundf((float)innerDim * this->config.mlpRatio);

    // Sinusoidal time embedding (GPU-based)
    ElementType timeComputeType = elementType;
    if (timeComputeType == ElementType::BFloat16 || timeComputeType == ElementType::Float16)
        timeComputeType = ElementType::Float32;
    timeEmbedKernel = ctx.sinusoidalEmbedding(timeComputeType, this->config.timestepChannels)
                          .maxPeriod(10000.0f)
                          .flipSinToCos(true)
                          .build();

    // Final output
    finalNorm =
        ctx.layerNorm(elementType, innerDim).epsilon(this->config.rmsNormEps).build();
    initLayerNormNoAffine(ctx, finalNorm, innerDim);

    // Flash attention
    int32_t attnOutPermDims[] = {0, 2, 1, 3};
    auto attnOutSink = ctx.sinkPermute(ctx.sinkBuffer(elementType), attnOutPermDims, 4);
    flashAttn = ctx.flashAttention(elementType, this->config.headDim, this->config.numHeads)
                    .sinkExpr(attnOutSink)
                    .build();

    // Joint attention (shared by all blocks, owns its own RoPE with OffsetSink)
    attnQExpr = ctx.exprBuffer(0);
    attnKExpr = ctx.exprBuffer(1);
    attnVExpr = ctx.exprBuffer(2);
    jointAttn = std::make_unique<Flux2JointAttention>(
        ctx,
        elementType,
        this->config.numHeads,
        this->config.headDim,
        &flashAttn,
        attnQExpr,
        attnKExpr,
        attnVExpr,
        this->config.ropeTheta,
        this->config.ropeAxesDims,
        this->config.ropeCoordReferenceSeqLen);

    // Shared elementwise kernels
    shared.modInputExpr = ctx.exprBuffer(0);
    shared.modScaleExpr = ctx.exprBuffer(1);
    shared.modShiftExpr = ctx.exprBuffer(2);
    shared.modKernel = ctx.elementwise(
        shared.modInputExpr * (1.0f + broadcast(shared.modScaleExpr, shared.modInputExpr)) +
            broadcast(shared.modShiftExpr, shared.modInputExpr),
        3).type(elementType).build();

    shared.gateBaseExpr = ctx.exprBuffer(0);
    shared.gateUpdateExpr = ctx.exprBuffer(1);
    shared.gateExpr = ctx.exprBuffer(2);
    shared.gateAddKernel = ctx.elementwise(
        shared.gateBaseExpr +
            broadcast(shared.gateExpr, shared.gateBaseExpr) * shared.gateUpdateExpr,
        3).type(elementType).build();

    shared.gegluUpExpr = ctx.exprBuffer(0);
    shared.gegluGateExpr = ctx.exprBuffer(1);
    shared.gegluKernel = ctx.elementwise(
        silu(shared.gegluGateExpr) * shared.gegluUpExpr, 3).type(elementType).build();
    shared.gegluSinkKernel = ctx.elementwise(
        silu(shared.gegluGateExpr) * shared.gegluUpExpr, 3)
        .type(elementType)
        .sinkExpr(ctx.sinkSubregion(-1, elementType))
        .build();

    // Blocks
    doubleBlocks.setCount(this->config.numLayers);
    for (Index i = 0; i < doubleBlocks.getCount(); ++i)
        doubleBlocks[i] = std::make_unique<Flux2DoubleBlock>(
            ctx,
            elementType,
            innerDim,
            this->config.numHeads,
            this->config.headDim,
            mlpHiddenDim,
            this->config.rmsNormEps);

    singleBlocks.setCount(this->config.numSingleLayers);
    for (Index i = 0; i < singleBlocks.getCount(); ++i)
        singleBlocks[i] = std::make_unique<Flux2SingleBlock>(
            ctx,
            elementType,
            innerDim,
            this->config.numHeads,
            this->config.headDim,
            mlpHiddenDim,
            this->config.rmsNormEps);
}

void Flux2Denoiser::createLinearLayers(const WeightFile& file)
{
    int innerDim = config.innerDim;
    ElementType timeDataType = elementType;

    auto createLinear = [&](Kernel& kernel,
                            const char* name,
                            ElementType inType,
                            int inDim,
                            int outDim,
                            bool useSiluInput = false)
    {
        ElementType wt = getWeightElementType(file, name, elementType);
        bool useScales = isFp8ElementType(wt);
        auto builder = ctx.linear(inType, wt)
                           .inputVectorLength(inDim)
                           .outputVectorLength(outDim)
                           .useScales(useScales);
        if (useSiluInput)
            builder.inputExpr(silu(ctx.exprBuffer(0)));
        kernel = builder.build();
    };

    auto createParallelMod = [&](Kernel& kernel, const char* name, int partitions)
    {
        ElementType wt = getWeightElementType(file, name, elementType);
        bool useScales = isFp8ElementType(wt);
        kernel = ctx.parallelLinear(timeDataType, wt, partitions)
                     .inputExpr(silu(ctx.exprBuffer(0)))
                     .inFeatures(innerDim)
                     .outFeatures(innerDim)
                     .useScales(useScales)
                     .build();
    };

    createLinear(imgIn, "img_in.weight", elementType, config.inChannels, innerDim);
    createLinear(txtIn, "txt_in.weight", elementType, config.jointAttentionDim, innerDim);
    createLinear(timeIn1, "time_in.in_layer.weight", timeDataType, config.timestepChannels, innerDim);
    createLinear(timeIn2, "time_in.out_layer.weight", timeDataType, innerDim, innerDim, true);
    createParallelMod(doubleModImg, "double_stream_modulation_img.lin.weight", 6);
    createParallelMod(doubleModTxt, "double_stream_modulation_txt.lin.weight", 6);
    createParallelMod(singleModKernel, "single_stream_modulation.lin.weight", 3);
    createParallelMod(finalModKernel, "final_layer.adaLN_modulation.1.weight", 2);
    createLinear(finalLinear, "final_layer.linear.weight", elementType, innerDim, config.outChannels);
}

SlangResult Flux2Denoiser::loadParams(const WeightFile& file, const DiffusionCallbacks* callbacks)
{
    const char* imgInName = "img_in.weight";
    const char* txtInName = "txt_in.weight";
    const char* timeIn1Name = "time_in.in_layer.weight";
    const char* timeIn2Name = "time_in.out_layer.weight";
    const char* modImgName = "double_stream_modulation_img.lin.weight";
    const char* modTxtName = "double_stream_modulation_txt.lin.weight";
    const char* modSingleName = "single_stream_modulation.lin.weight";
    const char* finalModName = "final_layer.adaLN_modulation.1.weight";
    const char* finalLinearName = "final_layer.linear.weight";

    if (!checkWeightExists(file, imgInName, "img_in"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, txtInName, "txt_in"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, timeIn1Name, "time_in.in_layer"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, timeIn2Name, "time_in.out_layer"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, modImgName, "double_stream_modulation_img"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, modTxtName, "double_stream_modulation_txt"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, modSingleName, "single_stream_modulation"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, finalModName, "final_layer.adaLN_modulation"))
        return SLANG_FAIL;
    if (!checkWeightExists(file, finalLinearName, "final_layer.linear"))
        return SLANG_FAIL;

    int innerDim = config.innerDim;

    createLinearLayers(file);

    // Load non-fused linear weights
    imgIn.loadTorchParams(file, "img_in");
    txtIn.loadTorchParams(file, "txt_in");
    timeIn1.loadTorchParams(file, "time_in.in_layer");
    timeIn2.loadTorchParams(file, "time_in.out_layer");

    auto loadMod = [&](Kernel& kernel, const char* name, int partitions) -> SlangResult
    {
        ElementType wt = getWeightElementType(file, name, elementType);
        return loadParallelWeightsFromFused(
            ctx, kernel, file, wt, innerDim, innerDim, partitions, name, name);
    };

    SLANG_RETURN_ON_FAIL(loadMod(doubleModImg, modImgName, 6));
    SLANG_RETURN_ON_FAIL(loadMod(doubleModTxt, modTxtName, 6));
    SLANG_RETURN_ON_FAIL(loadMod(singleModKernel, modSingleName, 3));
    SLANG_RETURN_ON_FAIL(loadMod(finalModKernel, finalModName, 2));
    finalLinear.loadTorchParams(file, "final_layer.linear");

    int totalBlocks = (int)(doubleBlocks.getCount() + singleBlocks.getCount());
    int blockIndex = 0;
    for (Index i = 0; i < doubleBlocks.getCount(); ++i)
    {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "double_blocks.%d.", (int)i);
        if (callbacks)
            callbacks->reportProgress(++blockIndex, totalBlocks);
        SLANG_RETURN_ON_FAIL(doubleBlocks[i]->loadParams(file, prefix));
    }
    for (Index i = 0; i < singleBlocks.getCount(); ++i)
    {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "single_blocks.%d.", (int)i);
        if (callbacks)
            callbacks->reportProgress(++blockIndex, totalBlocks);
        SLANG_RETURN_ON_FAIL(singleBlocks[i]->loadParams(file, prefix));
    }

    return SLANG_OK;
}

TensorView Flux2Denoiser::allocateResultBuffer(
    ElementType elementType,
    int batchSize,
    int imgSeqLen)
{
    return ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, imgSeqLen, config.outChannels),
        "flux2_output");
}

void Flux2Denoiser::queueExecute(
    Task& task,
    TensorView output,
    TensorView imgInput,
    TensorView txtInput,
    int imgSeqLenX,
    int imgSeqLenY,
    float timestep,
    bool applyFinalNorm,
    TensorView refImgInput,
    int refSeqLenX,
    int refSeqLenY,
    float refTCoord)
{
    Context::ScratchScope scope(ctx);

    int batchSize = imgInput.shape.getRank() > 0 ? imgInput.shape[0] : 0;
    int outputImgSeqLen = imgInput.shape.getRank() > 1 ? imgInput.shape[1] : 0;
    int refSeqLen =
        (refImgInput && refSeqLenX > 0 && refSeqLenY > 0) ? refSeqLenX * refSeqLenY : 0;
    int imgSeqLen = outputImgSeqLen + refSeqLen;
    int txtSeqLen = txtInput.shape.getRank() > 1 ? txtInput.shape[1] : 0;
    if (imgSeqLenX <= 0 || imgSeqLenY <= 0 || imgSeqLenX * imgSeqLenY != outputImgSeqLen)
        throw Error(SLANG_E_INVALID_ARG, "Flux2Denoiser: invalid imgSeqLenX/imgSeqLenY");
    if (refSeqLen > 0 && refSeqLenX * refSeqLenY != refSeqLen)
        throw Error(SLANG_E_INVALID_ARG, "Flux2Denoiser: invalid refSeqLenX/refSeqLenY");

    // If reference image is provided, concatenate it with imgInput along seq dimension.
    TensorView combinedImgInput = imgInput;
    if (refSeqLen > 0)
    {
        combinedImgInput = ctx.allocScratchTensor(
            imgInput.elementType,
            Shape(batchSize, imgSeqLen, config.inChannels),
            "denoiser_combined_img");
        ctx.blit(
            task,
            combinedImgInput,
            {0, 0, 0},
            imgInput,
            {0, 0, 0},
            imgInput.shape,
            {},
            true);
        ctx.blit(
            task,
            combinedImgInput,
            {0, outputImgSeqLen, 0},
            refImgInput,
            {0, 0, 0},
            refImgInput.shape,
            {},
            true);
    }

    // Convert external BF16 inputs to internal FP16 if needed.
    TensorView imgInputInternal = combinedImgInput;
    TensorView txtInputInternal = txtInput;
    TensorView outputInternal = output;
    if (externalElementType != elementType)
    {
        auto imgFp16 =
            ctx.allocScratchTensor(elementType, combinedImgInput.shape, "denoiser_img_fp16");
        ctx.blit(task, imgFp16, {0, 0, 0}, combinedImgInput, {0, 0, 0}, combinedImgInput.shape, {});
        imgInputInternal = imgFp16;

        auto txtFp16 = ctx.allocScratchTensor(elementType, txtInput.shape, "denoiser_txt_fp16");
        ctx.blit(task, txtFp16, {0, 0, 0}, txtInput, {0, 0, 0}, txtInput.shape, {});
        txtInputInternal = txtFp16;

        // Allocate FP16 output buffer; will blit back to BF16 at exit.
        outputInternal = ctx.allocScratchTensor(elementType, output.shape, "denoiser_out_fp16");
    }

    int innerDim = config.innerDim;
    int mlpHiddenDim = (int)roundf((float)innerDim * config.mlpRatio);
    ElementType timeComputeType = elementType;
    if (timeComputeType == ElementType::BFloat16 || timeComputeType == ElementType::Float16)
        timeComputeType = ElementType::Float32;
    ElementType timeDataType = elementType;

    // === Time embedding ===
    float scaledTimestep = timestep * 1000.0f;

    // Compute sinusoidal embedding on GPU
    auto timeEmbedFp32 = ctx.allocScratchTensor(
        timeComputeType,
        Shape(batchSize, config.timestepChannels),
        "flux_time_embed");
    {
        SinusoidalEmbeddingDynParams seParams{};
        seParams.timestep = scaledTimestep;
        seParams.batchSize = batchSize;
        TensorView emptyInput = timeEmbedFp32; // dummy, kernel doesn't read from it
        timeEmbedKernel.queueExecute(task, timeEmbedFp32, &emptyInput, 1, nullptr, 0, &seParams);
    }

    // Quantize to model dtype if needed
    auto timeEmbedQuant = timeEmbedFp32;
    if (timeDataType != timeComputeType)
    {
        timeEmbedQuant = ctx.allocScratchTensor(
            timeDataType,
            Shape(batchSize, config.timestepChannels),
            "flux_time_embed_q");
        ctx.blit(
            task,
            timeEmbedQuant,
            {0, 0},
            timeEmbedFp32,
            {0, 0},
            timeEmbedFp32.shape,
            {});
    }

    auto temb1 = ctx.allocScratchTensor(timeDataType, Shape(batchSize, innerDim), "flux_temb1");
    timeIn1.queueExecute(task, temb1, timeEmbedQuant);
    auto temb = ctx.allocScratchTensor(timeDataType, Shape(batchSize, innerDim), "flux_temb");
    timeIn2.queueExecute(task, temb, temb1);

    // === Modulations ===
    auto modImg = ctx.allocScratchTensor(
        elementType, Shape(batchSize, 6 * innerDim), "flux_mod_img");
    modImg.shape = Shape(6, batchSize, innerDim);
    doubleModImg.queueExecute(task, modImg, temb);

    auto modTxt = ctx.allocScratchTensor(
        elementType, Shape(batchSize, 6 * innerDim), "flux_mod_txt");
    modTxt.shape = Shape(6, batchSize, innerDim);
    doubleModTxt.queueExecute(task, modTxt, temb);

    auto modSingle = ctx.allocScratchTensor(
        elementType, Shape(batchSize, 3 * innerDim), "flux_mod_single");
    modSingle.shape = Shape(3, batchSize, innerDim);
    singleModKernel.queueExecute(task, modSingle, temb);

    auto modFinal = ctx.allocScratchTensor(
        elementType, Shape(batchSize, 2 * innerDim), "flux_mod_final");
    modFinal.shape = Shape(2, batchSize, innerDim);
    finalModKernel.queueExecute(task, modFinal, temb);

    // === Input projections ===
    TensorView imgInputFlat = imgInputInternal;
    imgInputFlat.shape = Shape(batchSize * imgSeqLen, config.inChannels);
    auto imgHiddenFlat =
        ctx.allocScratchTensor(elementType, Shape(batchSize * imgSeqLen, innerDim), "flux_img_in");
    imgIn.queueExecute(task, imgHiddenFlat, imgInputFlat);
    TensorView imgHidden = imgHiddenFlat;
    imgHidden.shape = Shape(batchSize, imgSeqLen, innerDim);

    TensorView txtInputFlat = txtInputInternal;
    txtInputFlat.shape = Shape(batchSize * txtSeqLen, config.jointAttentionDim);
    auto txtHiddenFlat =
        ctx.allocScratchTensor(elementType, Shape(batchSize * txtSeqLen, innerDim), "flux_txt_in");
    txtIn.queueExecute(task, txtHiddenFlat, txtInputFlat);
    TensorView txtHidden = txtHiddenFlat;
    txtHidden.shape = Shape(batchSize, txtSeqLen, innerDim);

    // === Double-stream blocks ===
    // Ping-pong: reuse the projection output as buffer A, allocate one more as buffer B.
    // This avoids accumulating N stale output allocations in the scratch pool.
    TensorView imgBufA = imgHidden;
    auto imgBufB = ctx.allocScratchTensor(
        elementType, Shape(batchSize, imgSeqLen, innerDim), "flux_db_img_b");
    TensorView txtBufA = txtHidden;
    auto txtBufB = ctx.allocScratchTensor(
        elementType, Shape(batchSize, txtSeqLen, innerDim), "flux_db_txt_b");

    for (Index i = 0; i < doubleBlocks.getCount(); ++i)
    {
        TensorView imgOut = (i % 2 == 0) ? imgBufB : imgBufA;
        TensorView txtOut = (i % 2 == 0) ? txtBufB : txtBufA;
        doubleBlocks[i]->queueExecute(
            task,
            imgOut,
            txtOut,
            imgHidden,
            txtHidden,
            modImg,
            modTxt,
            jointAttn.get(),
            shared,
            imgSeqLenX,
            imgSeqLenY,
            refSeqLenX,
            refSeqLenY,
            refTCoord);
        imgHidden = imgOut;
        txtHidden = txtOut;
    }

    // === Single-stream blocks ===
    // Ping-pong: use combinedBufA for the initial concatenation, allocate combinedBufB.
    int totalSeq = txtSeqLen + imgSeqLen;
    auto combinedBufA = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, totalSeq, innerDim),
        "flux_sb_a");
    auto combinedBufB = ctx.allocScratchTensor(
        elementType,
        Shape(batchSize, totalSeq, innerDim),
        "flux_sb_b");
    TensorView combinedHidden = combinedBufA;
    {
        ctx.blit(
            task,
            combinedHidden,
            {0, 0, 0},
            txtHidden,
            {0, 0, 0},
            txtHidden.shape,
            {},
            true);
        ctx.blit(
            task,
            combinedHidden,
            {0, txtSeqLen, 0},
            imgHidden,
            {0, 0, 0},
            imgHidden.shape,
            {},
            true);
    }
    for (Index i = 0; i < singleBlocks.getCount(); ++i)
    {
        TensorView combinedOut = (i % 2 == 0) ? combinedBufB : combinedBufA;
        singleBlocks[i]->queueExecute(
            task,
            combinedOut,
            combinedHidden,
            modSingle,
            txtSeqLen,
            jointAttn.get(),
            shared,
            imgSeqLenX,
            imgSeqLenY,
            refSeqLenX,
            refSeqLenY,
            refTCoord);
        combinedHidden = combinedOut;
    }
    // Extract OUTPUT img portion from final combined output (skip txt and ref tokens).
    TensorView finalInput = combinedHidden;
    finalInput.shape = Shape(batchSize, outputImgSeqLen, innerDim);
    finalInput.bufferView.offset +=
        (size_t)txtSeqLen * (size_t)innerDim * getElementTypeSize(elementType);
    if (applyFinalNorm)
    {
        TensorView imgHiddenFlat2 = finalInput;
        imgHiddenFlat2.shape = Shape(batchSize * outputImgSeqLen, innerDim);
        auto normOut = ctx.allocScratchTensor(
            elementType,
            Shape(batchSize * outputImgSeqLen, innerDim),
            "flux_final_norm");
        finalNorm.queueExecute(task, normOut, imgHiddenFlat2);
        TensorView normOut3 = normOut;
        normOut3.shape = Shape(batchSize, outputImgSeqLen, innerDim);

        auto expandMod = [&](TensorView v)
        {
            v.shape = Shape(batchSize, 1, innerDim);
            return v;
        };
        TensorView finalShift = expandMod(modFinal.slice(0, 1).squeezeFront(1));
        TensorView finalScale = expandMod(modFinal.slice(1, 1).squeezeFront(1));

        auto modOut = ctx.allocScratchTensor(
            elementType,
            Shape(batchSize, outputImgSeqLen, innerDim),
            "flux_final_mod");
        {
            TensorView ins[] = {normOut3, finalScale, finalShift};
            shared.modKernel.queueExecute(task, modOut, ins, 3);
        }
        finalInput = modOut;
    }

    TensorView finalFlat = finalInput;
    finalFlat.shape = Shape(batchSize * outputImgSeqLen, innerDim);
    TensorView outputFlat = outputInternal;
    outputFlat.shape = Shape(batchSize * outputImgSeqLen, config.outChannels);
    finalLinear.queueExecute(task, outputFlat, finalFlat);

    // Convert internal FP16 output back to external BF16 if needed.
    if (externalElementType != elementType)
    {
        ctx.blit(task, output, {0, 0, 0}, outputInternal, {0, 0, 0}, output.shape, {});
    }
}
