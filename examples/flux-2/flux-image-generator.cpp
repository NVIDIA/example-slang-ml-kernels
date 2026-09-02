// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "flux-image-generator.h"

#include "half.h"
#include "flux-model-resource.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Constructor
// ============================================================================

Flux2ImageGenerator::Flux2ImageGenerator(
    Context& ctx,
    int width,
    int height,
    WeightPrecision weightPrecision)
    : ctx(ctx)
    , imgWidth(width)
    , imgHeight(height)
    , latentH(height / 8)
    , latentW(width / 8)
    , packedH(height / 16)
    , packedW(width / 16)
    , seqLen((height / 16) * (width / 16))
    , weightPrecision(weightPrecision)
{
}

SlangResult Flux2ImageGenerator::setOutputResolution(int width, int height)
{
    if (width <= 0 || height <= 0 || (width % 16) != 0 || (height % 16) != 0)
        return SLANG_E_INVALID_ARG;
    if (width == imgWidth && height == imgHeight)
        return SLANG_OK;
    imgWidth = width;
    imgHeight = height;
    if (!modelsLoaded)
        return SLANG_OK;
    return rebuildResolutionDependentState();
}

SlangResult Flux2ImageGenerator::rebuildResolutionDependentState()
{
    if (imgWidth <= 0 || imgHeight <= 0 || (imgWidth % 16) != 0 || (imgHeight % 16) != 0)
        return SLANG_E_INVALID_ARG;
    latentH = imgHeight / 8;
    latentW = imgWidth / 8;
    packedH = imgHeight / 16;
    packedW = imgWidth / 16;
    seqLen = packedH * packedW;

    VAEDecoderConfig vaeConfig;
    vaeConfig.latentChannels = kLatentChannels;
    vaeDecoder = new VAEDecoder(ctx, vaeConfig, ElementType::BFloat16, 1, latentH, latentW);
    {
        auto weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors,
            FluxResources::getFlux2VaeWeightsPath().getBuffer());
        vaeDecoder->loadParams(weights);
    }

    vaeBnMeanExpanded = Tensor();
    vaeBnStdExpanded = Tensor();
    if (bnNormKernel && vaeBnMeanValues.getCount() > 0 && vaeBnStdValues.getCount() > 0)
    {
        List<uint16_t> expandedMean, expandedStd;
        expandedMean.setCount(seqLen * kPackedChannels);
        expandedStd.setCount(seqLen * kPackedChannels);
        for (int s = 0; s < seqLen; s++)
            for (int c = 0; c < kPackedChannels; c++)
            {
                expandedMean[s * kPackedChannels + c] = floatToBFloat16(vaeBnMeanValues[c]);
                expandedStd[s * kPackedChannels + c] = floatToBFloat16(vaeBnStdValues[c]);
            }
        vaeBnMeanExpanded = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, seqLen, kPackedChannels),
            expandedMean.getBuffer(),
            expandedMean.getCount() * sizeof(uint16_t),
            "vae_bn_mean");
        vaeBnStdExpanded = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, seqLen, kPackedChannels),
            expandedStd.getBuffer(),
            expandedStd.getCount() * sizeof(uint16_t),
            "vae_bn_std");
    }

    int outC =
        denoiserConfig.outChannels > 0 ? denoiserConfig.outChannels : denoiserConfig.inChannels;
    latentA = ctx.createTensor(
        ElementType::BFloat16,
        Shape(1, seqLen, kPackedChannels),
        nullptr,
        0,
        "latent_a");
    latentB = ctx.createTensor(
        ElementType::BFloat16,
        Shape(1, seqLen, kPackedChannels),
        nullptr,
        0,
        "latent_b");
    denoiserOut =
        ctx.createTensor(ElementType::BFloat16, Shape(1, seqLen, outC), nullptr, 0, "denoiser_out");
    outputImage = ctx.createTensor(
        ElementType::BFloat16,
        Shape(1, imgHeight, imgWidth, 3),
        nullptr,
        0,
        "output_image");

    currentRefLatent = TensorView();
    currentRefPackedW = 0;
    currentRefPackedH = 0;
    buildSigmaSchedule(kDefaultSteps);
    return SLANG_OK;
}

void Flux2ImageGenerator::buildSigmaSchedule(int steps)
{
    float a1 = 8.73809524e-05f, b1 = 1.89833333f;
    float a2 = 0.00016927f, b2 = 0.45666666f;
    float imgSeqLenF = (float)seqLen;
    float mu;
    if (imgSeqLenF > 4300.0f)
        mu = a2 * imgSeqLenF + b2;
    else
    {
        float m_200 = a2 * imgSeqLenF + b2;
        float m_10 = a1 * imgSeqLenF + b1;
        float a = (m_200 - m_10) / 190.0f;
        float b = m_200 - 200.0f * a;
        mu = a * (float)steps + b;
    }
    auto timeShift = [mu](float t) -> float
    {
        if (t <= 0.0f)
            return 0.0f;
        if (t >= 1.0f)
            return 1.0f;
        return std::exp(mu) / (std::exp(mu) + std::pow(1.0f / t - 1.0f, 1.0f));
    };
    sigmaSchedule.clear();
    for (int i = 0; i <= steps; i++)
    {
        float t = (i < steps) ? (1.0f - (float)i / (float)steps) : 0.0f;
        sigmaSchedule.add(timeShift(t));
    }
    sigmaScheduleSteps = steps;
}

// ============================================================================
// Load Models
// ============================================================================

SlangResult Flux2ImageGenerator::loadModels()
{
    using Clock = std::chrono::high_resolution_clock;
    auto totalStart = Clock::now();

    // ---- Tokenizer ----
    callbacks.reportStatus("Loading tokenizer...");
    {
        auto start = Clock::now();
        tokenizer = new QwenTokenizer();
        SLANG_RETURN_ON_FAIL(tokenizer->load(
            FluxResources::getTokenizerJsonPath(),
            FluxResources::getTokenizerConfigPath()));
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        printf("  Tokenizer loaded (%.1f ms)\n", ms);
    }

    // ---- Qwen3 Text Encoder ----
    {
        auto start = Clock::now();
        String configPath = FluxResources::getQwen3ConfigPath();
        SLANG_RETURN_ON_FAIL(loadQwen3EncoderConfig(configPath, encoderConfig));

        int maxEncoderLayers = 27;
        String weightsDir = FluxResources::getQwen3WeightsDir(weightPrecision);
        bool isFp8Weights = weightsDir.contains("_fp8");
        const char* precisionLabel = isFp8Weights ? "FP8" : "BF16";

        const char* requestedLabel = weightPrecision == WeightPrecision::FP8    ? "FP8"
                                     : weightPrecision == WeightPrecision::BF16 ? "BF16"
                                                                                : "Auto";
        if (weightPrecision != WeightPrecision::Auto &&
            ((weightPrecision == WeightPrecision::FP8 && !isFp8Weights) ||
             (weightPrecision == WeightPrecision::BF16 && isFp8Weights)))
        {
            printf(
                "  (%s requested, %s weights not found, falling back to %s)\n",
                requestedLabel,
                requestedLabel,
                precisionLabel);
        }
        callbacks.reportStatusf("Loading text encoder (%s)...", precisionLabel);

        encoder = std::make_unique<Qwen3Encoder>(
            ctx,
            encoderConfig,
            ElementType::BFloat16,
            maxEncoderLayers,
            weightPrecision);
        auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsDir.getBuffer());
        SLANG_RETURN_ON_FAIL(encoder->loadParams(weights, &callbacks));

        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        printf(
            "  Encoder loaded: hiddenSize=%d, layers=%d, weights=%s (%.1f ms)\n",
            encoderConfig.hiddenSize,
            encoderConfig.numLayers,
            precisionLabel,
            ms);

        int hiddenSize = encoderConfig.hiddenSize;
        for (int k = 0; k < 3; k++)
            capturedTensors.add(ctx.createTensor(
                ElementType::BFloat16,
                Shape(1, kMaxTextSeqLen, hiddenSize),
                nullptr,
                0,
                "captured_hs"));
    }

    // ---- Flux2 Denoiser ----
    {
        auto start = Clock::now();
        String configPath = FluxResources::getFlux2DenoiserConfigPath();
        SLANG_RETURN_ON_FAIL(loadFlux2DenoiserConfig(configPath, denoiserConfig));

        String denoiserWeightsPath = FluxResources::getFlux2DenoiserWeightsPath(weightPrecision);
        bool isDenoiserFp8 = denoiserWeightsPath.contains("fp8");
        const char* denoiserPrecisionLabel = isDenoiserFp8 ? "FP8" : "BF16";
        if (weightPrecision != WeightPrecision::Auto &&
            ((weightPrecision == WeightPrecision::FP8 && !isDenoiserFp8) ||
             (weightPrecision == WeightPrecision::BF16 && isDenoiserFp8)))
        {
            const char* reqLabel = weightPrecision == WeightPrecision::FP8 ? "FP8" : "BF16";
            printf(
                "  (%s requested, %s weights not found, falling back to %s)\n",
                reqLabel,
                reqLabel,
                denoiserPrecisionLabel);
        }
        callbacks.reportStatusf("Loading denoiser (%s)...", denoiserPrecisionLabel);

        if (denoiserConfig.ropeCoordReferenceSeqLen <= 0)
            denoiserConfig.ropeCoordReferenceSeqLen = kDefaultImageSize / 16;

        denoiser = std::make_unique<Flux2Denoiser>(
            ctx,
            denoiserConfig,
            ElementType::BFloat16,
            weightPrecision);
        auto weights =
            ctx.loadWeightsFromFile(WeightFileType::Safetensors, denoiserWeightsPath.getBuffer());
        SLANG_RETURN_ON_FAIL(denoiser->loadParams(weights, &callbacks));

        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        printf(
            "  Denoiser loaded: in=%d, heads=%d, layers=%d+%d, jointAttnDim=%d, weights=%s (%.1f "
            "ms)\n",
            denoiserConfig.inChannels,
            denoiserConfig.numHeads,
            denoiserConfig.numLayers,
            denoiserConfig.numSingleLayers,
            denoiserConfig.jointAttentionDim,
            denoiserPrecisionLabel,
            ms);
    }

    // ---- VAE Decoder ----
    callbacks.reportStatus("Loading VAE decoder...");
    {
        auto start = Clock::now();
        auto weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors,
            FluxResources::getFlux2VaeWeightsPath().getBuffer());

        WeightInfo bnMeanInfo, bnVarInfo;
        if (weights.getWeightInfo("bn.running_mean", &bnMeanInfo) &&
            weights.getWeightInfo("bn.running_var", &bnVarInfo))
        {
            float bnEps = 1e-5f;
            size_t count = bnVarInfo.shape.getElementCount();
            List<float> meanValues, varValues, stdValues;
            meanValues.setCount((Index)count);
            varValues.setCount((Index)count);
            stdValues.setCount((Index)count);
            ctx.convertElementType(
                meanValues.getBuffer(),
                count * sizeof(float),
                ElementType::Float32,
                bnMeanInfo.data,
                bnMeanInfo.dataSize,
                bnMeanInfo.elementType,
                count);
            ctx.convertElementType(
                varValues.getBuffer(),
                count * sizeof(float),
                ElementType::Float32,
                bnVarInfo.data,
                bnVarInfo.dataSize,
                bnVarInfo.elementType,
                count);
            for (Index j = 0; j < (Index)count; j++)
                stdValues[j] = std::sqrt(varValues[j] + bnEps);

            {
                auto xE = ctx.exprBuffer(0);
                auto sE = ctx.exprBuffer(1);
                auto mE = ctx.exprBuffer(2);
                bnDenormKernel =
                    ctx.elementwise(xE * sE + mE, 3).type(ElementType::BFloat16).build();
            }
            vaeBnMeanValues = meanValues;
            vaeBnStdValues = stdValues;
            {
                auto xN = ctx.exprBuffer(0);
                auto sN = ctx.exprBuffer(1);
                auto mN = ctx.exprBuffer(2);
                bnNormKernel =
                    ctx.elementwise((xN - mN) / sN, 3).type(ElementType::BFloat16).build();
            }
            printf("  VAE BatchNorm loaded (%d channels)\n", (int)count);
        }
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        printf("  VAE loaded (%.1f ms)\n", ms);
    }

    printf("Building resolution-dependent runtime state (%dx%d)...\n", imgWidth, imgHeight);
    SLANG_RETURN_ON_FAIL(rebuildResolutionDependentState());

    double totalMs = std::chrono::duration<double, std::milli>(Clock::now() - totalStart).count();

    // CFG blend kernel: out = uncond + scale * (cond - uncond)
    {
        auto cfgUncondExpr = ctx.exprBuffer(0);
        auto cfgCondExpr = ctx.exprBuffer(1);
        auto cfgScaleExpr = ctx.exprUniformConstant(0);
        cfgBlendKernel =
            ctx.elementwise(cfgUncondExpr + cfgScaleExpr * (cfgCondExpr - cfgUncondExpr), 3)
                .type(ElementType::BFloat16)
                .build();
    }

    printf("All models loaded (%.1f ms)\n", totalMs);
    modelsLoaded = true;
    return SLANG_OK;
}

// ============================================================================
// Unpack / Pack latent helpers
// ============================================================================

void Flux2ImageGenerator::unpackLatent(Task& task, TensorView output, TensorView input)
{
    TensorView reshaped = input;
    reshaped.shape = Shape(1, packedH, packedW, kLatentChannels, 2, 2);
    TensorView outReshaped = output;
    outReshaped.shape = Shape(1, packedH, 2, packedW, 2, kLatentChannels);
    ctx.blit(
        task,
        outReshaped,
        {0, 0, 0, 0, 0, 0},
        reshaped,
        {0, 0, 0, 0, 0, 0},
        reshaped.shape,
        {0, 1, 4, 2, 5, 3});
}

void Flux2ImageGenerator::packLatent(Task& task, TensorView output, TensorView input)
{
    int lH = input.shape[1], lW = input.shape[2];
    int pW = lW / 2, pH = lH / 2;
    TensorView reshaped = input;
    reshaped.shape = Shape(1, pH, 2, pW, 2, kLatentChannels);
    TensorView outReshaped = output;
    outReshaped.shape = Shape(1, pH, pW, kLatentChannels, 2, 2);
    ctx.blit(
        task,
        outReshaped,
        {0, 0, 0, 0, 0, 0},
        reshaped,
        {0, 0, 0, 0, 0, 0},
        reshaped.shape,
        {0, 1, 3, 5, 2, 4});
}

// ============================================================================
// VAE Encoder (lazy init)
// ============================================================================

SlangResult Flux2ImageGenerator::ensureVaeEncoder(int refH, int refW)
{
    if (vaeEncoder && vaeEncoderH == refH && vaeEncoderW == refW)
        return SLANG_OK;

    using Clock = std::chrono::high_resolution_clock;
    auto start = Clock::now();
    callbacks.reportStatusf("Loading VAE encoder (%dx%d)...", refW, refH);

    VAEEncoderConfig encConfig;
    encConfig.inputChannels = 3;
    encConfig.latentChannels = kLatentChannels;
    vaeEncoder = new VAEEncoder(ctx, encConfig, ElementType::BFloat16, 1, refH, refW);

    auto weights = ctx.loadWeightsFromFile(
        WeightFileType::Safetensors,
        FluxResources::getFlux2VaeWeightsPath().getBuffer());
    SLANG_RETURN_ON_FAIL(vaeEncoder->loadParams(weights));

    vaeEncoderH = refH;
    vaeEncoderW = refW;
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    printf("  VAE encoder loaded (%.1f ms)\n", ms);
    return SLANG_OK;
}

// ============================================================================
// Encode reference image
// ============================================================================

TensorView Flux2ImageGenerator::encodeReferenceImage(
    Task& task,
    TensorView referenceImageRGB,
    int refPackedW,
    int refPackedH,
    TensorView bnMean,
    TensorView bnStd)
{
    int refH = referenceImageRGB.shape[1];
    int refW = referenceImageRGB.shape[2];
    int refLatentH = refH / 8;
    int refLatentW = refW / 8;
    int refSeqLen = refPackedW * refPackedH;

    auto encodedLatent = ctx.allocScratchTensor(
        ElementType::BFloat16,
        Shape(1, refLatentH, refLatentW, kLatentChannels),
        "ref_encoded");
    vaeEncoder->queueExecute(task, encodedLatent, referenceImageRGB);

    auto packedLatent = ctx.allocScratchTensor(
        ElementType::BFloat16,
        Shape(1, refSeqLen, kPackedChannels),
        "ref_packed");
    packLatent(task, packedLatent, encodedLatent);

    if (bnNormKernel && bnMean && bnStd)
    {
        auto normalizedLatent = ctx.allocScratchTensor(
            ElementType::BFloat16,
            Shape(1, refSeqLen, kPackedChannels),
            "ref_normalized");
        TensorView ins[] = {packedLatent, bnStd, bnMean};
        bnNormKernel.queueExecute(task, normalizedLatent, ins, 3);
        return normalizedLatent;
    }
    return packedLatent;
}

// ============================================================================
// Generate Image with Reference
// ============================================================================

TensorView Flux2ImageGenerator::generateImageWithRef(
    const char* prompt,
    uint32_t seed,
    int steps,
    float guidanceScale,
    TensorView referenceImageRGB,
    int refPackedW,
    int refPackedH)
{
    if (!modelsLoaded)
        throw std::runtime_error("Models not loaded. Call loadModels() first.");

    int refH = referenceImageRGB.shape[1];
    int refW = referenceImageRGB.shape[2];
    if (SLANG_FAILED(ensureVaeEncoder(refH, refW)))
        throw std::runtime_error("Failed to load VAE encoder.");

    int refSeqLen = refPackedW * refPackedH;
    callbacks.reportStatusf(
        "Encoding reference image (%dx%d, refSeqLen=%d)...",
        referenceImageRGB.shape[2],
        referenceImageRGB.shape[1],
        refSeqLen);

    Tensor refBnMean, refBnStd;
    if (bnNormKernel && vaeBnMeanValues.getCount() > 0)
    {
        List<uint16_t> expandedMean, expandedStd;
        expandedMean.setCount(refSeqLen * kPackedChannels);
        expandedStd.setCount(refSeqLen * kPackedChannels);
        for (int s = 0; s < refSeqLen; s++)
            for (int c = 0; c < kPackedChannels; c++)
            {
                expandedMean[s * kPackedChannels + c] = floatToBFloat16(vaeBnMeanValues[c]);
                expandedStd[s * kPackedChannels + c] = floatToBFloat16(vaeBnStdValues[c]);
            }
        refBnMean = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, refSeqLen, kPackedChannels),
            expandedMean.getBuffer(),
            expandedMean.getCount() * sizeof(uint16_t),
            "ref_bn_mean");
        refBnStd = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, refSeqLen, kPackedChannels),
            expandedStd.getBuffer(),
            expandedStd.getCount() * sizeof(uint16_t),
            "ref_bn_std");
    }

    Tensor refLatentTensor;
    {
        Context::ScratchScope encScope(ctx);
        auto task = ctx.createTask();
        TensorView bnMeanView = refBnMean ? refBnMean.getView() : TensorView();
        TensorView bnStdView = refBnStd ? refBnStd.getView() : TensorView();
        TensorView refPacked = encodeReferenceImage(
            task,
            referenceImageRGB,
            refPackedW,
            refPackedH,
            bnMeanView,
            bnStdView);
        task.execute();

        refLatentTensor = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, refSeqLen, kPackedChannels),
            nullptr,
            0,
            "ref_latent");
        auto copyTask = ctx.createTask();
        ctx.copyTensor(copyTask, refLatentTensor.getView(), refPacked);
        copyTask.execute();
    }

    refBnMean = Tensor();
    refBnStd = Tensor();

    currentRefLatent = refLatentTensor.getView();
    currentRefPackedW = refPackedW;
    currentRefPackedH = refPackedH;

    TensorView result = generateImage(prompt, seed, steps, guidanceScale);

    currentRefLatent = TensorView();
    currentRefPackedW = 0;
    currentRefPackedH = 0;
    return result;
}

// ============================================================================
// Image Generation
// ============================================================================

TensorView Flux2ImageGenerator::generateImage(
    const char* prompt,
    uint32_t seed,
    int steps,
    float guidanceScale)
{
    if (!modelsLoaded)
        throw std::runtime_error("Models not loaded. Call loadModels() first.");

    using Clock = std::chrono::high_resolution_clock;
    auto totalStart = Clock::now();

    bool useCFG = guidanceScale > 1.0f;
    printf(
        "Generating image: \"%s\" (seed=%u, steps=%d%s)\n",
        prompt,
        seed,
        steps,
        useCFG ? (", CFG=" + std::to_string(guidanceScale)).c_str() : "");

    // ========================================================================
    // Step 1: Tokenize
    // ========================================================================
    callbacks.reportStatus("Tokenizing...");
    List<QwenTokenizer::ChatMessage> messages;
    messages.add({String("user"), String(prompt)});
    String formattedPrompt = tokenizer->formatChat(messages, true);
    List<int> tokens = tokenizer->encode(formattedPrompt, false, kMaxTextSeqLen);
    int tokenCount = (int)tokens.getCount();
    printf("  Tokens: %d\n", tokenCount);

    // ========================================================================
    // Step 2: Qwen3 text encoding
    // ========================================================================
    callbacks.reportStatus("Encoding text...");
    auto encoderStart = Clock::now();

    int hiddenSize = encoderConfig.hiddenSize;
    int jad = denoiserConfig.jointAttentionDim;
    int numCapturedLayers = jad / hiddenSize;
    int captureLayerIndices[] = {8, 17, 26};

    const int padTokenId = 151643;
    List<int32_t> paddedTokens;
    paddedTokens.setCount(kMaxTextSeqLen);
    for (int i = 0; i < kMaxTextSeqLen; i++)
        paddedTokens[i] = (i < tokenCount) ? tokens[i] : padTokenId;

    Tensor textEmbedTensor = ctx.createTensor(
        ElementType::BFloat16,
        Shape(1, kMaxTextSeqLen, jad),
        nullptr,
        0,
        "text_embed");

    {
        auto tokenIdsTensor = ctx.createTensor(
            ElementType::Int32,
            Shape(1, kMaxTextSeqLen),
            paddedTokens.getBuffer(),
            paddedTokens.getCount() * sizeof(int32_t),
            "token_ids");

        Qwen3HiddenStateCapture capture;
        for (int k = 0; k < numCapturedLayers; k++)
        {
            capture.layers.add(captureLayerIndices[k]);
            capture.outputs.add(capturedTensors[k].getView());
        }

        {
            auto task = ctx.createTask();
            encoder->queueExecute(
                task,
                capturedTensors[numCapturedLayers - 1].getView(),
                tokenIdsTensor.getView(),
                kMaxTextSeqLen,
                1,
                -1,
                false,
                &capture);
            task.execute();
        }

        {
            auto task = ctx.createTask();
            for (int k = 0; k < numCapturedLayers; k++)
            {
                ctx.blit(
                    task,
                    textEmbedTensor,
                    {0, 0, k * hiddenSize},
                    capturedTensors[k],
                    {0, 0, 0},
                    capturedTensors[k].getView().shape,
                    {},
                    true);
            }
            task.execute();
        }
    }

    double encoderMs =
        std::chrono::duration<double, std::milli>(Clock::now() - encoderStart).count();
    printf("  Encoder done (%.1f ms)\n", encoderMs);

    // Compute unconditional embedding for CFG
    if (useCFG && !uncondEmbedTensor)
    {
        printf("  Computing unconditional embedding for CFG...\n");
        List<int32_t> emptyTokens;
        emptyTokens.setCount(kMaxTextSeqLen);
        for (int i = 0; i < kMaxTextSeqLen; i++)
            emptyTokens[i] = padTokenId;

        uncondEmbedTensor = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, kMaxTextSeqLen, jad),
            nullptr,
            0,
            "uncond_embed");
        auto uncondTokenIds = ctx.createTensor(
            ElementType::Int32,
            Shape(1, kMaxTextSeqLen),
            emptyTokens.getBuffer(),
            emptyTokens.getCount() * sizeof(int32_t),
            "uncond_tokens");

        Qwen3HiddenStateCapture uncondCapture;
        List<Tensor> uncondCaptured;
        for (int k = 0; k < numCapturedLayers; k++)
        {
            uncondCaptured.add(ctx.createTensor(
                ElementType::BFloat16,
                Shape(1, kMaxTextSeqLen, hiddenSize),
                nullptr,
                0,
                "uncond_hs"));
            uncondCapture.layers.add(captureLayerIndices[k]);
            uncondCapture.outputs.add(uncondCaptured[k].getView());
        }
        {
            auto task = ctx.createTask();
            encoder->queueExecute(
                task,
                uncondCaptured[numCapturedLayers - 1].getView(),
                uncondTokenIds.getView(),
                kMaxTextSeqLen,
                1,
                -1,
                false,
                &uncondCapture);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            for (int k = 0; k < numCapturedLayers; k++)
            {
                ctx.blit(
                    task,
                    uncondEmbedTensor,
                    {0, 0, k * hiddenSize},
                    uncondCaptured[k],
                    {0, 0, 0},
                    uncondCaptured[k].getView().shape,
                    {},
                    true);
            }
            task.execute();
        }
    }

    // ========================================================================
    // Step 3: Generate random initial latent
    // ========================================================================
    callbacks.reportStatus("Generating noise...");
    {
        auto task = ctx.createTask();
        ctx.fillRandom(task, latentA.getView(), seed);
        task.execute();
    }

    // ========================================================================
    // Step 4: Flow matching denoising loop (Euler discrete)
    // ========================================================================
    callbacks.reportStatusf("Denoising (%d steps)...", steps);
    auto diffusionStart = Clock::now();

    TensorView currentLatentView = latentA.getView();
    TensorView nextLatentView = latentB.getView();

    if (steps != sigmaScheduleSteps)
        buildSigmaSchedule(steps);

    for (int i = 0; i < steps; i++)
    {
        if (cancellationToken && cancellationToken->cancelled)
        {
            printf("  Cancelled at step %d/%d\n", i + 1, steps);
            return TensorView();
        }

        float sigma = sigmaSchedule[i];
        float sigmaNext = sigmaSchedule[i + 1];
        float dt = sigmaNext - sigma;
        printf(
            "    Step %d/%d: sigma=%.4f -> %.4f (dt=%.4f)\n",
            i + 1,
            steps,
            sigma,
            sigmaNext,
            dt);
        callbacks.reportProgress(i + 1, steps);

        Context::ScratchScope stepScope(ctx);

        if (useCFG)
        {
            // Conditional pass
            {
                auto task = ctx.createTask();
                denoiser->queueExecute(
                    task,
                    denoiserOut.getView(),
                    currentLatentView,
                    textEmbedTensor.getView(),
                    packedW,
                    packedH,
                    sigma,
                    true,
                    currentRefLatent,
                    currentRefPackedW,
                    currentRefPackedH);
                task.execute();
            }
            // Unconditional pass
            auto uncondOut =
                ctx.allocScratchTensor(ElementType::BFloat16, denoiserOut.getView().shape);
            {
                auto task2 = ctx.createTask();
                denoiser->queueExecute(
                    task2,
                    uncondOut,
                    currentLatentView,
                    uncondEmbedTensor.getView(),
                    packedW,
                    packedH,
                    sigma,
                    true,
                    currentRefLatent,
                    currentRefPackedW,
                    currentRefPackedH);
                task2.execute();
            }
            // CFG blend: v = v_uncond + scale * (v_cond - v_uncond)
            {
                float uniformConsts[] = {guidanceScale};
                auto task3 = ctx.createTask();
                TensorView cfgIns[] = {uncondOut, denoiserOut.getView()};
                cfgBlendKernel
                    .queueExecute(task3, denoiserOut.getView(), cfgIns, 2, uniformConsts, 1);
                task3.execute();
            }
        }
        else
        {
            auto task = ctx.createTask();
            denoiser->queueExecute(
                task,
                denoiserOut.getView(),
                currentLatentView,
                textEmbedTensor.getView(),
                packedW,
                packedH,
                sigma,
                true,
                currentRefLatent,
                currentRefPackedW,
                currentRefPackedH);
            task.execute();
        }

        // Euler step: x_{i+1} = x_i + dt * v
        {
            auto xExpr = ctx.exprBuffer(0);
            auto vExpr = ctx.exprBuffer(1);
            auto eulerKernel = ctx.elementwise(xExpr + ctx.exprConstant(dt) * vExpr, 3)
                                   .type(ElementType::BFloat16)
                                   .build();

            auto task = ctx.createTask();
            TensorView eulerIns[] = {currentLatentView, denoiserOut.getView()};
            eulerKernel.queueExecute(task, nextLatentView, eulerIns, 2);
            task.execute();
        }

        std::swap(currentLatentView, nextLatentView);
    }

    double diffusionMs =
        std::chrono::duration<double, std::milli>(Clock::now() - diffusionStart).count();
    printf("  Denoising done (%.1f ms, %.1f ms/step)\n", diffusionMs, diffusionMs / steps);

    // ========================================================================
    // Step 5: Apply VAE BatchNorm denormalization, unpack, and VAE decode
    // ========================================================================
    if (bnDenormKernel)
    {
        auto task = ctx.createTask();
        TensorView bnIns[] = {
            currentLatentView,
            vaeBnStdExpanded.getView(),
            vaeBnMeanExpanded.getView()};
        bnDenormKernel.queueExecute(task, currentLatentView, bnIns, 3);
        task.execute();
    }

    callbacks.reportStatus("Decoding with VAE...");
    auto vaeStart = Clock::now();

    {
        Context::ScratchScope vaeScope(ctx);
        auto unpackedLatent = ctx.allocScratchTensor(
            ElementType::BFloat16,
            Shape(1, latentH, latentW, kLatentChannels));
        {
            auto task = ctx.createTask();
            unpackLatent(task, unpackedLatent, currentLatentView);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            vaeDecoder->queueExecute(task, outputImage.getView(), unpackedLatent);
            task.execute();
        }
    }

    double vaeMs = std::chrono::duration<double, std::milli>(Clock::now() - vaeStart).count();
    printf("  VAE done (%.1f ms)\n", vaeMs);

    double totalMs = std::chrono::duration<double, std::milli>(Clock::now() - totalStart).count();
    printf("  Total: %.1f ms\n", totalMs);

    lastPerfStats.encoderTimeMs = encoderMs;
    lastPerfStats.diffusionTimeMs = diffusionMs;
    lastPerfStats.vaeTimeMs = vaeMs;
    lastPerfStats.totalTimeMs = totalMs;
    lastPerfStats.inferenceSteps = steps;

    return outputImage.getView();
}
