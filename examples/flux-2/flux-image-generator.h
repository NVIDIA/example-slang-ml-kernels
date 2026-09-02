// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "flux-denoiser.h"
#include "half.h"
#include "qwen-encoder.h"
#include "qwen-tokenizer.h"
#include "shared/diffusion_model_api.h"
#include "vae-decoder.h"
#include "vae-encoder.h"

#include <mlkl/mlkl.h>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Performance statistics from Flux2 image generation
// ============================================================================

struct Flux2PerformanceStats
{
    double encoderTimeMs = 0.0;
    double diffusionTimeMs = 0.0;
    double vaeTimeMs = 0.0;
    double totalTimeMs = 0.0;
    int inferenceSteps = 0;

    double msPerStep() const { return inferenceSteps > 0 ? diffusionTimeMs / inferenceSteps : 0.0; }
};

// ============================================================================
// Flux2ImageGenerator - Complete Flux2 Klein Text-to-Image Pipeline
// ============================================================================
//
// Usage:
//   auto ctx = std::make_unique<Context>(...);
//   Flux2ImageGenerator generator(*ctx);
//   generator.loadModels();
//   TensorView image = generator.generateImage("a crystal ball on a beach", 42, 4);
//   auto data = ctx->readTensorAsFloat(image);
//   writeImagePNG("output.png", 512, 512, 3, data);
//
class Flux2ImageGenerator
{
public:
    static const int kLatentChannels = 32;  // Flux2 uses 32 latent channels
    static const int kPackedChannels = 128; // latentChannels * 4 (2x2 patches)
    static const int kMaxTextSeqLen = 512;
    static const int kDefaultSteps = 4;
    static const int kMaxSteps = 50;
    static const int kDefaultImageSize = 1024;

private:
    Context& ctx;

    // Image dimensions (configurable)
    int imgWidth = kDefaultImageSize;
    int imgHeight = kDefaultImageSize;
    int latentH = kDefaultImageSize / 8;                              // imgHeight / 8
    int latentW = kDefaultImageSize / 8;                              // imgWidth / 8
    int packedH = kDefaultImageSize / 16;                             // latentH / 2
    int packedW = kDefaultImageSize / 16;                             // latentW / 2
    int seqLen = (kDefaultImageSize / 16) * (kDefaultImageSize / 16); // packedH * packedW

    // Components
    RefPtr<QwenTokenizer> tokenizer;

    // Qwen3 text encoder
    Qwen3EncoderConfig encoderConfig;
    std::unique_ptr<Qwen3Encoder> encoder;

    // Flux2 denoiser
    Flux2DenoiserConfig denoiserConfig;
    std::unique_ptr<Flux2Denoiser> denoiser;

    // VAE decoder and encoder (encoder is lazy-initialized with actual ref image dims)
    RefPtr<VAEDecoder> vaeDecoder;
    RefPtr<VAEEncoder> vaeEncoder;
    int vaeEncoderH = 0; // Height the encoder was constructed for (0 = not yet initialized)
    int vaeEncoderW = 0; // Width the encoder was constructed for

public:
    // Lazy-initialize the VAE encoder for the given reference image dimensions.
    // Reconstructs if dimensions change.
    SlangResult ensureVaeEncoder(int refH, int refW);

    // Encode a reference image through VAE and pack for the denoiser.
    // Returns a packed tensor [1, refSeqLen, 128] allocated from scratch.
    // bnMean/bnStd: if provided, apply BN normalization (caller owns these tensors
    // and must keep them alive until task.execute() completes).
    TensorView encodeReferenceImage(
        Task& task,
        TensorView referenceImageRGB, // [1, refH, refW, 3] BFloat16 in [-1, 1]
        int refPackedW,
        int refPackedH,
        TensorView bnMean = {},  // [1, refSeqLen, 128] or empty
        TensorView bnStd = {});  // [1, refSeqLen, 128] or empty

private:
    // Encoder hidden state capture tensors [1, kMaxTextSeqLen, hiddenSize] x numCapturedLayers
    List<Tensor> capturedTensors;

    // CFG support
    Tensor uncondEmbedTensor;         // Unconditional embedding (computed on first use)
    Kernel cfgBlendKernel; // v_uncond + scale * (v_cond - v_uncond)

    // Pre-computed sigma schedule
    List<float> sigmaSchedule;
    int sigmaScheduleSteps = 0;

    void buildSigmaSchedule(int steps);

    // VAE BatchNorm denormalization: latent = latent * bn_std + bn_mean
    Tensor vaeBnMeanExpanded; // [1, seqLen, 128] expanded BN mean
    Tensor vaeBnStdExpanded;  // [1, seqLen, 128] expanded BN std
    Kernel bnDenormKernel;

    // VAE BatchNorm normalization for encoder: latent = (latent - bn_mean) / bn_std
    // BN mean/std stored as raw [128] vectors for reference image encoding.
    List<float> vaeBnMeanValues;
    List<float> vaeBnStdValues;
    Kernel bnNormKernel;

    // Pre-allocated persistent buffers
    Tensor latentA;     // [B, seqLen, packedChannels] ping
    Tensor latentB;     // [B, seqLen, packedChannels] pong
    Tensor denoiserOut; // [B, seqLen, outChannels]
    Tensor outputImage; // [B, imgH, imgW, 3]

    WeightPrecision weightPrecision = WeightPrecision::Auto;

    bool modelsLoaded = false;
    Flux2PerformanceStats lastPerfStats;

    // Temporary state: reference image latent for image editing mode.
    // Set by generateImageWithRef() before calling generateImage().
    TensorView currentRefLatent;
    int currentRefPackedW = 0;
    int currentRefPackedH = 0;

public:
    DiffusionCallbacks callbacks;
    DiffusionCancellationToken* cancellationToken = nullptr;

    Flux2ImageGenerator(
        Context& ctx,
        int width = kDefaultImageSize,
        int height = kDefaultImageSize,
        WeightPrecision weightPrecision = WeightPrecision::Auto);

    // Load all model weights (tokenizer, encoder, denoiser, VAE)
    SlangResult loadModels();

    // Reconfigure output resolution without reloading the full model.
    // Width/height must be positive multiples of 16.
    SlangResult setOutputResolution(int width, int height);

    // Generate an image from a text prompt
    // Returns TensorView with BFloat16 data in range [-1, 1], shape [1, imgH, imgW, 3]
    // guidanceScale: 0 or 1 = no CFG; >1 = run denoiser twice per step (cond + uncond)
    TensorView generateImage(
        const char* prompt,
        uint32_t seed,
        int steps = kDefaultSteps,
        float guidanceScale = 0.0f);

    // Generate an image with a reference image prompt (image editing mode).
    // referenceImageRGB: [1, refH, refW, 3] BFloat16 in [-1, 1] (preprocessed).
    // refPackedW/H: packed dimensions of the reference image (refW/16, refH/16).
    TensorView generateImageWithRef(
        const char* prompt,
        uint32_t seed,
        int steps,
        float guidanceScale,
        TensorView referenceImageRGB,
        int refPackedW,
        int refPackedH);

    int getImageWidth() const { return imgWidth; }
    int getImageHeight() const { return imgHeight; }
    const Flux2PerformanceStats& getLastPerfStats() const { return lastPerfStats; }

private:
    SlangResult rebuildResolutionDependentState();

    // Unpack denoiser output [B, seqLen, 128] -> VAE input [B, latentH, latentW, 32]
    // Reverses the 2x2 patch packing used by the transformer
    void unpackLatent(
        Task& task,
        TensorView output, // [B, latentH, latentW, latentChannels]
        TensorView input); // [B, seqLen, packedChannels]

    // Pack VAE encoder output [B, latentH, latentW, 32] -> [B, seqLen, 128]
    // 2x2 patch packing for the transformer
    void packLatent(
        Task& task,
        TensorView output, // [B, seqLen, packedChannels]
        TensorView input); // [B, latentH, latentW, latentChannels]
};
