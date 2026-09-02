// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "clip-encoder.h"
#include "examples/shared/ddim-sampler.h"
#include "shared/diffusion_model_api.h"
#include "tokenizer.h"
#include "unet.h"
#include "vae-decoder.h"

#include <memory>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// SDImageGenerator - Complete Stable Diffusion 1.5 Image Generator
// ============================================================================
//
// Usage:
//   auto ctx = mlkl::Context::create();
//   RefPtr<SDImageGenerator> generator = new SDImageGenerator(ctx);
//   generator->loadModels("models/");  // Load all model weights
//
//   // Generate with CFG (guidance_scale=7.5 for best quality)
//   TensorView imageView = generator->generateImage("a beautiful sunset", 42, 20, 7.5f);
//
// Performance statistics from image generation
struct SDPerformanceStats
{
    double clipTimeMs = 0.0;      // CLIP text encoding time
    double diffusionTimeMs = 0.0; // DDIM sampling loop time
    double vaeTimeMs = 0.0;       // VAE decoding time
    double totalTimeMs = 0.0;     // Total generation time
    int inferenceSteps = 0;       // Number of diffusion steps

    double msPerStep() const { return inferenceSteps > 0 ? diffusionTimeMs / inferenceSteps : 0.0; }
};

class SDImageGenerator : public RefObject
{
public:
    // Configuration
    static const int kImageWidth = 512;
    static const int kImageHeight = 512;
    static const int kLatentWidth = 64;  // 512 / 8
    static const int kLatentHeight = 64; // 512 / 8
    static const int kLatentChannels = 4;
    static const int kMaxTokenLength = 77;
    static const int kTrainSteps = 1000;
    static const int kDefaultInferenceSteps = 30;

private:
    Context& ctx;
    ElementType computeElementType = ElementType::Float32;

    // Components
    RefPtr<CLIPTokenizer> tokenizer;
    RefPtr<CLIPTextEncoder> clipEncoder;
    RefPtr<SDUNet> unet;
    RefPtr<VAEDecoder> vaeDecoder;

    // Scaling kernel for VAE input
    Kernel vaeScaleKernel;

    // Latent duplicate kernel: duplicates [1,H,W,C] → [2,H,W,C] for batched CFG
    Kernel latentDuplicateKernel;

    // Embedding concat kernel: concatenates [1,S,D] + [1,S,D] → [2,S,D]
    Kernel embedConcatKernel;

    // DDIM sampler (includes fused CFG+step kernel)
    std::unique_ptr<DDIMSampler> sampler;

    // Pre-allocated persistent buffers
    Tensor tokenIds;
    Tensor latent;
    Tensor latentNext;
    Tensor noisePredBatched; // [2, H, W, C] for batched CFG
    Tensor latentBatched;    // [2, H, W, C] duplicated latent for batched UNet
    Tensor scaledLatent;
    Tensor outputImage;

    bool modelsLoaded = false;

    // Performance stats from last generation
    SDPerformanceStats lastPerfStats;

public:
    DiffusionCallbacks callbacks;
    DiffusionCancellationToken* cancellationToken = nullptr;

    SDImageGenerator(
        Context& context,
        ElementType computeElementType = ElementType::Float32);

    // Load all model weights from a directory
    // Expected files: vocab.json, merges.txt, clip.safetensors, unet.safetensors, vae.safetensors
    void loadModels(const String& modelsDir);

    // Generate an image from a text prompt
    // Returns TensorView with RGB float data in range [-1, 1] with shape [1, height, width, 3]
    // guidanceScale: 1.0 = no CFG, 7.5 = typical for good results
    TensorView generateImage(
        const String& prompt,
        uint32_t seed,
        int inferenceSteps = kDefaultInferenceSteps,
        float guidanceScale = 7.5f);

    // Get image dimensions
    int getImageWidth() const { return kImageWidth; }
    int getImageHeight() const { return kImageHeight; }
    ElementType getComputeElementType() const { return computeElementType; }

    // Get performance stats from last generation
    const SDPerformanceStats& getLastPerfStats() const { return lastPerfStats; }

private:
    void initializeKernels();
    void allocateBuffers();
    void fillRandomLatent(float* data, int count, uint32_t seed);
};
