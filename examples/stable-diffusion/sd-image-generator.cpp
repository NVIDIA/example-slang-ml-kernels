// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "sd-image-generator.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

using namespace mlkl;

// ============================================================================
// Constructor
// ============================================================================

SDImageGenerator::SDImageGenerator(Context& context, ElementType computeElementType)
    : ctx(context), computeElementType(computeElementType)
{
    // Initialize tokenizer
    tokenizer = new CLIPTokenizer();

    // Initialize model components (this compiles shaders)
    clipEncoder = new CLIPTextEncoder(ctx, computeElementType);
    unet = new SDUNet(ctx, computeElementType, 2, kLatentHeight, kLatentWidth);
    vaeDecoder = new VAEDecoder(ctx, computeElementType, 1, kLatentHeight, kLatentWidth);

    // Initialize kernels
    initializeKernels();

    // Initialize DDIM sampler
    // SD 1.5 uses: 1000 train steps, beta_start=0.00085, beta_end=0.012, scaled_linear schedule
    DiffusionSchedule schedule(kTrainSteps, 0.00085f, 0.012f, /*scaled_linear=*/true);
    sampler = std::make_unique<DDIMSampler>(ctx, computeElementType, std::move(schedule), kDefaultInferenceSteps);

    // Allocate persistent buffers
    allocateBuffers();
}

// ============================================================================
// Kernel and Buffer Initialization
// ============================================================================

void SDImageGenerator::initializeKernels()
{
    // VAE input scaling kernel: output = input / 0.18215
    const float vaeScalingFactor = 0.18215f;
    vaeScaleKernel = ctx.elementwise(
        ctx.exprBuffer(0) * ctx.exprConstant(1.0f / vaeScalingFactor), 4)
        .type(computeElementType)
        .build();

    // Duplicate kernel: [1, H, W, C] → [2, H, W, C] (duplicates batch dim for CFG)
    latentDuplicateKernel = ctx.elementwise(
        duplicate(ctx.exprBuffer(0), 0, 2), 4)
        .type(computeElementType)
        .build();

    // Embedding concat kernel: concatenates [1,S,D] + [1,S,D] → [2,S,D]
    embedConcatKernel = ctx.elementwise(
        concat(ctx.exprBuffer(0), ctx.exprBuffer(1), 0), 3)
        .type(computeElementType)
        .build();
}

void SDImageGenerator::allocateBuffers()
{
    const int latentSize = 1 * kLatentHeight * kLatentWidth * kLatentChannels;
    const size_t elementSize = getElementTypeSize(computeElementType);

    // Note: tokenIds and latent are created in generateImage() with actual data

    // Latent buffer for DDIM sampling (second buffer for double buffering)
    latentNext = ctx.createTensor(
        computeElementType,
        Shape{1, kLatentHeight, kLatentWidth, kLatentChannels},
        nullptr,
        latentSize * elementSize,
        "LatentNext");

    // Noise prediction buffer for batched CFG [2, H, W, C] = [uncond, cond]
    noisePredBatched = ctx.createTensor(
        computeElementType,
        Shape{2, kLatentHeight, kLatentWidth, kLatentChannels},
        nullptr,
        2 * latentSize * elementSize,
        "NoisePredBatched");

    // Batched latent for CFG (holds [uncond_latent, cond_latent])
    latentBatched = ctx.createTensor(
        computeElementType,
        Shape{2, kLatentHeight, kLatentWidth, kLatentChannels},
        nullptr,
        2 * latentSize * elementSize,
        "LatentBatched");

    // Scaled latent for VAE input
    scaledLatent = ctx.createTensor(
        computeElementType,
        Shape{1, kLatentHeight, kLatentWidth, kLatentChannels},
        nullptr,
        latentSize * elementSize,
        "ScaledLatent");

    // Output image buffer
    outputImage = ctx.createTensor(
        computeElementType,
        Shape{1, kImageHeight, kImageWidth, 3},
        nullptr,
        (uint64_t)1 * kImageHeight * kImageWidth * 3 * elementSize,
        "OutputImage");
}

// ============================================================================
// Model Loading
// ============================================================================

void SDImageGenerator::loadModels(const String& modelsDir)
{
    // Ensure trailing separator
    String dir = modelsDir;
    if (!dir.endsWith("/") && !dir.endsWith("\\"))
        dir = dir + "/";

    // Load tokenizer vocabulary and merges
    String vocabPath = dir + "vocab.json";
    String mergesPath = dir + "merges.txt";
    if (SLANG_FAILED(tokenizer->load(vocabPath, mergesPath)))
        throw std::runtime_error("Failed to load tokenizer");

    // Load CLIP text encoder
    {
        String clipPath = dir + "clip.safetensors";
        auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, clipPath.getBuffer());

        // Auto-detect weight prefix by probing for a known weight
        String clipPrefix = "";
        WeightInfo probe;
        if (weights.getWeightInfo("text_model.embeddings.token_embedding.weight", &probe))
        {
            clipPrefix = "text_model.";
        }
        clipEncoder->loadParams(weights, clipPrefix);
    }

    // Load UNet
    {
        String unetPath = dir + "unet.safetensors";
        auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, unetPath.getBuffer());
        unet->loadParams(weights);
    }

    // Load VAE decoder
    {
        String vaePath = dir + "vae.safetensors";
        auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, vaePath.getBuffer());
        vaeDecoder->loadParams(weights);
    }

    modelsLoaded = true;
}

// ============================================================================
// Random Latent Generation
// ============================================================================

void SDImageGenerator::fillRandomLatent(float* data, int count, uint32_t seed)
{
    // Simple Box-Muller transform for Gaussian noise
    srand(seed);
    for (int i = 0; i < count; i += 2)
    {
        float u1 = (float)(rand() + 1) / ((float)RAND_MAX + 2);
        float u2 = (float)(rand() + 1) / ((float)RAND_MAX + 2);
        float r = std::sqrt(-2.0f * std::log(u1));
        float theta = 2.0f * 3.14159265358979f * u2;
        data[i] = r * std::cos(theta);
        if (i + 1 < count)
            data[i + 1] = r * std::sin(theta);
    }
}

// ============================================================================
// Image Generation
// ============================================================================

TensorView SDImageGenerator::generateImage(
    const String& prompt,
    uint32_t seed,
    int inferenceSteps,
    float guidanceScale)
{
    if (!modelsLoaded)
    {
        return TensorView();
    }

    // Recreate sampler if inference steps changed
    if (inferenceSteps != sampler->inference_steps)
    {
        DiffusionSchedule schedule(kTrainSteps, 0.00085f, 0.012f, /*scaled_linear=*/true);
        sampler = std::make_unique<DDIMSampler>(ctx, computeElementType, std::move(schedule), inferenceSteps);
    }

    bool useCFG = guidanceScale > 1.0f;

    // Performance timing
    using Clock = std::chrono::high_resolution_clock;
    auto totalStart = Clock::now();
    double clipTimeMs = 0.0, diffusionTimeMs = 0.0, vaeTimeMs = 0.0;

    // ========================================================================
    // Step 1: Tokenize prompt (and empty prompt for CFG)
    // ========================================================================
    callbacks.reportStatus("Tokenizing...");
    List<int> tokens = tokenizer->encode(prompt, kMaxTokenLength);

    // Create conditional token IDs tensor (Int32)
    List<int> tokenData;
    tokenData.setCount(kMaxTokenLength);
    for (int i = 0; i < kMaxTokenLength; i++)
    {
        tokenData[i] = (i < (int)tokens.getCount()) ? tokens[i] : CLIPTokenizer::kEndOfText;
    }
    tokenIds = ctx.createTensor(
        ElementType::Int32,
        Shape{1, kMaxTokenLength},
        tokenData.getBuffer(),
        (uint64_t)tokenData.getCount() * sizeof(int),
        "TokenIds");

    // For CFG, also create unconditional (empty prompt) tokens
    Tensor uncondTokenIds;
    if (useCFG)
    {
        List<int> uncondTokens = tokenizer->encode("", kMaxTokenLength);
        List<int> uncondTokenData;
        uncondTokenData.setCount(kMaxTokenLength);
        for (int i = 0; i < kMaxTokenLength; i++)
        {
            uncondTokenData[i] =
                (i < (int)uncondTokens.getCount()) ? uncondTokens[i] : CLIPTokenizer::kEndOfText;
        }
        uncondTokenIds = ctx.createTensor(
            ElementType::Int32,
            Shape{1, kMaxTokenLength},
            uncondTokenData.getBuffer(),
            (uint64_t)uncondTokenData.getCount() * sizeof(int),
            "UncondTokenIds");
    }

    // ========================================================================
    // Step 2: CLIP text encoding
    // ========================================================================
    callbacks.reportStatus("Encoding text (CLIP)...");
    auto clipStart = Clock::now();

    // For CFG, we create batched embeddings [2, 77, 768] = [uncond, cond]
    // For non-CFG, just [1, 77, 768]
    TensorView textEmbeddings;
    Tensor textEmbeddingsTensor; // Keep tensor alive for the function duration

    if (useCFG)
    {
        // CLIP uses scratch intermediates (allocateResultBuffer -> allocScratchTensor).
        // Wrap in ScratchScope so these allocations don't accumulate across the run.
        Context::ScratchScope clipScope(ctx);

        // Encode unconditional (empty prompt)
        TensorView uncondEmbed =
            clipEncoder->allocateResultBuffer(computeElementType, kMaxTokenLength, 1);
        {
            auto task = ctx.createTask();
            clipEncoder
                ->queueExecute(task, uncondEmbed, uncondTokenIds.getView(), kMaxTokenLength, 1);
            task.execute();
        }

        // Encode conditional (user prompt)
        TensorView condEmbed =
            clipEncoder->allocateResultBuffer(computeElementType, kMaxTokenLength, 1);
        {
            auto task = ctx.createTask();
            clipEncoder->queueExecute(task, condEmbed, tokenIds.getView(), kMaxTokenLength, 1);
            task.execute();
        }

        // Concatenate along batch dimension: [uncond, cond] → [2, 77, 768]
        textEmbeddingsTensor = ctx.createTensor(
            computeElementType,
            Shape{2, kMaxTokenLength, 768},
            nullptr,
            (uint64_t)2 * kMaxTokenLength * 768 * getElementTypeSize(computeElementType),
            "BatchedTextEmbeddings");
        {
            auto task = ctx.createTask();
            embedConcatKernel.queueExecute(
                task,
                textEmbeddingsTensor.getView(),
                {uncondEmbed, condEmbed});
            task.execute();
        }
        textEmbeddings = textEmbeddingsTensor.getView();
    }
    else
    {
        Context::ScratchScope clipScope(ctx);
        textEmbeddings = clipEncoder->allocateResultBuffer(computeElementType, kMaxTokenLength, 1);
        auto task = ctx.createTask();
        clipEncoder->queueExecute(task, textEmbeddings, tokenIds.getView(), kMaxTokenLength, 1);
        task.execute();
    }

    clipTimeMs = std::chrono::duration<double, std::milli>(Clock::now() - clipStart).count();

    // ========================================================================
    // Step 3: Initialize random latent
    // ========================================================================
    const int latentSize = 1 * kLatentHeight * kLatentWidth * kLatentChannels;
    List<float> latentData;
    latentData.setCount(latentSize);
    fillRandomLatent(latentData.getBuffer(), latentSize, seed);
    latent = ctx.createTensorFromFloat(
        computeElementType,
        Shape{1, kLatentHeight, kLatentWidth, kLatentChannels},
        latentData.getBuffer(),
        latentData.getCount(),
        "Latent");

    // ========================================================================
    // Step 4: DDIM sampling loop with CFG
    // ========================================================================
    callbacks.reportStatus("Denoising...");
    auto diffusionStart = Clock::now();

    // Use Tensor for swapping
    Tensor currentLatent = latent;
    Tensor nextLatent = latentNext;

    for (int i = 0; i < inferenceSteps; i++)
    {
        // Check for cancellation before each step
        if (cancellationToken && cancellationToken->cancelled)
        {
            printf("  Cancelled at step %d/%d\n", i + 1, inferenceSteps);
            return TensorView();
        }

        int t = sampler->timesteps[i];
        callbacks.reportProgress(i + 1, inferenceSteps);

        // IMPORTANT: UNet and sampler code allocates many scratch tensors.
        // Scope them to one diffusion step so memory does not "leak" (grow) across steps.
        {
            Context::ScratchScope diffusionStepScope(ctx);

            if (useCFG)
            {
                // Duplicate latent to batch dimension: [1, H, W, C] → [2, H, W, C]
                {
                    auto task = ctx.createTask();
                    latentDuplicateKernel.queueExecute(
                        task,
                        latentBatched.getView(),
                        currentLatent.getView());
                    task.execute();
                }

                // Run UNet once with batched inputs: [2, H, W, C] latent, [2, 77, 768] context
                {
                    auto task = ctx.createTask();
                    unet->queueExecute(
                        task,
                        noisePredBatched.getView(),
                        latentBatched.getView(),
                        t,
                        textEmbeddings);
                    task.execute();
                }

                // Fused CFG + DDIM step: applies CFG combination and DDIM update in one kernel
                {
                    auto task = ctx.createTask();
                    sampler->stepWithCFG(
                        task,
                        nextLatent.getView(),
                        currentLatent.getView(),
                        noisePredBatched.getView(),
                        guidanceScale,
                        i);
                    task.execute();
                }
            }
            else
            {
                // No CFG - single UNet pass
                TensorView noisePred = noisePredBatched.getView();
                noisePred.shape = Shape{1, kLatentHeight, kLatentWidth, kLatentChannels};
                {
                    auto task = ctx.createTask();
                    unet->queueExecute(
                        task,
                        noisePred,
                        currentLatent.getView(),
                        t,
                        textEmbeddings);
                    task.execute();
                }

                // DDIM update step
                {
                    auto task = ctx.createTask();
                    sampler
                        ->step(task, nextLatent.getView(), currentLatent.getView(), noisePred, i);
                    task.execute();
                }
            }

            // Swap latent buffers
            std::swap(currentLatent, nextLatent);
        }
    }

    diffusionTimeMs =
        std::chrono::duration<double, std::milli>(Clock::now() - diffusionStart).count();

    // ========================================================================
    // Step 5: Scale latent for VAE and decode
    // ========================================================================
    callbacks.reportStatus("Decoding with VAE...");
    auto vaeStart = Clock::now();

    {
        auto task = ctx.createTask();
        ctx.pushAllocScope();
        vaeScaleKernel.queueExecute(task, scaledLatent.getView(), currentLatent.getView());
        task.execute();
        ctx.popAllocScope();
    }
    {
        auto task = ctx.createTask();
        ctx.pushAllocScope();
        vaeDecoder->queueExecute(task, outputImage.getView(), scaledLatent.getView());
        task.execute();
        ctx.popAllocScope();
    }

    vaeTimeMs = std::chrono::duration<double, std::milli>(Clock::now() - vaeStart).count();

    // Store performance stats
    lastPerfStats.clipTimeMs = clipTimeMs;
    lastPerfStats.diffusionTimeMs = diffusionTimeMs;
    lastPerfStats.vaeTimeMs = vaeTimeMs;
    lastPerfStats.totalTimeMs =
        std::chrono::duration<double, std::milli>(Clock::now() - totalStart).count();
    lastPerfStats.inferenceSteps = inferenceSteps;

    return outputImage.getView();
}
