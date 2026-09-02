// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Stable Diffusion Example
// With --test: runs all component tests
// Without --test (via CLI): generates an image

#include "clip-encoder-test.h"
#include "example-base/mlkl-app-base.h"
#include "example-base/test-utils.h"
#include "sd-image-generator.h"
#include "shared/diffusion_model_api.h"
#include "tokenizer-test.h"
#include "unet-test.h"
#include "vae-decoder-test.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <memory>

using namespace Slang;
using namespace mlkl;

static const ExampleResources resourceBase("stable-diffusion");

struct DiffusionModelHandle
{
    std::unique_ptr<Context> ctx;
    RefPtr<SDImageGenerator> generator;
    Tensor outputF32; // Float32 output for uniform API
    ElementType computeElementType = ElementType::Float32;
};

static ElementType getElementTypeFromPrecision(ModelPrecision precision)
{
    return precision == ModelPrecision_Fp16 ? ElementType::Float16 : ElementType::Float32;
}

static bool equalsIgnoreCase(const char* a, const char* b)
{
    if (!a || !b)
        return false;
    while (*a && *b)
    {
        if (std::tolower(*a) != std::tolower(*b))
            return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

// ============================================================================
// Test Mode
// ============================================================================

static SlangResult testSDEndToEnd(Context& ctx, ElementType elementType, const char* deviceLabel)
{
    printf("--- End-to-End Image Generation Test (%s) ---\n", deviceLabel);

    // Create generator and load models
    RefPtr<SDImageGenerator> generator = new SDImageGenerator(ctx, elementType);
    String modelsDir = getTestFilePath("models/stable-diffusion");
    if (modelsDir.getLength() == 0)
    {
        printf("  SKIP: models directory not found\n");
        return SLANG_E_NOT_FOUND;
    }
    try
    {
        generator->loadModels(modelsDir);
    }
    catch (const std::exception& e)
    {
        printf("  FAIL: could not load models: %s\n", e.what());
        return SLANG_FAIL;
    }

    // Fixed generation parameters for reproducibility
    const char* prompt = "a beautiful sunset over mountains, digital art, highly detailed";
    const uint32_t seed = 1377;
    const int steps = SDImageGenerator::kDefaultInferenceSteps;
    const float guidanceScale = 7.5f;

    printf("  Prompt: \"%s\"\n", prompt);
    printf("  Seed: %u, Steps: %d, Guidance: %.1f\n", seed, steps, guidanceScale);

    TensorView imageView = generator->generateImage(prompt, seed, steps, guidanceScale);
    if (!imageView)
    {
        printf("  FAIL: generateImage returned null\n");
        return SLANG_FAIL;
    }

    // Read back image data as float
    const int width = SDImageGenerator::kImageWidth;
    const int height = SDImageGenerator::kImageHeight;
    const int channels = 3;
    const int expectedSize = width * height * channels;

    List<float> imageData;
    imageData.setCount(expectedSize);
    uint64_t readCount = ctx.readTensorAsFloat(imageView, imageData.getBuffer(), expectedSize);

    if ((int)readCount != expectedSize)
    {
        printf(
            "  FAIL: unexpected image size %lld (expected %d)\n",
            (long long)readCount,
            expectedSize);
        return SLANG_FAIL;
    }

    // Compute image statistics
    ImageStats stats;
    computeImageStatsFromFloat(imageData, width, height, channels, stats);

    printf("  Image stats:\n");
    const char* chNames[] = {"R", "G", "B"};
    for (int c = 0; c < 3; ++c)
    {
        printf(
            "    %s: mean=%.6f min=%.6f max=%.6f std=%.6f\n",
            chNames[c],
            stats.channels[c].mean,
            stats.channels[c].min,
            stats.channels[c].max,
            stats.channels[c].stddev);
    }

    // Reference stats
    ImageStats expected;
    expected.channels[0] = {0.531223, 0.011765, 1.000000, 0.263076}; // R
    expected.channels[1] = {0.366146, 0.000000, 1.000000, 0.216159}; // G
    expected.channels[2] = {0.343651, 0.000000, 1.000000, 0.281777}; // B

    // Check against reference (tolerances for mean, min/max, stddev)
    if (!stats.checkForMatch(expected, /*tolMean=*/0.01, /*tolMinMax=*/0.05, /*tolStd=*/0.01))
    {
        printf("  FAIL: image stats do not match reference\n");
        return SLANG_FAIL;
    }

    printf("  PASS\n");
    return SLANG_OK;
}

static SlangResult runTests(Context& ctx, ElementType elementType)
{
    printf("=== Running Stable Diffusion Tests ===\n\n");

    // Run end-to-end test on both coopmat and non-coopmat devices.
    // If both pass, skip the component tests.
    bool e2ePassed = true;

    SlangResult e2eResult =
        testSDEndToEnd(ctx, elementType, ctx.isTensorCoreEnabled() ? "coopmat" : "non-coopmat");
    if (SLANG_FAILED(e2eResult))
        e2ePassed = false;

    {
        bool needAlt = ctx.isTensorCoreEnabled();
        if (needAlt)
        {
            printf("\n");
            Context altCtx(ContextDesc{.useTensorCore = false});
            SlangResult altResult = testSDEndToEnd(altCtx, elementType, "non-coopmat");
            if (SLANG_FAILED(altResult))
                e2ePassed = false;
        }
    }

    if (e2ePassed)
    {
        printf("\n=== End-to-end tests passed — skipping component tests ===\n");
        return SLANG_OK;
    }
    printf("\n=== Running Component Tests ===\n\n");

    bool anyFailures = false;

    // Test tokenizer
    printf("--- Tokenizer Tests ---\n");
    if (SLANG_FAILED(testCLIPTokenizer()))
        anyFailures = true;

    // Test VAE decoder
    printf("\n--- VAE Decoder Tests ---\n");
    if (SLANG_FAILED(testVAEDecoderSD15(ctx, elementType)))
        anyFailures = true;
    if (elementType == ElementType::Float16)
    {
        printf("\n--- VAE FP16 vs FP32 (layer-by-layer) ---\n");
        if (SLANG_FAILED(testVAEDecoderSD15_half_vs_float(ctx)))
            anyFailures = true;
    }

    // Test UNet
    printf("\n--- UNet Tests ---\n");
    if (SLANG_FAILED(testSDUNet(ctx, elementType)))
        anyFailures = true;

    // Test CLIP encoder
    printf("\n--- CLIP Encoder Tests ---\n");
    if (SLANG_FAILED(testCLIPEncoderSD15(ctx, elementType)))
        anyFailures = true;

    if (!anyFailures)
    {
        printf("\n=== All tests passed! ===\n");
        return SLANG_OK;
    }

    printf("\n=== Tests completed with failures ===\n");
    return SLANG_FAIL;
}

// ============================================================================
// DLL API exports
// ============================================================================

extern "C"
{

    int initModel(const DiffusionModelDesc* desc, DiffusionModelHandle** outHandle)
    {
        if (!outHandle || !desc || !desc->context)
            return 0;

        DiffusionModelHandle* handle = new DiffusionModelHandle();

        handle->ctx = std::make_unique<Context>(Slang::ComPtr<IContext>(desc->context));

        handle->computeElementType = getElementTypeFromPrecision(desc->precision);

        printf("Initializing SD generator (compiling shaders)...\n");
        handle->generator = new SDImageGenerator(*handle->ctx, handle->computeElementType);
        handle->generator->callbacks.set(
            desc->progressCallback,
            desc->statusCallback,
            desc->callbackUserData);

        handle->generator->callbacks.reportStatus("Loading models...");
        String modelsDir = desc->modelsDir && desc->modelsDir[0]
                               ? String(desc->modelsDir)
                               : getTestFilePath("models/stable-diffusion");
        try
        {
            handle->generator->loadModels(modelsDir);
        }
        catch (const std::exception& e)
        {
            printf("Failed to load models: %s\n", e.what());
            delete handle;
            *outHandle = nullptr;
            return 0;
        }

        // Pre-allocate Float32 output buffer for uniform API
        int w = handle->generator->getImageWidth();
        int h = handle->generator->getImageHeight();
        handle->outputF32 = handle->ctx->createTensor(
            ElementType::Float32,
            Shape(1, h, w, 3),
            nullptr,
            (uint64_t)h * w * 3 * sizeof(float),
            "output_f32");

        *outHandle = handle;
        return 1;
    }

    IContext* getContext(DiffusionModelHandle* handle)
    {
        return handle ? handle->ctx->get() : nullptr;
    }

    void getModelInfo(DiffusionModelInfo* outInfo)
    {
        if (!outInfo)
            return;
        memset(outInfo, 0, sizeof(*outInfo));
        outInfo->displayName = "Stable Diffusion 1.5";
        outInfo->defaultWidth = 512;
        outInfo->defaultHeight = 512;
        outInfo->defaultSteps = 30;
        outInfo->maxSteps = 50;
        outInfo->defaultGuidanceScale = 7.5f;
        outInfo->precision = ModelPrecision_Fp16;
        outInfo->numPrecisionOptions = 2;
        outInfo->precisionOptions[0] = ModelPrecision_Fp16;
        outInfo->precisionOptions[1] = ModelPrecision_Fp32;
        outInfo->defaultPrecisionIndex = 0;
        outInfo->numResolutionOptions = 1;
        outInfo->resolutionOptions[0] = 512;
        outInfo->defaultResolutionIndex = 0;
    }

    int getOutputResolution(DiffusionModelHandle* handle, int* outWidth, int* outHeight)
    {
        if (!handle || !handle->generator || !outWidth || !outHeight)
            return 0;
        *outWidth = handle->generator->getImageWidth();
        *outHeight = handle->generator->getImageHeight();
        return 1;
    }

    int setOutputResolution(DiffusionModelHandle* handle, int width, int height)
    {
        if (!handle || !handle->generator || width <= 0 || height <= 0)
            return 0;
        // SD 1.5 implementation is fixed-size in this DLL build.
        return (width == handle->generator->getImageWidth() &&
                height == handle->generator->getImageHeight())
                   ? 1
                   : 0;
    }

    int runInference(
        DiffusionModelHandle* handle,
        const DiffusionRunParams* params,
        rhi::IBuffer** outBuffer)
    {
        if (!handle || !handle->generator)
        {
            if (outBuffer)
                *outBuffer = nullptr;
            return 0;
        }

        try
        {
            const char* prompt =
                (params && params->prompt && params->prompt[0])
                    ? params->prompt
                    : "a beautiful sunset over mountains, digital art, highly detailed";
            unsigned int seed = params ? params->seed : 1377;
            float guidanceScale =
                (params && params->guidanceScale > 0) ? params->guidanceScale : 7.5f;

            // Steps: use param value, default to SD's 30 if 0
            int steps = (params && params->steps > 0) ? params->steps
                                                      : SDImageGenerator::kDefaultInferenceSteps;

            printf("=== Stable Diffusion Image Generation ===\n\n");
            printf("Prompt: \"%s\"\n", prompt);
            printf("Seed: %u\n", seed);
            printf("Steps: %d\n", steps);
            printf("Guidance scale: %.1f\n\n", guidanceScale);

            printf("Generating image...\n");
            handle->generator->callbacks.set(
                params->progressCallback,
                params->statusCallback,
                params->callbackUserData);
            handle->generator->cancellationToken = params->cancellationToken;
            TensorView imageView =
                handle->generator->generateImage(prompt, seed, steps, guidanceScale);
            handle->generator->cancellationToken = nullptr;

            if (!imageView)
            {
                // Check if this was a cancellation or a real failure
                if (params->cancellationToken && params->cancellationToken->cancelled)
                {
                    printf("Generation cancelled.\n");
                    if (outBuffer)
                        *outBuffer = nullptr;
                    return DiffusionResult_Cancelled;
                }
                printf("Failed to generate image\n");
                if (outBuffer)
                    *outBuffer = nullptr;
                return DiffusionResult_Error;
            }

            // Print performance stats
            const auto& perf = handle->generator->getLastPerfStats();
            printf("\n=== Performance ===\n");
            printf("  CLIP encoding:        %7.1f ms\n", perf.clipTimeMs);
            printf(
                "  Diffusion (%2d steps): %7.1f ms (%.1f ms/step)\n",
                perf.inferenceSteps,
                perf.diffusionTimeMs,
                perf.msPerStep());
            printf("  VAE decoding:         %7.1f ms\n", perf.vaeTimeMs);
            printf("  Total:                %7.1f ms\n", perf.totalTimeMs);

            // Always return Float32 for uniform API
            if (outBuffer)
            {
                if (imageView.elementType == ElementType::Float32)
                {
                    // Already Float32 — return directly
                    *outBuffer = imageView.bufferView.buffer;
                    if (*outBuffer)
                        (*outBuffer)->addRef();
                }
                else
                {
                    // Convert to Float32 via readback + re-upload
                    uint64_t elemCount = imageView.shape.getElementCount();
                    List<float> floatData;
                    floatData.setCount((Index)elemCount);
                    handle->ctx->readTensorAsFloat(imageView, floatData.getBuffer(), elemCount);
                    handle->outputF32 = handle->ctx->createTensor(
                        ElementType::Float32,
                        imageView.shape,
                        floatData.getBuffer(),
                        (uint64_t)floatData.getCount() * sizeof(float),
                        "output_f32");
                    rhi::IBuffer* buf = handle->outputF32.getView().bufferView.buffer;
                    *outBuffer = buf;
                    if (buf)
                        buf->addRef();
                }
            }
            return DiffusionResult_Success;
        }
        catch (const std::exception& e)
        {
            printf("Unhandled exception: %s\n", e.what());
            if (outBuffer)
                *outBuffer = nullptr;
            return DiffusionResult_Error;
        }
        catch (const Slang::Exception& e)
        {
            printf("Unhandled Slang exception: %s\n", e.Message.getBuffer());
            if (outBuffer)
                *outBuffer = nullptr;
            return DiffusionResult_Error;
        }
    }

    void destroyModel(DiffusionModelHandle* handle)
    {
        delete handle;
    }

    int testMain(int argc, char** argv)
    {
        try
        {
            bool profileMode = false;
            ModelPrecision precision = ModelPrecision_Fp32;

            for (int i = 1; i < argc; i++)
            {
                if (strcmp(argv[i], "--profile") == 0)
                    profileMode = true;
                else if (strcmp(argv[i], "--fp16") == 0)
                    precision = ModelPrecision_Fp16;
                else if (strcmp(argv[i], "--fp32") == 0)
                    precision = ModelPrecision_Fp32;
                else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
                {
                    const char* p = argv[++i];
                    if (equalsIgnoreCase(p, "fp16") || equalsIgnoreCase(p, "f16") ||
                        equalsIgnoreCase(p, "half"))
                        precision = ModelPrecision_Fp16;
                }
            }

            ElementType elementType = getElementTypeFromPrecision(precision);
            Context ctx;

            if (profileMode)
            {
                printf("GPU profiling enabled\n\n");
                ctx.setCollectPerfMeasurements(true);
            }

            SlangResult result = runTests(ctx, elementType);

            if (profileMode)
            {
                ctx.printPerfMeasurements();
            }
            ctx.printMemoryStats();
            return SLANG_SUCCEEDED(result) ? 0 : 1;
        }
        catch (const std::exception& e)
        {
            printf("Unhandled exception: %s\n", e.what());
            return 1;
        }
        catch (const Slang::Exception& e)
        {
            printf("Unhandled Slang exception: %s\n", e.Message.getBuffer());
            return 1;
        }
    }

} // extern "C"
