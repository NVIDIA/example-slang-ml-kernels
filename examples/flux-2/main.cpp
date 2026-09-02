// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Flux 2 Example
// With --test: runs component tests
// Without --test (via CLI): runs image generation

#include "half.h"
#include "example-base/mlkl-app-base.h"
#include "example-base/test-utils.h"
#include "flux-denoiser-test.h"
#include "flux-image-generator.h"
#include "qwen-encoder.h"
#include "shared/diffusion_model_api.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mlkl/mlkl.h>

using namespace Slang;
using namespace mlkl;

struct DiffusionModelHandle
{
    std::unique_ptr<Context> ctx;
    std::unique_ptr<Flux2ImageGenerator> generator;
    Tensor lastOutputF32; // Kept alive for CLI readback
    int outputWidth = 0;
    int outputHeight = 0;
};

// ============================================================================
// Helpers
// ============================================================================

static List<float> readTensorAsFloatList(Context& ctx, const TensorView& view)
{
    auto v = ctx.readTensorAsFloat(view);
    List<float> result;
    result.addRange(v.data(), (Index)v.size());
    return result;
}

// ============================================================================
// Test mode
// ============================================================================

static SlangResult testFlux2EndToEnd(Context& ctx, const char* deviceLabel)
{
    printf("--- End-to-End Image Generation Test (%s) ---\n", deviceLabel);

    const int width = 512;
    const int height = 512;

    Flux2ImageGenerator generator(ctx, width, height);
    if (SLANG_FAILED(generator.loadModels()))
    {
        printf("  FAIL: could not load models\n");
        return SLANG_FAIL;
    }

    const char* prompt = "a beautiful crystal ball on a sandy beach";
    const uint32_t seed = 42;
    const int steps = Flux2ImageGenerator::kDefaultSteps;
    const float guidanceScale = 0.0f;

    printf("  Prompt: \"%s\"\n", prompt);
    printf("  Seed: %u, Steps: %d, Guidance: %.1f\n", seed, steps, guidanceScale);
    printf("  Resolution: %dx%d\n", width, height);

    TensorView imageView = generator.generateImage(prompt, seed, steps, guidanceScale);
    if (!imageView)
    {
        printf("  FAIL: generateImage returned null\n");
        return SLANG_FAIL;
    }

    List<float> imageData = readTensorAsFloatList(ctx, imageView);
    const int channels = 3;
    const int expectedSize = width * height * channels;

    if (imageData.getCount() != expectedSize)
    {
        printf(
            "  FAIL: unexpected image size %lld (expected %d)\n",
            (long long)imageData.getCount(),
            expectedSize);
        return SLANG_FAIL;
    }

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

    ImageStats expected;
    expected.channels[0] = {0.731476, 0.019608, 1.000000, 0.177259};
    expected.channels[1] = {0.704289, 0.000000, 1.000000, 0.150407};
    expected.channels[2] = {0.654489, 0.000000, 1.000000, 0.207235};

    if (!stats.checkForMatch(expected, 0.03, 0.01, 0.01))
    {
        printf("  FAIL: image stats do not match reference\n");
        return SLANG_FAIL;
    }

    printf("  PASS\n");
    return SLANG_OK;
}

static SlangResult runTests(Context& ctx, ElementType elementType)
{
    printf("=== Flux 2 Tests ===\n");

    bool anyFailures = false;

    printf("\n--- Qwen3 Encoder Tests ---\n");
    if (SLANG_FAILED(testQwen3Encoder(ctx, ElementType::BFloat16, WeightPrecision::BF16)))
        anyFailures = true;
    if (SLANG_FAILED(testQwen3Encoder(ctx, ElementType::BFloat16, WeightPrecision::FP8)))
        anyFailures = true;


    printf("\n--- Flux 2 VAE Encoder Test ---\n");
    if (SLANG_FAILED(testFlux2VaeEncoder(ctx, ElementType::BFloat16)))
        anyFailures = true;

    printf("\n--- Flux 2 Encode Reference Image Pipeline Test ---\n");
    if (SLANG_FAILED(testFlux2EncodeReferenceImage(ctx, ElementType::BFloat16)))
        anyFailures = true;

    bool e2ePassed = true;
    SlangResult e2eResult =
        testFlux2EndToEnd(ctx, ctx.isTensorCoreEnabled() ? "coopmat" : "non-coopmat");
    if (SLANG_FAILED(e2eResult))
        e2ePassed = false;

    {
        bool needAlt = ctx.isTensorCoreEnabled();
        if (needAlt)
        {
            printf("\n");
            ContextDesc altDesc;
            altDesc.scratchPoolSize = 1024ULL * 1024 * 1024;
            altDesc.useTensorCore = false;
            Context altCtx(altDesc);
            SlangResult altResult = testFlux2EndToEnd(altCtx, "non-coopmat");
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

    printf("\n--- Tokenizer Tests ---\n");
    if (SLANG_FAILED(testQwenTokenizer()))
        anyFailures = true;

    printf("\n--- Flux 2 Denoiser Tests ---\n");
    if (SLANG_FAILED(testFlux2Denoiser(ctx, elementType)))
        anyFailures = true;

    printf("\n--- Flux 2 VAE Decoder Test ---\n");
    if (SLANG_FAILED(testFlux2VaeDecoder(ctx, ElementType::BFloat16)))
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

static WeightPrecision modelPrecisionToWeightPrecision(ModelPrecision mp)
{
    switch (mp)
    {
    case ModelPrecision_FP8:
        return WeightPrecision::FP8;
    case ModelPrecision_BF16:
        return WeightPrecision::BF16;
    default:
        return WeightPrecision::Auto;
    }
}

extern "C"
{

    int initModel(const DiffusionModelDesc* desc, DiffusionModelHandle** outHandle)
    {
        if (!outHandle || !desc || !desc->context)
            return 0;

        DiffusionModelHandle* handle = new DiffusionModelHandle();

        handle->ctx = std::make_unique<Context>(Slang::ComPtr<IContext>(desc->context));

        handle->outputWidth =
            desc->width > 0 ? desc->width : Flux2ImageGenerator::kDefaultImageSize;
        handle->outputHeight =
            desc->height > 0 ? desc->height : Flux2ImageGenerator::kDefaultImageSize;

        WeightPrecision wp = modelPrecisionToWeightPrecision(desc->precision);

        handle->generator = std::make_unique<Flux2ImageGenerator>(
            *handle->ctx,
            handle->outputWidth,
            handle->outputHeight,
            wp);
        handle->generator->callbacks.set(
            desc->progressCallback,
            desc->statusCallback,
            desc->callbackUserData);
        if (SLANG_FAILED(handle->generator->loadModels()))
        {
            printf("Failed to load Flux 2 models.\n");
            delete handle;
            *outHandle = nullptr;
            return 0;
        }

        int w = handle->outputWidth;
        int h = handle->outputHeight;
        handle->lastOutputF32 =
            handle->ctx
                ->createTensor(ElementType::Float32, Shape(1, h, w, 3), nullptr, 0, "output_f32");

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
        outInfo->displayName = "Flux 2 Klein";
        outInfo->defaultWidth = 1024;
        outInfo->defaultHeight = 1024;
        outInfo->defaultSteps = Flux2ImageGenerator::kDefaultSteps;
        outInfo->maxSteps = Flux2ImageGenerator::kMaxSteps;
        outInfo->defaultGuidanceScale = 0.0f;
        outInfo->precision = ModelPrecision_FP8;
        outInfo->numResolutionOptions = 4;
        outInfo->resolutionOptions[0] = 512;
        outInfo->resolutionOptions[1] = 768;
        outInfo->resolutionOptions[2] = 1024;
        outInfo->resolutionOptions[3] = 1280;
        outInfo->defaultResolutionIndex = 2;
        outInfo->supportsImagePrompt = true;
        outInfo->numPrecisionOptions = 2;
        outInfo->precisionOptions[0] = ModelPrecision_FP8;
        outInfo->precisionOptions[1] = ModelPrecision_BF16;
        outInfo->defaultPrecisionIndex = 0;
    }

    int getOutputResolution(DiffusionModelHandle* handle, int* outWidth, int* outHeight)
    {
        if (!outWidth || !outHeight)
            return 0;
        if (handle)
        {
            *outWidth = handle->outputWidth;
            *outHeight = handle->outputHeight;
        }
        else
        {
            *outWidth = Flux2ImageGenerator::kDefaultImageSize;
            *outHeight = Flux2ImageGenerator::kDefaultImageSize;
        }
        return 1;
    }

    int setOutputResolution(DiffusionModelHandle* handle, int width, int height)
    {
        if (!handle || !handle->generator || width <= 0 || height <= 0)
            return 0;

        if (SLANG_FAILED(handle->generator->setOutputResolution(width, height)))
            return 0;

        handle->outputWidth = width;
        handle->outputHeight = height;
        handle->lastOutputF32 = handle->ctx->createTensor(
            ElementType::Float32,
            Shape(1, height, width, 3),
            nullptr,
            0,
            "output_f32");
        return 1;
    }

    int runInference(
        DiffusionModelHandle* handle,
        const DiffusionRunParams* params,
        rhi::IBuffer** outBuffer)
    {
        if (!handle || !handle->generator || !params)
        {
            if (outBuffer)
                *outBuffer = nullptr;
            return 0;
        }

        try
        {
            const char* prompt =
                params->prompt ? params->prompt : "a beautiful crystal ball on a sandy beach";

            int steps = params->steps > 0 ? params->steps : Flux2ImageGenerator::kDefaultSteps;
            steps = std::min(steps, Flux2ImageGenerator::kMaxSteps);

            float guidanceScale = params->guidanceScale;
            handle->generator->callbacks.set(
                params->progressCallback,
                params->statusCallback,
                params->callbackUserData);
            handle->generator->cancellationToken = params->cancellationToken;

            TensorView imageView;
            if (params->referenceImageData && params->referenceImageWidth > 0 &&
                params->referenceImageHeight > 0)
            {
                int refW = params->referenceImageWidth;
                int refH = params->referenceImageHeight;
                int refPixels = refW * refH;
                List<uint16_t> bf16Data;
                bf16Data.setCount((Index)refPixels * 3);
                for (int j = 0; j < refPixels * 3; j++)
                {
                    float v = params->referenceImageData[j] * 2.0f - 1.0f;
                    bf16Data[j] = floatToBFloat16(v);
                }
                auto refTensor = handle->ctx->createTensor(
                    ElementType::BFloat16,
                    Shape(1, refH, refW, 3),
                    bf16Data.getBuffer(),
                    bf16Data.getCount() * sizeof(uint16_t),
                    "ref_image_input");

                int refPackedW = refW / 16;
                int refPackedH = refH / 16;

                imageView = handle->generator->generateImageWithRef(
                    prompt,
                    params->seed,
                    steps,
                    guidanceScale,
                    refTensor.getView(),
                    refPackedW,
                    refPackedH);
            }
            else
            {
                imageView =
                    handle->generator->generateImage(prompt, params->seed, steps, guidanceScale);
            }
            handle->generator->cancellationToken = nullptr;

            if (!imageView)
            {
                if (outBuffer)
                    *outBuffer = nullptr;
                return DiffusionResult_Cancelled;
            }

            // Convert BFloat16 output to Float32 via GPU blit.
            {
                auto task = handle->ctx->createTask();
                handle->ctx->blit(
                    task,
                    handle->lastOutputF32.getView(),
                    {0, 0, 0, 0},
                    imageView,
                    {0, 0, 0, 0},
                    imageView.shape,
                    {});
                task.execute();
            }

            if (outBuffer)
            {
                rhi::IBuffer* buf = handle->lastOutputF32.getView().bufferView.buffer;
                *outBuffer = buf;
                if (buf)
                    buf->addRef();
            }

            return DiffusionResult_Success;
        }
        catch (const std::exception& e)
        {
            printf("Inference error: %s\n", e.what());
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
            for (int i = 1; i < argc; i++)
            {
                if (strcmp(argv[i], "--profile") == 0)
                    profileMode = true;
            }

            Context ctx;
            if (profileMode)
            {
                printf("GPU profiling enabled\n\n");
                ctx.setCollectPerfMeasurements(true);
            }

            SlangResult result = runTests(ctx, ElementType::BFloat16);

            if (profileMode)
                ctx.printPerfMeasurements();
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
