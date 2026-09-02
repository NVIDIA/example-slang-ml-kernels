// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include <mlkl/mlkl.h>

#include "core/slang-io.h"
#include "core/slang-platform.h"
#include "example-base/mlkl-app-base.h"
#include "example-base/image-utils.h"
#include "half.h"
#include "shared/diffusion_model_api.h"
#include "slang-com-ptr.h"
#include "stb_image.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace mlkl;
using Slang::Index;
using Slang::List;
using Slang::String;
using Slang::StringBuilder;

struct ModelApi
{
    int (*initModel)(const DiffusionModelDesc* desc, DiffusionModelHandle** outHandle) = nullptr;
    mlkl::IContext* (*getContext)(DiffusionModelHandle* handle) = nullptr;
    int (*getOutputResolution)(DiffusionModelHandle* handle, int* outWidth, int* outHeight) =
        nullptr;
    int (*runInference)(
        DiffusionModelHandle* handle,
        const DiffusionRunParams* params,
        rhi::IBuffer** outBuffer) = nullptr;
    void (*destroyModel)(DiffusionModelHandle* handle) = nullptr;
    int (*testMain)(int argc, char** argv) = nullptr;
};

static String getExecutableDir()
{
    StringBuilder pathBuilder;
    if (SLANG_FAILED(Slang::PlatformUtil::getInstancePath(pathBuilder)))
        return String();
    String exePath(pathBuilder);
    String parentDir = Slang::Path::getParentDirectory(exePath);
    return parentDir;
}

static bool loadModelLibrary(
    const char* moduleName,
    ModelApi& api,
    Slang::SharedLibrary::Handle* outHandle)
{
    String baseDir = getExecutableDir();
    Slang::SharedLibrary::Handle handle = nullptr;
    if (baseDir.getLength() > 0)
    {
        StringBuilder pathBuilder;
        Slang::Path::combineIntoBuilder(
            Slang::UnownedStringSlice(baseDir.getBuffer()),
            Slang::UnownedStringSlice(moduleName),
            pathBuilder);
        String modulePath(pathBuilder);
        if (SLANG_FAILED(Slang::SharedLibrary::load(modulePath.getBuffer(), handle)))
            handle = nullptr;
    }
    if (!handle)
    {
        if (SLANG_FAILED(Slang::SharedLibrary::load(moduleName, handle)))
        {
            printf("Failed to load model module: %s\n", moduleName);
            return false;
        }
    }

    api.initModel =
        (decltype(api.initModel))Slang::SharedLibrary::findSymbolAddressByName(handle, "initModel");
    api.getContext = (decltype(api.getContext))
        Slang::SharedLibrary::findSymbolAddressByName(handle, "getContext");
    api.getOutputResolution = (decltype(api.getOutputResolution))
        Slang::SharedLibrary::findSymbolAddressByName(handle, "getOutputResolution");
    api.runInference = (decltype(api.runInference))Slang::SharedLibrary::findSymbolAddressByName(
        handle,
        "runInference");
    api.destroyModel = (decltype(api.destroyModel))Slang::SharedLibrary::findSymbolAddressByName(
        handle,
        "destroyModel");
    api.testMain =
        (decltype(api.testMain))Slang::SharedLibrary::findSymbolAddressByName(handle, "testMain");

    if (!api.initModel || !api.runInference || !api.destroyModel || !api.testMain)
    {
        printf("Model module is missing required exports.\n");
        Slang::SharedLibrary::unload(handle);
        return false;
    }
    *outHandle = handle;
    return true;
}

static void cliStatusCallback(const char* status, void* /*userData*/)
{
    if (status)
        printf("  %s\n", status);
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

static ModelPrecision parsePrecision(const char* precision)
{
    if (equalsIgnoreCase(precision, "fp16") || equalsIgnoreCase(precision, "float16") ||
        equalsIgnoreCase(precision, "f16") || equalsIgnoreCase(precision, "half"))
        return ModelPrecision_Fp16;
    if (equalsIgnoreCase(precision, "fp32") || equalsIgnoreCase(precision, "float32") ||
        equalsIgnoreCase(precision, "f32"))
        return ModelPrecision_Fp32;
    if (equalsIgnoreCase(precision, "bf16") || equalsIgnoreCase(precision, "bfloat16"))
        return ModelPrecision_BF16;
    if (equalsIgnoreCase(precision, "fp8") || equalsIgnoreCase(precision, "float8"))
        return ModelPrecision_FP8;
    if (equalsIgnoreCase(precision, "auto"))
        return ModelPrecision_Auto;
    return ModelPrecision_Auto;
}

int main(int argc, char** argv)
{
    // Model descriptor (passed to model DLL)
    DiffusionModelDesc desc = {};
    desc.precision = ModelPrecision_Auto;
    desc.statusCallback = cliStatusCallback;

    // CLI-owned settings (not passed to model)
    bool testMode = false;
    bool profileMode = false;
    bool profileStages = false;
    int warmupRuns = 0;

    String prompt;
    String outputPath = "result.png";
    String modelName = "sd15";
    String imagePath;

    DiffusionRunParams runParams = {};
    runParams.seed = 1377;
    runParams.steps = 0;            // 0 = model default
    runParams.guidanceScale = 0.0f; // 0 = model default (SD uses 7.5, Flux2 uses 0)
    runParams.statusCallback = cliStatusCallback;
    runParams.referenceImageData = nullptr;
    runParams.referenceImageWidth = 0;
    runParams.referenceImageHeight = 0;

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--test") == 0)
        {
            testMode = true;
        }
        else if (strcmp(argv[i], "--profile") == 0)
        {
            profileMode = true;
        }
        else if (strcmp(argv[i], "--profile-stages") == 0)
        {
            profileStages = true;
            profileMode = true;
        }
        else if (strcmp(argv[i], "--warmup-runs") == 0 && i + 1 < argc)
        {
            warmupRuns = atoi(argv[++i]);
            if (warmupRuns < 0)
                warmupRuns = 0;
        }
        else if (strcmp(argv[i], "--check-scratch-leaks") == 0)
        {
            desc.checkScratchLeaks = 1;
        }
        else if (strcmp(argv[i], "--break-on-scratch-leak") == 0)
        {
            desc.breakOnScratchLeak = 1;
            desc.checkScratchLeaks = 1;
        }
        else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc)
        {
            desc.precision = parsePrecision(argv[++i]);
        }
        else if ((strcmp(argv[i], "--gen") == 0) && i + 1 < argc)
        {
            prompt = argv[++i];
        }
        else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc)
        {
            outputPath = argv[++i];
        }
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
        {
            runParams.seed = (unsigned int)atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)
        {
            runParams.steps = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--guidance") == 0 && i + 1 < argc)
        {
            runParams.guidanceScale = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc)
        {
            desc.width = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc)
        {
            desc.height = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
        {
            modelName = argv[++i];
        }
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc)
        {
            imagePath = argv[++i];
        }
    }

    // Resolve model library name
    ModelApi api = {};
    Slang::SharedLibrary::Handle moduleHandle = nullptr;
    String moduleName;
    if (equalsIgnoreCase(modelName.getBuffer(), "sd15"))
        moduleName = "stable-diffusion";
    else if (equalsIgnoreCase(modelName.getBuffer(), "flux2"))
        moduleName = "flux-2";
    else
        moduleName = modelName;

    if (!loadModelLibrary(moduleName.getBuffer(), api, &moduleHandle))
        return 1;

    // Test mode: delegate entirely to the model's testMain
    if (testMode)
    {
        int result = api.testMain(argc, argv);
        Slang::SharedLibrary::unload(moduleHandle);
        return result;
    }

    // Set up run params
    if (prompt.getLength() > 0)
        runParams.prompt = prompt.getBuffer();
    runParams.outputPath = outputPath.getBuffer();

    // Create an MLKL context for the model DLL.
    mlkl::Context mlklCtx;
    rhi::IDevice* device = mlklCtx.getDevice();
    if (!device)
    {
        printf("Failed to create RHI device.\n");
        Slang::SharedLibrary::unload(moduleHandle);
        return 1;
    }

    desc.context = mlklCtx.get();

    // Initialize model (shares the host context)
    DiffusionModelHandle* model = nullptr;
    if (!api.initModel(&desc, &model))
    {
        printf("Failed to initialize model.\n");
        Slang::SharedLibrary::unload(moduleHandle);
        return 1;
    }

    // Get the IContext from the model for profiling control (public COM API).
    mlkl::IContext* ctx = nullptr;
    if (api.getContext)
        ctx = api.getContext(model);

    // ========================================================================
    // Load reference image (if --image was specified)
    // ========================================================================
    List<float> refImageData;
    if (imagePath.getLength() > 0)
    {
        int imgW = 0, imgH = 0, imgChannels = 0;
        unsigned char* pixels =
            stbi_load(imagePath.getBuffer(), &imgW, &imgH, &imgChannels, 3);
        if (!pixels)
        {
            printf("Failed to load reference image: %s\n", imagePath.getBuffer());
            api.destroyModel(model);
            Slang::SharedLibrary::unload(moduleHandle);
            return 1;
        }

        printf("Loaded reference image: %s (%dx%d)\n", imagePath.getBuffer(), imgW, imgH);

        // Compute target dimensions: scale proportionally to fit within 1M pixels
        int dstW = imgW;
        int dstH = imgH;
        const int maxPixels = 1024 * 1024;
        if (dstW * dstH > maxPixels)
        {
            float scale = std::sqrt((float)maxPixels / (float)(dstW * dstH));
            dstW = (int)(dstW * scale);
            dstH = (int)(dstH * scale);
        }

        // Round to multiple of 16
        dstW = (dstW / 16) * 16;
        dstH = (dstH / 16) * 16;
        if (dstW < 16) dstW = 16;
        if (dstH < 16) dstH = 16;

        printf("  Final reference size: %dx%d\n", dstW, dstH);

        // Bilinear scale from source to destination (RGB uint8 -> float [0,1])
        resizeImageBilinearToFloat(pixels, imgW, imgH, refImageData, dstW, dstH);
        stbi_image_free(pixels);

        runParams.referenceImageData = refImageData.getBuffer();
        runParams.referenceImageWidth = dstW;
        runParams.referenceImageHeight = dstH;
        printf("  Reference image ready (%dx%d, %d pixels)\n", dstW, dstH, dstW * dstH);
    }

    // ========================================================================
    // Warmup runs (CLI-controlled)
    // ========================================================================
    if (warmupRuns > 0)
    {
        printf("\nWarming up (%d runs)...\n", warmupRuns);
        if (ctx)
            ctx->setCollectPerfMeasurements(false);  // disable profiling during warmup

        DiffusionRunParams warmupParams = runParams;
        if (warmupParams.steps == 0 || warmupParams.steps > 2)
            warmupParams.steps = 2;

        for (int i = 0; i < warmupRuns; i++)
        {
            Slang::ComPtr<rhi::IBuffer> warmupBuf;
            api.runInference(model, &warmupParams, warmupBuf.writeRef());
        }
        printf("Warmup complete.\n\n");
    }

    // ========================================================================
    // Profiled inference run
    // ========================================================================
    if (profileMode && ctx)
    {
        printf("GPU profiling enabled\n\n");
        ctx->setCollectPerfMeasurements(true);
    }

    Slang::ComPtr<rhi::IBuffer> outputBuffer;
    int resultCode = api.runInference(model, &runParams, outputBuffer.writeRef());

    if (profileMode && ctx)
        ctx->printPerfMeasurements();
    if (ctx)
        ctx->printMemoryStats();

    // Query output resolution
    int outputWidth = 0;
    int outputHeight = 0;
    if (resultCode == 0)
    {
        if (!api.getOutputResolution(model, &outputWidth, &outputHeight))
        {
            printf("Failed to query output resolution.\n");
            resultCode = -1;
        }
    }

    // Read output buffer and save image BEFORE destroying model
    if (resultCode == 0 && outputBuffer)
    {
        size_t elementCount = (size_t)outputWidth * (size_t)outputHeight * 3;
        List<float> imageData;
        imageData.setCount((Index)elementCount);
        device->readBuffer(
            outputBuffer,
            0,
            imageData.getCount() * sizeof(float),
            imageData.getBuffer());
        outputBuffer = nullptr;

        writeImagePNG(outputPath.getBuffer(), outputWidth, outputHeight, 3, imageData);
        printf("Image saved to %s (%dx%d)\n", outputPath.getBuffer(), outputWidth, outputHeight);
    }

    // All cleanup happens inside the DLL (no cross-heap issues)
    api.destroyModel(model);
    Slang::SharedLibrary::unload(moduleHandle);

    return resultCode;
}
