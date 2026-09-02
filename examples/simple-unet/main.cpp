// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// An example showing how to build a simple unet model to produce
// 32x32 MNIST digit images unconditioned in a diffusion process.

#include "../shared/ddim-sampler.h"
#include "example-base/mlkl-app-base.h"
#include "simple-unet.h"
#include "test-unet-model.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace mlkl;
static const ExampleResources resourceBase("simple-unet");

struct SimpleUNetProgram : public TestBase
{
    mlkl::Context ctx;

    SlangResult execute(int argc, char* argv[])
    {
        parseOption(argc, argv);

        // Check for comparison test flags
        for (int i = 1; i < argc; i++)
        {
            if (strcmp(argv[i], "--compare-up0") == 0)
            {
                printf("Running up block 0 comparison test...\n\n");
                return testUpBlock0(ctx);
            }
            if (strcmp(argv[i], "--compare-down0") == 0)
            {
                printf("Running down block 0 comparison test...\n\n");
                return testDownBlock0(ctx);
            }
            if (strcmp(argv[i], "--compare-conv0") == 0)
            {
                printf("Running initial conv (conv0) comparison test...\n\n");
                return testInitialConv(ctx);
            }
            if (strcmp(argv[i], "--compare-time-embed") == 0)
            {
                printf("Running time embedding comparison test...\n\n");
                return testTimeEmbedding(ctx);
            }
            if (strcmp(argv[i], "--compare") == 0)
            {
                printf("Running full UNet PyTorch comparison test...\n\n");
                return testUNetModelAgainstPyTorch(ctx);
            }
        }

        SLANG_RETURN_ON_FAIL(testUNetModel());

        printf("all tests passed!\n");
        return SLANG_OK;
    }

    SlangResult testCheck(bool condition, const char* testName, const char* message)
    {
        if (!condition)
        {
            printf("%s: check failed: %s\n", testName, message);
            return SLANG_FAIL;
        }
        return SLANG_OK;
    }

#define TEST_CHECK(testName, condition) \
    SLANG_RETURN_ON_FAIL(testCheck((condition), (testName), #condition))

    void initImage(std::vector<float>& imageData, int width, int height, int channels = 1)
    {
        uint32_t seed = 171;
        std::mt19937 gen(seed);

        std::normal_distribution<float> dist(0.0f, 1.0f);
        imageData.resize(width * height * channels);

        for (size_t i = 0; i < imageData.size(); i++)
        {
            imageData[i] = dist(gen);
        }
    }

    SlangResult loadModel(UNetModel& model, const char* modelWeightsPath)
    {
        Slang::String resolvedPath =
            resourceBase.resolveResource(modelWeightsPath);
        if (!Slang::File::exists(resolvedPath))
        {
            printf(
                "Model weights not found at %s, make sure to run train.py to generate the model!\n",
                resolvedPath.getBuffer());
            return SLANG_FAIL;
        }
        auto weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, resolvedPath.getBuffer());
        model.loadParams(weights);
        return SLANG_OK;
    }

    SlangResult testUNetModel()
    {
        UNetModel model(ctx, 1, 1);
        SLANG_RETURN_ON_FAIL(loadModel(model, "models/simple-unet.safetensors"));

        uint32_t imageSize = 32;
        int outputChannelCount = 1;
        int inputChannelCount = 1;

        std::vector<float> inputImageData;
        initImage(inputImageData, imageSize, imageSize, inputChannelCount);

        int trainingSteps = 500;
        int inferenceSteps = 50;
        DiffusionSchedule schedule(trainingSteps, 0.0001f, 0.02f, /*scaled_linear=*/false);
        DDIMSampler sampler(
            ctx,
            ElementType::Float32,
            std::move(schedule),
            inferenceSteps);

        auto imageAStorage = ctx.createTensor(
            ElementType::Float32,
            Shape(1, imageSize, imageSize, inputChannelCount),
            inputImageData.data(),
            inputImageData.size() * sizeof(float),
            "imageA");
        auto imageA = imageAStorage.getView();
        auto imageB = ctx.allocScratchTensor(
            ElementType::Float32,
            Shape(1, imageSize, imageSize, inputChannelCount),
            "imageB");
        auto outputImage = imageA;

        renderDocBeginFrame();
        auto task = ctx.createTask();
        Context::ScratchScope scratchScope(ctx);

        auto predictedNoise = ctx.allocScratchTensor(
            ElementType::Float32,
            Shape(1, imageSize, imageSize, inputChannelCount),
            "predictedNoise");
        for (int step = 0; step < inferenceSteps; step++)
        {
            int t = sampler.timesteps[step];
            model.queueExecute(task, predictedNoise, imageA, t);

            sampler.step(task, imageB, imageA, predictedNoise, step);

            outputImage = imageB;
            std::swap(imageA, imageB);
        }
        auto startTime = std::chrono::high_resolution_clock::now();
        task.execute();
        auto endTime = std::chrono::high_resolution_clock::now();
        auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
        printf("Inference Time: %lld ms\n", (long long)elapsedMs);
        renderDocEndFrame();

        // Read back final image
        printf(
            "Output tensor shape: [%d, %d, %d, %d], element count: %zu\n",
            outputImage.shape[0],
            outputImage.shape[1],
            outputImage.shape[2],
            outputImage.shape[3],
            outputImage.shape.getElementCount());

        size_t elementCount = outputImage.shape.getElementCount();
        std::vector<float> outputImageData(elementCount);
        ctx.readTensorAsFloat(outputImage, outputImageData.data(), elementCount);
        printf("Read %zu floats from output buffer\n", elementCount);

        // Normalize from [-1, 1] (training range) to [0, 255] for PNG output.
        std::vector<uint8_t> imageBytes(elementCount);
        for (size_t i = 0; i < elementCount; i++)
        {
            float v = outputImageData[i];
            v = std::max(-1.0f, std::min(1.0f, v));
            imageBytes[i] = static_cast<uint8_t>((v + 1.0f) * 0.5f * 255.0f);
        }
        writeImagePNG("output.png", imageSize, imageSize, outputChannelCount, imageBytes.data());
        return SLANG_OK;
    }
};

int main(int argc, char** argv)
{
    SimpleUNetProgram app;
    if (SLANG_FAILED(app.execute(argc, argv)))
    {
        return -1;
    }
    return 0;
}
