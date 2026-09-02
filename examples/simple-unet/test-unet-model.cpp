// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/**
 * Test UNet model by comparing C++ output against PyTorch reference.
 *
 * Usage:
 * 1. Run train.py to generate models/simple-unet.safetensors
 * 2. Run dump_unet_reference.py to generate ref_input.bin, ref_output.bin, etc.
 * 3. Run this test to compare C++ output against PyTorch reference
 */

#include "test-unet-model.h"

#include "example-base/mlkl-app-base.h"
#include "simple-unet.h"

#include <cmath>
#include <fstream>
#include <vector>

using namespace mlkl;

// Helper to load a binary file of floats
static std::vector<float> loadFloatBin(const char* inFilepath)
{
    const ExampleResources resourceBase("simple-unet");
    std::string filepath = resourceBase.resolveResource(inFilepath).getBuffer();

    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        printf("ERROR: Could not open file: %s\n", filepath.c_str());
        return {};
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<float> data(size / sizeof(float));
    if (!file.read(reinterpret_cast<char*>(data.data()), size))
    {
        printf("ERROR: Could not read file: %s\n", filepath.c_str());
        return {};
    }

    return data;
}

// Helper to load a binary file of int32
static std::vector<int32_t> loadInt32Bin(const char* inFilepath)
{
    const ExampleResources resourceBase("simple-unet");
    std::string filepath = resourceBase.resolveResource(inFilepath).getBuffer();

    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        printf("ERROR: Could not open file: %s\n", filepath.c_str());
        return {};
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<int32_t> data(size / sizeof(int32_t));
    if (!file.read(reinterpret_cast<char*>(data.data()), size))
    {
        printf("ERROR: Could not read file: %s\n", filepath.c_str());
        return {};
    }

    return data;
}

// Compute statistics of a float array
static void printStats(const char* name, const float* data, size_t count)
{
    if (count == 0)
        return;

    float minVal = data[0], maxVal = data[0], sum = 0;
    int nanCount = 0, infCount = 0;

    for (size_t i = 0; i < count; i++)
    {
        if (std::isnan(data[i]))
            nanCount++;
        else if (std::isinf(data[i]))
            infCount++;
        else
        {
            minVal = std::min(minVal, data[i]);
            maxVal = std::max(maxVal, data[i]);
            sum += data[i];
        }
    }

    printf("  %s: min=%.4f, max=%.4f, mean=%.4f", name, minVal, maxVal, sum / count);
    if (nanCount > 0)
        printf(", NaN=%d", nanCount);
    if (infCount > 0)
        printf(", Inf=%d", infCount);
    printf("\n");
}

// Compare two float arrays and report differences
static bool compareArrays(
    const char* name,
    const float* ref,
    const float* test,
    size_t count,
    float tolerance = 1e-3f)
{
    float maxAbsDiff = 0;
    float maxRelDiff = 0;
    size_t maxDiffIdx = 0;
    int mismatchCount = 0;

    for (size_t i = 0; i < count; i++)
    {
        float absDiff = std::abs(ref[i] - test[i]);
        float relDiff = (std::abs(ref[i]) > 1e-6f) ? absDiff / std::abs(ref[i]) : absDiff;

        if (absDiff > maxAbsDiff)
        {
            maxAbsDiff = absDiff;
            maxRelDiff = relDiff;
            maxDiffIdx = i;
        }

        if (absDiff > tolerance)
        {
            mismatchCount++;
        }
    }

    printf("\n%s Comparison:\n", name);
    printf(
        "  Max absolute diff: %.6f at index %zu (ref=%.4f, test=%.4f)\n",
        maxAbsDiff,
        maxDiffIdx,
        ref[maxDiffIdx],
        test[maxDiffIdx]);
    printf("  Max relative diff: %.6f\n", maxRelDiff);
    printf(
        "  Mismatches (>%.1e): %d / %zu (%.2f%%)\n",
        tolerance,
        mismatchCount,
        count,
        100.0f * mismatchCount / count);

    bool passed = (maxAbsDiff < tolerance);
    printf("  Result: %s\n", passed ? "PASSED" : "FAILED");

    return passed;
}

// Helper: load model weights from safetensors
static WeightFile loadModelWeights(Context& ctx)
{
    const ExampleResources resourceBase("simple-unet");
    auto weightsPath = resourceBase.resolveResource("models/simple-unet.safetensors");
    return ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsPath.getBuffer());
}

// Helper: read tensor as float vector
static std::vector<float> readTensor(Context& ctx, const TensorView& view)
{
    size_t count = view.shape.getElementCount();
    std::vector<float> data(count);
    ctx.readTensorAsFloat(view, data.data(), count);
    return data;
}

SlangResult testUpBlock0(Context& ctx)
{
    printf("========================================\n");
    printf("Up Block 0 Test - C++ vs PyTorch\n");
    printf("========================================\n\n");

    // Load reference data
    printf("Loading reference data...\n");
    auto refBeforeUp0 = loadFloatBin("ref_before_up0.bin");
    auto refUp0AfterConcat = loadFloatBin("ref_up0_after_concat.bin");
    auto refUp0AfterConv1 = loadFloatBin("ref_up0_after_conv1.bin");
    auto refAfterUp0 = loadFloatBin("ref_after_up0.bin");
    auto refTimeEmbed = loadFloatBin("ref_time_embed.bin");

    if (refBeforeUp0.empty() || refAfterUp0.empty())
    {
        printf("ERROR: Could not load reference files. Run dump_unet_reference.py first.\n");
        return SLANG_FAIL;
    }

    printf("  Ref before up0 (bottleneck): %zu floats\n", refBeforeUp0.size());
    printf("  Ref up0 after concat: %zu floats\n", refUp0AfterConcat.size());
    printf("  Ref up0 after conv1: %zu floats\n", refUp0AfterConv1.size());
    printf("  Ref after up0: %zu floats\n", refAfterUp0.size());

    printStats("Ref Before Up0", refBeforeUp0.data(), refBeforeUp0.size());
    printStats("Ref After Concat", refUp0AfterConcat.data(), refUp0AfterConcat.size());
    printStats("Ref After Up0", refAfterUp0.data(), refAfterUp0.size());

    const int bottleneckSize = 2;
    const int bottleneckChannels = 1024;
    const int timeEmbedDim = 32;

    // Load full UNet model
    printf("\nLoading C++ UNet model...\n");
    UNetModel model(ctx, 1, 1);
    auto weights = loadModelWeights(ctx);
    model.loadParams(weights);
    printf("  Model loaded successfully.\n");

    // Create input tensors from reference data
    auto bottleneckTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, bottleneckSize, bottleneckSize, bottleneckChannels),
        refBeforeUp0.data(),
        refBeforeUp0.size() * sizeof(float),
        "bottleneck");

    auto timeEmbedTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, timeEmbedDim),
        refTimeEmbed.data(),
        refTimeEmbed.size() * sizeof(float),
        "timeEmbed");

    // Test the concat operation
    printf("\nTesting concat operation...\n");

    auto concatOutput = ctx.allocScratchTensor(
        ElementType::Float32,
        Shape(1, bottleneckSize, bottleneckSize, 2 * bottleneckChannels),
        "concatOut");

    auto task = ctx.createTask();
    TensorView bottleneckView = bottleneckTensor.getView();
    model.concatKernel.queueExecute(task, concatOutput, {bottleneckView, bottleneckView});
    task.execute();

    auto cppConcat = readTensor(ctx, concatOutput);
    printf("  C++ concat output: %zu floats\n", cppConcat.size());
    printStats("C++ After Concat", cppConcat.data(), cppConcat.size());

    bool concatPassed = compareArrays(
        "Concat",
        refUp0AfterConcat.data(),
        cppConcat.data(),
        std::min(refUp0AfterConcat.size(), cppConcat.size()),
        0.01f);

    if (!concatPassed)
    {
        printf("\nConcat failed! First 20 values:\n");
        printf("  Index |    PyTorch |       C++ |      Diff\n");
        printf("  ------|------------|-----------|----------\n");
        for (int i = 0; i < 20 && i < (int)refUp0AfterConcat.size(); i++)
        {
            float diff = cppConcat[i] - refUp0AfterConcat[i];
            printf("  %5d | %10.4f | %9.4f | %9.4f\n", i, refUp0AfterConcat[i], cppConcat[i], diff);
        }
    }

    // Test the full up block
    printf("\nTesting full up block 0...\n");
    auto& upBlock0 = model.upBlocks[0];

    auto concatRefTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, bottleneckSize, bottleneckSize, 2 * bottleneckChannels),
        refUp0AfterConcat.data(),
        refUp0AfterConcat.size() * sizeof(float),
        "up0ConcatInput");

    auto upOutput = upBlock0.allocOutput(
        ElementType::Float32,
        bottleneckSize,
        bottleneckSize,
        1);

    task = ctx.createTask();
    upBlock0.queueExecute(task, upOutput, concatRefTensor.getView(), timeEmbedTensor.getView());
    task.execute();

    auto cppUpOutput = readTensor(ctx, upOutput);
    printf("  C++ up0 output: %zu floats\n", cppUpOutput.size());
    printStats("C++ After Up0", cppUpOutput.data(), cppUpOutput.size());

    bool upBlockPassed = compareArrays(
        "Up Block 0",
        refAfterUp0.data(),
        cppUpOutput.data(),
        std::min(refAfterUp0.size(), cppUpOutput.size()),
        0.01f);

    printf("\nFirst 20 up0 output values:\n");
    printf("  Index |    PyTorch |       C++ |      Diff\n");
    printf("  ------|------------|-----------|----------\n");
    for (int i = 0; i < 20 && i < (int)refAfterUp0.size(); i++)
    {
        float diff = cppUpOutput[i] - refAfterUp0[i];
        const char* marker = (std::abs(diff) > 0.01f) ? " <-- DIFF" : "";
        printf("  %5d | %10.4f | %9.4f | %9.4f%s\n",
            i, refAfterUp0[i], cppUpOutput[i], diff, marker);
    }

    bool passed = concatPassed && upBlockPassed;
    printf("\n========================================\n");
    printf("Up Block 0 Test %s\n", passed ? "PASSED" : "FAILED");
    printf("  Concat: %s\n", concatPassed ? "PASSED" : "FAILED");
    printf("  Up Block: %s\n", upBlockPassed ? "PASSED" : "FAILED");
    printf("========================================\n");

    return passed ? SLANG_OK : SLANG_FAIL;
}

SlangResult testDownBlock0(Context& ctx)
{
    printf("========================================\n");
    printf("Down Block 0 Test - C++ vs PyTorch\n");
    printf("========================================\n\n");

    printf("Loading reference data...\n");
    auto refAfterConv0 = loadFloatBin("ref_after_conv0.bin");
    auto refTimeEmbed = loadFloatBin("ref_time_embed.bin");
    auto refAfterDown0 = loadFloatBin("ref_after_down0.bin");

    if (refAfterConv0.empty() || refAfterDown0.empty())
    {
        printf("ERROR: Could not load reference files. Run dump_unet_reference.py first.\n");
        return SLANG_FAIL;
    }

    printf("  Ref after conv0: %zu floats\n", refAfterConv0.size());
    printf("  Ref time embed: %zu floats\n", refTimeEmbed.size());
    printf("  Ref after down0: %zu floats\n", refAfterDown0.size());

    printStats("Ref After Conv0", refAfterConv0.data(), refAfterConv0.size());
    printStats("Ref Time Embed", refTimeEmbed.data(), refTimeEmbed.size());
    printStats("Ref After Down0", refAfterDown0.data(), refAfterDown0.size());

    // Load full UNet model
    printf("\nLoading C++ UNet model...\n");
    UNetModel model(ctx, 1, 1);
    auto weights = loadModelWeights(ctx);
    model.loadParams(weights);
    printf("  Model loaded successfully.\n");

    const int imageSize = 32;
    const int conv0OutChannels = 64;
    const int timeEmbedDim = 32;

    auto inputTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, imageSize, imageSize, conv0OutChannels),
        refAfterConv0.data(),
        refAfterConv0.size() * sizeof(float),
        "down0Input");

    auto timeEmbedTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, timeEmbedDim),
        refTimeEmbed.data(),
        refTimeEmbed.size() * sizeof(float),
        "timeEmbed");

    auto& downBlock0 = model.downBlocks[0];

    printf("\nRunning C++ down block 0...\n");
    auto outputTensor = downBlock0.allocOutput(
        ElementType::Float32,
        imageSize,
        imageSize,
        1);

    auto task = ctx.createTask();
    downBlock0.queueExecute(task, outputTensor, inputTensor.getView(), timeEmbedTensor.getView());
    task.execute();

    auto cppOutput = readTensor(ctx, outputTensor);
    printf("  C++ output: %zu floats\n", cppOutput.size());
    printStats("C++ After Down0", cppOutput.data(), cppOutput.size());

    printf("\n========================================\n");
    printf("Comparison Results\n");
    printf("========================================\n");

    bool passed = compareArrays(
        "Down Block 0 Output",
        refAfterDown0.data(),
        cppOutput.data(),
        std::min(refAfterDown0.size(), cppOutput.size()),
        0.01f);

    printf("\nFirst 20 output values:\n");
    printf("  Index |    PyTorch |       C++ |      Diff\n");
    printf("  ------|------------|-----------|----------\n");
    for (int i = 0; i < 20 && i < (int)refAfterDown0.size(); i++)
    {
        float diff = cppOutput[i] - refAfterDown0[i];
        const char* marker = (std::abs(diff) > 0.01f) ? " <-- DIFF" : "";
        printf("  %5d | %10.4f | %9.4f | %9.4f%s\n",
            i, refAfterDown0[i], cppOutput[i], diff, marker);
    }

    printf("\n========================================\n");
    printf("Down Block 0 Test %s\n", passed ? "PASSED" : "FAILED");
    printf("========================================\n");

    return passed ? SLANG_OK : SLANG_FAIL;
}

SlangResult testInitialConv(Context& ctx)
{
    printf("========================================\n");
    printf("Initial Conv (conv0) Test - C++ vs PyTorch\n");
    printf("========================================\n\n");

    printf("Loading reference data...\n");
    auto refInput = loadFloatBin("ref_input.bin");
    auto refAfterConv0 = loadFloatBin("ref_after_conv0.bin");

    if (refInput.empty() || refAfterConv0.empty())
    {
        printf("ERROR: Could not load reference files. Run dump_unet_reference.py first.\n");
        return SLANG_FAIL;
    }

    const int imageSize = 32;
    const int inputChannels = 1;
    const int outputChannels = 64;

    printf("  Ref input: %zu floats\n", refInput.size());
    printf("  Ref after conv0: %zu floats\n", refAfterConv0.size());
    printStats("Ref Input", refInput.data(), refInput.size());
    printStats("Ref After Conv0", refAfterConv0.data(), refAfterConv0.size());

    auto inputTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, imageSize, imageSize, inputChannels),
        refInput.data(),
        refInput.size() * sizeof(float),
        "testInput");

    // Create conv0 using public API
    printf("\nCreating Conv2DKernel (conv0) via public API...\n");
    auto conv0 = ctx.conv2d(ElementType::Float32, inputChannels, outputChannels)
                     .kernel(3).stride(1).padding(1)
                     .layout(TensorLayout::NHWC)
                     .build();

    // Load weights from safetensors
    auto weights = loadModelWeights(ctx);
    conv0.loadTorchParams(weights, "conv0");
    printf("  Conv0 loaded successfully.\n");

    // Allocate output and execute
    printf("\nRunning C++ conv0...\n");
    auto outputTensor = ctx.allocScratchTensor(
        ElementType::Float32,
        Shape(1, imageSize, imageSize, outputChannels),
        "conv0_out");

    auto task = ctx.createTask();
    conv0.queueExecute(task, outputTensor, inputTensor.getView());
    task.execute();

    auto cppOutput = readTensor(ctx, outputTensor);
    printf("  C++ output: %zu floats\n", cppOutput.size());
    printStats("C++ After Conv0", cppOutput.data(), cppOutput.size());

    printf("\n========================================\n");
    printf("Comparison Results\n");
    printf("========================================\n");

    bool passed = compareArrays(
        "Conv0 Output",
        refAfterConv0.data(),
        cppOutput.data(),
        std::min(refAfterConv0.size(), cppOutput.size()),
        0.01f);

    printf("\nFirst 20 output values:\n");
    printf("  Index |    PyTorch |       C++ |      Diff\n");
    printf("  ------|------------|-----------|----------\n");
    for (int i = 0; i < 20 && i < (int)refAfterConv0.size(); i++)
    {
        float diff = cppOutput[i] - refAfterConv0[i];
        const char* marker = (std::abs(diff) > 0.01f) ? " <-- DIFF" : "";
        printf("  %5d | %10.4f | %9.4f | %9.4f%s\n",
            i, refAfterConv0[i], cppOutput[i], diff, marker);
    }

    printf("\n========================================\n");
    printf("Initial Conv Test %s\n", passed ? "PASSED" : "FAILED");
    printf("========================================\n");

    return passed ? SLANG_OK : SLANG_FAIL;
}

SlangResult testTimeEmbedding(Context& ctx)
{
    printf("========================================\n");
    printf("Time Embedding Test - C++ vs PyTorch\n");
    printf("========================================\n\n");

    printf("Loading reference data...\n");
    auto refTimestep = loadInt32Bin("ref_timestep.bin");
    auto refSinusoidal = loadFloatBin("ref_sinusoidal_embed.bin");
    auto refTimeEmbed = loadFloatBin("ref_time_embed.bin");

    if (refTimestep.empty() || refTimeEmbed.empty())
    {
        printf("ERROR: Could not load reference files. Run dump_unet_reference.py first.\n");
        return SLANG_FAIL;
    }

    int timestep = refTimestep[0];
    printf("  Timestep: %d\n", timestep);
    printf("  Ref sinusoidal: %zu floats\n", refSinusoidal.size());
    printf("  Ref time embed (after linear+ReLU): %zu floats\n", refTimeEmbed.size());

    if (!refSinusoidal.empty())
        printStats("Ref Sinusoidal", refSinusoidal.data(), refSinusoidal.size());
    printStats("Ref Time Embed", refTimeEmbed.data(), refTimeEmbed.size());

    // Build the sinusoidal + linear kernels using the public API
    const int timeEmbedDim = 32;

    printf("\nBuilding time embedding kernels via public API...\n");

    // Sinusoidal embedding kernel
    auto sinusoidalKernel = makeSinusoidalEmbeddingKernel(ctx, timeEmbedDim);

    // Linear + ReLU kernel
    auto linearKernel = ctx.linear(ElementType::Float32, ElementType::Float32)
                            .outputExpr(relu(ctx.exprKernelOutput()))
                            .build();

    // Load weights
    auto weights = loadModelWeights(ctx);
    linearKernel.loadTorchParams(weights, "time_mlp.1");
    printf("  Time embedding kernels loaded successfully.\n");

    // Execute sinusoidal embedding
    printf("\nRunning C++ time embedding...\n");

    auto sinusoidalOut = ctx.allocScratchTensor(
        ElementType::Float32, Shape(1, timeEmbedDim), "sinusoidal_out");
    {
        auto task = ctx.createTask();
        sinusoidalKernel.queueExecute(task, sinusoidalOut, {sinusoidalOut}, {(float)timestep});
        task.execute();
    }

    // Check sinusoidal output
    if (!refSinusoidal.empty())
    {
        auto cppSinusoidal = readTensor(ctx, sinusoidalOut);
        printStats("C++ Sinusoidal", cppSinusoidal.data(), cppSinusoidal.size());
        compareArrays(
            "Sinusoidal Embedding",
            refSinusoidal.data(),
            cppSinusoidal.data(),
            std::min(refSinusoidal.size(), cppSinusoidal.size()),
            0.001f);
    }

    // Execute linear + ReLU
    auto outputTensor = ctx.allocScratchTensor(
        ElementType::Float32, Shape(1, timeEmbedDim), "time_embed_out");
    {
        auto task = ctx.createTask();
        linearKernel.queueExecute(task, outputTensor, sinusoidalOut);
        task.execute();
    }

    auto cppOutput = readTensor(ctx, outputTensor);
    printf("  C++ output: %zu floats\n", cppOutput.size());
    printStats("C++ Time Embed", cppOutput.data(), cppOutput.size());

    printf("\n========================================\n");
    printf("Comparison Results\n");
    printf("========================================\n");

    bool passed = compareArrays(
        "Time Embedding",
        refTimeEmbed.data(),
        cppOutput.data(),
        std::min(refTimeEmbed.size(), cppOutput.size()),
        0.001f);

    printf("\nAll time embedding values:\n");
    printf("  Index |    PyTorch |       C++ |      Diff\n");
    printf("  ------|------------|-----------|----------\n");
    for (size_t i = 0; i < refTimeEmbed.size() && i < cppOutput.size(); i++)
    {
        float diff = cppOutput[i] - refTimeEmbed[i];
        const char* marker = (std::abs(diff) > 0.001f) ? " <-- DIFF" : "";
        printf("  %5zu | %10.4f | %9.4f | %9.4f%s\n",
            i, refTimeEmbed[i], cppOutput[i], diff, marker);
    }

    printf("\n========================================\n");
    printf("Time Embedding Test %s\n", passed ? "PASSED" : "FAILED");
    printf("========================================\n");

    return passed ? SLANG_OK : SLANG_FAIL;
}

SlangResult testUNetModelAgainstPyTorch(Context& ctx)
{
    printf("========================================\n");
    printf("UNet Model Test - C++ vs PyTorch\n");
    printf("========================================\n\n");

    printf("Loading reference data from Python...\n");

    auto refInput = loadFloatBin("ref_input.bin");
    auto refOutput = loadFloatBin("ref_output.bin");
    auto refTimestep = loadInt32Bin("ref_timestep.bin");

    if (refInput.empty() || refOutput.empty() || refTimestep.empty())
    {
        printf("ERROR: Could not load reference files. Run dump_unet_reference.py first.\n");
        return SLANG_FAIL;
    }

    printf("  Input: %zu floats\n", refInput.size());
    printf("  Output: %zu floats\n", refOutput.size());
    printf("  Timestep: %d\n", refTimestep[0]);
    printStats("Ref Input", refInput.data(), refInput.size());
    printStats("Ref Output", refOutput.data(), refOutput.size());

    // Load C++ model
    printf("\nLoading C++ UNet model...\n");
    UNetModel model(ctx, 1, 1);
    auto weights = loadModelWeights(ctx);
    model.loadParams(weights);
    printf("  Model loaded successfully.\n");

    const int imageSize = 32;
    const int channels = 1;

    auto inputTensor = ctx.createTensor(
        ElementType::Float32,
        Shape(1, imageSize, imageSize, channels),
        refInput.data(),
        refInput.size() * sizeof(float),
        "testInput");

    auto outputTensor = ctx.allocScratchTensor(
        ElementType::Float32,
        Shape(1, imageSize, imageSize, channels),
        "testOutput");

    printf("\nRunning C++ UNet forward pass...\n");
    int timestep = refTimestep[0];

    auto task = ctx.createTask();
    model.queueExecute(task, outputTensor, inputTensor.getView(), timestep);
    task.execute();

    auto cppOutput = readTensor(ctx, outputTensor);
    printf("  C++ output: %zu floats\n", cppOutput.size());
    printStats("C++ Output", cppOutput.data(), cppOutput.size());

    printf("\n========================================\n");
    printf("Comparison Results\n");
    printf("========================================\n");

    bool passed = compareArrays(
        "Full Output",
        refOutput.data(),
        cppOutput.data(),
        std::min(refOutput.size(), cppOutput.size()),
        0.01f);

    printf("\nFirst 10 output values:\n");
    printf("  Index |    PyTorch |       C++ |      Diff\n");
    printf("  ------|------------|-----------|----------\n");
    for (int i = 0; i < 10 && i < (int)refOutput.size(); i++)
    {
        float diff = cppOutput[i] - refOutput[i];
        printf("  %5d | %10.4f | %9.4f | %9.4f\n", i, refOutput[i], cppOutput[i], diff);
    }

    printf("\n========================================\n");
    printf("Test %s\n", passed ? "PASSED" : "FAILED");
    printf("========================================\n");

    return passed ? SLANG_OK : SLANG_FAIL;
}
