// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "unet-test.h"

#include "example-base/test-utils.h"
#include "unet.h"

#include <cmath>

using namespace mlkl;

static Tensor createTensorFromFloat(
    Context& ctx,
    ElementType elementType,
    const Shape& shape,
    const List<float>& data,
    const char* label)
{
    return ctx.createTensorFromFloat(
        elementType, shape, data.getBuffer(), data.getCount(), label);
}

static List<float> readTensorAsFloat(Context& ctx, TensorView view)
{
    auto v = ctx.readTensorAsFloat(view);
    List<float> result;
    result.addRange(v.data(), (Index)v.size());
    return result;
}

SlangResult testSDResNetBlock(Context& ctx, ElementType elementType)
{
    printf("testSDResNetBlock: Testing construction and shapes...\n");

    // Test with channel change
    SDResNetBlock block(ctx, elementType, 320, 640, 1, 64, 64, 1280);

    // Verify construction
    if (!block.norm1 || !block.conv1 || !block.timeProj || !block.norm2 || !block.conv2)
    {
        printf("testSDResNetBlock: FAILED (null kernels)\n");
        return SLANG_FAIL;
    }

    if (!block.hasResidualConv || !block.residualConv)
    {
        printf("testSDResNetBlock: FAILED (should have residual conv)\n");
        return SLANG_FAIL;
    }

    // Test without channel change
    SDResNetBlock block2(ctx, elementType, 640, 640, 1, 64, 64, 1280);
    if (block2.hasResidualConv)
    {
        printf("testSDResNetBlock: FAILED (should not have residual conv)\n");
        return SLANG_FAIL;
    }

    printf("testSDResNetBlock: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// Test SDSelfAttention
// ============================================================================
SlangResult testSDSelfAttention(Context& ctx, ElementType elementType)
{
    printf("testSDSelfAttention: Testing construction...\n");

    SDSelfAttention attn(ctx, elementType, 640, 8); // 640 dim, 8 heads

    if (!attn.toQKV || !attn.toOut)
    {
        printf("testSDSelfAttention: FAILED (null linear kernels)\n");
        return SLANG_FAIL;
    }

    if (!attn.flashAttn)
    {
        printf("testSDSelfAttention: FAILED (null flash attention kernel)\n");
        return SLANG_FAIL;
    }

    if (attn.headDim != 80) // 640 / 8 = 80
    {
        printf("testSDSelfAttention: FAILED (wrong headDim: %d, expected 80)\n", attn.headDim);
        return SLANG_FAIL;
    }

    printf("testSDSelfAttention: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// Test SDCrossAttention
// ============================================================================
SlangResult testSDCrossAttention(Context& ctx, ElementType elementType)
{
    printf("testSDCrossAttention: Testing construction...\n");

    SDCrossAttention attn(ctx, elementType, 640, 768, 8); // query=640, context=768 (CLIP), 8 heads

    if (!attn.toKV || !attn.toQ || !attn.toOut)
    {
        printf("testSDCrossAttention: FAILED (null linear kernels)\n");
        return SLANG_FAIL;
    }

    if (attn.headDim != 80)
    {
        printf("testSDCrossAttention: FAILED (wrong headDim: %d, expected 80)\n", attn.headDim);
        return SLANG_FAIL;
    }

    printf("testSDCrossAttention: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// Test SDSpatialTransformer
// ============================================================================
SlangResult testSDSpatialTransformer(Context& ctx, ElementType elementType)
{
    printf("testSDSpatialTransformer: Testing construction...\n");

    SDSpatialTransformer transformer(
        ctx,
        elementType,
        640,
        1,
        64,
        64,
        8,
        768,
        1); // 640 channels, 8 heads, 768 context

    if (!transformer.norm || !transformer.projIn || !transformer.projOut)
    {
        printf("testSDSpatialTransformer: FAILED (null projection kernels)\n");
        return SLANG_FAIL;
    }

    if (transformer.blocks.getCount() != 1)
    {
        printf(
            "testSDSpatialTransformer: FAILED (wrong block count: %lld)\n",
            (long long)transformer.blocks.getCount());
        return SLANG_FAIL;
    }

    printf("testSDSpatialTransformer: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// Test Full SDUNet with real weights
// ============================================================================
SlangResult testSDUNet(Context& ctx, ElementType elementType)
{
    printf("testSDUNet: Loading SD 1.5 UNet...\n");

    // Find the UNet weights file
    String weightsPath = getTestFilePath("models/stable-diffusion/unet.safetensors");
    if (weightsPath.getLength() == 0)
    {
        printf("  UNet weights not found. Run: python download_models.py\n");
        printf("testSDUNet: SKIPPED (no weights)\n");
        return SLANG_OK;
    }

    printf("  Found weights: %s\n", weightsPath.getBuffer());

    // Load weights
    WeightFile weights;
    try
    {
        weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, weightsPath.getBuffer());
    }
    catch (...)
    {
        printf("testSDUNet: FAILED (couldn't load weights)\n");
        return SLANG_FAIL;
    }

    // Create UNet
    printf("  Creating UNet model...\n");
    SDUNet unet(ctx, elementType, 1, 64, 64);

    // Load parameters
    printf("  Loading parameters...\n");
    unet.loadParams(weights);

    // Load test inputs
    String latentPath = getTestFilePath("test_data/unet_input_latent.bin");
    String contextPath = getTestFilePath("test_data/unet_input_context.bin");
    String outputPath = getTestFilePath("test_data/unet_output.bin");

    List<float> latentData, contextData, expectedOutput;

    if (SLANG_FAILED(loadBinaryTensor(latentPath, latentData)) ||
        SLANG_FAILED(loadBinaryTensor(contextPath, contextData)) ||
        SLANG_FAILED(loadBinaryTensor(outputPath, expectedOutput)))
    {
        printf("  Test data not found. Run unet-test-generate.py to create test data.\n");
        printf("testSDUNet: SKIPPED (no test data)\n");
        return SLANG_OK;
    }

    // Create input tensors
    int batchSize = 1;
    int height = 64;
    int width = 64;
    int latentChannels = 4;
    int seqLen = 77;
    int contextDim = 768;
    int timestep = 500;

    auto latentTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(batchSize, height, width, latentChannels),
        latentData,
        "LatentInput");

    auto contextTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(batchSize, seqLen, contextDim),
        contextData,
        "ContextInput");

    auto outputTensor = unet.allocateResultBuffer(elementType, height, width, batchSize);

    // Run inference with debug output
    printf("  Running UNet inference (timestep=%d)...\n", timestep);
    {
        auto task = ctx.createTask();
        unet.queueExecute(
            task,
            outputTensor,
            latentTensor,
            timestep,
            contextTensor);
        task.execute();
    }
    printf("  Inference complete.\n");

    // Read output and compare
    auto output = readTensorAsFloat(ctx, outputTensor);

    // UNet is a very deep network (~100+ layers), use combined metric for robustness
    double cosTh = (elementType == ElementType::Float16) ? 0.9995 : 0.999999;
    double nmseTh = (elementType == ElementType::Float16) ? 5e-3 : 1e-6;
    float maxDiffTh = (elementType == ElementType::Float16) ? 2.0f : 0.1f;
    if (!checkTensorMatch(output, expectedOutput, cosTh, nmseTh, maxDiffTh, "unet_output"))
    {
        printf("testSDUNet: FAILED (output mismatch)\n");
        return SLANG_FAIL;
    }

    printf("testSDUNet: PASSED\n");
    return SLANG_OK;
}
