// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "clip-encoder-test.h"

#include "clip-encoder.h"
#include "example-base/test-utils.h"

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

SlangResult testCLIPEncoderSD15(Context& ctx, ElementType elementType)
{
    printf("testCLIPEncoderSD15: Loading CLIP text encoder...\n");

    // Load CLIP model weights
    String modelPath = getTestFilePath("models/stable-diffusion/clip.safetensors");

    if (!File::exists(modelPath))
    {
        printf("  CLIP model not found. Run: python download_models.py\n");
        printf("  testCLIPEncoderSD15: SKIPPED\n");
        return SLANG_OK;
    }

    WeightFile weights;
    try
    {
        weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, modelPath.getBuffer());
    }
    catch (...)
    {
        printf("  Failed to load CLIP model from %s\n", modelPath.getBuffer());
        return SLANG_FAIL;
    }

    // Determine the weight prefix by checking if "text_model." prefixed weights exist
    String clipPrefix = "";
    if (weights.hasTensor("text_model.embeddings.token_embedding.weight"))
    {
        clipPrefix = "text_model.";
        printf("  Using weight prefix: 'text_model.'\n");
    }
    else
    {
        printf("  Using weight prefix: '' (empty)\n");
    }

    // Create encoder
    printf("  Creating CLIP encoder...\n");
    CLIPTextEncoder encoder(ctx, elementType);

    // Load parameters
    printf("  Loading parameters...\n");
    encoder.loadParams(weights, clipPrefix);

    // Load test input
    String inputPath = getTestFilePath("test_data/clip_input_tokens.bin");
    List<float> inputTokens;
    if (SLANG_FAILED(loadBinaryTensor(inputPath, inputTokens)))
    {
        printf("  No test input found at %s\n", inputPath.getBuffer());
        printf("  Run clip-encoder-test-generate.py to generate test data.\n");
        printf("  testCLIPEncoderSD15: SKIPPED\n");
        return SLANG_OK;
    }

    int batchSize = 1;
    int seqLen = 77;

    if (inputTokens.getCount() != (Index)(batchSize * seqLen))
    {
        printf(
            "  Input size mismatch: got %lld, expected %d\n",
            (long long)inputTokens.getCount(),
            batchSize * seqLen);
        return SLANG_FAIL;
    }

    // Create input tensor (token IDs are Int32)
    List<int32_t> tokenIds;
    tokenIds.setCount(inputTokens.getCount());
    for (Index i = 0; i < inputTokens.getCount(); i++)
        tokenIds[i] = (int32_t)inputTokens[i];
    auto inputTensor = ctx.createTensor(
        ElementType::Int32,
        Shape(batchSize, seqLen),
        tokenIds.getBuffer(),
        tokenIds.getCount() * sizeof(int32_t),
        "InputTokens");

    // Allocate output
    auto outputTensor = encoder.allocateResultBuffer(elementType, seqLen, batchSize);

    // Run encoder
    printf("  Running encoder...\n");
    {
        auto task = ctx.createTask();
        encoder.queueExecute(task, outputTensor, inputTensor, seqLen, batchSize);
        task.execute();
    }
    printf("  Encoder done.\n");

    // Read output
    auto output = readTensorAsFloat(ctx, outputTensor);

    // Verify shape
    int expectedSize = batchSize * seqLen * encoder.hiddenSize;
    if (output.getCount() != expectedSize)
    {
        printf(
            "  Output size mismatch: got %lld, expected %d\n",
            (long long)output.getCount(),
            expectedSize);
        return SLANG_FAIL;
    }

    // Check against reference if available
    String refPath = getTestFilePath("test_data/clip_output.bin");
    List<float> expectedOutput;
    if (SLANG_SUCCEEDED(loadBinaryTensor(refPath, expectedOutput)))
    {
        double cosTh = (elementType == ElementType::Float16) ? 0.9999 : 0.999999;
        double nmseTh = (elementType == ElementType::Float16) ? 1e-4 : 1e-6;
        float maxDiffTh = (elementType == ElementType::Float16) ? 0.5f : 0.05f;
        if (!checkTensorMatch(output, expectedOutput, cosTh, nmseTh, maxDiffTh, "clip_output"))
        {
            printf("testCLIPEncoderSD15: FAILED (output mismatch)\n");
            return SLANG_FAIL;
        }
    }
    else
    {
        printf("  No reference output found, skipping numerical validation\n");

        // Print first few output values for inspection
        printf("  First 8 output values: ");
        for (int i = 0; i < 8 && i < output.getCount(); i++)
        {
            printf("%.4f ", output[i]);
        }
        printf("\n");
    }

    printf("testCLIPEncoderSD15: PASSED\n");
    return SLANG_OK;
}
