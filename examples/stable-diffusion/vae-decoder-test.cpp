// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "vae-decoder-test.h"

#include "example-base/test-utils.h"
#include "vae-decoder.h"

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

static Tensor createEmptyTensor(
    Context& ctx,
    ElementType elementType,
    const Shape& shape,
    const char* label)
{
    size_t sizeBytes = shape.getElementCount() * getElementTypeSize(elementType);
    return ctx.createTensor(elementType, shape, nullptr, sizeBytes, label);
}

static bool compareStage(
    Context& ctx,
    const char* label,
    TensorView outputFloat,
    TensorView outputHalf)
{
    auto expected = readTensorAsFloat(ctx, outputFloat);
    auto actual = readTensorAsFloat(ctx, outputHalf);

    bool ok = checkTensorMatch(actual, expected, 0.999, 1e-3, 1.0f, label);
    if (ok)
    {
        printf("  %s: PASSED\n", label);
    }
    else
    {
        printf("  %s: FAILED\n", label);
    }
    return ok;
}

static Tensor runResnetStage(
    Context& ctx,
    RefPtr<VAEResNetBlock> block,
    Tensor input,
    ElementType elementType,
    const Shape& outShape,
    const char* label)
{
    auto output = createEmptyTensor(ctx, elementType, outShape, label);
    auto task = ctx.createTask();
    block->queueExecute(task, output, input);
    task.execute();
    return output;
}

static Tensor runAttnStage(
    Context& ctx,
    RefPtr<VAEAttentionBlock> block,
    Tensor input,
    ElementType elementType,
    const Shape& outShape,
    const char* label)
{
    auto output = createEmptyTensor(ctx, elementType, outShape, label);
    auto task = ctx.createTask();
    block->queueExecute(task, output, input);
    task.execute();
    return output;
}

static Tensor runUpStage(
    Context& ctx,
    RefPtr<VAEUpBlock> block,
    Tensor input,
    ElementType elementType,
    const Shape& outShape,
    const char* label)
{
    auto output = createEmptyTensor(ctx, elementType, outShape, label);
    auto task = ctx.createTask();
    block->queueExecute(task, output, input);
    task.execute();
    return output;
}

SlangResult testVAEResNetBlock(Context& ctx, ElementType elementType)
{
    printf("Running testVAEResNetBlock...\n");

    // Test construction with various channel configurations
    {
        VAEResNetBlock block(ctx, elementType, 64, 64, 1, 16, 16, 32); // Same in/out channels
        printf("  Created block 64->64, 32 groups\n");
    }
    {
        VAEResNetBlock
            block(ctx, elementType, 256, 128, 1, 16, 16, 32); // Different in/out (needs skip conv)
        printf("  Created block 256->128, 32 groups\n");
    }
    {
        VAEResNetBlock block(ctx, elementType, 512, 512, 1, 16, 16, 32); // SD VAE typical size
        printf("  Created block 512->512, 32 groups\n");
    }

    // Verify allocateResultBuffer returns correct shape
    VAEResNetBlock block(ctx, elementType, 64, 128, 1, 16, 16, 32);
    auto output = block.allocateResultBuffer(elementType, 16, 16, 2);
    if (output.shape[0] != 2 || output.shape[1] != 16 || output.shape[2] != 16 ||
        output.shape[3] != 128)
    {
        printf("testVAEResNetBlock: FAILED (wrong output shape)\n");
        return SLANG_FAIL;
    }

    printf("testVAEResNetBlock: PASSED\n");
    return SLANG_OK;
}

SlangResult testVAEAttentionBlock(Context& ctx, ElementType elementType)
{
    printf("Running testVAEAttentionBlock...\n");

    // Test construction with various configurations
    {
        VAEAttentionBlock block(ctx, elementType, 64, 1); // 64 channels, 1 head (head_dim=64)
        printf("  Created attention block 64 channels, 1 head\n");
    }
    {
        VAEAttentionBlock block(ctx, elementType, 512, 1); // SD VAE typical size
        printf("  Created attention block 512 channels, 1 head\n");
    }
    {
        VAEAttentionBlock block(ctx, elementType, 256, 8); // 256 channels, 8 heads (head_dim=32)
        printf("  Created attention block 256 channels, 8 heads\n");
    }

    // Verify allocateResultBuffer returns correct shape
    VAEAttentionBlock block(ctx, elementType, 512, 1);
    auto output = block.allocateResultBuffer(elementType, 8, 8, 1);
    if (output.shape[0] != 1 || output.shape[1] != 8 || output.shape[2] != 8 ||
        output.shape[3] != 512)
    {
        printf("testVAEAttentionBlock: FAILED (wrong output shape)\n");
        return SLANG_FAIL;
    }

    printf("testVAEAttentionBlock: PASSED\n");
    return SLANG_OK;
}

SlangResult testVAEUpBlock(Context& ctx, ElementType elementType)
{
    printf("Running testVAEUpBlock...\n");

    // Test construction with upsample
    {
        VAEUpBlock block(ctx, elementType, 512, 512, 1, 64, 64, true, 3); // SD VAE up_block_0
        printf("  Created up block 512->512 with upsample, 3 resnets\n");
    }
    {
        VAEUpBlock block(ctx, elementType, 512, 256, 1, 256, 256, true, 3); // SD VAE up_block_2
        printf("  Created up block 512->256 with upsample, 3 resnets\n");
    }
    {
        VAEUpBlock block(ctx, elementType, 256, 128, 1, 512, 512, false, 3); // SD VAE up_block_3
                                                                             // (no upsample)
        printf("  Created up block 256->128 without upsample, 3 resnets\n");
    }

    // Verify allocateResultBuffer returns correct shape with upsample
    {
        VAEUpBlock block(ctx, elementType, 512, 512, 1, 64, 64, true, 3);
        auto output = block.allocateResultBuffer(elementType, 64, 64, 1);
        // With 2x upsample: 64 -> 128
        if (output.shape[0] != 1 || output.shape[1] != 128 || output.shape[2] != 128 ||
            output.shape[3] != 512)
        {
            printf("testVAEUpBlock: FAILED (wrong output shape with upsample)\n");
            return SLANG_FAIL;
        }
    }

    // Verify allocateResultBuffer without upsample
    {
        VAEUpBlock block(ctx, elementType, 256, 128, 1, 512, 512, false, 3);
        auto output = block.allocateResultBuffer(elementType, 512, 512, 1);
        // No upsample: 512 stays 512
        if (output.shape[0] != 1 || output.shape[1] != 512 || output.shape[2] != 512 ||
            output.shape[3] != 128)
        {
            printf("testVAEUpBlock: FAILED (wrong output shape without upsample)\n");
            return SLANG_FAIL;
        }
    }

    printf("testVAEUpBlock: PASSED\n");
    return SLANG_OK;
}

SlangResult testVAEDecoderSmall(Context& ctx, ElementType elementType)
{
    printf("Running testVAEDecoderSmall...\n");

    // Test that the full decoder can be instantiated
    VAEDecoder decoder(ctx, elementType, 1, 64, 64);
    printf("  Created full VAE decoder\n");

    // Verify allocateResultBuffer returns correct shape
    // For latent [1, 64, 64, 4], output should be [1, 512, 512, 3]
    auto output = decoder.allocateResultBuffer(elementType, 64, 64, 1);
    if (output.shape[0] != 1 || output.shape[1] != 512 || output.shape[2] != 512 ||
        output.shape[3] != 3)
    {
        printf("testVAEDecoderSmall: FAILED (wrong output shape)\n");
        printf(
            "  Expected [1, 512, 512, 3], got [%d, %d, %d, %d]\n",
            output.shape[0],
            output.shape[1],
            output.shape[2],
            output.shape[3]);
        return SLANG_FAIL;
    }

    // Small latent test
    auto smallOutput = decoder.allocateResultBuffer(elementType, 8, 8, 1);
    if (smallOutput.shape[1] != 64 || smallOutput.shape[2] != 64)
    {
        printf("testVAEDecoderSmall: FAILED (wrong small output shape)\n");
        return SLANG_FAIL;
    }

    printf("testVAEDecoderSmall: PASSED\n");
    return SLANG_OK;
}

SlangResult testVAEDecoderSD15(Context& ctx, ElementType elementType)
{
    printf("Running testVAEDecoderSD15...\n");

    // Try to load SD 1.5 VAE weights
    String weightsPath = getTestFilePath("models/stable-diffusion/vae.safetensors");
    WeightFile weights;
    try
    {
        weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, weightsPath.getBuffer());
    }
    catch (...)
    {
        printf("testVAEDecoderSD15: SKIPPED (weights not found)\n");
        printf("  Run: python download_models.py\n");
        return SLANG_OK; // Skip, don't fail
    }

    VAEDecoder decoder(ctx, elementType, 1, 64, 64);
    decoder.loadParams(weights);

    // Load test input (if available)
    List<float> inputData;
    SlangResult inputResult =
        loadBinaryTensor(getTestFilePath("test_data/vae_latent_input.bin"), inputData);

    if (SLANG_FAILED(inputResult))
    {
        // Generate random input
        printf("  Using random input (no test_data/vae_latent_input.bin found)\n");
        inputData.setCount(1 * 64 * 64 * 4);
        for (Index i = 0; i < inputData.getCount(); i++)
        {
            inputData[i] = ((float)(i % 1000) / 1000.0f - 0.5f) * 2.0f;
        }
    }

    auto inputTensor =
        createTensorFromFloat(ctx, elementType, Shape(1, 64, 64, 4), inputData, "LatentInput");

    auto outputTensor = decoder.allocateResultBuffer(elementType, 64, 64, 1);

    auto task = ctx.createTask();
    decoder.queueExecute(task, outputTensor, inputTensor);
    task.execute();

    auto output = readTensorAsFloat(ctx, outputTensor);

    // Verify output shape
    if (output.getCount() != 1 * 512 * 512 * 3)
    {
        printf(
            "testVAEDecoderSD15: FAILED (expected %d elements, got %lld)\n",
            1 * 512 * 512 * 3,
            (long long)output.getCount());
        return SLANG_FAIL;
    }

    // Note: clamp to [-1, 1] is fused into the decoder's final conv layer

    // Check against reference if available
    List<float> expectedOutput;
    if (SLANG_SUCCEEDED(
            loadBinaryTensor(getTestFilePath("test_data/vae_decoder_output.bin"), expectedOutput)))
    {
        double cosTh = (elementType == ElementType::Float16) ? 0.99 : 0.999999;
        double nmseTh = (elementType == ElementType::Float16) ? 0.05 : 1e-6;
        float maxDiffTh = (elementType == ElementType::Float16) ? 100.0f : 0.05f;
        if (!checkTensorMatch(output, expectedOutput, cosTh, nmseTh, maxDiffTh, "vae_output"))
        {
            printf("testVAEDecoderSD15: FAILED (output mismatch)\n");
            return SLANG_FAIL;
        }
    }
    else
    {
        printf("  No reference output found, skipping numerical validation\n");
    }

    printf("testVAEDecoderSD15: PASSED\n");
    return SLANG_OK;
}

SlangResult testVAEDecoderSD15_half_vs_float(Context& ctx)
{
    printf("Running testVAEDecoderSD15_half_vs_float...\n");

    String weightsPath = getTestFilePath("models/stable-diffusion/vae.safetensors");
    WeightFile weights;
    try
    {
        weights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, weightsPath.getBuffer());
    }
    catch (...)
    {
        printf("testVAEDecoderSD15_half_vs_float: SKIPPED (weights not found)\n");
        printf("  Run: python download_models.py\n");
        return SLANG_OK;
    }

    VAEDecoder decoderF32(ctx, ElementType::Float32, 1, 64, 64);
    VAEDecoder decoderF16(ctx, ElementType::Float16, 1, 64, 64);
    decoderF32.loadParams(weights);
    decoderF16.loadParams(weights);

    List<float> inputData;
    SlangResult inputResult =
        loadBinaryTensor(getTestFilePath("test_data/vae_latent_input.bin"), inputData);
    if (SLANG_FAILED(inputResult))
    {
        printf("  Using random input (no test_data/vae_latent_input.bin found)\n");
        inputData.setCount(1 * 64 * 64 * 4);
        for (Index i = 0; i < inputData.getCount(); i++)
        {
            inputData[i] = ((float)(i % 1000) / 1000.0f - 0.5f) * 2.0f;
        }
    }

    int B = 1;
    int H = 64;
    int W = 64;

    auto inputF32 = createTensorFromFloat(
        ctx,
        ElementType::Float32,
        Shape(B, H, W, 4),
        inputData,
        "VaeInputF32");
    auto inputF16 = createTensorFromFloat(
        ctx,
        ElementType::Float16,
        Shape(B, H, W, 4),
        inputData,
        "VaeInputF16");

    bool allOk = true;

    auto runStageConv = [&](const char* label,
                            Kernel& convF32,
                            Kernel& convF16,
                            Tensor inF32,
                            Tensor inF16,
                            const Shape& outShape,
                            Tensor& outF32,
                            Tensor& outF16)
    {
        outF32 = createEmptyTensor(ctx, ElementType::Float32, outShape, label);
        outF16 = createEmptyTensor(ctx, ElementType::Float16, outShape, label);

        {
            auto task = ctx.createTask();
            convF32.queueExecute(task, outF32, inF32);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            convF16.queueExecute(task, outF16, inF16);
            task.execute();
        }

        if (!compareStage(ctx, label, outF32, outF16))
            allOk = false;
    };

    auto runStageBlock = [&](const char* label,
                             RefPtr<VAEResNetBlock> blockF32,
                             RefPtr<VAEResNetBlock> blockF16,
                             Tensor inF32,
                             Tensor inF16,
                             const Shape& outShape,
                             Tensor& outF32,
                             Tensor& outF16)
    {
        outF32 = createEmptyTensor(ctx, ElementType::Float32, outShape, label);
        outF16 = createEmptyTensor(ctx, ElementType::Float16, outShape, label);
        {
            auto task = ctx.createTask();
            blockF32->queueExecute(task, outF32, inF32);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            blockF16->queueExecute(task, outF16, inF16);
            task.execute();
        }

        if (!compareStage(ctx, label, outF32, outF16))
            allOk = false;
    };

    auto runStageAttn = [&](const char* label,
                            RefPtr<VAEAttentionBlock> blockF32,
                            RefPtr<VAEAttentionBlock> blockF16,
                            Tensor inF32,
                            Tensor inF16,
                            const Shape& outShape,
                            Tensor& outF32,
                            Tensor& outF16)
    {
        outF32 = createEmptyTensor(ctx, ElementType::Float32, outShape, label);
        outF16 = createEmptyTensor(ctx, ElementType::Float16, outShape, label);
        {
            auto task = ctx.createTask();
            blockF32->queueExecute(task, outF32, inF32);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            blockF16->queueExecute(task, outF16, inF16);
            task.execute();
        }

        if (!compareStage(ctx, label, outF32, outF16))
            allOk = false;
    };

    auto runStageUp = [&](const char* label,
                          RefPtr<VAEUpBlock> blockF32,
                          RefPtr<VAEUpBlock> blockF16,
                          Tensor inF32,
                          Tensor inF16,
                          const Shape& outShape,
                          Tensor& outF32,
                          Tensor& outF16)
    {
        outF32 = createEmptyTensor(ctx, ElementType::Float32, outShape, label);
        outF16 = createEmptyTensor(ctx, ElementType::Float16, outShape, label);
        {
            auto task = ctx.createTask();
            blockF32->queueExecute(task, outF32, inF32);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            blockF16->queueExecute(task, outF16, inF16);
            task.execute();
        }

        if (!compareStage(ctx, label, outF32, outF16))
            allOk = false;
    };

    auto runStageNorm = [&](const char* label,
                            Kernel& normF32,
                            Kernel& normF16,
                            Tensor inF32,
                            Tensor inF16,
                            const Shape& outShape,
                            Tensor& outF32,
                            Tensor& outF16)
    {
        outF32 = createEmptyTensor(ctx, ElementType::Float32, outShape, label);
        outF16 = createEmptyTensor(ctx, ElementType::Float16, outShape, label);
        {
            auto task = ctx.createTask();
            normF32.queueExecute(task, outF32, inF32);
            task.execute();
        }
        {
            auto task = ctx.createTask();
            normF16.queueExecute(task, outF16, inF16);
            task.execute();
        }

        if (!compareStage(ctx, label, outF32, outF16))
            allOk = false;
    };

    Tensor curF32 = inputF32;
    Tensor curF16 = inputF16;
    Tensor tmpF32;
    Tensor tmpF16;

    runStageConv(
        "post_quant_conv",
        decoderF32.postQuantConv,
        decoderF16.postQuantConv,
        curF32,
        curF16,
        Shape(B, H, W, 4),
        tmpF32,
        tmpF16);
    curF32 = tmpF32;
    curF16 = tmpF16;

    runStageConv(
        "conv_in",
        decoderF32.convIn,
        decoderF16.convIn,
        curF32,
        curF16,
        Shape(B, H, W, 512),
        tmpF32,
        tmpF16);
    curF32 = tmpF32;
    curF16 = tmpF16;

    runStageBlock(
        "mid_resnet_0",
        decoderF32.midResnet1,
        decoderF16.midResnet1,
        curF32,
        curF16,
        Shape(B, H, W, 512),
        tmpF32,
        tmpF16);
    curF32 = tmpF32;
    curF16 = tmpF16;

    runStageAttn(
        "mid_attn",
        decoderF32.midAttn,
        decoderF16.midAttn,
        curF32,
        curF16,
        Shape(B, H, W, 512),
        tmpF32,
        tmpF16);
    curF32 = tmpF32;
    curF16 = tmpF16;

    runStageBlock(
        "mid_resnet_1",
        decoderF32.midResnet2,
        decoderF16.midResnet2,
        curF32,
        curF16,
        Shape(B, H, W, 512),
        tmpF32,
        tmpF16);
    curF32 = tmpF32;
    curF16 = tmpF16;

    if (allOk)
    {
        printf("testVAEDecoderSD15_half_vs_float: PASSED\n");
        return SLANG_OK;
    }

    printf("testVAEDecoderSD15_half_vs_float: FAILED\n");
    return SLANG_FAIL;
}
