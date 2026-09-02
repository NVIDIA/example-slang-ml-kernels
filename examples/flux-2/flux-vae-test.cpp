// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "example-base/test-utils.h"
#include "flux-denoiser-test.h"
#include "flux-image-generator.h"
#include "flux-model-resource.h"
#include "half.h"
#include "json.h"
#include "vae-decoder.h"
#include "vae-encoder.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Helpers
// ============================================================================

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

// ============================================================================
// JSON helpers (same as in flux-denoiser-test.cpp)
// ============================================================================

static JSONValue findObjValue(JSONContainer* container, JSONValue obj, const char* key)
{
    if (!obj.isValid() || obj.getKind() != JSONValue::Kind::Object)
        return JSONValue();
    for (const auto& kv : container->getObject(obj))
    {
        if (container->getStringFromKey(kv.key) == key)
            return kv.value;
    }
    return JSONValue();
}

static bool getInt(JSONContainer* c, JSONValue r, const char* k, int& out)
{
    JSONValue v = findObjValue(c, r, k);
    if (!v.isValid())
        return false;
    out = (int)c->asInteger(v);
    return true;
}

static bool getString(JSONContainer* c, JSONValue r, const char* k, String& out)
{
    JSONValue v = findObjValue(c, r, k);
    if (!v.isValid())
        return false;
    out = String(c->getString(v));
    return true;
}

// ============================================================================
// testFlux2VaeDecoder
// ============================================================================

SlangResult testFlux2VaeDecoder(Context& ctx, ElementType elementType)
{
    printf("testFlux2VaeDecoder: Loading Flux2 VAE decoder...\n");

    String weightsPath = FluxResources::getFlux2VaeWeightsPath();
    String metaPath = FluxResources::getFlux2VaeTestMetaPath();

    if (!File::exists(weightsPath) || !File::exists(metaPath))
    {
        printf("  Missing VAE weights or meta; skipping.\n");
        printf("testFlux2VaeDecoder: SKIPPED\n");
        return SLANG_OK;
    }

    // Parse meta
    String metaText;
    SLANG_RETURN_ON_FAIL(File::readAllText(metaPath, metaText));
    auto parsed = parseJson(metaText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("  Failed to parse meta.json\n");
        return SLANG_FAIL;
    }

    auto* container = parsed->container.get();
    auto root = parsed->rootValue;

    int latentH = 0, latentW = 0, latentC = 0, outH = 0, outW = 0;
    String latentFile, decodedFile;
    getInt(container, root, "latent_height", latentH);
    getInt(container, root, "latent_width", latentW);
    getInt(container, root, "latent_channels", latentC);
    getInt(container, root, "output_height", outH);
    getInt(container, root, "output_width", outW);
    getString(container, root, "latent_input", latentFile);
    getString(container, root, "decoded_output", decodedFile);

    if (latentH <= 0 || latentW <= 0 || latentC <= 0)
    {
        printf("  Invalid meta.json values\n");
        return SLANG_FAIL;
    }

    String metaDir = Path::getParentDirectory(metaPath);

    // Load input latent (NHWC format)
    List<float> latentData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, latentFile), latentData));

    // Load expected output
    List<float> expectedData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, decodedFile), expectedData));

    // Create VAE decoder with Flux2 config
    VAEDecoderConfig vaeConfig;
    vaeConfig.latentChannels = latentC;
    VAEDecoder decoder(ctx, vaeConfig, elementType, 1, latentH, latentW);

    // Load weights
    auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsPath.getBuffer());
    decoder.loadParams(weights);

    printf(
        "  VAE loaded. Latent: [1, %d, %d, %d] -> Output: [1, %d, %d, 3]\n",
        latentH,
        latentW,
        latentC,
        outH,
        outW);

    // Upload latent input
    auto latentTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(1, latentH, latentW, latentC),
        latentData,
        "vae_latent_input");

    // Run decoder
    Context::ScratchScope decScope(ctx);
    auto outputTensor = decoder.allocateResultBuffer(elementType, latentH, latentW, 1);
    {
        auto task = ctx.createTask();
        decoder.queueExecute(task, outputTensor, latentTensor.getView());
        task.execute();
    }

    // Compare
    auto actual = readTensorAsFloat(ctx, outputTensor);

    // Quantize expected if using BFloat16
    if (elementType == ElementType::BFloat16)
    {
        for (Index i = 0; i < expectedData.getCount(); i++)
        {
            uint16_t bf16 = floatToBFloat16(expectedData[i]);
            expectedData[i] = bfloat16ToFloat(bf16);
        }
    }

    if (!checkTensorMatch(actual, expectedData, 0.99, 0.01, 5.0f, "vae_vs_ref"))
    {
        printf("testFlux2VaeDecoder: FAILED\n");
        return SLANG_FAIL;
    }
    printf("testFlux2VaeDecoder: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// testFlux2VaeEncoder
// ============================================================================

SlangResult testFlux2VaeEncoder(Context& ctx, ElementType elementType)
{
    printf("testFlux2VaeEncoder: Loading Flux2 VAE encoder...\n");

    String weightsPath = FluxResources::getFlux2VaeWeightsPath();
    String metaPath = FluxResources::getFlux2VaeEncoderTestMetaPath();

    if (!File::exists(weightsPath) || !File::exists(metaPath))
    {
        printf("  Missing VAE weights or encoder test meta; skipping.\n");
        printf(
            "  To generate reference data, run: python generate_references.py --vae-encoder\n");
        printf("testFlux2VaeEncoder: SKIPPED\n");
        return SLANG_OK;
    }

    // Parse meta
    String metaText;
    SLANG_RETURN_ON_FAIL(File::readAllText(metaPath, metaText));
    auto parsed = parseJson(metaText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("  Failed to parse meta.json\n");
        return SLANG_FAIL;
    }

    auto* container = parsed->container.get();
    auto root = parsed->rootValue;

    int inputH = 0, inputW = 0, latentH = 0, latentW = 0, latentC = 0;
    String inputFile, encodedFile;
    getInt(container, root, "input_height", inputH);
    getInt(container, root, "input_width", inputW);
    getInt(container, root, "latent_height", latentH);
    getInt(container, root, "latent_width", latentW);
    getInt(container, root, "latent_channels", latentC);
    getString(container, root, "rgb_input", inputFile);
    getString(container, root, "encoded_output", encodedFile);

    if (inputH <= 0 || inputW <= 0 || latentC <= 0)
    {
        printf("  Invalid meta.json values\n");
        return SLANG_FAIL;
    }

    String metaDir = Path::getParentDirectory(metaPath);

    // Load RGB input (NHWC)
    List<float> inputData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, inputFile), inputData));

    // Load expected encoded output
    List<float> expectedData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, encodedFile), expectedData));

    // Create VAE encoder with Flux2 config
    VAEEncoderConfig encConfig;
    encConfig.latentChannels = latentC;
    VAEEncoder encoder(ctx, encConfig, elementType, 1, inputH, inputW);

    // Load weights
    auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsPath.getBuffer());
    SLANG_RETURN_ON_FAIL(encoder.loadParams(weights));

    printf(
        "  VAE encoder loaded. Input: [1, %d, %d, 3] -> Latent: [1, %d, %d, %d]\n",
        inputH,
        inputW,
        latentH,
        latentW,
        latentC);

    // Upload RGB input
    auto inputTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(1, inputH, inputW, 3),
        inputData,
        "vae_enc_input");

    // Run encoder
    Context::ScratchScope encScope(ctx);
    auto outputTensor =
        ctx.allocScratchTensor(elementType, Shape(1, latentH, latentW, latentC), "vae_enc_out");
    {
        auto task = ctx.createTask();
        encoder.queueExecute(task, outputTensor, inputTensor.getView());
        task.execute();
    }

    // Compare
    auto actual = readTensorAsFloat(ctx, outputTensor);

    if (elementType == ElementType::BFloat16)
    {
        for (Index i = 0; i < expectedData.getCount(); i++)
        {
            uint16_t bf16 = floatToBFloat16(expectedData[i]);
            expectedData[i] = bfloat16ToFloat(bf16);
        }
    }

    if (!checkTensorMatch(actual, expectedData, 0.99, 0.01, 5.0f, "vae_enc_vs_ref"))
    {
        printf("testFlux2VaeEncoder: FAILED\n");
        return SLANG_FAIL;
    }
    printf("testFlux2VaeEncoder: PASSED\n");
    return SLANG_OK;
}

// ============================================================================
// testFlux2EncodeReferenceImage
//
// Tests the full encodeReferenceImage pipeline:
//   VAE encode -> patchify + pack -> BN normalize
// Compares against the Python reference (packed_output.bin).
// ============================================================================

SlangResult testFlux2EncodeReferenceImage(Context& ctx, ElementType elementType)
{
    printf("testFlux2EncodeReferenceImage: Testing full encode pipeline...\n");

    String weightsPath = FluxResources::getFlux2VaeWeightsPath();
    String metaPath = FluxResources::getFlux2VaeEncoderTestMetaPath();

    if (!File::exists(weightsPath) || !File::exists(metaPath))
    {
        printf("  Missing VAE weights or encoder test meta; skipping.\n");
        printf("testFlux2EncodeReferenceImage: SKIPPED\n");
        return SLANG_OK;
    }

    // Parse meta
    String metaText;
    SLANG_RETURN_ON_FAIL(File::readAllText(metaPath, metaText));
    auto parsed = parseJson(metaText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("  Failed to parse meta.json\n");
        return SLANG_FAIL;
    }

    auto* container = parsed->container.get();
    auto root = parsed->rootValue;

    int inputH = 0, inputW = 0, packedH = 0, packedW = 0, packedSeqLen = 0, packedChannels = 0;
    int latentC = 0;
    String inputFile, packedFile;
    getInt(container, root, "input_height", inputH);
    getInt(container, root, "input_width", inputW);
    getInt(container, root, "latent_channels", latentC);
    getInt(container, root, "packed_height", packedH);
    getInt(container, root, "packed_width", packedW);
    getInt(container, root, "packed_seq_len", packedSeqLen);
    getInt(container, root, "packed_channels", packedChannels);
    getString(container, root, "rgb_input", inputFile);
    getString(container, root, "packed_output", packedFile);

    if (inputH <= 0 || inputW <= 0 || packedSeqLen <= 0)
    {
        printf("  Invalid or missing packed_output fields in meta.json\n");
        printf("  Regenerate with: python tools/flux2_vae_encoder_reference.py ...\n");
        printf("testFlux2EncodeReferenceImage: SKIPPED\n");
        return SLANG_OK;
    }

    String metaDir = Path::getParentDirectory(metaPath);

    // Load RGB input (NHWC)
    List<float> inputData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, inputFile), inputData));

    // Load expected packed output [1, packedSeqLen, packedChannels]
    List<float> expectedData;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, packedFile), expectedData));

    printf(
        "  Input: [1, %d, %d, 3] -> Packed: [1, %d, %d]\n",
        inputH,
        inputW,
        packedSeqLen,
        packedChannels);

    // Create Flux2ImageGenerator (loads all models including VAE)
    Flux2ImageGenerator generator(ctx, inputW, inputH);
    SLANG_RETURN_ON_FAIL(generator.loadModels());

    // Lazy-init the VAE encoder for the test input dimensions
    SLANG_RETURN_ON_FAIL(generator.ensureVaeEncoder(inputH, inputW));

    // Upload RGB input as BFloat16
    auto inputTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(1, inputH, inputW, 3),
        inputData,
        "enc_pipeline_input");

    // Create BN tensors at this scope (must survive past task.execute)
    // Access the BN values from the generator
    const int kPackedChannels = Flux2ImageGenerator::kPackedChannels;
    Tensor bnMean, bnStd;
    {
        List<uint16_t> expandedMean, expandedStd;
        expandedMean.setCount(packedSeqLen * kPackedChannels);
        expandedStd.setCount(packedSeqLen * kPackedChannels);

        // Read BN values from the VAE weights file directly
        auto bnWeights = ctx.loadWeightsFromFile(
            WeightFileType::Safetensors, weightsPath.getBuffer());
        WeightInfo meanInfo, varInfo;
        if (!bnWeights.getWeightInfo("bn.running_mean", &meanInfo) ||
            !bnWeights.getWeightInfo("bn.running_var", &varInfo))
        {
            printf("  Missing BN parameters; skipping pipeline test.\n");
            printf("testFlux2EncodeReferenceImage: SKIPPED\n");
            return SLANG_OK;
        }
        float bnEps = 1e-5f;
        List<float> meanF, varF;
        meanF.setCount(kPackedChannels);
        varF.setCount(kPackedChannels);
        ctx.convertElementType(
            meanF.getBuffer(), kPackedChannels * sizeof(float), ElementType::Float32,
            meanInfo.data, meanInfo.dataSize, meanInfo.elementType, kPackedChannels);
        ctx.convertElementType(
            varF.getBuffer(), kPackedChannels * sizeof(float), ElementType::Float32,
            varInfo.data, varInfo.dataSize, varInfo.elementType, kPackedChannels);
        for (int s = 0; s < packedSeqLen; s++)
            for (int c = 0; c < kPackedChannels; c++)
            {
                float stdVal = std::sqrt(varF[c] + bnEps);
                expandedMean[s * kPackedChannels + c] = floatToBFloat16(meanF[c]);
                expandedStd[s * kPackedChannels + c] = floatToBFloat16(stdVal);
            }

        bnMean = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, packedSeqLen, kPackedChannels),
            expandedMean.getBuffer(),
            expandedMean.getCount() * sizeof(uint16_t),
            "test_bn_mean");
        bnStd = ctx.createTensor(
            ElementType::BFloat16,
            Shape(1, packedSeqLen, kPackedChannels),
            expandedStd.getBuffer(),
            expandedStd.getCount() * sizeof(uint16_t),
            "test_bn_std");
    }

    // Run encodeReferenceImage
    TensorView outputTensor;
    {
        Context::ScratchScope scope(ctx);
        auto task = ctx.createTask();
        outputTensor = generator.encodeReferenceImage(
            task,
            inputTensor.getView(),
            packedW,
            packedH,
            bnMean.getView(),
            bnStd.getView());
        task.execute();

        // Read back before scratch is reclaimed
        auto actual = readTensorAsFloat(ctx, outputTensor);

        if (elementType == ElementType::BFloat16)
        {
            for (Index i = 0; i < expectedData.getCount(); i++)
            {
                uint16_t bf16 = floatToBFloat16(expectedData[i]);
                expectedData[i] = bfloat16ToFloat(bf16);
            }
        }

        if (!checkTensorMatch(actual, expectedData, 0.99, 0.01, 5.0f, "enc_pipeline_vs_ref"))
        {
            printf("testFlux2EncodeReferenceImage: FAILED\n");
            return SLANG_FAIL;
        }
    }

    printf("testFlux2EncodeReferenceImage: PASSED\n");
    return SLANG_OK;
}
