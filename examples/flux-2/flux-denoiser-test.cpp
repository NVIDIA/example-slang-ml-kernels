// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "flux-denoiser-test.h"

#include "example-base/test-utils.h"
#include "flux-denoiser.h"
#include "flux-model-resource.h"
#include "half.h"
#include "json.h"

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
// JSON helpers
// ============================================================================

static JSONValue findObjectValue(JSONContainer* container, JSONValue obj, const char* key)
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

static bool tryGetInt(JSONContainer* container, JSONValue root, const char* key, int& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid() || v.getKind() == JSONValue::Kind::Null)
        return false;
    out = (int)container->asInteger(v);
    return true;
}

static bool tryGetFloat(JSONContainer* container, JSONValue root, const char* key, float& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid() || v.getKind() == JSONValue::Kind::Null)
        return false;
    out = (float)container->asFloat(v);
    return true;
}

static bool tryGetBool(JSONContainer* container, JSONValue root, const char* key, bool& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid() || v.getKind() != JSONValue::Kind::Bool)
        return false;
    out = container->asBool(v);
    return true;
}

static bool tryGetString(JSONContainer* container, JSONValue root, const char* key, String& out)
{
    JSONValue v = findObjectValue(container, root, key);
    if (!v.isValid())
        return false;
    out = String(container->getString(v));
    return true;
}

// ============================================================================
// Test metadata
// ============================================================================

struct Flux2DenoiserTestMeta
{
    int batchSize = 1;
    int imgSeqLenX = 0;
    int imgSeqLenY = 0;
    int txtSeqLen = 0;
    float timestep = 0.0f;
    bool applyFinalNorm = true;
    String imgInputFile;
    String txtInputFile;
    String fp8OutputFile;
};

static bool parseDenoiserMeta(JSONContainer* container, JSONValue root, Flux2DenoiserTestMeta& out)
{
    Flux2DenoiserTestMeta meta = {};
    tryGetInt(container, root, "batch_size", meta.batchSize);
    tryGetInt(container, root, "img_seq_len_x", meta.imgSeqLenX);
    tryGetInt(container, root, "img_seq_len_y", meta.imgSeqLenY);
    tryGetInt(container, root, "txt_seq_len", meta.txtSeqLen);
    tryGetFloat(container, root, "timestep", meta.timestep);
    tryGetBool(container, root, "apply_final_norm", meta.applyFinalNorm);
    tryGetString(container, root, "img_input", meta.imgInputFile);
    tryGetString(container, root, "txt_input", meta.txtInputFile);
    tryGetString(container, root, "fp8_output", meta.fp8OutputFile);

    out = meta;
    return meta.imgSeqLenX > 0 && meta.imgSeqLenY > 0 && meta.txtSeqLen > 0 &&
           meta.imgInputFile.getLength() > 0 && meta.txtInputFile.getLength() > 0;
}

static void quantizeExpectedForBFloat16(List<float>& expected)
{
    for (Index i = 0; i < expected.getCount(); i++)
    {
        uint16_t bf16 = floatToBFloat16(expected[i]);
        expected[i] = bfloat16ToFloat(bf16);
    }
}

// ============================================================================
// testFlux2Denoiser
// ============================================================================

SlangResult testFlux2Denoiser(Context& ctx, ElementType elementType, WeightPrecision precision)
{
    printf("testFlux2Denoiser: Loading Flux 2 denoiser...\n");

    String configPath = FluxResources::getFlux2DenoiserConfigPath();
    String weightsPath = FluxResources::getFlux2DenoiserWeightsPath(precision);
    String metaPath = FluxResources::getFlux2DenoiserTestMetaPath();

    if (!File::exists(configPath) || !File::exists(weightsPath) || !File::exists(metaPath))
    {
        printf("  Missing config/weights/meta; skipping.\n");
        printf("testFlux2Denoiser: SKIPPED\n");
        return SLANG_OK;
    }

    Flux2DenoiserConfig config;
    SLANG_RETURN_ON_FAIL(loadFlux2DenoiserConfig(configPath, config));

    auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsPath.getBuffer());

    Flux2Denoiser denoiser(ctx, config, elementType, precision);
    SLANG_RETURN_ON_FAIL(denoiser.loadParams(weights));

    String metaText;
    SLANG_RETURN_ON_FAIL(File::readAllText(metaPath, metaText));
    auto parsed = parseJson(metaText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("  Failed to parse meta.json\n");
        return SLANG_FAIL;
    }

    Flux2DenoiserTestMeta meta = {};
    if (!parseDenoiserMeta(parsed->container.get(), parsed->rootValue, meta))
    {
        printf("  Invalid meta.json\n");
        return SLANG_FAIL;
    }

    int imgSeqLen = meta.imgSeqLenX * meta.imgSeqLenY;
    if (imgSeqLen <= 0)
    {
        printf("  Invalid img seq len\n");
        return SLANG_FAIL;
    }

    String metaDir = Path::getParentDirectory(metaPath);

    // Load inputs
    List<float> imgInput, txtInput;
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, meta.imgInputFile), imgInput));
    SLANG_RETURN_ON_FAIL(loadBinaryTensor(Path::combine(metaDir, meta.txtInputFile), txtInput));

    auto imgInputTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(meta.batchSize, imgSeqLen, config.inChannels),
        imgInput,
        "img_input");
    auto txtInputTensor = createTensorFromFloat(
        ctx,
        elementType,
        Shape(meta.batchSize, meta.txtSeqLen, config.jointAttentionDim),
        txtInput,
        "txt_input");

    // Run denoiser
    Context::ScratchScope denoiserScope(ctx);
    auto outputTensor = denoiser.allocateResultBuffer(elementType, meta.batchSize, imgSeqLen);
    {
        auto task = ctx.createTask();
        denoiser.queueExecute(
            task,
            outputTensor,
            imgInputTensor.getView(),
            txtInputTensor.getView(),
            meta.imgSeqLenX,
            meta.imgSeqLenY,
            meta.timestep,
            meta.applyFinalNorm);
        task.execute();
    }

    // Compare against reference outputs
    bool passed = true;
    auto checkRef = [&](const char* label, const String& fileName)
    {
        if (fileName.getLength() == 0)
            return;
        String refPath = Path::combine(metaDir, fileName);
        List<float> expected;
        if (SLANG_FAILED(loadBinaryTensor(refPath, expected)))
        {
            printf("  Missing %s reference: %s\n", label, refPath.getBuffer());
            return;
        }
        auto actual = readTensorAsFloat(ctx, outputTensor);
        if (outputTensor.elementType == ElementType::BFloat16)
            quantizeExpectedForBFloat16(expected);
        if (!checkTensorMatch(actual, expected, 0.99, 0.01, 5.0f, label))
            passed = false;
    };
    checkRef("vs_fp8", meta.fp8OutputFile);

    printf("testFlux2Denoiser: %s\n", passed ? "PASSED" : "FAILED");
    return passed ? SLANG_OK : SLANG_FAIL;
}
