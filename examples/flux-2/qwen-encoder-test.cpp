// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "qwen-encoder-test.h"

#include "example-base/test-utils.h"
#include "flux-model-resource.h"
#include "half.h"
#include "json.h"
#include "qwen-encoder.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Helpers
// ============================================================================

static List<float> readTensorAsFloat(Context& ctx, TensorView view)
{
    auto v = ctx.readTensorAsFloat(view);
    List<float> result;
    result.addRange(v.data(), (Index)v.size());
    return result;
}

// ============================================================================
// JSON / metadata
// ============================================================================

struct Qwen3PromptRef
{
    String text;
    int seqLen = 0;
    String inputIdsFile;
    List<int> layers;
    List<String> hiddenFiles;
};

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

static SlangResult loadBinaryInt32(const String& path, List<int32_t>& out)
{
    List<uint8_t> bytes;
    SLANG_RETURN_ON_FAIL(File::readAllBytes(path, bytes));
    if (bytes.getCount() % sizeof(int32_t) != 0)
        return SLANG_FAIL;
    size_t count = bytes.getCount() / sizeof(int32_t);
    out.setCount((Index)count);
    memcpy(out.getBuffer(), bytes.getBuffer(), bytes.getCount());
    return SLANG_OK;
}

static void quantizeExpectedForBFloat16(List<float>& expected)
{
    for (Index i = 0; i < expected.getCount(); i++)
    {
        uint16_t bf16 = floatToBFloat16(expected[i]);
        expected[i] = bfloat16ToFloat(bf16);
    }
}

static bool parsePromptRef(JSONContainer* container, JSONValue obj, Qwen3PromptRef& out)
{
    if (!obj.isValid() || obj.getKind() != JSONValue::Kind::Object)
        return false;

    for (const auto& kv : container->getObject(obj))
    {
        UnownedStringSlice key = container->getStringFromKey(kv.key);
        if (key == "text")
        {
            out.text = String(container->getString(kv.value));
        }
        else if (key == "seq_len")
        {
            out.seqLen = (int)container->asInteger(kv.value);
        }
        else if (key == "input_ids")
        {
            out.inputIdsFile = String(container->getString(kv.value));
        }
        else if (key == "hidden_states")
        {
            JSONValue hiddenArray = kv.value;
            if (hiddenArray.getKind() != JSONValue::Kind::Array)
                continue;
            for (const auto& hv : container->getArray(hiddenArray))
            {
                if (hv.getKind() != JSONValue::Kind::Object)
                    continue;
                int layerIndex = -1;
                String fileName;
                for (const auto& hvk : container->getObject(hv))
                {
                    UnownedStringSlice hkey = container->getStringFromKey(hvk.key);
                    if (hkey == "layer")
                        layerIndex = (int)container->asInteger(hvk.value);
                    else if (hkey == "file")
                        fileName = String(container->getString(hvk.value));
                }
                if (layerIndex >= 0 && fileName.getLength() > 0)
                {
                    out.layers.add(layerIndex);
                    out.hiddenFiles.add(fileName);
                }
            }
        }
    }

    return out.seqLen > 0 && out.inputIdsFile.getLength() > 0 && out.layers.getCount() > 0;
}

// ============================================================================
// testQwen3Encoder
// ============================================================================

SlangResult testQwen3Encoder(
    Context& ctx,
    ElementType elementType,
    WeightPrecision precision)
{
    const char* precisionLabel =
        precision == Qwen3WeightPrecision::FP8    ? "FP8"
        : precision == Qwen3WeightPrecision::BF16 ? "BF16"
                                                   : "Auto";
    printf("testQwen3Encoder[%s]: Loading Qwen3 text encoder...\n", precisionLabel);

    String configPath = FluxResources::getQwen3ConfigPath();
    String weightsDir = FluxResources::getQwen3WeightsDir(precision);
    String metaPath = FluxResources::getQwen3TestMetaPath();

    if (!File::exists(configPath))
    {
        printf("  Missing config.json: %s\n", configPath.getBuffer());
        printf("  testQwen3Encoder[%s]: SKIPPED\n", precisionLabel);
        return SLANG_OK;
    }
    if (!File::exists(weightsDir))
    {
        printf("  Missing weights directory: %s\n", weightsDir.getBuffer());
        printf("  testQwen3Encoder[%s]: SKIPPED\n", precisionLabel);
        return SLANG_OK;
    }
    if (!File::exists(metaPath))
    {
        printf("  Missing test metadata: %s\n", metaPath.getBuffer());
        printf("  testQwen3Encoder[%s]: SKIPPED\n", precisionLabel);
        return SLANG_OK;
    }

    Qwen3EncoderConfig config;
    if (SLANG_FAILED(loadQwen3EncoderConfig(configPath, config)))
    {
        printf("  Failed to parse config.json\n");
        return SLANG_FAIL;
    }

    auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors, weightsDir.getBuffer());

    Qwen3Encoder encoder(ctx, config, elementType, -1, precision);
    if (SLANG_FAILED(encoder.loadParams(weights)))
    {
        printf("  Failed to load encoder parameters\n");
        return SLANG_FAIL;
    }

    String metaText;
    SLANG_RETURN_ON_FAIL(File::readAllText(metaPath, metaText));
    auto parsed = parseJson(metaText.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("  Failed to parse meta.json\n");
        return SLANG_FAIL;
    }

    JSONContainer* container = parsed->container.get();
    JSONValue root = parsed->rootValue;

    int batchSize = 1;
    String layerIndexing = "1-based";
    JSONValue batchValue = findObjectValue(container, root, "batch_size");
    if (batchValue.isValid())
        batchSize = (int)container->asInteger(batchValue);
    JSONValue indexingValue = findObjectValue(container, root, "layer_indexing");
    if (indexingValue.isValid())
        layerIndexing = String(container->getString(indexingValue));

    JSONValue prompts = findObjectValue(container, root, "prompts");
    if (!prompts.isValid() || prompts.getKind() != JSONValue::Kind::Array)
    {
        printf("  Invalid prompts list in meta.json\n");
        return SLANG_FAIL;
    }

    String metaDir = Path::getParentDirectory(metaPath);
    bool anyFailures = false;

    int promptIndex = 0;
    for (const auto& v : container->getArray(prompts))
    {
        Qwen3PromptRef prompt;
        if (!parsePromptRef(container, v, prompt))
        {
            promptIndex++;
            continue;
        }

        String inputPath = Path::combine(metaDir, prompt.inputIdsFile);
        List<int32_t> tokenIds;
        if (SLANG_FAILED(loadBinaryInt32(inputPath, tokenIds)))
        {
            printf("  Failed to load input IDs: %s\n", inputPath.getBuffer());
            anyFailures = true;
            continue;
        }

        if (tokenIds.getCount() != (Index)(batchSize * prompt.seqLen))
        {
            printf(
                "  Input size mismatch: got %lld, expected %d\n",
                (long long)tokenIds.getCount(),
                batchSize * prompt.seqLen);
            anyFailures = true;
            continue;
        }

        Context::ScratchScope promptScope(ctx);

        auto inputTensor = ctx.createTensor(
            ElementType::Int32,
            Shape(batchSize, prompt.seqLen),
            tokenIds.getBuffer(),
            tokenIds.getCount() * sizeof(int32_t),
            "Qwen3InputTokens");

        auto outputTensor = encoder.allocateResultBuffer(elementType, prompt.seqLen, batchSize);

        printf("  Running encoder for prompt: \"%s\"\n", prompt.text.getBuffer());
        for (Index i = 0; i < prompt.layers.getCount(); i++)
        {
            int layerIndex = prompt.layers[i];
            if (layerIndexing == "1-based")
                layerIndex -= 1;
            if (layerIndex < 0)
                continue;

            {
                auto task = ctx.createTask();
                encoder.queueExecute(
                    task,
                    outputTensor,
                    inputTensor.getView(),
                    prompt.seqLen,
                    batchSize,
                    layerIndex + 1,
                    false,
                    nullptr);
                task.execute();
            }

            String refPath = Path::combine(metaDir, prompt.hiddenFiles[i]);
            List<float> expected;
            if (SLANG_FAILED(loadBinaryTensor(refPath, expected)))
            {
                printf("  Missing reference: %s\n", refPath.getBuffer());
                anyFailures = true;
                continue;
            }

            if (elementType == ElementType::BFloat16)
            {
                quantizeExpectedForBFloat16(expected);
            }
            auto actual = readTensorAsFloat(ctx, outputTensor);
            auto layerLabel = StringUtil::makeStringWithFormat("layer_%d", prompt.layers[i]);

            // FP8 weights introduce quantization error; use looser tolerance.
            // maxAbsDiff can reach ~200-300 at layer 9+ due to FP8 noise accumulation.
            double cosineSim = (precision == Qwen3WeightPrecision::FP8) ? 0.985 : 0.999;
            float absTol = (precision == Qwen3WeightPrecision::FP8) ? 0.05f : 1e-3f;
            float relTol = (precision == Qwen3WeightPrecision::FP8) ? 500.0f : 2.0f;
            if (!checkTensorMatch(actual, expected, cosineSim, absTol, relTol, layerLabel.getBuffer()))
            {
                printf(
                    "  Hidden state mismatch at layer %d (file: %s)\n",
                    prompt.layers[i],
                    refPath.getBuffer());
                anyFailures = true;
            }
        }

        promptIndex++;
    }

    if (!anyFailures)
    {
        printf("testQwen3Encoder[%s]: PASSED\n", precisionLabel);
        return SLANG_OK;
    }
    printf("testQwen3Encoder[%s]: FAILED\n", precisionLabel);
    return SLANG_FAIL;
}
