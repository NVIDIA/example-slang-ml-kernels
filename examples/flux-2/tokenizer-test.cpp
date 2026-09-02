// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "tokenizer-test.h"

#include "example-base/mlkl-app-base.h"
#include "example-base/test-utils.h"
#include "flux-model-resource.h"
#include "json.h"
#include "qwen-tokenizer.h"

#include <cstdio>

using namespace Slang;
using namespace mlkl;

static bool parseIntArray(JSONContainer* container, JSONValue value, List<int>& out)
{
    if (value.getKind() != JSONValue::Kind::Array)
        return false;
    out.clear();
    for (const auto& v : container->getArray(value))
    {
        out.add((int)container->asInteger(v));
    }
    return true;
}

static bool parseMessages(
    JSONContainer* container,
    JSONValue value,
    List<QwenTokenizer::ChatMessage>& out)
{
    if (value.getKind() != JSONValue::Kind::Array)
        return false;
    out.clear();
    for (const auto& v : container->getArray(value))
    {
        if (v.getKind() != JSONValue::Kind::Object)
            return false;
        String role;
        String content;
        for (const auto& kv : container->getObject(v))
        {
            UnownedStringSlice key = container->getStringFromKey(kv.key);
            if (key == toSlice("role"))
                role = String(container->getString(kv.value));
            else if (key == toSlice("content"))
                content = String(container->getString(kv.value));
        }
        QwenTokenizer::ChatMessage msg;
        msg.role = role;
        msg.content = content;
        out.add(msg);
    }
    return true;
}

static JSONValue findObjectValue(JSONContainer* container, JSONValue objectValue, const char* key)
{
    if (objectValue.getKind() != JSONValue::Kind::Object)
        return JSONValue::makeInvalid();
    UnownedStringSlice keySlice(key);
    for (const auto& kv : container->getObject(objectValue))
    {
        if (container->getStringFromKey(kv.key) == keySlice)
            return kv.value;
    }
    return JSONValue::makeInvalid();
}

SlangResult testQwenTokenizer()
{
    printf("Testing Qwen Tokenizer...\n");

    String tokenizerJsonPath = FluxResources::getTokenizerJsonPath();
    String tokenizerConfigPath = FluxResources::getTokenizerConfigPath();
    String referencePath = FluxResources::getTokenizerTestReferencePath();

    if (!File::exists(tokenizerJsonPath))
    {
        printf("Missing tokenizer.json: %s\n", tokenizerJsonPath.getBuffer());
        return SLANG_FAIL;
    }
    if (!File::exists(tokenizerConfigPath))
    {
        printf("Missing tokenizer_config.json: %s\n", tokenizerConfigPath.getBuffer());
        return SLANG_FAIL;
    }
    if (!File::exists(referencePath))
    {
        printf("Missing reference data: %s\n", referencePath.getBuffer());
        return SLANG_FAIL;
    }

    QwenTokenizer tokenizer;
    SLANG_RETURN_ON_FAIL(tokenizer.load(tokenizerJsonPath, tokenizerConfigPath));

    String refJson;
    SLANG_RETURN_ON_FAIL(File::readAllText(referencePath, refJson));
    auto parsed = parseJson(refJson.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
    {
        printf("Failed to parse reference JSON\n");
        return SLANG_FAIL;
    }

    JSONContainer* container = parsed->container.get();
    JSONValue root = parsed->rootValue;

    bool anyFailures = false;
    int testsPassed = 0;
    int testsFailed = 0;

    // Prompt tests
    JSONValue prompts = findObjectValue(container, root, "prompts");
    if (prompts.isValid())
    {
        for (const auto& v : container->getArray(prompts))
        {
            if (v.getKind() != JSONValue::Kind::Object)
                continue;
            String text;
            List<int> expected;
            for (const auto& kv : container->getObject(v))
            {
                UnownedStringSlice key = container->getStringFromKey(kv.key);
                if (key == toSlice("text"))
                    text = String(container->getString(kv.value));
                else if (key == toSlice("ids"))
                    parseIntArray(container, kv.value, expected);
            }
            List<int> actual = tokenizer.encode(text, /*addSpecialTokens*/ false);
            if (actual.getCount() != expected.getCount())
            {
                testsFailed++;
                anyFailures = true;
                printf(
                    "  FAIL (len): \"%s\" expected %lld got %lld\n",
                    text.getBuffer(),
                    (long long)expected.getCount(),
                    (long long)actual.getCount());
                continue;
            }
            bool match = true;
            for (Index i = 0; i < actual.getCount(); i++)
            {
                if (actual[i] != expected[i])
                {
                    match = false;
                    break;
                }
            }
            if (match)
            {
                testsPassed++;
            }
            else
            {
                testsFailed++;
                anyFailures = true;
                printf("  FAIL: \"%s\"\n", text.getBuffer());
            }
        }
    }

    // Chat tests
    JSONValue chats = findObjectValue(container, root, "chat");
    if (chats.isValid())
    {
        for (const auto& v : container->getArray(chats))
        {
            if (v.getKind() != JSONValue::Kind::Object)
                continue;
            List<QwenTokenizer::ChatMessage> messages;
            List<int> expected;
            bool addGenerationPrompt = true;
            String formattedExpected;

            for (const auto& kv : container->getObject(v))
            {
                UnownedStringSlice key = container->getStringFromKey(kv.key);
                if (key == toSlice("messages"))
                    parseMessages(container, kv.value, messages);
                else if (key == toSlice("ids"))
                    parseIntArray(container, kv.value, expected);
                else if (key == toSlice("add_generation_prompt"))
                    addGenerationPrompt = container->asBool(kv.value);
                else if (key == toSlice("formatted"))
                    formattedExpected = String(container->getString(kv.value));
            }

            String formatted = tokenizer.formatChat(messages, addGenerationPrompt);
            if (formattedExpected.getLength() > 0 && formatted != formattedExpected)
            {
                printf("  FAIL: chat template mismatch\n");
                testsFailed++;
                anyFailures = true;
                continue;
            }

            List<int> actual = tokenizer.encode(formatted, /*addSpecialTokens*/ false);
            if (actual.getCount() != expected.getCount())
            {
                testsFailed++;
                anyFailures = true;
                printf(
                    "  FAIL (chat len): expected %lld got %lld\n",
                    (long long)expected.getCount(),
                    (long long)actual.getCount());
                printf("    Expected IDs: ");
                for (Index i = 0; i < expected.getCount() && i < 24; i++)
                    printf("%d ", expected[i]);
                if (expected.getCount() > 24)
                    printf("...");
                printf("\n");
                printf("    Actual IDs:   ");
                for (Index i = 0; i < actual.getCount() && i < 24; i++)
                    printf("%d ", actual[i]);
                if (actual.getCount() > 24)
                    printf("...");
                printf("\n");
                continue;
            }
            bool match = true;
            for (Index i = 0; i < actual.getCount(); i++)
            {
                if (actual[i] != expected[i])
                {
                    match = false;
                    break;
                }
            }
            if (match)
            {
                testsPassed++;
            }
            else
            {
                testsFailed++;
                anyFailures = true;
                printf("  FAIL: chat tokens mismatch\n");
            }
        }
    }

    printf("  Results: %d passed, %d failed\n", testsPassed, testsFailed);
    if (anyFailures)
    {
        printf("testQwenTokenizer: FAILED\n");
        return SLANG_FAIL;
    }
    printf("testQwenTokenizer: PASSED\n");
    return SLANG_OK;
}
