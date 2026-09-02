// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-list.h"
#include "inference-context.h"

#include <cstdio>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Test context passed to every test function
// ============================================================================

struct UnitTestContext
{
    const char* name = nullptr;        // set by wrapper before calling body
    const char* deviceLabel = nullptr; // e.g. "vk", "cuda" (set by test runner)
    InferencingContext* inferencingCtx = nullptr;
    // Future extensibility: TestReporter, fixtures, config, etc.
};

// ============================================================================
// Test classification
// ============================================================================

enum class TestKind
{
    CPU, // No GPU context needed (e.g. SafeTensors)
    GPU, // Requires InferencingContext
};

// ============================================================================
// Test registry
// ============================================================================

typedef SlangResult (*TestFunc)(UnitTestContext* testCtx);

struct UnitTest
{
    const char* name;
    TestFunc func;
    TestKind kind;
};

inline List<UnitTest>& getTestRegistry()
{
    static List<UnitTest> tests;
    return tests;
}

struct TestRegistrar
{
    TestRegistrar(const char* name, TestFunc func, TestKind kind)
    {
        getTestRegistry().add({name, func, kind});
    }
};

// ============================================================================
// RAII test reporter (used internally by wrapper)
// ============================================================================

struct TestReportingRAII
{
    const char* testName;
    const char* deviceLabel;
    bool testOK = false;
    TestReportingRAII(const char* name, const char* device = nullptr)
        : testName(name), deviceLabel(device)
    {
    }
    void markSuccess() { testOK = true; }
    ~TestReportingRAII()
    {
        if (deviceLabel)
            printf("%s test: %s (%s)\n", (testOK ? "Passed" : "Failed"), testName, deviceLabel);
        else
            printf("%s test: %s\n", (testOK ? "Passed" : "Failed"), testName);
    }
};

// ============================================================================
// Test check helpers
// ============================================================================

// testCheck reads the test name from testCtx->name automatically.
// `label` is a descriptive tag for the specific assertion.
SlangResult testCheck(
    UnitTestContext* testCtx,
    const char* label,
    bool condition,
    const char* conditionStr);

#define TEST_CHECK(label, condition) \
    SLANG_RETURN_ON_FAIL(testCheck(testCtx, (label), (condition), #condition))

// ============================================================================
// Test registration macros
// ============================================================================

// GPU test: testCtx->inferencingCtx is a valid InferencingContext*
#define MLKL_TEST(testName)                                                  \
    static SlangResult _mlklTestBody_##testName(UnitTestContext* testCtx);   \
    static SlangResult _mlklTestWrapper_##testName(UnitTestContext* testCtx) \
    {                                                                        \
        testCtx->name = #testName;                                           \
        TestReportingRAII _raii(#testName, testCtx->deviceLabel);            \
        SlangResult _result = _mlklTestBody_##testName(testCtx);             \
        if (SLANG_SUCCEEDED(_result))                                        \
            _raii.markSuccess();                                             \
        return _result;                                                      \
    }                                                                        \
    static TestRegistrar _mlklTestReg_##testName(                            \
        #testName,                                                           \
        _mlklTestWrapper_##testName,                                         \
        TestKind::GPU);                                                      \
    SlangResult _mlklTestBody_##testName(UnitTestContext* testCtx)

// CPU test: no GPU context needed (testCtx->inferencingCtx is nullptr)
#define MLKL_CPU_TEST(testName)                                              \
    static SlangResult _mlklTestBody_##testName(UnitTestContext* testCtx);   \
    static SlangResult _mlklTestWrapper_##testName(UnitTestContext* testCtx) \
    {                                                                        \
        testCtx->name = #testName;                                           \
        TestReportingRAII _raii(#testName);                                  \
        SlangResult _result = _mlklTestBody_##testName(testCtx);             \
        if (SLANG_SUCCEEDED(_result))                                        \
            _raii.markSuccess();                                             \
        return _result;                                                      \
    }                                                                        \
    static TestRegistrar _mlklTestReg_##testName(                            \
        #testName,                                                           \
        _mlklTestWrapper_##testName,                                         \
        TestKind::CPU);                                                      \
    SlangResult _mlklTestBody_##testName([[maybe_unused]] UnitTestContext* testCtx)
