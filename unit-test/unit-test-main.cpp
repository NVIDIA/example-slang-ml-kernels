// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Unit test for kernels

#include "example-base/mlkl-app-base.h"
#include "inference-context.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <algorithm>
#include <cstring>

using namespace mlkl;
// Forward declarations for conv2d benchmark
int runConvBenchmark(int argc, char* argv[]);
// Forward declarations for linear benchmark
int runLinearBenchmark(int argc, char* argv[]);
int runLinearProfile(int argc, char* argv[]);
int runLinearTrace(int argc, char* argv[]);
int runLinearCmSingle(int argc, char* argv[]);
// Forward declarations for flash-attention benchmark
int runFlashAttnBenchmark(int argc, char* argv[]);
int runFlashAttnProfile(int argc, char* argv[]);
int runFlashAttnTrace(int argc, char* argv[]);
// Forward declarations for batched-gemm profiling
int runBatchGemmProfile(int argc, char* argv[]);
// Forward declarations for ggml conv slang benchmark
int runGgmlConvSlangBenchmark(int argc, char* argv[]);

// Check if a specific flag is present in command line arguments
static bool hasFlag(int argc, char** argv, const char* flag);

static const ExampleResources resourceBase("unit-test");

struct UnitTestProgram : public TestBase
{
    RefPtr<InferencingContext> gInferencingCtx;

    SlangResult execute(int argc, char* argv[])
    {
        parseOption(argc, argv);
        bool cpuOnly = hasFlag(argc, argv, "--cpu-only");

        // Find optional filter prefix (first non-flag argument)
        const char* filter = nullptr;
        for (int i = 1; i < argc; i++)
        {
            if (argv[i][0] != '-')
            {
                filter = argv[i];
                break;
            }
        }

        auto& tests = getTestRegistry();

        // Sort tests alphabetically for deterministic execution order
        std::sort(
            tests.getBuffer(),
            tests.getBuffer() + tests.getCount(),
            [](const UnitTest& a, const UnitTest& b) { return strcmp(a.name, b.name) < 0; });

        int passed = 0, failed = 0, skipped = 0;
        List<String> failedTests;

        UnitTestContext testCtx;

        // --- Phase 1: CPU tests (no GPU context needed) ---
        printf("=== CPU Tests ===\n");
        for (Index i = 0; i < tests.getCount(); i++)
        {
            auto& test = tests[i];
            if (test.kind != TestKind::CPU)
                continue;
            if (filter && strncmp(test.name, filter, strlen(filter)) != 0)
            {
                skipped++;
                continue;
            }
            if (SLANG_FAILED(test.func(&testCtx)))
            {
                failed++;
                failedTests.add(String(test.name));
            }
            else
                passed++;
        }

        // --- Phase 2: GPU tests (run on each available device) ---
        struct DeviceConfig
        {
            rhi::DeviceType deviceType;
            const char* label;
            bool useTensorCore;
        };
        DeviceConfig deviceConfigs[] = {
            {rhi::DeviceType::Vulkan, "vk", true},
            {rhi::DeviceType::CUDA, "cuda", false},
        };

        if (cpuOnly)
        {
            for (Index i = 0; i < tests.getCount(); i++)
            {
                if (tests[i].kind == TestKind::GPU &&
                    (!filter || strncmp(tests[i].name, filter, strlen(filter)) == 0))
                {
                    skipped++;
                }
            }
        }
        else
        {
            for (auto& config : deviceConfigs)
            {
                printf("=== GPU Kernel Tests (%s) ===\n", config.label);
                try
                {
                    gInferencingCtx = new InferencingContext(
                        config.deviceType, 1024 * 1024 * 1024, config.useTensorCore);
                }
                catch (...)
                {
                    printf("  Skipping %s: device not available\n", config.label);
                    for (Index i = 0; i < tests.getCount(); i++)
                    {
                        if (tests[i].kind == TestKind::GPU)
                        {
                            if (!filter || strncmp(tests[i].name, filter, strlen(filter)) == 0)
                                skipped++;
                        }
                    }
                    continue;
                }
                testCtx.inferencingCtx = gInferencingCtx;
                testCtx.deviceLabel = config.label;

                for (Index i = 0; i < tests.getCount(); i++)
                {
                    auto& test = tests[i];
                    if (test.kind != TestKind::GPU)
                        continue;
                    if (filter && strncmp(test.name, filter, strlen(filter)) != 0)
                    {
                        skipped++;
                        continue;
                    }
                    if (SLANG_FAILED(test.func(&testCtx)))
                    {
                        failed++;
                        failedTests.add(String(test.name) + " (" + config.label + ")");
                    }
                    else
                        passed++;
                }

                gInferencingCtx = nullptr;
            }
        }

        // --- Summary ---
        printf("\n=== Results: %d passed, %d failed, %d skipped ===\n", passed, failed, skipped);
        if (failed == 0)
            printf("all tests passed!\n");
        else
        {
            printf("\nFailed tests:\n");
            for (Index i = 0; i < failedTests.getCount(); i++)
                printf("  FAIL: %s\n", failedTests[i].getBuffer());
        }

        return (failed > 0) ? SLANG_FAIL : SLANG_OK;
    }
};

// Check if a specific flag is present in command line arguments
static bool hasFlag(int argc, char** argv, const char* flag)
{
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], flag) == 0)
            return true;
    }
    return false;
}

int main(int argc, char** argv)
{
    // Check for benchmark mode
    if (hasFlag(argc, argv, "--bench-conv2d"))
    {
        return runConvBenchmark(argc, argv);
    }

    // Check for ggml conv slang benchmark mode
    if (hasFlag(argc, argv, "--bench-ggml-conv-slang"))
    {
        return runGgmlConvSlangBenchmark(argc, argv);
    }

    // Check for linear benchmark mode
    if (hasFlag(argc, argv, "--bench-linear"))
    {
        return runLinearBenchmark(argc, argv);
    }

    // Check for linear profiling mode (for Nsight)
    if (hasFlag(argc, argv, "--profile-linear-cm"))
    {
        return runLinearCmSingle(argc, argv);
    }
    if (hasFlag(argc, argv, "--profile-linear"))
    {
        return runLinearProfile(argc, argv);
    }

    // Check for linear trace mode (for Nsight Graphics / Vulkan)
    if (hasFlag(argc, argv, "--trace-linear"))
    {
        return runLinearTrace(argc, argv);
    }

    // Flash attention benchmark / profiling / trace modes
    if (hasFlag(argc, argv, "--bench-flashattn"))
    {
        return runFlashAttnBenchmark(argc, argv);
    }
    if (hasFlag(argc, argv, "--profile-flashattn"))
    {
        return runFlashAttnProfile(argc, argv);
    }
    if (hasFlag(argc, argv, "--trace-flashattn"))
    {
        return runFlashAttnTrace(argc, argv);
    }

    // BGEMM profiling mode (SD VAE attention workload)
    if (hasFlag(argc, argv, "--profile-bgemm"))
    {
        return runBatchGemmProfile(argc, argv);
    }

    // Default: run unit tests
    UnitTestProgram app;
    if (SLANG_FAILED(app.execute(argc, argv)))
    {
        return -1;
    }
    return 0;
}
