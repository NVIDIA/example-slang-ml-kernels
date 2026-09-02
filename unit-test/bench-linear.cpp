// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Linear Benchmark for Stable Diffusion-relevant configurations (FP32)
//
// Mirrors the convolution benchmark/profiling harness patterns:
// - `--bench-linear` runs a small suite of SD-like linear shapes and prints per-shape timings.
// - `--profile-linear [iterations]` runs one representative shape in a tight loop, queuing all
//   dispatches into a single task (Nsight-friendly, minimizes CPU overhead).
//
// Note: This benchmark is focused on FP32 SIMT performance (no TF32 / TensorImpl Core concerns on MLKL
// side). The companion PyTorch script disables TF32 to give an apples-to-apples FP32 target.

#include "example-base/test-utils.h"
#include "inference-context.h"
#include "linear.h"
#include "tensor.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

using namespace Slang;
using namespace mlkl;

// ============================================================================
// Benchmark Configuration
// ============================================================================

struct LinearConfig
{
    const char* name;
    int M; // rows (batch * tokens)
    int K; // input dim
    int N; // output dim
};

// Representative SD 1.5-ish shapes (UNet attention + MLP + time embedding + CLIP)
// NOTE: these are "shape-representative" and not an exact per-layer count model (yet).
static const LinearConfig kBenchConfigs[] = {
    // UNet time embedding projections (CFG batch=2)
    {"time_proj_320->1280_M2", 2, 320, 1280},
    {"time_proj_1280->1280_M2", 2, 1280, 1280},

    // UNet attention projections: flatten [B,H,W,C] -> [M=B*H*W, K=C], output N=C (Q/K/V/out)
    {"attn_64x64_C320", 2 * 64 * 64, 320, 320},
    {"attn_32x32_C640", 2 * 32 * 32, 640, 640},
    {"attn_16x16_C1280", 2 * 16 * 16, 1280, 1280},

    // UNet transformer MLP (GEGLU): proj1 dim->(innerDim*2), proj2 innerDim->dim
    // Typical innerDim ~= 4*dim, so proj1 N ~= 8*dim and proj2 K ~= 4*dim.
    {"mlp_geglu_proj1_16x16_1280->10240", 2 * 16 * 16, 1280, 10240},
    {"mlp_geglu_proj2_16x16_5120->1280", 2 * 16 * 16, 5120, 1280},

    // CLIP encoder shapes (batch=2 CFG, seq=77)
    {"clip_qkv_154x768", 2 * 77, 768, 768},
    {"clip_fc1_154x768->3072", 2 * 77, 768, 3072},
    {"clip_fc2_154x3072->768", 2 * 77, 3072, 768},
};

// CM sweep shapes derived from SD perf dump (labels are M{M} K{K} N{N}).
static const LinearConfig kCmSweepConfigs[] = {
    {"M2048 K640 N640", 2048, 640, 640},     {"M512 K1280 N1280", 512, 1280, 1280},
    {"M8192 K320 N320", 8192, 320, 320},     {"M512 K5120 N1280", 512, 5120, 1280},
    {"M8192 K320 N2560", 8192, 320, 2560},   {"M2048 K2560 N640", 2048, 2560, 640},
    {"M512 K1280 N10240", 512, 1280, 10240}, {"M2048 K640 N5120", 2048, 640, 5120},
    {"M8192 K1280 N320", 8192, 1280, 320},   {"M128 K2560 N1280", 128, 2560, 1280},
    {"M2048 K640 N1920", 2048, 640, 1920},   {"M8192 K320 N960", 8192, 320, 960},
    {"M512 K2560 N1280", 512, 2560, 1280},   {"M512 K1280 N3840", 512, 1280, 3840},
    {"M2048 K1920 N640", 2048, 1920, 640},   {"M8192 K640 N320", 8192, 640, 320},
    {"M128 K1280 N1280", 128, 1280, 1280},   {"M2048 K1280 N640", 2048, 1280, 640},
    {"M8192 K960 N320", 8192, 960, 320},     {"M512 K1920 N1280", 512, 1920, 1280},
    {"M2048 K960 N640", 2048, 960, 640},     {"M128 K5120 N1280", 128, 5120, 1280},
    {"M154 K768 N2560", 154, 768, 2560},     {"M154 K768 N1280", 154, 768, 1280},
    {"M154 K768 N640", 154, 768, 640},       {"M128 K1280 N10240", 128, 1280, 10240},
    {"M77 K768 N768", 77, 768, 768},         {"M77 K3072 N768", 77, 3072, 768},
    {"M2048 K320 N640", 2048, 320, 640},     {"M128 K1280 N3840", 128, 1280, 3840},
    {"M512 K640 N1280", 512, 640, 1280},     {"M262144 K256 N128", 262144, 256, 128},
    {"M77 K768 N3072", 77, 768, 3072},       {"M65536 K512 N256", 65536, 512, 256},
    {"M4096 K512 N512", 4096, 512, 512},     {"M4096 K4 N4", 4096, 4, 4},
};

static double calcLinearGFLOPS(int M, int K, int N, double timeMs)
{
    // GEMM FLOPs (matmul): 2*M*K*N  (+ bias add is ~M*N, ignored)
    double flops = 2.0 * (double)M * (double)K * (double)N;
    return flops / (timeMs * 1e6);
}

// Transpose weights from [N, K] (weights[n*K + k]) to [K, N] (weightsT[k*N + n]).
static void transposeLinearWeightsNKtoKN(
    int K,
    int N,
    const List<float>& weightsNK,
    List<float>& weightsKN)
{
    if ((Index)(N * K) != weightsNK.getCount())
        throw ShapeMismatchException("transposeLinearWeightsNKtoKN: weights size mismatch");
    weightsKN.setCount((Index)N * K);
    float* dst = weightsKN.getBuffer();
    for (int n = 0; n < N; n++)
    {
        for (int k = 0; k < K; k++)
        {
            dst[(Index)k * N + n] = weightsNK[(Index)n * K + k];
        }
    }
}

struct BenchResult
{
    const char* name;
    ElementType elementType;
    LinearAlgorithm algorithm;
    String kernelName;
    double avgMs;
    double gflops;
};

static const char* algorithmName(LinearAlgorithm a)
{
    switch (a)
    {
    case LinearAlgorithm::Auto:
        return "Auto";
    case LinearAlgorithm::Tiled:
        return "Tiled";
    case LinearAlgorithm::Gemv:
        return "Gemv";
    default:
        return "Unknown";
    }
}

static bool nameLooksLikeLinearKernel(const char* s)
{
    if (!s)
        return false;
    return (strstr(s, "linearTiled") != nullptr) || (strstr(s, "linearGemv") != nullptr);
}

struct PreparedLinear
{
    RefPtr<LinearKernel> kernel;
    RefPtr<TensorImpl> input;
    TensorView output;
    const LinearConfig* cfg;
};

static PreparedLinear prepareLinearKernelWithTiles(
    InferencingContext* ctx,
    const LinearConfig& cfg,
    ElementType elementType,
    int tileM,
    int tileN,
    int tileK);

static void warmupLinear(
    InferencingContext* ctx,
    PreparedLinear& pl,
    LinearAlgorithm algo,
    int warmupRuns);

static BenchResult runLinearBench(
    InferencingContext* ctx,
    PreparedLinear& pl,
    LinearAlgorithm algo,
    int benchRuns);

static PreparedLinear prepareLinearKernel(
    InferencingContext* ctx,
    const LinearConfig& cfg,
    ElementType elementType)
{
    return prepareLinearKernelWithTiles(ctx, cfg, elementType, 0, 0, 0);
}

static PreparedLinear prepareLinearKernelWithTiles(
    InferencingContext* ctx,
    const LinearConfig& cfg,
    ElementType elementType,
    int tileM,
    int tileN,
    int tileK)
{
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    // Input
    List<float> inputData;
    inputData.setCount((Index)cfg.M * cfg.K);
    for (Index i = 0; i < inputData.getCount(); ++i)
        inputData[i] = dist(rng);
    RefPtr<TensorImpl> inputTensor;
    if (elementType == ElementType::Float32)
    {
        inputTensor =
            ctx->createTensor(ElementType::Float32, Shape(cfg.M, cfg.K), inputData, cfg.name);
    }
    else
    {
        auto inputBytes = convertFloatData(inputData, elementType);
        inputTensor = ctx->createTensor(
            elementType,
            Shape(cfg.M, cfg.K),
            inputBytes.getCount(),
            inputBytes.getBuffer(),
            cfg.name);
    }

    // Kernel
    RefPtr<LinearKernel> kernel = new LinearKernel(
        ctx,
        elementType,
        elementType,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        bufferSink(),
        cfg.K,
        cfg.N,
        tileM,
        tileN,
        tileK,
        false);

    // Weights + bias (persistent)
    List<float> weights;
    weights.setCount((Index)cfg.N * cfg.K);
    for (Index i = 0; i < weights.getCount(); ++i)
        weights[i] = dist(rng);
    String weightsLabel = String(cfg.name) + "_W";
    // LinearKernel stores weights transposed on GPU as [K, N].
    List<float> weightsKN;
    transposeLinearWeightsNKtoKN(cfg.K, cfg.N, weights, weightsKN);
    if (elementType == ElementType::Float32)
    {
        kernel->weightsTensor = ctx->createTensor(
            ElementType::Float32,
            Shape(cfg.K * cfg.N),
            weightsKN,
            weightsLabel.getBuffer());
    }
    else
    {
        auto weightsBytes = convertFloatData(weightsKN, elementType);
        kernel->weightsTensor = ctx->createTensor(
            elementType,
            Shape(cfg.K * cfg.N),
            weightsBytes.getCount(),
            weightsBytes.getBuffer(),
            weightsLabel.getBuffer());
    }

    List<float> bias;
    bias.setCount(cfg.N);
    for (Index i = 0; i < bias.getCount(); ++i)
        bias[i] = dist(rng) * 0.01f;
    String biasLabel = String(cfg.name) + "_b";
    if (elementType == ElementType::Float32)
    {
        kernel->biasesTensor =
            ctx->createTensor(ElementType::Float32, Shape(cfg.N), bias, biasLabel.getBuffer());
    }
    else
    {
        auto biasBytes = convertFloatData(bias, elementType);
        kernel->biasesTensor = ctx->createTensor(
            elementType,
            Shape(cfg.N),
            biasBytes.getCount(),
            biasBytes.getBuffer(),
            biasLabel.getBuffer());
    }

    // Output
    String outputLabel = String(cfg.name) + "_out";
    auto outputTensor =
        ctx->allocScratchTensor(elementType, Shape(cfg.M, cfg.N), outputLabel.getBuffer());

    PreparedLinear pl;
    pl.kernel = kernel;
    pl.input = inputTensor;
    pl.output = outputTensor;
    pl.cfg = &cfg;
    return pl;
}

static uint32_t pickCoopMatWgSizeForSweep(int tileM, int tileN, int tileK)
{
    auto isMultipleOf16 = [](int v) { return (v & 15) == 0; };
    if (!isMultipleOf16(tileM) || !isMultipleOf16(tileN) || !isMultipleOf16(tileK))
        return 0;
    if (tileM < 32)
        return 0;
    if (tileN >= 32 && tileK >= 32)
        return 256;
    if (tileN >= 16 && tileK >= 16)
        return 128;
    return 0;
}

static bool parseCmTileFromLabel(const String& label, int& tileM, int& tileN, int& tileK)
{
    const char* s = label.getBuffer();
    if (!s)
        return false;
    int tM = 0, tN = 0, tK = 0;
    if (sscanf(s, "linearTiled_cm TM=%d TN=%d TK=%d", &tM, &tN, &tK) == 3)
    {
        tileM = tM;
        tileN = tN;
        tileK = tK;
        return true;
    }
    return false;
}

static int runLinearCmTileSweep(int warmupRuns, int benchRuns)
{
    printf("\n=== LINEAR CM TILE SWEEP (FP16) ===\n\n");
    printf("Warmup: %d runs, Bench: %d runs\n", warmupRuns, benchRuns);

    RefPtr<InferencingContext> ctx = new InferencingContext();
    ctx->setCollectPerfMeasurements(true);

    const int tileM_candidates[] = {32, 64, 128};
    const int tileN_candidates[] = {32, 64, 128};
    const int tileK_candidates[] = {32, 64, 128};
    const uint32_t maxThreads = ctx->getDevice()->getInfo().limits.maxComputeThreadsPerGroup;

    struct CmSweepResult
    {
        int tileM;
        int tileN;
        int tileK;
        double avgMs;
        double gflops;
        String kernelName;
    };

    struct CmSummary
    {
        String name;
        int bestTM = 0;
        int bestTN = 0;
        int bestTK = 0;
        double bestMs = 0.0;
        String currentLabel;
        int currentTM = 0;
        int currentTN = 0;
        int currentTK = 0;
        double currentMs = 0.0;
        double pctDiff = 0.0;
    };
    List<CmSummary> summaries;

    for (const auto& cfg : kCmSweepConfigs)
    {
        printf("\n--- Shape %s (M=%d, K=%d, N=%d) ---\n", cfg.name, cfg.M, cfg.K, cfg.N);
        List<CmSweepResult> results;
        int skipped = 0;

        // Baseline: current heuristic (auto tile selection)
        CmSummary summary;
        summary.name = cfg.name;
        {
            auto plAuto = prepareLinearKernelWithTiles(ctx, cfg, ElementType::Float16, 0, 0, 0);
            warmupLinear(ctx, plAuto, LinearAlgorithm::Tiled, warmupRuns);
            BenchResult r = runLinearBench(ctx, plAuto, LinearAlgorithm::Tiled, benchRuns);
            summary.currentLabel = r.kernelName;
            summary.currentMs = r.avgMs;
            parseCmTileFromLabel(
                r.kernelName,
                summary.currentTM,
                summary.currentTN,
                summary.currentTK);
        }

        for (int tM : tileM_candidates)
        {
            for (int tN : tileN_candidates)
            {
                for (int tK : tileK_candidates)
                {
                    uint32_t wgSize = pickCoopMatWgSizeForSweep(tM, tN, tK);
                    if (tK == 256 && (tM >= 128 || tN >= 128))
                        continue;
                    if (wgSize == 0 || wgSize > maxThreads)
                    {
                        skipped++;
                        continue;
                    }

                    auto pl =
                        prepareLinearKernelWithTiles(ctx, cfg, ElementType::Float16, tM, tN, tK);
                    warmupLinear(ctx, pl, LinearAlgorithm::Tiled, warmupRuns);
                    BenchResult r = runLinearBench(ctx, pl, LinearAlgorithm::Tiled, benchRuns);

                    if (!r.kernelName.getLength() ||
                        strstr(r.kernelName.getBuffer(), "linearTiled_cm") == nullptr)
                    {
                        skipped++;
                        continue;
                    }

                    CmSweepResult cr;
                    cr.tileM = tM;
                    cr.tileN = tN;
                    cr.tileK = tK;
                    cr.avgMs = r.avgMs;
                    cr.gflops = r.gflops;
                    cr.kernelName = r.kernelName;
                    results.add(cr);
                }
            }
        }

        if (results.getCount() == 0)
        {
            printf("No valid CM variants (skipped=%d)\n", skipped);
            summaries.add(summary);
            continue;
        }

        results.sort([](const CmSweepResult& a, const CmSweepResult& b)
                     { return a.avgMs < b.avgMs; });

        printf("%-6s %-6s %-6s %10s %10s %s\n", "TM", "TN", "TK", "ms", "GFLOPS", "kernel");
        printf("---------------------------------------------------------------\n");

        int count = std::min((int)results.getCount(), 8);
        for (int i = 0; i < count; i++)
        {
            const auto& r = results[i];
            printf(
                "%-6d %-6d %-6d %10.3f %10.1f %s\n",
                r.tileM,
                r.tileN,
                r.tileK,
                r.avgMs,
                r.gflops,
                r.kernelName.getBuffer());
        }
        const auto& best = results[0];
        printf(
            "Best:  TM=%d TN=%d TK=%d (%.3f ms, %.1f GFLOPS)\n",
            best.tileM,
            best.tileN,
            best.tileK,
            best.avgMs,
            best.gflops);
        if (results.getCount() > 1)
        {
            const auto& second = results[1];
            printf(
                "2nd:   TM=%d TN=%d TK=%d (%.3f ms, %.1f GFLOPS)\n",
                second.tileM,
                second.tileN,
                second.tileK,
                second.avgMs,
                second.gflops);
        }

        summary.bestTM = best.tileM;
        summary.bestTN = best.tileN;
        summary.bestTK = best.tileK;
        summary.bestMs = best.avgMs;
        if (summary.currentMs > 0.0 && summary.bestMs > 0.0)
            summary.pctDiff = (summary.currentMs - summary.bestMs) / summary.currentMs * 100.0;
        summaries.add(summary);
    }

    if (summaries.getCount() > 0)
    {
        printf("\n=== CM Sweep Summary ===\n");
        printf(
            "%-28s %-16s %-12s %-16s %-12s %8s\n",
            "Shape",
            "Best Tiling",
            "Best Time",
            "Current Tiling",
            "Current Time",
            "% Diff");
        printf("-----------------------------------------------------------------------------------"
               "---\n");
        for (const auto& s : summaries)
        {
            char bestStrBuf[32];
            char currentStrBuf[32];
            char bestTimeBuf[32];
            char currentTimeBuf[32];
            char pctBuf[32];

            const char* bestStr = "n/a";
            const char* currentStr = "n/a";
            const char* bestTimeStr = "n/a";
            const char* currentTimeStr = "n/a";
            const char* pctStr = "n/a";

            if (s.bestTM > 0)
            {
                snprintf(bestStrBuf, sizeof(bestStrBuf), "%dx%dx%d", s.bestTM, s.bestTN, s.bestTK);
                bestStr = bestStrBuf;
            }
            if (s.currentTM > 0)
            {
                snprintf(
                    currentStrBuf,
                    sizeof(currentStrBuf),
                    "%dx%dx%d",
                    s.currentTM,
                    s.currentTN,
                    s.currentTK);
                currentStr = currentStrBuf;
            }
            if (s.bestMs > 0.0)
            {
                snprintf(bestTimeBuf, sizeof(bestTimeBuf), "%.3f", s.bestMs);
                bestTimeStr = bestTimeBuf;
            }
            if (s.currentMs > 0.0)
            {
                snprintf(currentTimeBuf, sizeof(currentTimeBuf), "%.3f", s.currentMs);
                currentTimeStr = currentTimeBuf;
            }
            if (s.bestMs > 0.0 && s.currentMs > 0.0)
            {
                snprintf(pctBuf, sizeof(pctBuf), "%.1f", s.pctDiff);
                pctStr = pctBuf;
            }

            printf(
                "%-28s %-16s %-12s %-16s %-12s %8s\n",
                s.name.getBuffer(),
                bestStr,
                bestTimeStr,
                currentStr,
                currentTimeStr,
                pctStr);
        }
    }

    return 0;
}

static void dispatchLinearCom(InferencingTask& task, PreparedLinear& pl)
{
    TensorView inputs[] = {pl.input->getView()};
    pl.kernel->queueExecute(&task, &pl.output, inputs, 1, nullptr, 0, nullptr);
}

static void warmupLinear(
    InferencingContext* ctx,
    PreparedLinear& pl,
    LinearAlgorithm algo,
    int warmupRuns)
{
    pl.kernel->setAlgorithmOverride(algo);
    for (int i = 0; i < warmupRuns; i++)
    {
        auto task = ctx->createTask();
        dispatchLinearCom(task, pl);
        task.execute();
    }
}

static BenchResult runLinearBench(
    InferencingContext* ctx,
    PreparedLinear& pl,
    LinearAlgorithm algo,
    int benchRuns)
{
    pl.kernel->setAlgorithmOverride(algo);
    ctx->resetPerfMeasurements();

    for (int i = 0; i < benchRuns; i++)
    {
        auto task = ctx->createTask();
        dispatchLinearCom(task, pl);
        task.execute();
    }

    double totalMs = 0.0;
    int callCount = 0;
    String kernelName;
    for (const auto& entry : ctx->getPerfMeasurements())
    {
        if (nameLooksLikeLinearKernel(entry.name.getBuffer()))
        {
            totalMs = entry.totalTimeMs;
            callCount = entry.callCount;
            kernelName = entry.name;
            break;
        }
    }

    double avgMs = (callCount > 0) ? (totalMs / callCount) : 0.0;

    BenchResult r;
    r.name = pl.cfg->name;
    r.elementType = pl.kernel->getComputeElementType();
    r.algorithm = algo;
    r.kernelName = kernelName;
    r.avgMs = avgMs;
    r.gflops = (avgMs > 0) ? calcLinearGFLOPS(pl.cfg->M, pl.cfg->K, pl.cfg->N, avgMs) : 0.0;
    return r;
}

// ============================================================================
// Entry point for running benchmark from unit-test.exe --bench-linear
// ============================================================================
int runLinearBenchmark(int argc, char* argv[])
{
    bool sweepCm = false;
    bool benchVanilla = false;
    int sweepWarmup = 5;
    int sweepRuns = 100;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--sweep-cm") == 0)
        {
            sweepCm = true;
        }
        else if (strcmp(argv[i], "--bench-linear-vanilla") == 0)
        {
            benchVanilla = true;
        }
        else if (strcmp(argv[i], "--sweep-warmup") == 0 && i + 1 < argc)
        {
            sweepWarmup = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--sweep-runs") == 0 && i + 1 < argc)
        {
            sweepRuns = atoi(argv[i + 1]);
        }
    }

    if (sweepCm)
        return runLinearCmTileSweep(sweepWarmup, sweepRuns);

    if (benchVanilla)
    {
        printf("\n=== LINEAR BENCHMARK (VANILLA FP16, SD DUMP SHAPES) ===\n\n");

        RefPtr<InferencingContext> ctx = new InferencingContext();
        ctx->setCollectPerfMeasurements(true);

        const int warmupRuns = 10;
        const int benchRuns = 50;

        printf("Warmup: %d runs, Bench: %d runs\n\n", warmupRuns, benchRuns);
        printf(
            "%-20s %-14s %8s %8s %8s %10s %10s\n",
            "Shape",
            "Kernel",
            "M",
            "K",
            "N",
            "Time(ms)",
            "GFLOPS");
        printf("-------------------------------------------------------------------------------\n");

        for (const auto& cfg : kCmSweepConfigs)
        {
            auto pl16 = prepareLinearKernel(ctx, cfg, ElementType::Float16);
            warmupLinear(ctx, pl16, LinearAlgorithm::Tiled, warmupRuns);
            BenchResult r16 = runLinearBench(ctx, pl16, LinearAlgorithm::Tiled, benchRuns);
            printf(
                "%-20s %-14s %8d %8d %8d %10.3f %10.1f\n",
                cfg.name,
                r16.kernelName.getBuffer(),
                cfg.M,
                cfg.K,
                cfg.N,
                r16.avgMs,
                r16.gflops);
        }

        return 0;
    }

    printf("\n=== LINEAR BENCHMARK (SD-like shapes) ===\n\n");

    // Initialize device (match unit-test / conv bench setup)
    RefPtr<InferencingContext> ctx = new InferencingContext();
    ctx->setCollectPerfMeasurements(true);

    const int warmupRuns = 10;
    const int benchRuns = 50;

    printf("Warmup: %d runs, Bench: %d runs\n\n", warmupRuns, benchRuns);
    printf(
        "%-32s %5s %6s %-14s %8s %8s %8s %10s %10s\n",
        "Configuration",
        "Prec",
        "Algo",
        "Kernel",
        "M",
        "K",
        "N",
        "Time(ms)",
        "GFLOPS");
    printf("---------------------------------------------------------------------------------------"
           "-------\n");

    for (const auto& cfg : kBenchConfigs)
    {
        // FP32 Auto
        auto pl32 = prepareLinearKernel(ctx, cfg, ElementType::Float32);
        warmupLinear(ctx, pl32, LinearAlgorithm::Auto, warmupRuns);
        BenchResult r32 = runLinearBench(ctx, pl32, LinearAlgorithm::Auto, benchRuns);
        printf(
            "%-32s %5s %6s %-14s %8d %8d %8d %10.3f %10.1f\n",
            r32.name,
            "fp32",
            algorithmName(r32.algorithm),
            r32.kernelName.getBuffer(),
            cfg.M,
            cfg.K,
            cfg.N,
            r32.avgMs,
            r32.gflops);

        // FP16 Tiled (tiled_cm if eligible)
        auto pl16 = prepareLinearKernel(ctx, cfg, ElementType::Float16);
        warmupLinear(ctx, pl16, LinearAlgorithm::Tiled, warmupRuns);
        BenchResult r16 = runLinearBench(ctx, pl16, LinearAlgorithm::Tiled, benchRuns);
        printf(
            "%-32s %5s %6s %-14s %8d %8d %8d %10.3f %10.1f\n",
            r16.name,
            "fp16",
            algorithmName(r16.algorithm),
            r16.kernelName.getBuffer(),
            cfg.M,
            cfg.K,
            cfg.N,
            r16.avgMs,
            r16.gflops);
    }

    printf("\nNote: fp16 uses Tiled to expose linearTiled_cm when eligible.\n");
    return 0;
}

// ============================================================================
// Linear Profiling Mode for Nsight: unit-test.exe --profile-linear [iterations]
// ============================================================================
int runLinearProfile(int argc, char* argv[])
{
    // Parse iteration count (default 2000)
    int iterations = 2000;
    const char* shapeName = nullptr;
    bool sweepV1 = false;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--profile-linear") == 0 && i + 1 < argc)
        {
            iterations = atoi(argv[i + 1]);
            if (iterations <= 0)
                iterations = 2000;
        }
        else if (strcmp(argv[i], "--shape") == 0 && i + 1 < argc)
        {
            shapeName = argv[i + 1];
        }
        else if (strcmp(argv[i], "--sweep-v1") == 0)
        {
            sweepV1 = true;
        }
    }

    // Default: representative UNet attention projection at 64x64, C=320, CFG batch=2 => M=8192,
    // K=N=320
    LinearConfig cfg = {"attn_64x64_C320", 2 * 64 * 64, 320, 320};
    if (shapeName)
    {
        bool found = false;
        for (const auto& c : kBenchConfigs)
        {
            if (strcmp(c.name, shapeName) == 0)
            {
                cfg = c;
                found = true;
                break;
            }
        }
        if (!found)
        {
            printf("ERROR: Unknown --shape \"%s\".\n", shapeName);
            printf("Valid shapes:\n");
            for (const auto& c : kBenchConfigs)
                printf("  - %s\n", c.name);
            return -1;
        }
    }

    printf("=== Linear Profiling Mode ===\n");
    printf("Iterations: %d\n", iterations);
    printf("Config: %s (M=%d, K=%d, N=%d)\n\n", cfg.name, cfg.M, cfg.K, cfg.N);

    RefPtr<InferencingContext> ctx = new InferencingContext();

    // --------------------------------------------------------------------
    // Prototype v1 comparison (direct pipeline dispatch, no LinearKernel integration yet)
    // --------------------------------------------------------------------
    // Baseline v1 tile config matches LinearKernel defaults.
    // (Keep this in sync with src/linear.h defaults.)
    const int tileM_baseline = 128;
    const int tileN_v1_baseline = 64;
    const int tileK_v1_baseline = 32;

    // Build the same expression chain used in most SD linears: buffer() -> kernelOutput() ->
    // bufferSink().
    int globalRegCounter = 0;
    ProgramNode inputProgram = compileExprToInputProgram(ExprImpl(ctx->getOrCreateBufferExprNode(0)), &globalRegCounter, 2);
    ProgramNode outputProgram = compileExprToOutputProgram(kernelOutput(), &globalRegCounter, 2);
    SinkExprImpl sinkExpr = bufferSink();

    // Spec args mirror LinearKernel::LinearKernel()
    String elemTypeName = getSlangElementTypeName(ElementType::Float32);
    String specArgsV1[] = {
        String(tileM_baseline),
        String(tileN_v1_baseline),
        String(tileK_v1_baseline),
        String("false"),
        elemTypeName,
        elemTypeName,
        elemTypeName,
        inputProgram.getSlangTypeName(ElementType::Float32),
        sinkExpr.node->getSlangTypeName(ElementType::Float32, 2),
        outputProgram.getSlangTypeName(ElementType::Float32)};

    auto pipelineV1 = ctx->createComputePipeline("linearTiled", makeConstArrayView(specArgsV1));
    if (!pipelineV1)
    {
        printf("ERROR: Failed to create linearTiled pipeline\n");
        return -1;
    }

    // Create input/weights/bias once and reuse for both paths.
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    List<float> inputData;
    inputData.setCount((Index)cfg.M * cfg.K);
    for (Index i = 0; i < inputData.getCount(); i++)
        inputData[i] = dist(rng);
    auto inputTensor =
        ctx->createTensor(ElementType::Float32, Shape(cfg.M, cfg.K), inputData, "linear_input");

    List<float> weightsNK;
    weightsNK.setCount((Index)cfg.N * cfg.K);
    for (Index i = 0; i < weightsNK.getCount(); i++)
        weightsNK[i] = dist(rng);

    List<float> bias;
    bias.setCount(cfg.N);
    for (Index i = 0; i < bias.getCount(); i++)
        bias[i] = dist(rng) * 0.01f;

    // v1 kernels now expect weights transposed on GPU as [K, N].
    List<float> weightsKN;
    transposeLinearWeightsNKtoKN(cfg.K, cfg.N, weightsNK, weightsKN);
    auto weightsV1 = ctx->createPersistentBuffer(weightsKN, "linear_weights_v1_KN");
    auto biasV1 = ctx->createPersistentBuffer(bias, "linear_bias_v1");

    // Outputs (persistent, separate buffers so we can compare)
    auto outV1 =
        ctx->createTensor(ElementType::Float32, Shape(cfg.M, cfg.N), 0, nullptr, "linear_out_v1");
    auto outScratch =
        ctx->createTensor(ElementType::Float32, Shape(cfg.M, cfg.N), 0, nullptr, "linear_out_tmp");
    if (!inputTensor || !outV1 || !outScratch || !weightsV1 || !biasV1)
    {
        printf("ERROR: Failed to allocate tensors/buffers\n");
        return -1;
    }

    // Eval context binds buffer inputs by index.
    TensorView bufferInputs[] = {inputTensor->getView()};
    EvalContext ectx;
    ectx.bufferInputs = makeConstArrayView(bufferInputs);

    auto buildParams = [&](TensorView output,
                           rhi::DeviceAddress weightsAddr,
                           rhi::DeviceAddress biasAddr) -> List<uint8_t>
    {
        List<uint8_t> paramData;
        ParameterWriter writer(paramData, getLayoutRules(ctx->getDeviceType()));
        writer.beginStruct();

        inputProgram.pack(writer, ectx);
        outputProgram.pack(writer, ectx);

        SinkExprEvalContext sinkCtx;
        sinkCtx.outputBuffer = output;
        sinkCtx.logicalShape = Shape(cfg.M, cfg.N);
        sinkExpr.node->pack(writer, sinkCtx);

        writer.writePointer(weightsAddr);
        writer.writePointer(biasAddr);
        writer.write((uint32_t)cfg.M);
        writer.write((uint32_t)cfg.K);
        writer.write((uint32_t)cfg.N);
        writer.write((uint32_t)1);
        writer.endStruct();
        return paramData;
    };

    List<uint8_t> paramsV1 =
        buildParams(outV1->getView(), weightsV1->getDeviceAddress(), biasV1->getDeviceAddress());

    int gridX_v1 = (cfg.N + tileN_v1_baseline - 1) / tileN_v1_baseline;
    int gridY = (cfg.M + tileM_baseline - 1) / tileM_baseline;

    auto runProfile = [&](const char* label,
                          rhi::IComputePipeline* pipeline,
                          int gridX,
                          int gridY,
                          const List<uint8_t>& paramData) -> double
    {
        // Warmup
        for (int i = 0; i < 10; i++)
        {
            auto task = ctx->createTask();
            task.dispatchKernel(pipeline, (uint32_t)gridX, (uint32_t)gridY, 1, paramData, label);
            task.execute();
        }

        ctx->setCollectPerfMeasurements(true);
        ctx->resetPerfMeasurements();

        auto start = std::chrono::high_resolution_clock::now();
        {
            auto task = ctx->createTask();
            for (int i = 0; i < iterations; i++)
                task.dispatchKernel(
                    pipeline,
                    (uint32_t)gridX,
                    (uint32_t)gridY,
                    1,
                    paramData,
                    label);
            task.execute();
        }
        auto end = std::chrono::high_resolution_clock::now();
        double avgMs = std::chrono::duration<double, std::milli>(end - start).count() / iterations;

        printf("Average per iteration: %.3f ms\n", avgMs);
        printf("GFLOPS (effective):    %.1f\n", calcLinearGFLOPS(cfg.M, cfg.K, cfg.N, avgMs));
        ctx->printPerfMeasurements();
        ctx->resetPerfMeasurements();
        ctx->setCollectPerfMeasurements(false);

        return avgMs;
    };

    printf(
        "\n=== linearTiled (v1, weights KN on GPU, tileN=%d, tileK=%d) ===\n",
        tileN_v1_baseline,
        tileK_v1_baseline);
    double v1Ms = runProfile("linearTiled_v1_proto", pipelineV1, gridX_v1, gridY, paramsV1);

    // Read back a v1 reference output once for correctness checks.
    List<float> refV1 = ctx->readBuffer<float>(outV1->getView());

    // (linearTiled_wT was integrated into linearTiled, then removed.)

    // --------------------------------------------------------------------
    // Optional: sweep v1 tiling to see if LinearKernel defaults are optimal.
    // --------------------------------------------------------------------
    struct V1Variant
    {
        int tileM;
        int tileN;
        int tileK;
        ComPtr<rhi::IComputePipeline> pipeline;
    };
    List<V1Variant> v1Variants;
    if (sweepV1)
    {
        // Keep this small & safe: respect 1024 threads/group and reasonable shared memory sizes.
        const int tileM_candidates[] = {32, 64, 128};
        const int tileN_candidates[] = {32, 64, 128};
        // With transposed weights + vec4 loads, larger K tiles can be beneficial.
        const int tileK_candidates[] = {8, 16, 32, 64};

        for (int tM : tileM_candidates)
        {
            if ((tM % 4) != 0)
                continue;
            for (int tN : tileN_candidates)
            {
                if ((tN % 4) != 0)
                    continue;
                // numthreads = (tN/4, tM/4, 1)
                int threadsX = tN / 4;
                int threadsY = tM / 4;
                int threads = threadsX * threadsY;
                if (threads <= 0 || threads > 1024)
                    continue;

                for (int tK : tileK_candidates)
                {
                    if (tK <= 0)
                        continue;

                    String specArgs[] = {
                        String(tM),
                        String(tN),
                        String(tK),
                        String("false"),
                        elemTypeName,
                        elemTypeName,
                        elemTypeName,
                        inputProgram.getSlangTypeName(ElementType::Float32),
                        sinkExpr.node->getSlangTypeName(ElementType::Float32, 2),
                        outputProgram.getSlangTypeName(ElementType::Float32)};

                    V1Variant v;
                    v.tileM = tM;
                    v.tileN = tN;
                    v.tileK = tK;
                    v.pipeline =
                        ctx->createComputePipeline("linearTiled", makeConstArrayView(specArgs));
                    if (!v.pipeline)
                    {
                        printf(
                            "ERROR: Failed to create linearTiled v1 pipeline (TM=%d,TN=%d,TK=%d)\n",
                            tM,
                            tN,
                            tK);
                        return -1;
                    }
                    v1Variants.add(v);
                }
            }
        }
        printf("\n=== v1 tiling sweep (%d variants) ===\n", (int)v1Variants.getCount());
        if (v1Variants.getCount() == 0)
        {
            printf("ERROR: No v1 variants were created.\n");
            return -1;
        }
    }

    printf("\n=== Summary ===\n");
    printf("v1 (linearTiled):    %.3f ms\n", v1Ms);

    if (sweepV1)
    {
        struct V1Result
        {
            int tileM;
            int tileN;
            int tileK;
            double ms;
            double maxAbs;
            double maxRel;
        };
        List<V1Result> v1Results;

        // Reuse scratch output tensor for sweep output.
        for (auto& v : v1Variants)
        {
            int gx = (cfg.N + v.tileN - 1) / v.tileN;
            int gy = (cfg.M + v.tileM - 1) / v.tileM;

            // Build params targeting scratch output for this run (keeps allocations stable).
            List<uint8_t> p = buildParams(
                outScratch->getView(),
                weightsV1->getDeviceAddress(),
                biasV1->getDeviceAddress());

            String label =
                (StringBuilder() << "linearTiled_v1_sweep_TM" << v.tileM << "_TN" << v.tileN
                                 << "_TK" << v.tileK);
            printf("\n--- v1 sweep TM=%d TN=%d TK=%d ---\n", v.tileM, v.tileN, v.tileK);
            double ms = runProfile(label.getBuffer(), v.pipeline, gx, gy, p);

            auto b = ctx->readBuffer<float>(outScratch->getView());
            double maxAbs = 0.0, maxRel = 0.0;
            for (Index i = 0; i < b.getCount(); i++)
            {
                double da = (double)refV1[i];
                double db = (double)b[i];
                double absErr = fabs(da - db);
                double relErr = absErr / (fabs(da) + 1e-6);
                if (absErr > maxAbs)
                    maxAbs = absErr;
                if (relErr > maxRel)
                    maxRel = relErr;
            }
            printf(
                "Correctness v1(TM=%d,TN=%d,TK=%d) vs v1(ref): maxAbs=%.6g  maxRel=%.6g\n",
                v.tileM,
                v.tileN,
                v.tileK,
                maxAbs,
                maxRel);

            V1Result r;
            r.tileM = v.tileM;
            r.tileN = v.tileN;
            r.tileK = v.tileK;
            r.ms = ms;
            r.maxAbs = maxAbs;
            r.maxRel = maxRel;
            v1Results.add(r);
        }

        // Print best few
        v1Results.sort([](const V1Result& a, const V1Result& b) { return a.ms < b.ms; });
        printf("\n=== v1 sweep summary (best first) ===\n");
        printf(
            "%-6s %-6s %-6s %10s %10s %12s %12s\n",
            "TM",
            "TN",
            "TK",
            "ms",
            "speedup",
            "maxAbs",
            "maxRel");
        printf("-----------------------------------------------------------------\n");
        int count = std::min((int)v1Results.getCount(), 10);
        for (int i = 0; i < count; i++)
        {
            const auto& r = v1Results[i];
            double speedup = (r.ms > 0.0) ? (v1Ms / r.ms) : 0.0;
            printf(
                "%-6d %-6d %-6d %10.3f %10.2fx %12.3g %12.3g\n",
                r.tileM,
                r.tileN,
                r.tileK,
                r.ms,
                speedup,
                r.maxAbs,
                r.maxRel);
        }
    }
    return 0;
}

// ============================================================================
// Single CM kernel run (explicit tile + shape)
// unit-test.exe --profile-linear-cm [iterations] --M <m> --K <k> --N <n>
//               --TM <tm> --TN <tn> --TK <tk> [--warmup <w>]
// ============================================================================
int runLinearCmSingle(int argc, char* argv[])
{
    int iterations = 1;
    int warmupRuns = 0;
    int M = 0;
    int K = 0;
    int N = 0;
    int tM = 0;
    int tN = 0;
    int tK = 0;
    LinearCmBoundsOverride boundsOverride = LinearCmBoundsOverride::Auto;

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--profile-linear-cm") == 0 && i + 1 < argc)
        {
            iterations = atoi(argv[i + 1]);
            if (iterations <= 0)
                iterations = 1;
        }
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc)
        {
            warmupRuns = atoi(argv[i + 1]);
            if (warmupRuns < 0)
                warmupRuns = 0;
        }
        else if (strcmp(argv[i], "--M") == 0 && i + 1 < argc)
        {
            M = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--K") == 0 && i + 1 < argc)
        {
            K = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--N") == 0 && i + 1 < argc)
        {
            N = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--TM") == 0 && i + 1 < argc)
        {
            tM = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--TN") == 0 && i + 1 < argc)
        {
            tN = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--TK") == 0 && i + 1 < argc)
        {
            tK = atoi(argv[i + 1]);
        }
        else if (strcmp(argv[i], "--force-ib") == 0)
        {
            boundsOverride = LinearCmBoundsOverride::ForceInBounds;
        }
        else if (strcmp(argv[i], "--force-general") == 0)
        {
            boundsOverride = LinearCmBoundsOverride::ForceGeneral;
        }
    }

    if (M <= 0 || K <= 0 || N <= 0 || tM <= 0 || tN <= 0 || tK <= 0)
    {
        printf(
            "ERROR: Missing or invalid args.\n"
            "Usage: unit-test.exe --profile-linear-cm [iterations] --M <m> --K <k> --N <n>\n"
            "       --TM <tm> --TN <tn> --TK <tk> [--warmup <w>] [--force-ib|--force-general]\n");
        return -1;
    }

    LinearConfig cfg = {"custom_cm", M, K, N};

    RefPtr<InferencingContext> ctx = new InferencingContext();
    ctx->setCollectPerfMeasurements(true);

    auto pl = prepareLinearKernelWithTiles(ctx, cfg, ElementType::Float16, tM, tN, tK);
    pl.kernel->setCmBoundsOverride(boundsOverride);
    if (warmupRuns > 0)
        warmupLinear(ctx, pl, LinearAlgorithm::Tiled, warmupRuns);

    BenchResult r = runLinearBench(ctx, pl, LinearAlgorithm::Tiled, iterations);
    printf("=== Linear CM Single Kernel ===\n");
    printf("Config: M=%d K=%d N=%d TM=%d TN=%d TK=%d\n", M, K, N, tM, tN, tK);
    printf("Kernel: %s\n", r.kernelName.getBuffer());
    printf("Time(ms): %.3f  GFLOPS: %.1f\n", r.avgMs, r.gflops);
    return 0;
}

// ============================================================================
// Linear Trace Mode for Nsight Graphics (Vulkan)
//   unit-test.exe --trace-linear [iterations] --kernel <linearTiled> --shape <name>
//                 [--tileM <int> --tileN <int> --tileK <int>] [--sleep-ms <int>] [--no-bias]
//
// Goal: run exactly ONE compute kernel many times with minimal extra noise (no sweeps, no
// readbacks), making Nsight Graphics captures straightforward even without working debug labels.
// ============================================================================
static const char* getArgValue(int argc, char** argv, const char* key)
{
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], key) == 0)
            return argv[i + 1];
    return nullptr;
}

static int getArgInt(int argc, char** argv, const char* key, int defaultValue)
{
    const char* v = getArgValue(argc, argv, key);
    if (!v)
        return defaultValue;
    int x = atoi(v);
    return (x != 0) ? x : defaultValue;
}

static bool hasArgFlag(int argc, char** argv, const char* key)
{
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], key) == 0)
            return true;
    return false;
}

int runLinearTrace(int argc, char* argv[])
{
    int iterations = 2000;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--trace-linear") == 0 && i + 1 < argc)
        {
            iterations = atoi(argv[i + 1]);
            if (iterations <= 0)
                iterations = 2000;
        }
    }

    const char* kernelName = getArgValue(argc, argv, "--kernel");
    const char* shapeName = getArgValue(argc, argv, "--shape");
    int tileM = getArgInt(argc, argv, "--tileM", 128);
    int tileN = getArgInt(argc, argv, "--tileN", 64);
    int tileK = getArgInt(argc, argv, "--tileK", 32);
    int sleepMs = getArgInt(argc, argv, "--sleep-ms", 0);
    bool noBias = hasArgFlag(argc, argv, "--no-bias");

    if (!kernelName)
    {
        printf("ERROR: --kernel is required.\n");
        printf("  --kernel linearTiled\n");
        return -1;
    }
    if (strcmp(kernelName, "linearTiled_wT") == 0)
    {
        printf(
            "ERROR: linearTiled_wT was removed; use linearTiled (integrated wT path) instead.\n");
        return -1;
    }
    if (!shapeName)
    {
        printf("ERROR: --shape is required.\n");
        printf("Valid shapes:\n");
        for (const auto& c : kBenchConfigs)
            printf("  - %s\n", c.name);
        return -1;
    }

    LinearConfig cfg = {};
    bool found = false;
    for (const auto& c : kBenchConfigs)
    {
        if (strcmp(c.name, shapeName) == 0)
        {
            cfg = c;
            found = true;
            break;
        }
    }
    if (!found)
    {
        printf("ERROR: Unknown --shape \"%s\".\n", shapeName);
        printf("Valid shapes:\n");
        for (const auto& c : kBenchConfigs)
            printf("  - %s\n", c.name);
        return -1;
    }

    printf("=== Linear Trace Mode ===\n");
    printf("Kernel:     %s\n", kernelName);
    printf("Iterations: %d\n", iterations);
    printf("Shape:      %s (M=%d, K=%d, N=%d)\n", cfg.name, cfg.M, cfg.K, cfg.N);
    printf("Tiles:      TM=%d TN=%d TK=%d\n", tileM, tileN, tileK);
    printf("Bias:       %s\n", noBias ? "disabled" : "enabled");
    if (sleepMs > 0)
        printf("Sleep:      %d ms (before dispatch loop)\n", sleepMs);
    printf("\n");

    // Validate tiling limits (keep it safe for Vulkan: <=1024 threads per workgroup).
    // v1/wT kernels: numthreads = (tileN/THREAD_N, tileM/THREAD_M, 1) with THREAD_N=4, THREAD_M=4.
    {
        int threadsX = tileN / 4;
        int threadsY = tileM / 4;
        int threads = threadsX * threadsY;
        if (threads <= 0 || threads > 1024 || (tileN % 4) != 0 || (tileM % 4) != 0)
        {
            printf("ERROR: Invalid tileM/tileN for v1-style kernels. Require tileM%%4==0, "
                   "tileN%%4==0 and (tileM/4)*(tileN/4)<=1024.\n");
            return -1;
        }
    }

    RefPtr<InferencingContext> ctx = new InferencingContext();

    // Build the canonical expression chain: buffer() -> kernelOutput() -> bufferSink().
    int globalRegCounter = 0;
    ProgramNode inputProgram = compileExprToInputProgram(ExprImpl(ctx->getOrCreateBufferExprNode(0)), &globalRegCounter, 2);
    ProgramNode outputProgram = compileExprToOutputProgram(kernelOutput(), &globalRegCounter, 2);
    SinkExprImpl sinkExpr = bufferSink();

    // Compile exactly one pipeline.
    String elemTypeName = getSlangElementTypeName(ElementType::Float32);
    String specArgs[] = {
        String(tileM),
        String(tileN),
        String(tileK),
        String("false"),
        elemTypeName,
        elemTypeName,
        elemTypeName,
        inputProgram.getSlangTypeName(ElementType::Float32),
        sinkExpr.node->getSlangTypeName(ElementType::Float32, 2),
        outputProgram.getSlangTypeName(ElementType::Float32)};

    auto pipeline = ctx->createComputePipeline(kernelName, makeConstArrayView(specArgs));
    if (!pipeline)
    {
        printf("ERROR: Failed to create pipeline for kernel \"%s\"\n", kernelName);
        return -1;
    }

    // Create input/weights/bias (persistent) and output (scratch).
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    List<float> inputData;
    inputData.setCount((Index)cfg.M * cfg.K);
    for (Index i = 0; i < inputData.getCount(); i++)
        inputData[i] = dist(rng);
    auto inputTensor = ctx->createTensor(
        ElementType::Float32,
        Shape(cfg.M, cfg.K),
        inputData,
        "trace_linear_input");

    List<float> weightsNK;
    weightsNK.setCount((Index)cfg.N * cfg.K);
    for (Index i = 0; i < weightsNK.getCount(); i++)
        weightsNK[i] = dist(rng);

    List<float> bias;
    bias.setCount(cfg.N);
    for (Index i = 0; i < bias.getCount(); i++)
        bias[i] = dist(rng) * 0.01f;

    ComPtr<rhi::IBuffer> weightsBuf;
    ComPtr<rhi::IBuffer> biasBuf;

    // v1 kernels expect weights transposed on GPU as [K, N].
    List<float> weightsKN;
    transposeLinearWeightsNKtoKN(cfg.K, cfg.N, weightsNK, weightsKN);
    weightsBuf = ctx->createPersistentBuffer(weightsKN, "trace_linear_weights_KN");
    if (!noBias)
        biasBuf = ctx->createPersistentBuffer(bias, "trace_linear_bias");

    auto outputTensor =
        ctx->allocScratchTensor(ElementType::Float32, Shape(cfg.M, cfg.N), "trace_linear_out");

    if (!inputTensor || !outputTensor || !weightsBuf || (!noBias && !biasBuf))
    {
        printf("ERROR: Failed to allocate trace buffers/tensors\n");
        return -1;
    }

    // Build params blob (matches LinearParams layout).
    TensorView bufferInputs[] = {inputTensor->getView()};
    EvalContext ectx;
    ectx.bufferInputs = makeConstArrayView(bufferInputs);

    List<uint8_t> paramData;
    {
        ParameterWriter writer(paramData, getLayoutRules(ctx->getDeviceType()));
        writer.beginStruct();
        inputProgram.pack(writer, ectx);
        outputProgram.pack(writer, ectx);

        SinkExprEvalContext sinkCtx;
        sinkCtx.outputBuffer = outputTensor;
        sinkCtx.logicalShape = Shape(cfg.M, cfg.N);
        sinkExpr.node->pack(writer, sinkCtx);

        writer.writePointer(weightsBuf->getDeviceAddress());
        writer.writePointer(noBias ? (uint64_t)0 : biasBuf->getDeviceAddress());
        writer.write((uint32_t)cfg.M);
        writer.write((uint32_t)cfg.K);
        writer.write((uint32_t)cfg.N);
        writer.write((uint32_t)(noBias ? 0 : 1));
        writer.endStruct();
    }

    int gridX = (cfg.N + tileN - 1) / tileN;
    int gridY = (cfg.M + tileM - 1) / tileM;

    // Warmup a bit so compilation/pipeline creation isn't in the capture.
    for (int i = 0; i < 10; i++)
    {
        auto task = ctx->createTask();
        task.dispatchKernel(
            pipeline,
            (uint32_t)gridX,
            (uint32_t)gridY,
            1,
            paramData,
            "trace_linear_warmup");
        task.execute();
    }

    if (sleepMs > 0)
    {
        printf("Sleeping %d ms... start capture now in Nsight Graphics.\n", sleepMs);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
    }

    printf("Dispatching %d iterations...\n", iterations);
    {
        auto task = ctx->createTask();
        for (int i = 0; i < iterations; i++)
            task.dispatchKernel(
                pipeline,
                (uint32_t)gridX,
                (uint32_t)gridY,
                1,
                paramData,
                "trace_linear_loop");
        task.execute();
    }
    printf("Done.\n");

    return 0;
}
