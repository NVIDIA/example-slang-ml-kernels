// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// FlashAttention2 Benchmark / Profile / Trace harness (FP32-focused)
//
// Modes:
// - `--bench-flashattn` runs a small suite of SD/CLIP-like attention shapes.
// - `--profile-flashattn [iters] --shape <name>` runs one shape in a tight loop (Nsight-friendly).
// - `--trace-flashattn [iters] --shape <name> [--sleep-ms N]` runs one kernel many times with
// minimal noise
//   (Nsight Graphics-friendly for Vulkan).
//
// Note: This is step-0 infrastructure. We keep the kernel generic over ITensorElement, but the
// harness currently benchmarks Float32 because SD hotpath today is FP32.

#include "flash-attention.h"
#include "inference-context.h"
#include "test-kernels.h"

#include <mlkl/mlkl-com.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

using namespace Slang;
using namespace mlkl;

struct FlashAttnConfig
{
    const char* name;
    int B;
    int H;
    int Sq;
    int Skv;
    int D;
    bool causal;
};

// Representative SD + CLIP shapes (approximate but close to what SD runs):
// - UNet self-attn at spatial tokens (Sq=Skv=64*64,32*32,16*16) with D = dim/heads.
// - UNet cross-attn: Sq = spatial tokens, Skv = 77 (text tokens), D = dim/heads.
// - CLIP self-attn: Sq=Skv=77, H=12, D=64 (768 model dim).
static const FlashAttnConfig kFlashAttnBenchConfigs[] = {
    // UNet self-attn (CFG batch=2)
    {"unet_self_64x64_dim320", 2, 8, 64 * 64, 64 * 64, 40, false},
    {"unet_self_32x32_dim640", 2, 8, 32 * 32, 32 * 32, 80, false},
    {"unet_self_16x16_dim1280", 2, 8, 16 * 16, 16 * 16, 160, false},
    {"unet_self_8x8_dim1280", 2, 8, 8 * 8, 8 * 8, 160, false},

    // UNet cross-attn (KV from text: 77 tokens)
    {"unet_cross_64x64_dim320_kv77", 2, 8, 64 * 64, 77, 40, false},
    {"unet_cross_32x32_dim640_kv77", 2, 8, 32 * 32, 77, 80, false},
    {"unet_cross_16x16_dim1280_kv77", 2, 8, 16 * 16, 77, 160, false},
    {"unet_cross_8x8_dim1280_kv77", 2, 8, 8 * 8, 77, 160, false},

    // CLIP encoder self-attn
    {"clip_self_77_dim768", 2, 12, 77, 77, 64, false},
    // CLIP encoder self-attn as used in stable-diffusion.exe (batch=1, causal mask)
    {"clip_self_77_dim768_causal_b1", 1, 12, 77, 77, 64, true},
};

static const FlashAttnConfig kFlashAttnCmSweepConfigs[] = {
    {"cm_sq4096_d40", 2, 8, 4096, 4096, 40, false},
    {"cm_sq1024_d80", 2, 8, 1024, 1024, 80, false},
    {"cm_sq4096_kv77_d40", 2, 8, 4096, 77, 40, false},
    {"cm_sq256_d160", 2, 8, 256, 256, 160, false},
    {"cm_sq1024_kv77_d80", 2, 8, 1024, 77, 80, false},
    {"cm_sq256_kv77_d160", 2, 8, 256, 77, 160, false},
    {"cm_sq64_d160", 2, 8, 64, 64, 160, false},
    {"cm_sq64_kv77_d160", 2, 8, 64, 77, 160, false},
    {"cm_clip77_d64_causal_b1", 1, 12, 77, 77, 64, true},
};

static const FlashAttnConfig* findFlashAttnConfigByName(const char* shapeName)
{
    if (!shapeName)
        return nullptr;
    for (const auto& c : kFlashAttnBenchConfigs)
        if (strcmp(c.name, shapeName) == 0)
            return &c;
    return nullptr;
}

static bool nameLooksLikeFlashAttnKernel(const char* s)
{
    if (!s)
        return false;
    return strstr(s, "flashAttention2") != nullptr;
}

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

static FlashAttentionAlgorithm parseKernelAlgorithm(int argc, char** argv)
{
    const char* v = getArgValue(argc, argv, "--kernel");
    if (!v)
        return FlashAttentionAlgorithm::Auto;
    if (strcmp(v, "auto") == 0)
        return FlashAttentionAlgorithm::Auto;
    if (strcmp(v, "large") == 0)
        return FlashAttentionAlgorithm::Large;
    if (strcmp(v, "small") == 0)
        return FlashAttentionAlgorithm::Small;
    if (strcmp(v, "tiled") == 0)
        return FlashAttentionAlgorithm::Tiled;
    if (strcmp(v, "cm") == 0)
        return FlashAttentionAlgorithm::Cm;
    printf("ERROR: unknown --kernel \"%s\" (expected auto|large|small|tiled|cm)\n", v);
    return FlashAttentionAlgorithm::Auto;
}

static void printFlashAttnShapes()
{
    printf("Valid shapes:\n");
    printf("  - sd_mix (SD-representative alternating mix)\n");
    for (const auto& c : kFlashAttnBenchConfigs)
        printf("  - %s\n", c.name);
}

struct PreparedFlashAttn
{
    RefPtr<FlashAttentionKernel> kernel;
    RefPtr<TensorImpl> q;
    RefPtr<TensorImpl> k;
    RefPtr<TensorImpl> v;
    TensorView out;
    FlashAttnConfig cfg;
};

static void dispatchFlashAttn(
    FlashAttentionKernel* kernel,
    InferencingTask& task,
    TensorView& output,
    TensorView q, TensorView k, TensorView v,
    uint32_t seqLenQ, uint32_t seqLenKV,
    uint32_t numHeads, uint32_t batchSize,
    float scale)
{
    TensorView inputs[] = {q, k, v};
    FlashAttentionDynParams dynParams{};
    dynParams.seqLenQ = seqLenQ;
    dynParams.seqLenKV = seqLenKV;
    dynParams.numHeadsQ = numHeads;
    dynParams.numHeadsKV = numHeads;
    dynParams.batchSize = batchSize;
    dynParams.scale = scale;
    kernel->queueExecute(
        static_cast<ITask*>(&task), &output, inputs, 3, nullptr, 0, &dynParams);
}

static PreparedFlashAttn prepareFlashAttnKernel(
    InferencingContext* ctx,
    const FlashAttnConfig& cfg,
    int br,
    int bc,
    FlashAttentionAlgorithm algorithm,
    ElementType elementType)
{
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    auto makeTensor = [&](const char* name, int S) -> RefPtr<TensorImpl>
    {
        List<float> data;
        data.setCount((Index)cfg.B * cfg.H * S * cfg.D);
        for (Index i = 0; i < data.getCount(); i++)
            data[i] = dist(rng);
        if (elementType == ElementType::Float16)
        {
            List<uint16_t> dataHalf;
            floatToHalf(data, dataHalf);
            return ctx->createTensor(
                ElementType::Float16,
                Shape(cfg.B, cfg.H, S, cfg.D),
                dataHalf.getCount() * sizeof(uint16_t),
                dataHalf.getBuffer(),
                name);
        }
        return ctx->createTensor(ElementType::Float32, Shape(cfg.B, cfg.H, S, cfg.D), data, name);
    };

    auto q = makeTensor("flash_q", cfg.Sq);
    auto k = makeTensor("flash_k", cfg.Skv);
    auto v = makeTensor("flash_v", cfg.Skv);

    // Output sink: identity store into a buffer.
    ExprImpl outFunc = kernelOutput();
    SinkExprImpl sink = bufferSink();

    RefPtr<FlashAttentionKernel> kernel = new FlashAttentionKernel(
        ctx,
        elementType,
        elementType,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        ExprImpl(ctx->getOrCreateBufferExprNode(1)),
        ExprImpl(ctx->getOrCreateBufferExprNode(2)),
        outFunc,
        br,
        bc,
        cfg.D,
        sink,
        algorithm,
        cfg.causal);

    // Output
    TensorView out =
        ctx->allocScratchTensor(elementType, Shape(cfg.B, cfg.H, cfg.Sq, cfg.D), "flash_out");

    PreparedFlashAttn p;
    p.kernel = kernel;
    p.q = q;
    p.k = k;
    p.v = v;
    p.out = out;
    p.cfg = cfg;
    return p;
}

static double runFlashProfile(
    InferencingContext* ctx,
    PreparedFlashAttn& p,
    int iterations,
    int warmupRuns)
{
    float scale = 1.0f / std::sqrt((float)p.cfg.D);

    // Warmup
    for (int i = 0; i < warmupRuns; i++)
    {
        auto task = ctx->createTask();
        dispatchFlashAttn(
            p.kernel, task, p.out,
            p.q->getView(), p.k->getView(), p.v->getView(),
            (uint32_t)p.cfg.Sq, (uint32_t)p.cfg.Skv,
            (uint32_t)p.cfg.H, (uint32_t)p.cfg.B, scale);
        task.execute();
    }

    ctx->setCollectPerfMeasurements(true);
    ctx->resetPerfMeasurements();

    auto start = std::chrono::high_resolution_clock::now();
    {
        auto task = ctx->createTask();
        for (int i = 0; i < iterations; i++)
        {
            dispatchFlashAttn(
                p.kernel, task, p.out,
                p.q->getView(), p.k->getView(), p.v->getView(),
                (uint32_t)p.cfg.Sq, (uint32_t)p.cfg.Skv,
                (uint32_t)p.cfg.H, (uint32_t)p.cfg.B, scale);
        }
        task.execute();
    }
    auto end = std::chrono::high_resolution_clock::now();
    double avgMs = std::chrono::duration<double, std::milli>(end - start).count() / iterations;

    // Print grouped perf info (names depend on kernel label support).
    ctx->printPerfMeasurements();
    ctx->resetPerfMeasurements();
    ctx->setCollectPerfMeasurements(false);

    return avgMs;
}

static bool parseFlashAttnCmLabel(const String& label, int& br, int& bc, int& bk)
{
    int tBr = 0;
    int tBc = 0;
    int tBk = 0;
    if (sscanf(
            label.getBuffer(),
            "flashAttention_cm BR=%d BC=%d BK=%d D=%*d B=%*d H=%*d Sq=%*d Skv=%*d causal=%*d T=%*s",
            &tBr,
            &tBc,
            &tBk) == 3)
    {
        br = tBr;
        bc = tBc;
        bk = tBk;
        return true;
    }
    return false;
}

static double runFlashCmBenchmark(
    InferencingContext* ctx,
    PreparedFlashAttn& p,
    int warmupRuns,
    int benchRuns,
    String* outLabel)
{
    float scale = 1.0f / std::sqrt((float)p.cfg.D);

    ctx->setCollectPerfMeasurements(false);
    for (int i = 0; i < warmupRuns; i++)
    {
        auto task = ctx->createTask();
        dispatchFlashAttn(
            p.kernel, task, p.out,
            p.q->getView(), p.k->getView(), p.v->getView(),
            (uint32_t)p.cfg.Sq, (uint32_t)p.cfg.Skv,
            (uint32_t)p.cfg.H, (uint32_t)p.cfg.B, scale);
        task.execute();
    }

    ctx->setCollectPerfMeasurements(true);
    ctx->resetPerfMeasurements();
    auto task = ctx->createTask();
    for (int i = 0; i < benchRuns; i++)
        dispatchFlashAttn(
            p.kernel, task, p.out,
            p.q->getView(), p.k->getView(), p.v->getView(),
            (uint32_t)p.cfg.Sq, (uint32_t)p.cfg.Skv,
            (uint32_t)p.cfg.H, (uint32_t)p.cfg.B, scale);
    task.execute();

    double totalMs = 0.0;
    int callCount = 0;
    String label;
    auto perfEntries = ctx->getPerfMeasurements();
    for (const auto& entry : perfEntries)
    {
        if (strstr(entry.name.getBuffer(), "flashAttention_cm") != nullptr)
        {
            totalMs = entry.totalTimeMs;
            callCount = (int)entry.callCount;
            label = entry.name;
            break;
        }
    }
    ctx->setCollectPerfMeasurements(false);

    if (outLabel)
        *outLabel = label;

    if (callCount == 0)
        return 0.0;
    return totalMs / double(callCount);
}

static int runFlashAttnCmSweep(int warmupRuns, int benchRuns)
{
    printf("\n=== FlashAttention CM Sweep ===\n\n");
    printf("Warmup: %d runs, Bench: %d runs\n\n", warmupRuns, benchRuns);

    RefPtr<InferencingContext> ctx = new InferencingContext();
    if (!ctx->isTensorCoreEnabled())
    {
        printf("TensorImpl cores not available; skipping sweep.\n");
        return 0;
    }

    struct SummaryRow
    {
        String shape;
        int bestBR = 0;
        int bestBC = 0;
        int bestBK = 0;
        double bestMs = 0.0;
        int curBR = 0;
        int curBC = 0;
        int curBK = 0;
        double curMs = 0.0;
        double pctDiff = 0.0;
    };

    List<SummaryRow> rows;

    for (const auto& cfg : kFlashAttnCmSweepConfigs)
    {
        auto p = prepareFlashAttnKernel(
            ctx,
            cfg,
            0,
            0,
            FlashAttentionAlgorithm::Cm,
            ElementType::Float16);

        SummaryRow row;
        row.shape = (StringBuilder()
                     << "B=" << cfg.B << " H=" << cfg.H << " Sq=" << cfg.Sq << " Skv=" << cfg.Skv
                     << " D=" << cfg.D << " causal=" << (cfg.causal ? 1 : 0))
                        .toString();

        p.kernel->setCmVariantOverride(-1);
        String label;
        row.curMs = runFlashCmBenchmark(ctx, p, warmupRuns, benchRuns, &label);
        parseFlashAttnCmLabel(label, row.curBR, row.curBC, row.curBK);

        int curVariantIndex = -1;
        bool curAligned = (cfg.Sq % row.curBR) == 0 && (cfg.Skv % row.curBC) == 0;
        int variantCount = p.kernel->getCmVariantCount();
        for (int i = 0; i < variantCount; ++i)
        {
            int br = 0;
            int bc = 0;
            int bk = 0;
            bool isCausal = false;
            bool seqAligned = false;
            if (!p.kernel->getCmVariantInfo(i, br, bc, bk, isCausal, seqAligned))
                continue;
            if (isCausal != cfg.causal)
                continue;
            if (br != row.curBR || bc != row.curBC || bk != row.curBK)
                continue;
            if (seqAligned != curAligned)
                continue;
            curVariantIndex = i;
            break;
        }
        if (curVariantIndex >= 0)
        {
            p.kernel->setCmVariantOverride(curVariantIndex);
            row.curMs = runFlashCmBenchmark(ctx, p, warmupRuns, benchRuns, nullptr);
            p.kernel->setCmVariantOverride(-1);
        }

        double bestMs = 0.0;
        int bestBR = 0;
        int bestBC = 0;
        int bestBK = 0;

        for (int i = 0; i < variantCount; ++i)
        {
            int br = 0;
            int bc = 0;
            int bk = 0;
            bool isCausal = false;
            bool seqAligned = false;
            if (!p.kernel->getCmVariantInfo(i, br, bc, bk, isCausal, seqAligned))
                continue;
            if (isCausal != cfg.causal)
                continue;
            bool aligned = (cfg.Sq % br) == 0 && (cfg.Skv % bc) == 0;
            if (seqAligned != aligned)
                continue;

            p.kernel->setCmVariantOverride(i);
            double ms = runFlashCmBenchmark(ctx, p, warmupRuns, benchRuns, nullptr);
            if (bestMs == 0.0 || (ms > 0.0 && ms < bestMs))
            {
                bestMs = ms;
                bestBR = br;
                bestBC = bc;
                bestBK = bk;
            }
        }

        p.kernel->setCmVariantOverride(-1);

        row.bestBR = bestBR;
        row.bestBC = bestBC;
        row.bestBK = bestBK;
        row.bestMs = bestMs;
        row.curBR = (row.curBR == 0) ? row.bestBR : row.curBR;
        row.curBC = (row.curBC == 0) ? row.bestBC : row.curBC;
        row.curBK = (row.curBK == 0) ? row.bestBK : row.curBK;
        if (row.curMs > 0.0 && row.bestMs > 0.0)
            row.pctDiff = (row.curMs - row.bestMs) / row.curMs * 100.0;
        rows.add(row);
    }

    printf(
        "%-34s %-14s %-12s %-14s %-12s %8s\n",
        "Shape",
        "BestTiling",
        "BestTime",
        "CurrentTiling",
        "CurrentTime",
        "%Diff");
    printf("---------------------------------------------------------------------------------------"
           "--\n");
    for (const auto& row : rows)
    {
        printf(
            "%-34s %4dx%-4dx%-4d %10.3f %4dx%-4dx%-4d %10.3f %8.1f\n",
            row.shape.getBuffer(),
            row.bestBR,
            row.bestBC,
            row.bestBK,
            row.bestMs,
            row.curBR,
            row.curBC,
            row.curBK,
            row.curMs,
            row.pctDiff);
    }

    return 0;
}

// Entry point for running benchmark from unit-test.exe --bench-flashattn
int runFlashAttnBenchmark(int argc, char* argv[])
{
    int warmupRuns = getArgInt(argc, argv, "--warmup", 10);
    int benchRuns = getArgInt(argc, argv, "--bench", 50);
    // Default to auto-tiling to match stable-diffusion.
    int br = 0;
    int bc = 0;
    if (const char* brStr = getArgValue(argc, argv, "--br"))
        br = atoi(brStr);
    if (const char* bcStr = getArgValue(argc, argv, "--bc"))
        bc = atoi(bcStr);
    bool sweepTiles = hasArgFlag(argc, argv, "--sweep-tiles");
    bool sweepTilesCm = hasArgFlag(argc, argv, "--sweep-tiles-cm");
    bool sweepTilesCmBk = hasArgFlag(argc, argv, "--sweep-tiles-cm-bk");
    const char* shapeName = getArgValue(argc, argv, "--shape");
    FlashAttentionAlgorithm mode = parseKernelAlgorithm(argc, argv);

    printf("\n=== FLASH ATTENTION BENCHMARK (SD/CLIP-like shapes, FP32) ===\n\n");
    if (sweepTilesCmBk && (sweepTiles || sweepTilesCm))
    {
        printf("ERROR: --sweep-tiles-cm-bk cannot be combined with other sweep flags.\n");
        return -1;
    }
    if (sweepTiles && sweepTilesCm)
    {
        printf("ERROR: --sweep-tiles and --sweep-tiles-cm are mutually exclusive.\n");
        return -1;
    }

    if (!sweepTiles && !sweepTilesCm && !sweepTilesCmBk)
    {
        if (br == 0 && bc == 0)
            printf("Tiles: auto\n");
        else
            printf("Tiles: br=%d bc=%d\n", br, bc);
        const char* kName = "auto";
        if (mode == FlashAttentionAlgorithm::Large)
            kName = "large";
        if (mode == FlashAttentionAlgorithm::Small)
            kName = "small";
        if (mode == FlashAttentionAlgorithm::Tiled)
            kName = "tiled";
        if (mode == FlashAttentionAlgorithm::Cm)
            kName = "cm";
        printf("Kernel: %s\n", kName);
    }
    else if (sweepTiles)
        printf("Mode: tile sweep (--sweep-tiles)\n");
    else
        printf("Mode: cm tile sweep (--sweep-tiles-cm)\n");
    printf("Warmup: %d runs, Bench: %d runs\n\n", warmupRuns, benchRuns);

    RefPtr<InferencingContext> ctx = new InferencingContext();

    auto shouldRunShape = [&](const FlashAttnConfig& cfg) -> bool
    {
        if (!shapeName)
            return true;
        if (strcmp(shapeName, "sd_mix") == 0)
            return true;
        return strcmp(cfg.name, shapeName) == 0;
    };

    if (!sweepTiles && !sweepTilesCm && !sweepTilesCmBk)
    {
        if (shapeName && !findFlashAttnConfigByName(shapeName))
        {
            printf("ERROR: Unknown --shape \"%s\".\n", shapeName);
            printFlashAttnShapes();
            return -1;
        }

        printf(
            "%-28s %4s %4s %6s %6s %4s %6s %10s\n",
            "Configuration",
            "B",
            "H",
            "Sq",
            "Skv",
            "D",
            "causal",
            "ms/iter");
        printf(
            "--------------------------------------------------------------------------------\n");
    }

    if (sweepTilesCmBk)
        return runFlashAttnCmSweep(warmupRuns, benchRuns);

    for (const auto& cfg : kFlashAttnBenchConfigs)
    {
        if (!shouldRunShape(cfg))
            continue;

        ElementType elementType = ElementType::Float32;
        if (sweepTilesCm || mode == FlashAttentionAlgorithm::Cm)
            elementType = ElementType::Float16;

        if (!sweepTiles && !sweepTilesCm)
        {
            auto p = prepareFlashAttnKernel(ctx, cfg, br, bc, mode, elementType);

            // Warmup (no perf collection)
            (void)runFlashProfile(ctx, p, warmupRuns, 0);

            // Bench: measure wall time; keep perf off to reduce overhead.
            float scale = 1.0f / std::sqrt((float)cfg.D);
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto task = ctx->createTask();
                for (int i = 0; i < benchRuns; i++)
                {
                    dispatchFlashAttn(
                        p.kernel, task, p.out,
                        p.q->getView(), p.k->getView(), p.v->getView(),
                        (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
                        (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
                }
                task.execute();
            }
            auto end = std::chrono::high_resolution_clock::now();
            double avgMs =
                std::chrono::duration<double, std::milli>(end - start).count() / benchRuns;

            printf(
                "%-28s %4d %4d %6d %6d %4d %6d %10.3f\n",
                cfg.name,
                cfg.B,
                cfg.H,
                cfg.Sq,
                cfg.Skv,
                cfg.D,
                cfg.causal ? 1 : 0,
                avgMs);
        }
        else if (sweepTiles)
        {
            // Shared memory budget check (very conservative): we stage K and V as T.UnpackedType
            // arrays of [bc][D]. For Float32, bytes = 2 * bc * D * 4.
            // Many GPUs cap shared memory per-workgroup at 48KB (or 64KB). Use 48KB to be safe.
            const size_t kSmemBudgetBytes = 48 * 1024;

            // Candidate tiles (small curated set; override by changing code if needed).
            static const int kBrCandidates[] = {32, 64, 128, 256};
            static const int kBcCandidates[] = {16, 32, 64};

            // Baseline for speedup reference (default SD setting)
            double baselineMs = 0.0;
            {
                size_t baselineSmem = 2ull * 32ull * (size_t)cfg.D * sizeof(float);
                if (baselineSmem <= kSmemBudgetBytes)
                {
                    auto pBase = prepareFlashAttnKernel(ctx, cfg, 32, 32, mode, elementType);
                    (void)runFlashProfile(ctx, pBase, warmupRuns, 0);

                    float scale = 1.0f / std::sqrt((float)cfg.D);
                    auto start = std::chrono::high_resolution_clock::now();
                    {
                        auto task = ctx->createTask();
                        for (int i = 0; i < benchRuns; i++)
                        {
                            dispatchFlashAttn(
                                pBase.kernel, task, pBase.out,
                                pBase.q->getView(), pBase.k->getView(), pBase.v->getView(),
                                (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
                                (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
                        }
                        task.execute();
                    }
                    auto end = std::chrono::high_resolution_clock::now();
                    baselineMs =
                        std::chrono::duration<double, std::milli>(end - start).count() / benchRuns;
                }
            }

            printf(
                "\n-- Tile sweep: %s (B=%d H=%d Sq=%d Skv=%d D=%d causal=%d)\n",
                cfg.name,
                cfg.B,
                cfg.H,
                cfg.Sq,
                cfg.Skv,
                cfg.D,
                cfg.causal ? 1 : 0);
            if (baselineMs > 0.0)
                printf("Baseline (br=32 bc=32): %.3f ms\n", baselineMs);
            printf("%6s %6s %10s %10s %10s\n", "br", "bc", "smem(KV)", "ms/iter", "speedup");

            double bestMs = 1e30;
            int bestBr = 0, bestBc = 0;

            for (int brCand : kBrCandidates)
            {
                for (int bcCand : kBcCandidates)
                {
                    size_t smemBytes = 2ull * (size_t)bcCand * (size_t)cfg.D * sizeof(float);
                    if (smemBytes > kSmemBudgetBytes)
                    {
                        printf(
                            "%6d %6d %10zu %10s %10s\n",
                            brCand,
                            bcCand,
                            smemBytes,
                            "SKIP",
                            "SKIP");
                        continue;
                    }

                    auto p = prepareFlashAttnKernel(ctx, cfg, brCand, bcCand, mode, elementType);
                    (void)runFlashProfile(ctx, p, warmupRuns, 0);

                    float scale = 1.0f / std::sqrt((float)cfg.D);
                    auto start = std::chrono::high_resolution_clock::now();
                    {
                        auto task = ctx->createTask();
                        for (int i = 0; i < benchRuns; i++)
                        {
                            dispatchFlashAttn(
                                p.kernel, task, p.out,
                                p.q->getView(), p.k->getView(), p.v->getView(),
                                (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
                                (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
                        }
                        task.execute();
                    }
                    auto end = std::chrono::high_resolution_clock::now();
                    double avgMs =
                        std::chrono::duration<double, std::milli>(end - start).count() / benchRuns;

                    double speedup = (baselineMs > 0.0) ? (baselineMs / avgMs) : 0.0;
                    printf(
                        "%6d %6d %10zu %10.3f %10.3f\n",
                        brCand,
                        bcCand,
                        smemBytes,
                        avgMs,
                        speedup);

                    if (avgMs < bestMs)
                    {
                        bestMs = avgMs;
                        bestBr = brCand;
                        bestBc = bcCand;
                    }
                }
            }

            if (bestBr != 0)
            {
                double speedup = (baselineMs > 0.0) ? (baselineMs / bestMs) : 0.0;
                printf(
                    "Best: br=%d bc=%d  ms=%.3f  speedup=%.3f\n",
                    bestBr,
                    bestBc,
                    bestMs,
                    speedup);
            }
        }
        else
        {
            // CoopMat tile sweep (fp16 only)
            static const int kBrCandidates[] = {16, 32, 64};
            static const int kBcCandidates[] = {16, 32, 64, 128, 256};

            FlashAttentionAlgorithm cmMode = FlashAttentionAlgorithm::Cm;

            printf(
                "\n-- CM Tile sweep: %s (B=%d H=%d Sq=%d Skv=%d D=%d causal=%d)\n",
                cfg.name,
                cfg.B,
                cfg.H,
                cfg.Sq,
                cfg.Skv,
                cfg.D,
                cfg.causal ? 1 : 0);
            printf("%6s %6s %10s\n", "br", "bc", "ms/iter");

            double bestMs = 1e30;
            int bestBr = 0, bestBc = 0;

            for (int brCand : kBrCandidates)
            {
                for (int bcCand : kBcCandidates)
                {
                    printf("  -> testing br=%d bc=%d\n", brCand, bcCand);
                    fflush(stdout);

                    auto p = prepareFlashAttnKernel(ctx, cfg, brCand, bcCand, cmMode, elementType);
                    (void)runFlashProfile(ctx, p, warmupRuns, 0);

                    float scale = 1.0f / std::sqrt((float)cfg.D);
                    auto start = std::chrono::high_resolution_clock::now();
                    {
                        auto task = ctx->createTask();
                        for (int i = 0; i < benchRuns; i++)
                        {
                            dispatchFlashAttn(
                                p.kernel, task, p.out,
                                p.q->getView(), p.k->getView(), p.v->getView(),
                                (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
                                (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
                        }
                        task.execute();
                    }
                    auto end = std::chrono::high_resolution_clock::now();
                    double avgMs =
                        std::chrono::duration<double, std::milli>(end - start).count() / benchRuns;

                    printf("%6d %6d %10.3f\n", brCand, bcCand, avgMs);
                    if (avgMs < bestMs)
                    {
                        bestMs = avgMs;
                        bestBr = brCand;
                        bestBc = bcCand;
                    }
                }
            }

            if (bestBr != 0)
                printf("Best: br=%d bc=%d  ms=%.3f\n", bestBr, bestBc, bestMs);
        }
    }

    if (!sweepTiles && !sweepTilesCm)
        printf("\nNote: For detailed kernel breakdown, use --profile-flashattn.\n");
    else
        printf("\nDone. Tip: pass `--shape <name>` to sweep a single config.\n");
    return 0;
}

// Linear Profiling Mode for Nsight: unit-test.exe --profile-flashattn [iterations] --shape <name>
// [--br N --bc N]
int runFlashAttnProfile(int argc, char* argv[])
{
    int iterations = 2000;
    const char* shapeName = nullptr;
    // Default to auto-tiling to match stable-diffusion.
    int br = 0;
    int bc = 0;
    if (const char* brStr = getArgValue(argc, argv, "--br"))
        br = atoi(brStr);
    if (const char* bcStr = getArgValue(argc, argv, "--bc"))
        bc = atoi(bcStr);
    FlashAttentionAlgorithm mode = parseKernelAlgorithm(argc, argv);
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--profile-flashattn") == 0 && i + 1 < argc)
        {
            iterations = atoi(argv[i + 1]);
            if (iterations <= 0)
                iterations = 2000;
        }
        else if (strcmp(argv[i], "--shape") == 0 && i + 1 < argc)
        {
            shapeName = argv[i + 1];
        }
    }
    // If no shape was provided, default to an SD-representative MIX that yields
    // a similar *average per launch* as stable-diffusion --profile (flashAttention2 Avg(ms)
    // ~2.6ms).
    //
    // This is intentionally not a single layer; SD's reported Avg(ms) is averaged across
    // many flashAttention2 launches of different sizes.
    if (!shapeName)
        shapeName = "sd_mix";

    // Special "shape": sd_mix
    // Alternates between the dominant UNet self-attn (Sq=Skv=4096, dim=320, heads=8 => D=40)
    // and a smaller self-attn (Sq=Skv=256, dim=1280, heads=8 => D=160).
    // This tends to land close to SD's overall average flashAttention2 cost on our runs.
    const bool isSdMix = (strcmp(shapeName, "sd_mix") == 0);
    FlashAttnConfig cfg = kFlashAttnBenchConfigs[0];
    if (!isSdMix)
    {
        const FlashAttnConfig* found = findFlashAttnConfigByName(shapeName);
        if (!found)
        {
            printf("ERROR: Unknown --shape \"%s\".\n", shapeName);
            printf("Valid shapes:\n");
            printf("  - sd_mix (SD-representative alternating mix)\n");
            for (const auto& c : kFlashAttnBenchConfigs)
                printf("  - %s\n", c.name);
            return -1;
        }
        cfg = *found;
    }

    printf("=== FlashAttention Profiling Mode ===\n");
    printf("Iterations: %d\n", iterations);
    if (br == 0 && bc == 0)
        printf("Tiles: auto\n");
    else
        printf("Tiles: br=%d bc=%d\n", br, bc);
    {
        const char* kName = "auto";
        if (mode == FlashAttentionAlgorithm::Large)
            kName = "large";
        if (mode == FlashAttentionAlgorithm::Small)
            kName = "small";
        if (mode == FlashAttentionAlgorithm::Tiled)
            kName = "tiled";
        if (mode == FlashAttentionAlgorithm::Cm)
            kName = "cm";
        printf("Kernel: %s\n", kName);
    }
    if (isSdMix)
    {
        printf("Config: sd_mix (alternating SD-like self-attn shapes)\n\n");
    }
    else
    {
        printf(
            "Config: %s (B=%d H=%d Sq=%d Skv=%d D=%d causal=%d)\n\n",
            cfg.name,
            cfg.B,
            cfg.H,
            cfg.Sq,
            cfg.Skv,
            cfg.D,
            cfg.causal ? 1 : 0);
    }

    RefPtr<InferencingContext> ctx = new InferencingContext();

    double ms = 0.0;
    if (isSdMix)
    {
        // Pick two configs by name (must exist in kFlashAttnBenchConfigs)
        const FlashAttnConfig* cfgA = findFlashAttnConfigByName("unet_self_64x64_dim320");
        const FlashAttnConfig* cfgB = findFlashAttnConfigByName("unet_self_16x16_dim1280");
        if (!cfgA || !cfgB)
        {
            printf("ERROR: sd_mix presets missing from kFlashAttnBenchConfigs.\n");
            return -1;
        }
        ElementType elementType =
            (mode == FlashAttentionAlgorithm::Cm) ? ElementType::Float16 : ElementType::Float32;
        auto pA = prepareFlashAttnKernel(ctx, *cfgA, br, bc, mode, elementType);
        auto pB = prepareFlashAttnKernel(ctx, *cfgB, br, bc, mode, elementType);

        // Warmup a bit (no perf collection)
        (void)runFlashProfile(ctx, pA, 5, 0);
        (void)runFlashProfile(ctx, pB, 5, 0);

        ctx->setCollectPerfMeasurements(true);
        ctx->resetPerfMeasurements();

        auto start = std::chrono::high_resolution_clock::now();
        {
            auto task = ctx->createTask();
            for (int i = 0; i < iterations; i++)
            {
                PreparedFlashAttn& p = (i & 1) ? pB : pA;
                float scale = 1.0f / std::sqrt((float)p.cfg.D);
                dispatchFlashAttn(
                    p.kernel, task, p.out,
                    p.q->getView(), p.k->getView(), p.v->getView(),
                    (uint32_t)p.cfg.Sq, (uint32_t)p.cfg.Skv,
                    (uint32_t)p.cfg.H, (uint32_t)p.cfg.B, scale);
            }
            task.execute();
        }
        auto end = std::chrono::high_resolution_clock::now();
        ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;

        ctx->printPerfMeasurements();
        ctx->resetPerfMeasurements();
        ctx->setCollectPerfMeasurements(false);
    }
    else
    {
        ElementType elementType =
            (mode == FlashAttentionAlgorithm::Cm) ? ElementType::Float16 : ElementType::Float32;
        auto p = prepareFlashAttnKernel(ctx, cfg, br, bc, mode, elementType);
        ms = runFlashProfile(ctx, p, iterations, 10);
    }

    printf("\nAverage per iteration: %.3f ms\n", ms);
    return 0;
}

// Trace mode for Nsight Graphics:
// unit-test.exe --trace-flashattn [iters] --shape <name> [--br N --bc N] [--sleep-ms N]
int runFlashAttnTrace(int argc, char* argv[])
{
    int iterations = 2000;
    const char* shapeName = nullptr;
    // Default to auto-tiling to match stable-diffusion.
    int br = 0;
    int bc = 0;
    if (const char* brStr = getArgValue(argc, argv, "--br"))
        br = atoi(brStr);
    if (const char* bcStr = getArgValue(argc, argv, "--bc"))
        bc = atoi(bcStr);
    int sleepMs = getArgInt(argc, argv, "--sleep-ms", 0);
    FlashAttentionAlgorithm mode = parseKernelAlgorithm(argc, argv);
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--trace-flashattn") == 0 && i + 1 < argc)
        {
            iterations = atoi(argv[i + 1]);
            if (iterations <= 0)
                iterations = 2000;
        }
        else if (strcmp(argv[i], "--shape") == 0 && i + 1 < argc)
        {
            shapeName = argv[i + 1];
        }
    }
    if (!shapeName)
    {
        printf("ERROR: --shape is required for --trace-flashattn\n");
        printf("Valid shapes:\n");
        for (const auto& c : kFlashAttnBenchConfigs)
            printf("  - %s\n", c.name);
        return -1;
    }
    FlashAttnConfig cfg = {};
    bool found = false;
    for (const auto& c : kFlashAttnBenchConfigs)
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
        return -1;
    }

    printf("=== FlashAttention Trace Mode ===\n");
    printf("Iterations: %d\n", iterations);
    if (br == 0 && bc == 0)
        printf("Tiles:      auto\n");
    else
        printf("Tiles:      br=%d bc=%d\n", br, bc);
    {
        const char* kName = "auto";
        if (mode == FlashAttentionAlgorithm::Large)
            kName = "large";
        if (mode == FlashAttentionAlgorithm::Small)
            kName = "small";
        if (mode == FlashAttentionAlgorithm::Tiled)
            kName = "tiled";
        if (mode == FlashAttentionAlgorithm::Cm)
            kName = "cm";
        printf("Kernel:     %s\n", kName);
    }
    printf(
        "Shape:      %s (B=%d H=%d Sq=%d Skv=%d D=%d causal=%d)\n",
        cfg.name,
        cfg.B,
        cfg.H,
        cfg.Sq,
        cfg.Skv,
        cfg.D,
        cfg.causal ? 1 : 0);
    if (sleepMs > 0)
        printf("Sleep:      %d ms (before dispatch loop)\n", sleepMs);
    printf("\n");

    RefPtr<InferencingContext> ctx = new InferencingContext();
    ElementType elementType =
        (mode == FlashAttentionAlgorithm::Cm) ? ElementType::Float16 : ElementType::Float32;
    auto p = prepareFlashAttnKernel(ctx, cfg, br, bc, mode, elementType);

    float scale = 1.0f / std::sqrt((float)cfg.D);

    // Warmup a bit
    for (int i = 0; i < 10; i++)
    {
        auto task = ctx->createTask();
        dispatchFlashAttn(
            p.kernel, task, p.out,
            p.q->getView(), p.k->getView(), p.v->getView(),
            (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
            (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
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
        {
            dispatchFlashAttn(
                p.kernel, task, p.out,
                p.q->getView(), p.k->getView(), p.v->getView(),
                (uint32_t)cfg.Sq, (uint32_t)cfg.Skv,
                (uint32_t)cfg.H, (uint32_t)cfg.B, scale);
        }
        task.execute();
    }
    printf("Done.\n");
    return 0;
}
