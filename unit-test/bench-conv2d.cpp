// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "conv2d.h"
#include "elementwise.h"
#include "half.h"
#include "inference-context.h"
#include "test-kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace Slang;
using namespace mlkl;

struct Workload
{
    const char* name;
    int inputH;
    int inputW;
    int inChannels;
    int outChannels;
    int stride;
};

struct WinogradSweepWorkload
{
    int outputH;
    int outputW;
    int inChannels;
    int outChannels;
};

static const Workload kWorkloads[] = {
    {"64x64_320->320_s1", 64, 64, 320, 320, 1},
    {"16x16_1280->1280_s1", 16, 16, 1280, 1280, 1},
    {"8x8_1280->1280_s1", 8, 8, 1280, 1280, 1},
};

static const WinogradSweepWorkload kWinogradSweepWorkloads[] = {
    {8, 8, 1280, 1280},
    {16, 16, 1280, 1280},
    {8, 8, 2560, 1280},
    {16, 16, 2560, 1280},
    {32, 32, 640, 640},
    {16, 16, 1920, 1280},
    {32, 32, 1280, 1280},
    {32, 32, 1920, 640},
    {16, 16, 640, 1280},
    {32, 32, 1280, 640},
    {32, 32, 960, 640},
    {32, 32, 320, 640},
};

enum class AlgoKind
{
    Gemm,
    Winograd,
    CoopMat,
};

static const char* algoName(AlgoKind algo)
{
    switch (algo)
    {
    case AlgoKind::Gemm:
        return "Gemm";
    case AlgoKind::Winograd:
        return "Winograd";
    case AlgoKind::CoopMat:
        return "GemmCoopMat";
    }
    return "Unknown";
}

static const char* dtypeName(ElementType type)
{
    return type == ElementType::Float16 ? "F16" : "F32";
}

static bool isWinogradEligible(const Workload& wl)
{
    return (wl.inChannels % 4 == 0) && (wl.outChannels % 4 == 0);
}

static void initRandomDiscrete(List<float>& data, int count, uint32_t seed)
{
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, 3);
    static const float kValues[] = {0.25f, 0.5f, 0.75f, 1.0f};
    data.setCount(count);
    for (int i = 0; i < count; ++i)
        data[i] = kValues[dist(gen)];
}

static void floatToHalfList(const List<float>& src, List<uint16_t>& dst)
{
    dst.setCount(src.getCount());
    for (Index i = 0; i < src.getCount(); ++i)
        dst[i] = floatToHalf(src[i]);
}

struct BenchOptions
{
    const char* workloadName = nullptr;
    const char* algoName = nullptr;
    const char* dtypeName = nullptr;
    int warmupRuns = 5;
    int benchRuns = 50;
    int batchSize = 2;
    bool sweepWinogradCm = false;
};

static bool matchesFilter(const char* filter, const char* value)
{
    if (!filter || !filter[0])
        return true;
    return ::strcmp(filter, value) == 0;
}

static bool parseArgs(int argc, char** argv, BenchOptions& options)
{
    for (int i = 1; i < argc; ++i)
    {
        const char* arg = argv[i];
        if (!::strcmp(arg, "--workload") && i + 1 < argc)
        {
            options.workloadName = argv[++i];
        }
        else if (!::strcmp(arg, "--bench-conv2d"))
        {
            // Flag consumed by unit-test harness; ignore here.
        }
        else if (!::strcmp(arg, "--algo") && i + 1 < argc)
        {
            options.algoName = argv[++i];
        }
        else if (!::strcmp(arg, "--dtype") && i + 1 < argc)
        {
            options.dtypeName = argv[++i];
        }
        else if (!::strcmp(arg, "--warmup") && i + 1 < argc)
        {
            options.warmupRuns = ::atoi(argv[++i]);
        }
        else if (!::strcmp(arg, "--runs") && i + 1 < argc)
        {
            options.benchRuns = ::atoi(argv[++i]);
        }
        else if (!::strcmp(arg, "--batch") && i + 1 < argc)
        {
            options.batchSize = ::atoi(argv[++i]);
        }
        else if (!::strcmp(arg, "--sweep-winograd-cm"))
        {
            options.sweepWinogradCm = true;
        }
        else
        {
            printf("Unknown argument: %s\n", arg);
            printf("Usage: unit-test.exe --bench-conv2d [--workload NAME] [--algo "
                   "Gemm|Winograd|GemmCoopMat] [--dtype F16|F32] [--warmup N] [--runs N] [--batch "
                   "N] [--sweep-winograd-cm]\n");
            return false;
        }
    }
    return true;
}

static double runBenchmark(
    InferencingContext* ctx,
    Conv2DKernel& kernel,
    TensorView output,
    TensorView input,
    int warmupRuns,
    int benchRuns)
{
    ctx->setCollectPerfMeasurements(false);
    for (int i = 0; i < warmupRuns; ++i)
    {
        auto task = ctx->createTask();
        queueExecuteCom(kernel, task, output, input);
        task.execute();
    }

    ctx->setCollectPerfMeasurements(true);
    ctx->resetPerfMeasurements();
    auto task = ctx->createTask();
    for (int i = 0; i < benchRuns; ++i)
        queueExecuteCom(kernel, task, output, input);
    task.execute();

    double totalMs = 0.0;
    auto perfEntries = ctx->getPerfMeasurements();
    for (const auto& entry : perfEntries)
        totalMs += entry.totalTimeMs;
    ctx->setCollectPerfMeasurements(false);

    if (perfEntries.getCount() == 0)
        return 0.0;
    return totalMs / double(benchRuns);
}

static bool parseWinogradCmLabel(
    const String& label,
    int& tileM,
    int& tileN,
    int& tileK,
    int& wgSize)
{
    int tm = 0;
    int tn = 0;
    int tk = 0;
    int wg = 0;
    if (sscanf(
            label.getBuffer(),
            "winogradDomainGemmF43_cm outHxW=%*dx%*d in=%*d out=%*d tiles=%*d tile=%dx%d k=%d "
            "wg=%d",
            &tm,
            &tn,
            &tk,
            &wg) == 4)
    {
        tileM = tm;
        tileN = tn;
        tileK = tk;
        wgSize = wg;
        return true;
    }
    return false;
}

static double runWinogradCmBenchmark(
    InferencingContext* ctx,
    WinogradConv2DKernel& kernel,
    EvalContext& evalCtx,
    TensorView output,
    int warmupRuns,
    int benchRuns,
    String* outLabel)
{
    ctx->setCollectPerfMeasurements(false);
    for (int i = 0; i < warmupRuns; ++i)
    {
        auto task = ctx->createTask();
        kernel.queueExecute(task, evalCtx, output);
        task.execute();
    }

    ctx->setCollectPerfMeasurements(true);
    ctx->resetPerfMeasurements();
    auto task = ctx->createTask();
    for (int i = 0; i < benchRuns; ++i)
        kernel.queueExecute(task, evalCtx, output);
    task.execute();

    double totalMs = 0.0;
    int callCount = 0;
    String label;
    auto perfEntries = ctx->getPerfMeasurements();
    for (const auto& entry : perfEntries)
    {
        if (strstr(entry.name.getBuffer(), "winogradDomainGemmF43_cm") != nullptr)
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

static int runWinogradCmSweep(const BenchOptions& options)
{
    printf("\n=== Winograd F43 CM Sweep ===\n\n");
    printf(
        "warmup=%d runs=%d batch=%d\n\n",
        options.warmupRuns,
        options.benchRuns,
        options.batchSize);

    RefPtr<InferencingContext> ctx =
        new InferencingContext(rhi::DeviceType::Vulkan, 1024 * 1024 * 1024, true);
    if (!ctx->isTensorCoreEnabled())
    {
        printf("TensorImpl cores not available; skipping sweep.\n");
        return 0;
    }

    struct SummaryRow
    {
        String shape;
        int bestTM = 0;
        int bestTN = 0;
        int bestTK = 0;
        double bestMs = 0.0;
        int curTM = 0;
        int curTN = 0;
        int curTK = 0;
        double curMs = 0.0;
        double pctDiff = 0.0;
    };

    List<SummaryRow> rows;
    const int kernelSize = 3;
    const int stride = 1;
    const int padding = 1;
    const TensorLayout layout = TensorLayout::NHWC;

    for (const auto& wl : kWinogradSweepWorkloads)
    {
        const int batchSize = options.batchSize;
        const int inputCount = batchSize * wl.outputH * wl.outputW * wl.inChannels;
        const int weightCount = wl.inChannels * kernelSize * kernelSize * wl.outChannels;

        uint32_t seed =
            uint32_t(wl.outputH * 131 + wl.outputW * 17 + wl.inChannels * 7 + wl.outChannels);
        List<float> inputData;
        List<float> weightData;
        List<float> biasData;
        initRandomDiscrete(inputData, inputCount, seed + 1);
        initRandomDiscrete(weightData, weightCount, seed + 2);
        initRandomDiscrete(biasData, wl.outChannels, seed + 3);

        List<uint16_t> inputHalf;
        floatToHalfList(inputData, inputHalf);
        RefPtr<TensorImpl> inputTensor = ctx->createTensor(
            ElementType::Float16,
            Shape(batchSize, wl.outputH, wl.outputW, wl.inChannels),
            inputHalf.getCount() * sizeof(uint16_t),
            inputHalf.getBuffer());

        Conv2DKernelDescInternal desc;
        desc.kernelSize = kernelSize;
        desc.stride = stride;
        desc.padding = padding;
        desc.inChannels = wl.inChannels;
        desc.outChannels = wl.outChannels;
        desc.n = batchSize;
        desc.h = wl.outputH;
        desc.w = wl.outputW;
        desc.algorithm = ConvolutionAlgorithm::Winograd;
        desc.layout = layout;
        desc.elementType = ElementType::Float16;
        desc.inputExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        desc.outputExpr = kernelOutput();
        desc.sinkExpr = bufferSink();
        desc.name = "bench_winograd_cm";

        WinogradConv2DKernel kernel(ctx, ElementType::Float16, desc);
        WeightData weights(weightData);
        WeightData biases(biasData);
        if (SLANG_FAILED(kernel.loadParams(weights, &biases, WeightLayout::IKKO)))
        {
            printf(
                "ERROR: Failed to load Winograd params for outHxW=%dx%d in=%d out=%d\n",
                wl.outputH,
                wl.outputW,
                wl.inChannels,
                wl.outChannels);
            return 1;
        }

        auto outputBuffer = ctx->allocScratchTensor(
            ElementType::Float16,
            Shape(batchSize, wl.outputH, wl.outputW, wl.outChannels),
            "bench_winograd_output");

        TensorView benchBufInputs[] = {inputTensor->getView()};
        EvalContext evalCtx;
        evalCtx.bufferInputs = makeConstArrayView(benchBufInputs);

        SummaryRow row;
        row.shape = (StringBuilder() << "outHxW=" << wl.outputH << "x" << wl.outputW
                                     << " in=" << wl.inChannels << " out=" << wl.outChannels)
                        .toString();

        kernel.setWinogradCmVariantOverride(-1);
        String label;
        row.curMs = runWinogradCmBenchmark(
            ctx,
            kernel,
            evalCtx,
            outputBuffer,
            options.warmupRuns,
            options.benchRuns,
            &label);
        int wgSize = 0;
        parseWinogradCmLabel(label, row.curTM, row.curTN, row.curTK, wgSize);

        double bestMs = 0.0;
        int bestTM = 0;
        int bestTN = 0;
        int bestTK = 0;

        int variantCount = kernel.getWinogradCmVariantCount();
        for (int i = 0; i < variantCount; ++i)
        {
            auto variant = kernel.getWinogradCmVariant(i);
            if (!variant || !variant->pipeline)
                continue;
            kernel.setWinogradCmVariantOverride(i);
            double ms = runWinogradCmBenchmark(
                ctx,
                kernel,
                evalCtx,
                outputBuffer,
                options.warmupRuns,
                options.benchRuns,
                nullptr);
            if (bestMs == 0.0 || (ms > 0.0 && ms < bestMs))
            {
                bestMs = ms;
                bestTM = variant->tileM;
                bestTN = variant->tileN;
                bestTK = variant->tileK;
            }
        }
        kernel.setWinogradCmVariantOverride(-1);

        row.bestTM = bestTM;
        row.bestTN = bestTN;
        row.bestTK = bestTK;
        row.bestMs = bestMs;
        row.curTM = (row.curTM == 0) ? row.bestTM : row.curTM;
        row.curTN = (row.curTN == 0) ? row.bestTN : row.curTN;
        row.curTK = (row.curTK == 0) ? row.bestTK : row.curTK;
        if (row.curMs > 0.0 && row.bestMs > 0.0)
            row.pctDiff = (row.curMs - row.bestMs) / row.curMs * 100.0;
        rows.add(row);
    }

    printf(
        "%-28s %-14s %-12s %-14s %-12s %8s\n",
        "Shape",
        "BestTiling",
        "BestTime",
        "CurrentTiling",
        "CurrentTime",
        "%Diff");
    printf("-------------------------------------------------------------------------------\n");
    for (const auto& row : rows)
    {
        printf(
            "%-28s %4dx%-4dx%-4d %10.3f %4dx%-4dx%-4d %10.3f %8.1f\n",
            row.shape.getBuffer(),
            row.bestTM,
            row.bestTN,
            row.bestTK,
            row.bestMs,
            row.curTM,
            row.curTN,
            row.curTK,
            row.curMs,
            row.pctDiff);
    }

    return 0;
}

int runConvBenchmark(int argc, char* argv[])
{
    BenchOptions options;
    if (!parseArgs(argc, argv, options))
        return -1;

    if (options.sweepWinogradCm)
        return runWinogradCmSweep(options);

    printf("=== Conv2D Benchmark ===\n");
    printf(
        "warmup=%d runs=%d batch=%d\n",
        options.warmupRuns,
        options.benchRuns,
        options.batchSize);

    RefPtr<InferencingContext> ctx =
        new InferencingContext(rhi::DeviceType::Vulkan, 1024 * 1024 * 1024, true);
    bool hasTensorCores = ctx->isTensorCoreEnabled();

    const int kernelSize = 3;
    const int stride = 1;
    const int padding = 1;
    const TensorLayout layout = TensorLayout::NHWC;

    bool ranAny = false;
    for (const auto& wl : kWorkloads)
    {
        if (!matchesFilter(options.workloadName, wl.name))
            continue;

        const int batchSize = options.batchSize;
        const int stride = wl.stride;
        const int inputCount = batchSize * wl.inputH * wl.inputW * wl.inChannels;
        const int weightCount = wl.inChannels * kernelSize * kernelSize * wl.outChannels;

        uint32_t seed =
            uint32_t(wl.inputH * 131 + wl.inputW * 17 + wl.inChannels * 7 + wl.outChannels);
        List<float> inputData;
        List<float> weightData;
        List<float> biasData;
        initRandomDiscrete(inputData, inputCount, seed + 1);
        initRandomDiscrete(weightData, weightCount, seed + 2);
        initRandomDiscrete(biasData, wl.outChannels, seed + 3);

        for (ElementType elementType : {ElementType::Float16, ElementType::Float32})
        {
            if (options.dtypeName && ::strcmp(options.dtypeName, dtypeName(elementType)) != 0)
                continue;

            RefPtr<TensorImpl> inputTensor;
            TensorView inputBuffer;
            if (elementType == ElementType::Float16)
            {
                List<uint16_t> inputHalf;
                floatToHalfList(inputData, inputHalf);
                inputTensor = ctx->createTensor(
                    ElementType::Float16,
                    Shape(batchSize, wl.inputH, wl.inputW, wl.inChannels),
                    inputHalf.getCount() * sizeof(uint16_t),
                    inputHalf.getBuffer());
                inputBuffer = inputTensor->getView();
            }
            else
            {
                inputTensor = ctx->createTensor(
                    ElementType::Float32,
                    Shape(batchSize, wl.inputH, wl.inputW, wl.inChannels),
                    inputData.getCount() * sizeof(float),
                    inputData.getBuffer());
                inputBuffer = inputTensor->getView();
            }

            for (AlgoKind algo : {AlgoKind::Gemm, AlgoKind::Winograd, AlgoKind::CoopMat})
            {
                if (options.algoName && ::strcmp(options.algoName, algoName(algo)) != 0)
                    continue;

                if (algo == AlgoKind::Winograd && !isWinogradEligible(wl))
                    continue;
                if (algo == AlgoKind::CoopMat &&
                    (!hasTensorCores || elementType != ElementType::Float16))
                    continue;

                ranAny = true;
                ConvolutionAlgorithm kernelAlgo = ConvolutionAlgorithm::Gemm;
                if (algo == AlgoKind::Winograd)
                    kernelAlgo = ConvolutionAlgorithm::Winograd;
                else if (algo == AlgoKind::CoopMat)
                    kernelAlgo = ConvolutionAlgorithm::GemmCoopMat;

                Conv2DKernelDescInternal desc;
                desc.kernelSize = kernelSize;
                desc.stride = stride;
                desc.padding = padding;
                desc.inChannels = wl.inChannels;
                desc.outChannels = wl.outChannels;
                desc.n = batchSize;
                desc.h = wl.inputH;
                desc.w = wl.inputW;
                desc.algorithm = kernelAlgo;
                desc.layout = layout;
                desc.elementType = elementType;
                desc.inputExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
                desc.outputExpr = kernelOutput();
                desc.sinkExpr = bufferSink();
                desc.name = "bench_conv2d";

                Conv2DKernel kernel(ctx, desc);
                kernel.pendingWeights = WeightData(weightData);
                kernel.pendingBiases = WeightData(biasData);
                kernel.pendingLayout = WeightLayout::IKKO;

                int OH = (wl.inputH + 2 * padding - kernelSize) / stride + 1;
                int OW = (wl.inputW + 2 * padding - kernelSize) / stride + 1;
                auto outputBuffer = ctx->allocScratchTensor(
                    elementType,
                    Shape(batchSize, OH, OW, wl.outChannels),
                    "bench_conv2d_output");

                double avgMs = runBenchmark(
                    ctx,
                    kernel,
                    outputBuffer,
                    inputBuffer,
                    options.warmupRuns,
                    options.benchRuns);

                printf(
                    "%s | %s | %s | %.4f ms\n",
                    wl.name,
                    algoName(algo),
                    dtypeName(elementType),
                    avgMs);
            }
        }
    }
    if (!ranAny)
    {
        printf("No matching benchmarks (check --workload/--algo/--dtype filters).\n");
    }

    return 0;
}
