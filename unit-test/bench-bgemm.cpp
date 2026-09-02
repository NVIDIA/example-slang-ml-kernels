// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// BatchGemm (BGEMM) Profiling harness (SD VAE attention workload)
//
// Usage:
//   unit-test.exe --profile-bgemm [iters] [--warmup N]
//
// Profiles the two BatchGemm calls used by VAEAttentionBlock in stable-diffusion:
// - Q @ K^T: [B, S, C] @ [B, C, S] -> [B, S, S]
// - Attn @ V: [B, S, S] @ [B, S, C] -> [B, S, C]
//
// For SD @ 512x512, VAE mid-attn typically uses:
//   B=1, S=64*64=4096, C=512

#include "batch-gemm.h"
#include "core/slang-basic.h"
#include "example-base/mlkl-app-base.h"
#include "inference-context.h"
#include "kernels.h"
#include "test-kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace Slang;
using namespace mlkl;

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

static RefPtr<TensorImpl> makeRandomTensorF32(
    InferencingContext* ctx,
    const Shape& shape,
    const char* name)
{
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    List<float> data;
    Index count = shape.getElementCount();
    data.setCount(count);
    for (Index i = 0; i < count; i++)
        data[i] = dist(rng);
    return ctx->createTensor(ElementType::Float32, shape, data, name);
}

// unit-test.exe --profile-bgemm [iters] [--warmup N]
int runBatchGemmProfile(int argc, char* argv[])
{
    int iterations = 200;
    int warmupRuns = getArgInt(argc, argv, "--warmup", 5);
    if (const char* itStr = getArgValue(argc, argv, "--profile-bgemm"))
    {
        // Support both `--profile-bgemm 200` and `--profile-bgemm` (no arg).
        int v = atoi(itStr);
        if (v > 0)
            iterations = v;
    }
    // Also allow positional: --profile-bgemm 200
    for (int i = 1; i + 1 < argc; i++)
    {
        if (strcmp(argv[i], "--profile-bgemm") == 0)
        {
            int v = atoi(argv[i + 1]);
            if (v > 0)
                iterations = v;
        }
    }

    // SD VAE attention workload defaults
    int B = 1;
    int S = 64 * 64;
    int C = 512;

    if (const char* v = getArgValue(argc, argv, "--B"))
        B = atoi(v);
    if (const char* v = getArgValue(argc, argv, "--S"))
        S = atoi(v);
    if (const char* v = getArgValue(argc, argv, "--C"))
        C = atoi(v);

    printf("=== BGEMM Profiling Mode (SD VAE attention) ===\n");
    printf("Iterations: %d  Warmup: %d\n", iterations, warmupRuns);
    printf("Workload: B=%d  S=%d  C=%d\n", B, S, C);
    printf("Ops:\n");
    printf("  1) Q @ K^T : [B,S,C] @ [B,C,S] -> [B,S,S]   (alpha=1/sqrt(C))\n");
    printf("  2) Attn @ V: [B,S,S] @ [B,S,C] -> [B,S,C]   (alpha=1)\n\n");

    RefPtr<InferencingContext> ctx = new InferencingContext();

    // Expressions mirroring VAEAttentionBlock
    ExprImpl qExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    ExprImpl kExpr = ExprImpl(ctx->getOrCreateBufferExprNode(1));
    ExprImpl vExpr = ExprImpl(ctx->getOrCreateBufferExprNode(2));
    ExprImpl attnExpr = ExprImpl(ctx->getOrCreateBufferExprNode(3));

    // Q @ K^T: fuse K transpose in expression
    ExprImpl kT = transpose(kExpr, 1, 2);
    RefPtr<BatchGemmKernel> qk = new BatchGemmKernel(
        ctx,
        ElementType::Float32,
        qExpr,
        kT,
        constant(0.0f),
        bufferSink(),
        kernelOutput());

    // Attn @ V: plain
    RefPtr<BatchGemmKernel> av = new BatchGemmKernel(
        ctx,
        ElementType::Float32,
        attnExpr,
        vExpr,
        constant(0.0f),
        bufferSink(),
        kernelOutput());

    // Tensors
    auto Q = makeRandomTensorF32(ctx, Shape(B, S, C), "bgemm_Q");
    auto K = makeRandomTensorF32(ctx, Shape(B, S, C), "bgemm_K");
    auto V = makeRandomTensorF32(ctx, Shape(B, S, C), "bgemm_V");
    auto Attn = makeRandomTensorF32(ctx, Shape(B, S, S), "bgemm_Attn");

    auto OutQK = ctx->allocScratchTensor(ElementType::Float32, Shape(B, S, S), "bgemm_OutQK");
    auto OutAV = ctx->allocScratchTensor(ElementType::Float32, Shape(B, S, C), "bgemm_OutAV");

    float scale = 1.0f / std::sqrt((float)C);

    // Warmup
    for (int i = 0; i < warmupRuns; i++)
    {
        auto task = ctx->createTask();
        {
            BatchGemmDynParams p;
            p.alpha = scale;
            p.beta = 0.0f;
            TensorView ins[] = {Q->getView(), K->getView()};
            queueExecuteCom(*qk, task, OutQK, ins, 2, nullptr, 0, &p);
        }
        {
            BatchGemmDynParams p;
            p.alpha = 1.0f;
            p.beta = 0.0f;
            TensorView ins[] = {Attn->getView(), V->getView()};
            queueExecuteCom(*av, task, OutAV, ins, 2, nullptr, 0, &p);
        }
        task.execute();
    }

    // Profile
    ctx->setCollectPerfMeasurements(true);
    ctx->resetPerfMeasurements();

    auto start = std::chrono::high_resolution_clock::now();
    {
        auto task = ctx->createTask();
        for (int i = 0; i < iterations; i++)
        {
            {
                BatchGemmDynParams p;
                p.alpha = scale;
                p.beta = 0.0f;
                TensorView ins[] = {Q->getView(), K->getView()};
                queueExecuteCom(*qk, task, OutQK, ins, 2, nullptr, 0, &p);
            }
            {
                BatchGemmDynParams p;
                p.alpha = 1.0f;
                p.beta = 0.0f;
                TensorView ins[] = {Attn->getView(), V->getView()};
                queueExecuteCom(*av, task, OutAV, ins, 2, nullptr, 0, &p);
            }
        }
        task.execute();
    }
    auto end = std::chrono::high_resolution_clock::now();

    double avgMsPerIter =
        std::chrono::duration<double, std::milli>(end - start).count() / (double)iterations;
    printf("Wall time avg (both GEMMs per iter): %.3f ms\n\n", avgMsPerIter);

    ctx->printPerfMeasurements();
    ctx->resetPerfMeasurements();
    ctx->setCollectPerfMeasurements(false);

    printf("\nTip: override dims with --B/--S/--C.\n");
    printf("Example: --S %d --C %d\n", 32 * 32, 512);
    return 0;
}
