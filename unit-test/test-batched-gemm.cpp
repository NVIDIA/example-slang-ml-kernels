// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "batch-gemm.h"
#include "elementwise.h"
#include "test-framework.h"
#include "test-kernels.h"

using namespace mlkl;
void cpuBatchGemm(
    const float* A,
    const float* B,
    float* C,
    int batch,
    int M,
    int N,
    int K,
    bool transA,
    bool transB)
{
    int lda = transA ? M : K;
    int ldb = transB ? K : N;
    int strideA = M * K;
    int strideB = K * N;
    int strideC = M * N;

    for (int b = 0; b < batch; b++)
    {
        const float* matA = A + b * strideA;
        const float* matB = B + b * strideB;
        float* matC = C + b * strideC;
        for (int r = 0; r < M; r++)
        {
            for (int c = 0; c < N; c++)
            {
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                {
                    float valA = transA ? matA[k * lda + r] : matA[r * lda + k];
                    float valB = transB ? matB[c * ldb + k] : matB[k * ldb + c];
                    sum += valA * valB;
                }
                matC[r * N + c] = sum;
            }
        }
    }
}

MLKL_TEST(BatchGemm)
{
    auto* ctx = testCtx->inferencingCtx;

    int batch = 2, M = 16, N = 16, K = 64;
    List<float> A, B, Expected;
    initRandom(A, batch * M * K);
    initRandom(B, batch * N * K);
    Expected.setCount(batch * M * N);

    // Standard case: A @ B^T
    cpuBatchGemm(A.getBuffer(), B.getBuffer(), Expected.getBuffer(), batch, M, N, K, false, true);

    auto bufA = ctx->createTensor(ElementType::Float32, Shape(batch, M, K), A, "GemmA");
    auto bufB = ctx->createTensor(ElementType::Float32, Shape(batch, N, K), B, "GemmB");

    // Construct Exprs
    auto exprA = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto inputB = ExprImpl(ctx->getOrCreateBufferExprNode(1));
    auto exprB = transpose(inputB, 1, 2);
    auto exprC = constant(0.0f); // No bias for standard test
    auto exprOut = kernelOutput();

    BatchGemmKernel kernel(ctx, ElementType::Float32, exprA, exprB, exprC, bufferSink(), exprOut);
    auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape(batch, M, N), "GemmOut");

    auto task = ctx->createTask();
    BatchGemmDynParams dynParams;
    dynParams.alpha = 1.0f;
    dynParams.beta = 0.0f;
    TensorView bgemm_inputs[] = {bufA->getView(), bufB->getView()};
    queueExecuteCom(kernel, task, bufOut, bgemm_inputs, 2, nullptr, 0, &dynParams);
    task.execute();

    if (!checkOutput(ctx, bufOut, Expected))
    {
        printf("testBatchGemm FAILED\n");
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

static void cpuFusedGemm(
    const float* A,
    const float* B,
    const float* C,
    float* Output,
    int batch,
    int M,
    int N,
    int K)
{
    // A: [Batch, K, M] (Physical)
    // B: [Batch, K, N] (Physical)
    // C: [Batch, M, N]
    // Op: ReLU( (Trans(A) @ (B*2)) + C )
    for (int b = 0; b < batch; b++)
    {
        const float* pA = A + b * (K * M);
        const float* pB = B + b * (K * N);
        const float* pC = C + b * (M * N);
        float* pOut = Output + b * (M * N);

        for (int r = 0; r < M; r++)
        {
            for (int c = 0; c < N; c++)
            {
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                {
                    // Transpose A: A[r, k] -> Physical pA[k * M + r]
                    float valA = pA[k * M + r];
                    // Scale B: B[k, c] -> Physical pB[k * N + c] * 2.0
                    float valB = pB[k * N + c] * 2.0f;
                    sum += valA * valB;
                }
                float res = sum + pC[r * N + c];
                pOut[c * M + r] = std::max(0.0f, res); // Transposed output.
            }
        }
    }
}


MLKL_TEST(FusedBatchGemm)
{
    auto* ctx = testCtx->inferencingCtx;

    int B = 2, M = 16, N = 16, K = 32;

    List<float> dataA, dataB, dataC, expected;
    initRandom(dataA, B * K * M);
    initRandom(dataB, B * K * N);
    initRandom(dataC, B * M * N);
    expected.setCount(B * M * N);

    cpuFusedGemm(
        dataA.getBuffer(),
        dataB.getBuffer(),
        dataC.getBuffer(),
        expected.getBuffer(),
        B,
        M,
        N,
        K);

    auto bufA = ctx->createTensor(ElementType::Float32, Shape(B, K, M), dataA, "bufA");
    auto bufB = ctx->createTensor(ElementType::Float32, Shape(B, K, N), dataB, "bufB");
    auto bufC = ctx->createTensor(ElementType::Float32, Shape(B, N, M), dataC, "bufC");

    // Expressions
    // A: [B, K, M] -> Transpose(1, 2) -> [B, M, K]
    auto bufAExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto exprA = transpose(bufAExpr, 1, 2);
    // B: [B, K, N] -> Scale
    auto leafB = ExprImpl(ctx->getOrCreateBufferExprNode(1));
    auto exprB = leafB * 2.0f;
    // C: Bias
    auto exprC = ExprImpl(ctx->getOrCreateBufferExprNode(2));
    // Out: ReLU
    auto exprOut = relu(kernelOutput());
    // Sink: Permute
    auto sinkExpr = permute(bufferSink(), {0, 2, 1});
    BatchGemmKernel kernel(ctx, ElementType::Float32, exprA, exprB, exprC, sinkExpr, exprOut);

    auto task = ctx->createTask();
    auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape(B, N, M));

    BatchGemmDynParams fusedDynParams;
    fusedDynParams.alpha = 1.0f;
    fusedDynParams.beta = 1.0f;
    TensorView fusedInputs[] = {bufA->getView(), bufB->getView(), bufC->getView()};
    queueExecuteCom(kernel, task, bufOut, fusedInputs, 3, nullptr, 0, &fusedDynParams);
    task.execute();

    if (!checkOutput(ctx, bufOut, expected))
    {
        printf("testFusedBatchGemm FAILED\n");
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

MLKL_TEST(BatchGemmHalf)
{
    auto* ctx = testCtx->inferencingCtx;

    int batch = 2, M = 16, N = 16, K = 64;
    List<float> A, B, Expected;
    initRandom(A, batch * M * K);
    initRandom(B, batch * N * K);
    Expected.setCount(batch * M * N);

    // Standard case: A @ B^T
    cpuBatchGemm(A.getBuffer(), B.getBuffer(), Expected.getBuffer(), batch, M, N, K, false, true);

    // Convert to half precision
    List<uint16_t> AHalf, BHalf;
    floatToHalf(A, AHalf);
    floatToHalf(B, BHalf);

    auto bufA = ctx->createTensor(
        ElementType::Float16,
        Shape(batch, M, K),
        AHalf.getCount() * sizeof(uint16_t),
        AHalf.getBuffer(),
        "GemmA_Half");
    auto bufB = ctx->createTensor(
        ElementType::Float16,
        Shape(batch, N, K),
        BHalf.getCount() * sizeof(uint16_t),
        BHalf.getBuffer(),
        "GemmB_Half");

    // Construct Exprs
    auto exprA = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto inputB = ExprImpl(ctx->getOrCreateBufferExprNode(1));
    auto exprB = transpose(inputB, 1, 2);
    auto exprC = constant(0.0f);
    auto exprOut = kernelOutput();

    BatchGemmKernel kernel(ctx, ElementType::Float16, exprA, exprB, exprC, bufferSink(), exprOut);
    auto bufOut = ctx->allocScratchTensor(ElementType::Float16, Shape(batch, M, N), "GemmOut_Half");

    auto task = ctx->createTask();
    BatchGemmDynParams halfDynParams;
    halfDynParams.alpha = 1.0f;
    halfDynParams.beta = 0.0f;
    TensorView halfInputs[] = {bufA->getView(), bufB->getView()};
    queueExecuteCom(kernel, task, bufOut, halfInputs, 2, nullptr, 0, &halfDynParams);
    task.execute();

    if (!checkOutputHalf(ctx, bufOut, Expected))
    {
        printf("testBatchGemmHalf FAILED\n");
        return SLANG_FAIL;
    }
    return SLANG_OK;
}
