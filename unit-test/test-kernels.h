// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inference-context.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// COM INTERFACE BRIDGE HELPERS
// ============================================================================
//
// These helpers route internal kernel queueExecute calls through the public
// IKernel COM interface.  This exercises the same code path as the public
// DLL API while allowing tests to continue constructing kernels via internal
// classes.
//
// Note: We call IKernel::queueExecute directly rather than using the
// mlkl::Kernel wrapper from mlkl.h, because mlkl.h defines mlkl::Tensor
// which previously conflicted with the internal mlkl::Tensor (now TensorImpl).

/// Queue through IKernel COM with a single input.
inline void queueExecuteCom(
    IKernel& kernel,
    InferencingTask& task,
    const TensorView& output,
    const TensorView& input,
    const float* uniformConstants = nullptr,
    uint32_t uniformConstantCount = 0,
    const void* dynamicParams = nullptr)
{
    SlangResult r = kernel.queueExecute(
        &task, &output, &input, 1, uniformConstants, uniformConstantCount, dynamicParams);
    if (SLANG_FAILED(r))
        throw std::runtime_error("IKernel::queueExecute failed via COM");
}

/// Queue through IKernel COM with an explicit input array.
inline void queueExecuteCom(
    IKernel& kernel,
    InferencingTask& task,
    const TensorView& output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants = nullptr,
    uint32_t uniformConstantCount = 0,
    const void* dynamicParams = nullptr)
{
    SlangResult r = kernel.queueExecute(
        &task, &output, inputs, inputCount,
        uniformConstants, uniformConstantCount, dynamicParams);
    if (SLANG_FAILED(r))
        throw std::runtime_error("IKernel::queueExecute failed via COM");
}

// ============================================================================
// SHARED HELPERS
// ============================================================================

// Fills a list with random float values (Normal distribution)
void initRandom(List<float>& data, int count);

// Convert float data to half precision (stored as uint16_t)
void floatToHalf(const List<float>& src, List<uint16_t>& dst);

// Convert half precision data (stored as uint16_t) to float
void halfToFloat(const List<uint16_t>& src, List<float>& dst);

// Convert float data to bfloat16 (stored as uint16_t)
void floatToBFloat16(const List<float>& src, List<uint16_t>& dst);

// Convert bfloat16 data (stored as uint16_t) to float
void bfloat16ToFloat(const List<uint16_t>& src, List<float>& dst);

// Compares GPU buffer content with expected CPU results
bool checkOutput(InferencingContext* ctx, BufferView outputBuffer, const List<float>& expected);
bool checkOutput(InferencingContext* ctx, TensorView outputBuffer, const List<float>& expected);

// Compares GPU buffer content (half precision) with expected CPU results (float)
// Uses larger tolerance appropriate for half precision
bool checkOutputHalf(InferencingContext* ctx, TensorView outputBuffer, const List<float>& expected);

// Compares GPU buffer content (bfloat16 precision) with expected CPU results (float)
bool checkOutputBFloat16(
    InferencingContext* ctx,
    TensorView outputBuffer,
    const List<float>& expected);

// Compares GPU buffer content (int32) with expected CPU results (float, truncated to int)
bool checkOutputInt(InferencingContext* ctx, TensorView outputBuffer, const List<float>& expected);

// Convert float data to int32 (for creating test input tensors)
void floatToInt(const List<float>& src, List<int32_t>& dst);

// ============================================================================
// CPU REFERENCE IMPLEMENTATIONS
// ============================================================================

void cpuSoftmax(const float* input, float* output, int stride, int count);

void cpuBatchGemm(
    const float* A,
    const float* B,
    float* C,
    int batch,
    int M,
    int N,
    int K,
    bool transA,
    bool transB);

// Standard Linear: Out = In @ W^T + Bias (Weights expected in [In, Out] layout)
void cpuLinear(
    const float* input,
    const float* weights,
    const float* biases,
    float* output,
    int batch,
    int seqLen,
    int inDim,
    int outDim);
