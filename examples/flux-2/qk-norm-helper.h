// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

namespace mlkl
{

/// QK normalization helper -- applies RMS normalization to Q and K tensors
/// independently before attention. Rewritten to use the public API.
class QKNormHelper
{
public:
    QKNormHelper(
        Context& ctx,
        ElementType elementType,
        int headDim,
        float epsilon)
        : ctx(ctx), elementType(elementType), headDim(headDim), epsilon(epsilon)
    {
        qNorm = ctx.rmsNorm(elementType, headDim).epsilon(epsilon).build();
        kNorm = ctx.rmsNorm(elementType, headDim).epsilon(epsilon).build();
    }

    void loadParams(
        const WeightFile& file,
        const char* qScaleName,
        const char* kScaleName)
    {
        WeightBinding qBindings[] = {{ ParameterName::Gamma, qScaleName }};
        qNorm.loadParams(file, qBindings, 1);
        WeightBinding kBindings[] = {{ ParameterName::Gamma, kScaleName }};
        kNorm.loadParams(file, kBindings, 1);
    }

    void queueExecute(
        Task& task,
        TensorView qOut,
        TensorView kOut,
        TensorView qIn,
        TensorView kIn,
        int batchSize,
        int numHeads,
        int seqLen)
    {
        int rowCount = batchSize * numHeads * seqLen;
        TensorView qInFlat = qIn;
        qInFlat.shape = Shape(rowCount, headDim);
        TensorView kInFlat = kIn;
        kInFlat.shape = Shape(rowCount, headDim);
        TensorView qOutFlat = qOut;
        qOutFlat.shape = Shape(rowCount, headDim);
        TensorView kOutFlat = kOut;
        kOutFlat.shape = Shape(rowCount, headDim);

        TensorView qInputs[] = { qInFlat };
        qNorm.queueExecute(task, qOutFlat, qInputs, 1);
        TensorView kInputs[] = { kInFlat };
        kNorm.queueExecute(task, kOutFlat, kInputs, 1);
    }

private:
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    int headDim = 0;
    float epsilon = 1e-6f;
    Kernel qNorm;
    Kernel kNorm;
};

} // namespace mlkl
