// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"
#include "kernel-base.h"

namespace mlkl
{

// Layout types for reduction kernels
enum class ReductionLayoutType
{
    LastDim,   // Reduce last dimension of 2D tensor (LayerNorm, RMSNorm)
    GroupNorm, // Reduce (H, W, C/G) for NHWC GroupNorm
    Axis,      // General single-axis reduction
};

// Parameters for LastDimLayout
struct LastDimLayoutParams
{
    int numRows;
    int numCols;
};

// Parameters for GroupNormLayout
struct GroupNormLayoutParams
{
    int batchSize;
    int height;
    int width;
    int numGroups;
    int channelsPerGroup;
};

// Parameters for AxisLayout
struct AxisLayoutParams
{
    Shape shape; // Up to 8 dimensions
    int axis;
    int elementsPerGroup;
};

// Generic Reduction Kernel
// Computes (sum, sumSq) for each reduction group
class GroupNormKernel;
class RMSNormKernel;
class LayerNormKernel;

class ReduceKernel : public KernelBase
{
    friend class GroupNormKernel;
    friend class RMSNormKernel;
    friend class LayerNormKernel;
    friend struct ReduceKernelTestAccess;

public:
    ReduceKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl inputExpr,
        ReductionLayoutType layoutType,
        int rank);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }

    // Allocate stats buffer: [numGroups * 2] float elements for (sum, sumSq) pairs
    BufferView allocateStatsBuffer(int numGroups);

private:
    ComPtr<rhi::IComputePipeline> pipeline;
    InferencingContext* context;
    ElementType elementType;
    ReductionLayoutType layoutType;
    int rank = 0;

    ProgramNode inputProgram;

    // Execute reduction with EvalContext (core GroupNorm implementation)
    void queueExecuteImpl(
        InferencingTask& task,
        BufferView statsOutput,
        const EvalContext& ctx,
        const GroupNormLayoutParams& layout);

    // Execute reduction with LastDimLayout
    void queueExecuteImpl(
        InferencingTask& task,
        BufferView statsOutput,
        TensorView input,
        const LastDimLayoutParams& layout);

    // Execute reduction with AxisLayout
    void queueExecuteImpl(
        InferencingTask& task,
        BufferView statsOutput,
        TensorView input,
        const AxisLayoutParams& layout);
};

} // namespace mlkl
