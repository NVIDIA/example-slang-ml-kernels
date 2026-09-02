// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "elementwise.h"

namespace mlkl
{

enum class LinearAlgorithm
{
    Auto,  // Automatically select based on batch size (Gemv for <=8, Tiled for >8)
    Tiled, // Tiled GEMM (good for large batch sizes)
    Gemv,  // Batched GEMV (optimized for batch size 1-8)
};

enum class LinearCmBoundsOverride
{
    Auto,
    ForceInBounds,
    ForceGeneral,
};

// Linear Kernel: Out = In @ W^T + Bias
// Source weights are expected in PyTorch layout [Out, In] (i.e. [N, K]).
// For performance, MLKL stores weights transposed on GPU as [In, Out] (i.e. [K, N]).
// In is of shape [batchSize, inputVectorLength]
// Out is of shape [batchSize, outputVectorLength]
// Underlying implementation uses tiled matrix multiplication.
//
// IMPORTANT: Input must be 2D tensor [batchSize, inputVectorLength]
// For 4D tensors [B, H, W, C], reshape to [B*H*W, C] before calling.
//
// CONSTRUCTOR: LinearKernel(ctx, inputDim, outputDim)
//
// COMMON MISTAKES:
// - Passing 4D tensor - causes "Input tensor must be rank 2" error
// - Confusing input/output dimensions
class LinearKernel : public KernelBase
{
private:
    ComPtr<rhi::IComputePipeline> tiledPipeline;
    List<ComPtr<rhi::IComputePipeline>> pipelinesCm;      // flat array: tileIndex * 2 + inBounds
    ComPtr<rhi::IComputePipeline> cmExplicitPipelines[2]; // fallback for non-predefined tiles
    ComPtr<rhi::IComputePipeline> gemvPipeline;
    InferencingContext* context;
    ElementType inputElementType;
    ElementType weightElementType;
    ElementType storageElementType;
    int tileM, tileN, tileK;
    int outputVectorLength; // Rows of weight matrix.
    int inputVectorLength;  // Columns of weight matrix.
    bool useCoopMat = false;
    bool autoTileEnabled = false;
    bool tiledViable = false;
    bool useScales = false;
    LinearCmBoundsOverride cmBoundsOverride = LinearCmBoundsOverride::Auto;
    LinearAlgorithm algorithmOverride = LinearAlgorithm::Auto;

    // Deferred pipeline compilation state.
    String specInputElemType;
    String specWeightElemType;
    String specBiasElemType;
    String specInputType;
    String specSinkType;
    String specOutType;

    // Lazy pipeline compilation helpers.
    rhi::IComputePipeline* ensureGemvPipeline();
    rhi::IComputePipeline* ensureTiledPipeline();
    rhi::IComputePipeline* ensureCmPipeline(int tileM, int tileN, int tileK, bool inBounds);

    // For binding input buffer.
    ProgramNode inputProgram;
    ProgramNode outputProgram;
    SinkExprImpl sinkExpr;

    void queueExecuteImpl(
        InferencingTask& task,
        TensorView output,
        const EvalContext& ctx,
        LinearAlgorithm algorithm);

    friend class ParallelLinearKernel;
    friend class LinearConv2DKernel;

public:
    RefPtr<TensorImpl> weightsTensor;
    RefPtr<TensorImpl> biasesTensor;
    ElementType biasElementType;
    // Quantization scales (per-tensor). Only used when useScales=true.
    float inputScale = 1.0f;
    float weightScale = 1.0f;
    float outputScale = 1.0f;

    LinearKernel(
        InferencingContext* context,
        ElementType inputElementType,
        ElementType weightElementType,
        ExprImpl inputExpr,
        ExprImpl outputExpr,
        SinkExprImpl sinkExpr,
        int inputVectorLength,
        int outputVectorLength,
        int tileM,
        int tileN,
        int tileK,
        bool useScales);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    getParameterInfo(uint32_t index, ParameterInfo* outInfo) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    loadParams(IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadParamFromTensorView(
        const WeightTensorViewBinding* bindings,
        uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task,
        const TensorView* output,
        const TensorView* inputs,
        uint32_t inputCount,
        const float* uniformConstants,
        uint32_t uniformConstantCount,
        const void* dynamicParams) override;

    ElementType getInputElementType() const { return inputElementType; }
    ElementType getWeightElementType() const { return weightElementType; }
    ElementType getComputeElementType() const { return ElementType::Float32; }
    void setCmBoundsOverride(LinearCmBoundsOverride mode) { cmBoundsOverride = mode; }

    // Override algorithm selection for benchmarks. Default: Auto.
    void setAlgorithmOverride(LinearAlgorithm algo) { algorithmOverride = algo; }
};

// Parallel Linear Kernel: N-way Out = In @ W^T (+ Bias) for multiple partitions
// Each partition is of size outputVectorLength; weights are packed into a single
// transposed [K, Ntotal] tensor on GPU.
class ParallelLinearKernel : public KernelBase
{
private:
    InferencingContext* context;
    ElementType inputElementType;
    ElementType weightElementType;
    ExprImpl inputExpr;
    ExprImpl outputExpr;
    SinkExprImpl sinkExpr;
    SinkExprImpl partitionedSink;
    int inputVectorLength;
    int outputVectorLength;
    int numPartitions;
    int tileM, tileN, tileK;
    RefPtr<LinearKernel> inner;
    bool useScales = false;

    void queueExecuteImpl(
        InferencingTask& task,
        TensorView output,
        const EvalContext& ctx,
        LinearAlgorithm algorithm);

public:
    RefPtr<TensorImpl> weightsTensor;
    RefPtr<TensorImpl> biasesTensor;
    // Quantization scales (per-tensor). Only used when useScales=true.
    float inputScale = 1.0f;
    float weightScale = 1.0f;
    float outputScale = 1.0f;

    ParallelLinearKernel(
        InferencingContext* context,
        ElementType inputElementType,
        ElementType weightElementType,
        ExprImpl inputExpr,
        ExprImpl outputExpr,
        SinkExprImpl sinkExpr,
        int inputVectorLength,
        int outputVectorLength,
        int numPartitions,
        int tileM,
        int tileN,
        int tileK,
        bool useScales);

    int getNumPartitions() const { return numPartitions; }
    int getOutputVectorLength() const { return outputVectorLength; }

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    getParameterInfo(uint32_t index, ParameterInfo* outInfo) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    loadParams(IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadParamFromTensorView(
        const WeightTensorViewBinding* bindings,
        uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task,
        const TensorView* output,
        const TensorView* inputs,
        uint32_t inputCount,
        const float* uniformConstants,
        uint32_t uniformConstantCount,
        const void* dynamicParams) override;
};

} // namespace mlkl
