// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "elementwise.h"

namespace mlkl
{

// Flash Attention Kernel
// Implements Flash Attention 2 algorithm that computes:
//  Attention(Q, K, V) = mul(softmax(mul(Q,  transpose(K)) / sqrt(d)), V)
//
// Inputs:
// - Q: Query tensor of shape [B, Hq, Sq, D_head]
// - K: Key tensor of shape [B, Hkv, Skv, D_head]
// - V: Value tensor of shape [B, Hkv, Skv, D_head]
//   (GQA supported when Hq is a multiple of Hkv)
// - outFunc: Output TRANSFORMATION expression (use kernelOutput() for identity)
//            NOTE: This is NOT an input buffer - it transforms the output value.
// - br: Block size in rows (Sq dimension)
// - bc: Block size in columns (Skv dimension)
// - d: Head dimension (D_head)
// Output layout: Planar [B, Hq, Sq, D_head]
//
// IMPORTANT LIMITATIONS:
// - headDim (d) must be <= 256 due to GPU shared memory limits
// - For larger head dimensions (e.g., single-head attention with 512 dims),
//   use standard attention instead: BatchGemmKernel + SoftmaxKernel
//
// COMMON MISTAKES:
// - Using buffer() for outFunc - use kernelOutput() for no transformation
// - Passing headDim > 256 - will throw exception, use BatchGemm+Softmax instead

// Flash attention algorithm selection (mirrors LinearAlgorithm / ConvolutionAlgorithm patterns).
enum class FlashAttentionAlgorithm
{
    Auto,  // Heuristic selection between Large/Small/Tiled variants
    Large, // Force flashAttention2 (large-S schedule)
    Small, // Force flashAttention2_small (D-split / warp-coop dot schedule)
    Tiled, // Force flashAttention2_tiled (2D tiled schedule)
    Cm,    // Force flashAttention_cm (coopmat tensor-core path)
};

class FlashAttentionKernel : public KernelBase
{
public:
    bool getCmVariantInfo(int index, int& br, int& bc, int& bk, bool& isCausal, bool& seqAligned)
        const;
    int getCmVariantCount() const;
    void setCmVariantOverride(int index);

private:
    struct PipelineSelection
    {
        rhi::IComputePipeline* pipeline = nullptr;
        int br = 0;
        int bc = 0;
        int bk = 0;
        bool isCm = false;
        const char* entryPoint = nullptr;
    };

    struct CmCandidateInfo
    {
        int tileIndex;
        int br, bc, bk;
        bool isCausal;
        bool seqAligned;
    };

    // Lazy pipeline caches — flat arrays indexed by linearized tile config.
    // Slots start null, compiled on first use by ensure* methods.
    List<ComPtr<rhi::IComputePipeline>> pipelinesLarge;
    List<ComPtr<rhi::IComputePipeline>> pipelinesSmall;
    List<ComPtr<rhi::IComputePipeline>> pipelinesTiled;
    List<ComPtr<rhi::IComputePipeline>> pipelinesCm;

    // Validated cm candidates (for bench enumeration via getCmVariantInfo/Count).
    List<CmCandidateInfo> cmCandidates;

    InferencingContext* context;
    ElementType elementType;
    ElementType computeElementType;
    ElementType storageElementType;

    // Expressions for generalized inputs/outputs
    ExprImpl qExpr;
    ExprImpl kExpr;
    ExprImpl vExpr;
    SinkExprImpl sinkExpr;
    ExprImpl outFuncExpr;

    // Programs compiled from expressions
    ProgramNode qProgram;
    ProgramNode kProgram;
    ProgramNode vProgram;
    ProgramNode outFuncProgram;

    bool qIsContiguousBuffer = false;
    bool kIsContiguousBuffer = false;
    bool vIsContiguousBuffer = false;

    // Tile Configuration
    // If br/bc are 0, we auto-select at dispatch time.
    int blockSizeR;
    int blockSizeC;
    int cmVariantOverride = -1;
    int headDim;
    bool isCausal = false;
    FlashAttentionAlgorithm algorithm = FlashAttentionAlgorithm::Auto;

    // Eligibility flags (set in constructor, used by picker).
    bool cmEligible = false;
    uint32_t waveSize = 0;

    // Deferred pipeline compilation state — spec arg components stored for lazy builds.
    List<String> typeArgsTail; // shared by Large/Small/Tiled
    String specHeadDimCm;      // cm-specific
    String specElemTypeCm;
    String specSinkTypeCm;
    String specOutTypeCm;

    // Lazy pipeline compilation helpers.
    rhi::IComputePipeline* ensureLargePipeline(int tileIndex);
    rhi::IComputePipeline* ensureSmallPipeline(int tileIndex, int waveLog2);
    rhi::IComputePipeline* ensureTiledPipeline(int brIndex, int waveLog2);
    rhi::IComputePipeline* ensureCmPipeline(int tileIndex, bool causal, bool aligned);

public:
    FlashAttentionKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ElementType computeElementType,
        ExprImpl q,
        ExprImpl k,
        ExprImpl v,
        ExprImpl outFunc,
        int br,
        int bc,
        int d,
        SinkExprImpl sinkExpr,
        FlashAttentionAlgorithm algorithm,
        bool isCausal);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }

private:
    void queueExecuteImpl(
        InferencingTask& task,
        TensorView output,
        EvalContext& ctx,
        uint32_t seqLenQ,
        uint32_t seqLenKV,
        uint32_t numHeadsQ,
        uint32_t numHeadsKV,
        uint32_t batchSize,
        float scale,
        bool isCausal);

    PipelineSelection pickPipelineVariant(uint32_t seqLenQ, uint32_t seqLenKV, bool isCausal);
    void packParamsCm(
        ParameterWriter& writer,
        EvalContext& evalCtx,
        SinkExprEvalContext& sinkEvalCtx,
        uint32_t seqLenQ,
        uint32_t seqLenKV,
        uint32_t numHeadsQ,
        uint32_t numHeadsKV,
        uint32_t batchSize,
        float scale,
        bool isCausal);
    void packParamsGeneric(
        ParameterWriter& writer,
        EvalContext& evalCtx,
        SinkExprEvalContext& sinkEvalCtx,
        uint32_t seqLenQ,
        uint32_t seqLenKV,
        uint32_t numHeadsQ,
        uint32_t numHeadsKV,
        uint32_t batchSize,
        float scale,
        bool isCausal);
};

} // namespace mlkl
