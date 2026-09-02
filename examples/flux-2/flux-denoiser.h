// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include "fp8-weight-utils.h"
#include "qk-norm-helper.h"
#include "shared/diffusion_model_api.h"

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// Forward declarations
class Flux2DoubleBlock;
class Flux2SingleBlock;
class Flux2JointAttention;

// ============================================================================
// Config
// ============================================================================

struct Flux2DenoiserConfig
{
    int inChannels = 0;
    int outChannels = 0;
    int numLayers = 0;
    int numSingleLayers = 0;
    int numHeads = 0;
    int headDim = 0;
    int innerDim = 0;
    int jointAttentionDim = 0;
    int ropeAxesDims[4] = {0, 0, 0, 0};
    float mlpRatio = 3.0f;
    float rmsNormEps = 1e-6f;
    float ropeTheta = 2000.0f;
    int timestepChannels = 256;

    // RoPE coordinate rescaling: when > 0, 2D image coordinates are rescaled so
    // that coordinate range maps to [0, referenceSeqLen-1] regardless of actual
    // packed image dimensions. This prevents novel coordinate artifacts at
    // non-training resolutions. Set to kDefaultImageSize/16 (e.g. 64 for 1024).
    // 0 = disabled (no rescaling, backward compatible).
    int ropeCoordReferenceSeqLen = 0;
};

SlangResult loadFlux2DenoiserConfig(const String& path, Flux2DenoiserConfig& outConfig);

// ============================================================================
// Shared kernels used by both double and single blocks
// ============================================================================

struct Flux2SharedKernels
{
    // Elementwise kernels
    Kernel modKernel;       // input * (1 + scale) + shift
    Kernel gateAddKernel;   // base + gate * update
    Kernel gegluKernel;     // silu(gate) * up (flat output)
    Kernel gegluSinkKernel; // silu(gate) * up (subregion sink output)

    // Expressions for modKernel
    Expr modInputExpr;
    Expr modScaleExpr;
    Expr modShiftExpr;

    // Expressions for gateAddKernel
    Expr gateBaseExpr;
    Expr gateUpdateExpr;
    Expr gateExpr;

    // Expressions for gegluKernel
    Expr gegluUpExpr;
    Expr gegluGateExpr;
};

// ============================================================================
// Joint Attention
// ============================================================================

class Flux2JointAttention
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    int numHeads = 0;
    int headDim = 0;

    // RoPE with OffsetSink for writing directly into combined Q/K tensors
    Kernel ropeKernel;
    Expr ropeOffsetExpr;

    // Borrowed from Flux2Denoiser
    Kernel* flashAttn = nullptr;
    Expr attnQExpr;
    Expr attnKExpr;
    Expr attnVExpr;

    // RoPE config
    float ropeTheta = 2000.0f;
    int ropeAxesDims[4] = {0, 0, 0, 0};
    int ropeCoordReferenceSeqLen = 0;

    Flux2JointAttention(
        Context& ctx,
        ElementType elementType,
        int numHeads,
        int headDim,
        Kernel* flashAttn,
        Expr attnQExpr,
        Expr attnKExpr,
        Expr attnVExpr,
        float ropeTheta,
        const int ropeAxesDims[4],
        int ropeCoordReferenceSeqLen = 0);

    // combinedQ/K/V: [B, H, totalSeq, headDim] (post QK-norm, pre-RoPE, txt first then img)
    // combinedAttnOut: [B, totalSeq, H*headDim] (caller-allocated, txt first then img)
    // refSeqLenX/Y: if >0, the img portion contains an appended reference segment at T=refTCoord
    void queueExecute(
        Task& task,
        TensorView combinedAttnOut,
        TensorView combinedQ,
        TensorView combinedK,
        TensorView combinedV,
        int txtSeqLen,
        int imgSeqLenX,
        int imgSeqLenY,
        int refSeqLenX = 0,
        int refSeqLenY = 0,
        float refTCoord = 10.0f);

    // Convenience overload for double blocks with separate img/txt Q/K/V.
    // refSeqLenX/Y: if >0, the img Q/K/V contain an appended reference segment at T=refTCoord
    void queueExecuteSplit(
        Task& task,
        TensorView combinedAttnOut,
        TensorView imgQ,
        TensorView imgK,
        TensorView imgV,
        TensorView txtQ,
        TensorView txtK,
        TensorView txtV,
        int imgSeqLenX,
        int imgSeqLenY,
        int refSeqLenX = 0,
        int refSeqLenY = 0,
        float refTCoord = 10.0f);
};

// ============================================================================
// Double-stream block
// ============================================================================

struct Flux2DoubleBlock
{
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    int innerDim = 0;
    int numHeads = 0;
    int headDim = 0;
    int mlpHiddenDim = 0;

    Kernel imgNorm1;
    Kernel imgNorm2;
    Kernel txtNorm1;
    Kernel txtNorm2;

    QKNormHelper imgQkNorm;
    QKNormHelper txtQkNorm;

    Kernel imgQkv;
    Expr imgQkvInputExpr;
    Expr imgQkvShapeExpr;
    Kernel imgProj;

    Kernel imgMlp1;
    Expr imgMlpInputExpr;
    Expr imgMlpShapeExpr;
    Kernel imgMlp2;

    Kernel txtQkv;
    Expr txtQkvInputExpr;
    Expr txtQkvShapeExpr;
    Kernel txtProj;

    Kernel txtMlp1;
    Expr txtMlpInputExpr;
    Expr txtMlpShapeExpr;
    Kernel txtMlp2;

    Flux2DoubleBlock(
        Context& ctx,
        ElementType elementType,
        int innerDim,
        int numHeads,
        int headDim,
        int mlpHiddenDim,
        float eps);

    void createLinearLayers(const WeightFile& file, const char* prefix);
    SlangResult loadParams(const WeightFile& file, const char* prefix);

    // imgOut/txtOut: caller-allocated [B, seqLen, innerDim]
    // imgIn/txtIn: input hidden states [B, seqLen, innerDim]
    // imgMod/txtMod: modulation tensors [6, B, innerDim]
    void queueExecute(
        Task& task,
        TensorView imgOut,
        TensorView txtOut,
        TensorView imgIn,
        TensorView txtIn,
        TensorView imgMod,
        TensorView txtMod,
        Flux2JointAttention* jointAttn,
        Flux2SharedKernels& shared,
        int imgSeqLenX,
        int imgSeqLenY,
        int refSeqLenX = 0,
        int refSeqLenY = 0,
        float refTCoord = 10.0f);
};

// ============================================================================
// Single-stream block
// ============================================================================

struct Flux2SingleBlock
{
    Context& ctx;
    ElementType elementType = ElementType::Float32;
    int innerDim = 0;
    int numHeads = 0;
    int headDim = 0;
    int mlpHiddenDim = 0;

    Kernel norm;
    QKNormHelper qkNorm;

    Kernel qkv;
    Expr qkvInputExpr;
    Expr qkvShapeExpr;

    Kernel mlp1;
    Expr mlpInputExpr;
    Expr mlpShapeExpr;

    Kernel projOut;

    Flux2SingleBlock(
        Context& ctx,
        ElementType elementType,
        int innerDim,
        int numHeads,
        int headDim,
        int mlpHiddenDim,
        float eps);

    void createLinearLayers(const WeightFile& file, const char* prefix);
    SlangResult loadParams(const WeightFile& file, const char* prefix);

    // combinedOut/combinedIn: [B, txtSeqLen+imgSeqLen, innerDim]
    // mod: modulation tensor [3, B, innerDim] (shift, scale, gate)
    void queueExecute(
        Task& task,
        TensorView combinedOut,
        TensorView combinedIn,
        TensorView mod,
        int txtSeqLen,
        Flux2JointAttention* jointAttn,
        Flux2SharedKernels& shared,
        int imgSeqLenX,
        int imgSeqLenY,
        int refSeqLenX = 0,
        int refSeqLenY = 0,
        float refTCoord = 10.0f);
};

// ============================================================================
// Flux2 Denoiser
// ============================================================================

class Flux2Denoiser
{
public:
    Context& ctx;
    ElementType elementType = ElementType::Float16;          // Internal activation type (FP16)
    ElementType externalElementType = ElementType::BFloat16; // Caller's type (BF16 API)
    WeightPrecision precision = WeightPrecision::Auto;
    Flux2DenoiserConfig config;

public:
    Flux2Denoiser(
        Context& ctx,
        const Flux2DenoiserConfig& config,
        ElementType elementType = ElementType::BFloat16,
        WeightPrecision precision = WeightPrecision::Auto);

    void createLinearLayers(const WeightFile& file);
    SlangResult loadParams(const WeightFile& file, const DiffusionCallbacks* callbacks = nullptr);

    TensorView allocateResultBuffer(ElementType elementType, int batchSize, int imgSeqLen);

    void queueExecute(
        Task& task,
        TensorView output,
        TensorView imgInput,
        TensorView txtInput,
        int imgSeqLenX,
        int imgSeqLenY,
        float timestep,
        bool applyFinalNorm = true,
        TensorView refImgInput = {},
        int refSeqLenX = 0,
        int refSeqLenY = 0,
        float refTCoord = 10.0f);

    Flux2SingleBlock* getSingleBlock(Index index) const
    {
        return (index >= 0 && index < singleBlocks.getCount()) ? singleBlocks[index].get()
                                                               : nullptr;
    }

    Flux2DoubleBlock* getDoubleBlock(Index index) const
    {
        return (index >= 0 && index < doubleBlocks.getCount()) ? doubleBlocks[index].get()
                                                               : nullptr;
    }

private:
    // Sinusoidal time embedding (GPU-based)
    Kernel timeEmbedKernel;

    // Input projections
    Kernel imgIn;
    Kernel txtIn;
    Kernel timeIn1;
    Kernel timeIn2;

    // Modulation linears
    Kernel doubleModImg;
    Kernel doubleModTxt;
    Kernel singleModKernel;
    Kernel finalModKernel;

    // Final output
    Kernel finalNorm;
    Kernel finalLinear;

    // Shared attention components (owned here, borrowed by JointAttention)
    Kernel flashAttn;
    Expr attnQExpr;
    Expr attnKExpr;
    Expr attnVExpr;

    // Shared elementwise kernels
    Flux2SharedKernels shared;

    // Joint attention (shared by all blocks)
    std::unique_ptr<Flux2JointAttention> jointAttn;

    // Blocks
    List<std::unique_ptr<Flux2DoubleBlock>> doubleBlocks;
    List<std::unique_ptr<Flux2SingleBlock>> singleBlocks;
};
