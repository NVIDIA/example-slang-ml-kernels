// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "conv2d.h"

#include "half.h"
#include "exceptions.h"
#include "fastdiv.h"
#include "kernel-base.h"
#include "kernel-com-bridge.h"
#include "linear.h"
#include "safetensors-reader.h"

#include <climits>

namespace mlkl
{

static SlangResult readConv2dParamsFromSafeTensors(
    SafeTensorsReader& reader,
    UnownedStringSlice weightName,
    UnownedStringSlice biasName,
    WeightData& weights,
    WeightData& biases,
    bool& hasBias);

static SlangResult createBiasTensor(
    InferencingContext* context,
    ElementType targetType,
    int outChannels,
    const WeightData* biasesData,
    RefPtr<TensorImpl>& biasesTensor);

static float readElementAsFloat(const uint8_t* src, ElementType elementType);

// ============================================================================
// Conv2DKernelImplBase - Common base class implementation
// ============================================================================

Conv2DKernelImplBase::Conv2DKernelImplBase(
    InferencingContext* ctx,
    ElementType elementType,
    const Conv2DKernelDescInternal& d)
    : context(ctx), desc(d)
{
    this->desc.elementType = elementType;
    storageElementType = resolveSinkStorageElementType(desc.sinkExpr, elementType);
    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(this->desc.inputExpr, &globalRegCounter, 4);
    outputProgram = compileExprToOutputProgram(this->desc.outputExpr, &globalRegCounter, 4);
    inputProgram.name = desc.name + ".inputProgram";
    outputProgram.name = desc.name + ".outputProgram";
}


// ============================================================================
// GemmConv2DKernel
// ============================================================================

GemmConv2DKernel::GemmConv2DKernel(
    InferencingContext* ctx,
    ElementType elementType,
    const Conv2DKernelDescInternal& d)
    : Conv2DKernelImplBase(ctx, elementType, d)
{
    if (this->desc.layout == TensorLayout::Unknown)
        this->desc.layout = TensorLayout::NHWC;

    // Default pipeline: 16x16 spatial, TILE_OC=16, TILE_IC=8
    gemmConfig = GemmTileConfig::defaultConfig();
    gemmPipeline = createGemmPipelineWithConfig(gemmConfig);

    // Small-spatial pipeline for outputs <= 8x8: 8x8 spatial, TILE_OC=8, TILE_IC=8
    gemmSmallSpatialConfig = GemmTileConfig::defaultConfig();
    gemmSmallSpatialConfig.tileOH = 8;
    gemmSmallSpatialConfig.tileOW = 8;
    gemmSmallSpatialConfig.tileOC = 8;
    gemmSmallSpatialPipeline = createGemmPipelineWithConfig(gemmSmallSpatialConfig);
}

ComPtr<rhi::IComputePipeline> GemmConv2DKernel::createGemmPipelineWithConfig(
    const GemmTileConfig& config)
{
    String elemTypeName = getSlangElementTypeName(desc.elementType);

    // ========================================================================
    // Create GEMM-style tiled convolution pipeline
    // ========================================================================
    // This kernel caches both weights AND input in shared memory for maximum reuse.
    // Each thread computes THREAD_OH x THREAD_OW x TILE_OC outputs.
    //
    // Shared memory constraint for stride=2, kernelSize=3:
    //   INPUT_TILE_H = (TILE_OH-1)*stride + kernelSize
    //   s_input = TILE_IC * INPUT_TILE_H * INPUT_TILE_W * 4 bytes
    //   Must fit in ~48KB along with s_weight
    bool channelAligned = ((desc.inChannels & 3) == 0) && ((desc.outChannels & 3) == 0);
    String gemmV2Args[] = {
        String(config.tileOH),
        String(config.tileOW),
        String(config.tileOC),
        String(config.tileIC),
        String(config.threadOH),
        String(config.threadOW),
        String(channelAligned ? "true" : "false"),
        String(desc.kernelSize),
        String(desc.stride),
        String(desc.inChannels),
        String(desc.outChannels),
        elemTypeName,
        inputProgram.getSlangTypeName(desc.elementType),
        outputProgram.getSlangTypeName(desc.elementType),
        desc.sinkExpr.node->getSlangTypeName(desc.elementType, 4)};
    return context->createComputePipeline("gemmConvolution_v2", makeArrayView(gemmV2Args));
}

ComPtr<rhi::IComputePipeline> GemmCoopMatConv2DKernel::createGemmCoopMatPipeline()
{
    const uint32_t wgSize = (uint32_t)tcConfig.subgroups * 32;
    const uint32_t bsK = (uint32_t)tcConfig.tileOC;
    const uint32_t bsCrs = (uint32_t)tcConfig.tileK;
    const uint32_t bsNpq = (uint32_t)(tcConfig.tileOH * tcConfig.tileOW);
    const uint32_t tsK = 8;
    const uint32_t useCollectives = 0;
    const uint32_t shmemPad = 8;

    String inputTypeName = inputProgram.getSlangTypeName(desc.elementType);
    String outputTypeName = outputProgram.getSlangTypeName(desc.elementType);
    String sinkTypeName = desc.sinkExpr.node->getSlangTypeName(desc.elementType, 4);

    // NHWC kernel is generic on TElement; NCHW is still half-only.
    if (desc.layout == TensorLayout::NCHW)
    {
        String args[] = {
            String(wgSize),
            String(bsK),
            String(bsCrs),
            String(bsNpq),
            String(tsK),
            String(useCollectives),
            String(shmemPad),
            String(desc.stride),     // s0
            String(desc.stride),     // s1
            String(desc.padding),    // p0
            String(desc.padding),    // p1
            String(1),               // d0
            String(1),               // d1
            String(desc.kernelSize), // KW
            String(desc.kernelSize), // KH
            String(0),               // TRANSPOSE
            inputTypeName,
            outputTypeName,
            sinkTypeName};
        return context->createComputePipeline("conv2d_cm_nchw", makeArrayView(args));
    }
    else
    {
        String elemTypeName = getSlangElementTypeName(desc.elementType);
        String args[] = {
            String(wgSize),
            String(bsK),
            String(bsCrs),
            String(bsNpq),
            String(tsK),
            String(useCollectives),
            String(shmemPad),
            String(desc.stride),     // s0
            String(desc.stride),     // s1
            String(desc.padding),    // p0
            String(desc.padding),    // p1
            String(1),               // d0
            String(1),               // d1
            String(desc.kernelSize), // KW
            String(desc.kernelSize), // KH
            String(0),               // TRANSPOSE
            elemTypeName,            // TElement
            inputTypeName,
            outputTypeName,
            sinkTypeName};
        return context->createComputePipeline("conv2d_cm_nhwc", makeArrayView(args));
    }
}

struct WinogradCmTileChoice
{
    int tileM = 0;
    int tileN = 0;
    int tileK = 0;
};

static bool pickWinogradCmTileRuleBased(int m, int n, int k, WinogradCmTileChoice& out)
{
    // Small spatial (m <= 32): 8x8 prefers 64x128; 16x16 prefers 32x128
    // unless K is very large, where a smaller TK helps.
    if (m <= 32)
    {
        if (k >= 2048 && m >= 16)
        {
            out = {64, 128, 32};
            return true;
        }
        if (m >= 16)
        {
            out = {32, 128, 64};
            return true;
        }
        out = {64, 128, 64};
        return true;
    }

    // Mid spatial (m <= 128): 32x32 outputs favor 128x64, K selects TK.
    if (m <= 128)
    {
        if (n >= 1280)
        {
            out = {128, 64, 32};
            return true;
        }
        if (k >= 1280)
        {
            out = {128, 64, 64};
            return true;
        }
        out = {128, 64, 32};
        return true;
    }

    // Large spatial: use 128x64, choose K based on channel depth.
    if (k >= 1920)
    {
        out = {128, 64, 64};
        return true;
    }
    out = {128, 64, 32};
    return true;
}

static const WinogradConv2DKernel::WinogradCmPipelineVariant* findWinogradCmVariantExact(
    int tileM,
    int tileN,
    int tileK,
    const List<WinogradConv2DKernel::WinogradCmPipelineVariant>& candidates)
{
    for (Index i = 0; i < candidates.getCount(); i++)
    {
        const auto& cand = candidates[i];
        if (cand.tileM == tileM && cand.tileN == tileN && cand.tileK == tileK)
            return &cand;
    }
    return nullptr;
}

static const WinogradConv2DKernel::WinogradCmPipelineVariant* pickWinogradCmVariant(
    int m,
    int n,
    int k,
    const List<WinogradConv2DKernel::WinogradCmPipelineVariant>& candidates)
{
    if (candidates.getCount() == 0)
        return nullptr;
    WinogradCmTileChoice choice;
    if (!pickWinogradCmTileRuleBased(m, n, k, choice))
        return nullptr;
    return findWinogradCmVariantExact(choice.tileM, choice.tileN, choice.tileK, candidates);
}

void WinogradConv2DKernel::createWinogradPipelines()
{
    String elemTypeName = getSlangElementTypeName(desc.elementType);

    // Nonfused Winograd pipeline entrypoints live in `conv-winograd.slang`:
    //   winogradInputTransformBlock16
    //   winogradDomainGemmF43
    //   winogradOutputTransformBlock16
    //
    // Generic args order must match the Slang entrypoints:
    //   <int inChannels, int outChannels, T, TInput, FOutput, TSink>
    String args[] = {
        String(desc.inChannels),
        String(desc.outChannels),
        elemTypeName,
        inputProgram.getSlangTypeName(desc.elementType),
        outputProgram.getSlangTypeName(desc.elementType),
        desc.sinkExpr.node->getSlangTypeName(desc.elementType, outputProgram.outputRank),
    };

    winogradInputPipeline =
        context->createComputePipeline("winogradInputTransformBlock16", makeArrayView(args));
    winogradDomainGemmPipeline =
        context->createComputePipeline("winogradDomainGemmF43", makeArrayView(args));
    winogradOutputPipeline =
        context->createComputePipeline("winogradOutputTransformBlock16", makeArrayView(args));

    if (desc.elementType == ElementType::Float16 && context->isTensorCoreEnabled())
    {
        winogradInputPipelineCm =
            context->createComputePipeline("winogradInputTransformBlock16_cm", makeArrayView(args));
        const uint32_t maxThreads =
            context->getDevice()->getInfo().limits.maxComputeThreadsPerGroup;
        auto addCmVariant = [&](int tileM, int tileN, int tileK, int wgSize)
        {
            if ((uint32_t)wgSize > maxThreads)
            {
                logInfo(
                    "WinogradConv2DKernel: skip winogradDomainGemmF43_cm "
                    "(WG=%d exceeds max %u)\n",
                    wgSize,
                    maxThreads);
                return;
            }
            WinogradCmPipelineVariant v;
            v.tileM = tileM;
            v.tileN = tileN;
            v.tileK = tileK;
            v.wgSize = wgSize;
            String cmArgs[] = {
                String(wgSize),
                String(tileM),
                String(tileN),
                String(tileK),
            };
            v.pipeline =
                context->createComputePipeline("winogradDomainGemmF43_cm", makeArrayView(cmArgs));
            winogradDomainGemmCmPipelines.add(v);
        };

        // Heuristic preferences: larger tiles for reuse, but avoid excessive remainder overhead.
        // Workgroup-scope CoopMat prefers larger tiles; keep tile sizes >= 32.
        // tileK is in scalar channels (must be >= 32 for CoopMat).
        addCmVariant(128, 64, 64, 256); // 128x64 tile, K=64
        addCmVariant(128, 64, 32, 256); // 128x64 tile, K=32
        addCmVariant(64, 64, 64, 256);  // 64x64 tile, K=64
        addCmVariant(64, 64, 32, 256);  // 64x64 tile, K=32
        addCmVariant(32, 64, 128, 256); // 32x64 tile, K=128
        addCmVariant(32, 64, 64, 256);  // 32x64 tile, K=64
        addCmVariant(32, 64, 32, 256);  // 32x64 tile, K=32
        addCmVariant(64, 128, 64, 256); // 64x128 tile, K=64
        addCmVariant(64, 128, 32, 256); // 64x128 tile, K=32
        addCmVariant(32, 128, 64, 256); // 32x128 tile, K=64
        addCmVariant(32, 32, 128, 256); // 32x32 tile, K=128
        addCmVariant(32, 32, 64, 256);  // 32x32 tile, K=64
        addCmVariant(32, 32, 32, 256);  // 32x32 tile, K=32
    }
}

WinogradConv2DKernel::WinogradConv2DKernel(
    InferencingContext* ctx,
    ElementType elementType,
    const Conv2DKernelDescInternal& d)
    : Conv2DKernelImplBase(ctx, elementType, d)
{
    if (this->desc.layout == TensorLayout::Unknown)
        this->desc.layout = TensorLayout::NHWC;
    if (this->desc.layout != TensorLayout::NHWC)
        throw KernelValidationException("WinogradConv2DKernel requires NHWC layout.");
    if (this->desc.kernelSize != 3 || this->desc.stride != 1)
        throw KernelValidationException("WinogradConv2DKernel requires kernel=3 and stride=1.");
    if ((this->desc.inChannels & 3) != 0 || (this->desc.outChannels & 3) != 0)
        throw KernelValidationException(
            "WinogradConv2DKernel requires in/out channels divisible by 4.");
    if (this->desc.elementType != ElementType::Float32 &&
        this->desc.elementType != ElementType::Float16)
        throw TypeMismatchException("WinogradConv2DKernel requires Float32 or Float16.");

    createWinogradPipelines();
}

int WinogradConv2DKernel::getWinogradCmVariantCount() const
{
    return (int)winogradDomainGemmCmPipelines.getCount();
}

const WinogradConv2DKernel::WinogradCmPipelineVariant* WinogradConv2DKernel::getWinogradCmVariant(
    int index) const
{
    if (index < 0 || index >= (int)winogradDomainGemmCmPipelines.getCount())
        return nullptr;
    return &winogradDomainGemmCmPipelines[(Index)index];
}

void WinogradConv2DKernel::setWinogradCmVariantOverride(int index)
{
    winogradCmVariantOverride = index;
}

GemmCoopMatConv2DKernel::GemmCoopMatConv2DKernel(
    InferencingContext* ctx,
    ElementType elementType,
    const Conv2DKernelDescInternal& d)
    : Conv2DKernelImplBase(ctx, elementType, d), tcConfig(CoopMatTcConfig::defaultConfig())
{
    if (this->desc.layout == TensorLayout::Unknown)
        this->desc.layout = TensorLayout::NHWC;
    if (this->desc.elementType != ElementType::Float16 &&
        this->desc.elementType != ElementType::BFloat16)
        throw TypeMismatchException("GemmCoopMatConv2DKernel requires Float16 or BFloat16.");

    gemmCoopMatPipeline = createGemmCoopMatPipeline();
}

// Permutation constants for Conv2D weight layouts
// PyTorch Conv2D: [OutCh, InCh, Ky, Kx] -> Engine: [InCh, Ky, Kx, OutCh]
static const int kConv2DWeightPermutation[] = {1, 2, 3, 0};
static const int kIdentityPerm2[2] = {0, 1};
static const int kTransposePerm2[2] = {1, 0};

static WeightData packGemmConvV2Weights(
    int kernelSize,
    int inChannels,
    int outChannels,
    const WeightData& weightsIOKO,
    WeightLayout layout)
{
    size_t elemSize = getElementTypeSize(weightsIOKO.elementType);
    if (elemSize == 0)
        throw TypeMismatchException("packGemmConvV2Weights: invalid element type");

    size_t expectedCount = (size_t)kernelSize * kernelSize * inChannels * outChannels;
    if (weightsIOKO.getSize() != expectedCount * elemSize)
        throw KernelValidationException("packGemmConvV2Weights: input size mismatch");

    // v2 packing supports both aligned and unaligned channel counts by padding with zeros.
    int icVecCount = (inChannels + 3) >> 2;
    int ocVecCount = (outChannels + 3) >> 2;
    int K = kernelSize;

    // Each packed entry is a float4 across IC lanes. Total packed floats:
    //   (K*K*icVecCount*ocVecCount*4 entries) * 4 floats/entry
    int packedElementCount = K * K * icVecCount * ocVecCount * 16;
    WeightData outPacked(weightsIOKO.elementType, packedElementCount * elemSize, true);

    const uint8_t* src = weightsIOKO.getData();
    uint8_t* dst = outPacked.getData();

    // For a fixed (kh,kw,icVec,o), ocVec is contiguous in memory:
    // wIdx = (((((kh*K + kw) * icVecCount + icVec) * ocVecCount + ocVec) * 4) + o)
    // Each wIdx points to 4 floats (IC lanes).
    for (int ky = 0; ky < K; ky++)
    {
        for (int kx = 0; kx < K; kx++)
        {
            int pos = ky * K + kx;
            for (int icVec = 0; icVec < icVecCount; icVec++)
            {
                for (int ocVec = 0; ocVec < ocVecCount; ocVec++)
                {
                    for (int o = 0; o < 4; o++)
                    {
                        int wIdx = ((((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4) + o);
                        int dstBase = wIdx * 4;
                        int oc = (ocVec << 2) + o;

                        // Fill the 4 IC lanes for this output-channel lane.
                        for (int lane = 0; lane < 4; lane++)
                        {
                            int ic = (icVec << 2) + lane;
                            if (ic < inChannels && oc < outChannels)
                            {
                                int64_t srcIdx = 0;
                                if (layout == WeightLayout::IKKO)
                                {
                                    srcIdx = (int64_t)ic * (K * K * outChannels) +
                                             (int64_t)ky * (K * outChannels) +
                                             (int64_t)kx * outChannels + oc;
                                }
                                else
                                {
                                    srcIdx = ((int64_t)oc * inChannels + ic) * K * K +
                                             (int64_t)ky * K + kx;
                                }
                                memcpy(
                                    dst + ((size_t)dstBase + lane) * elemSize,
                                    src + (size_t)srcIdx * elemSize,
                                    elemSize);
                            }
                        }
                    }
                }
            }
        }
    }
    return outPacked;
}
// Winograd F(4x4,3x3) weights transform + pack (icVec-major, laneCount = 4 or 8).
//
// Input layout (engine): weightsIOKO[ic, ky, kx, oc]
// Output layout (float scalar array backing packed weights in the shader):
//   vecIndex = (((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4 + o)
//   lane     = 0..laneCount-1  (input channels inside icVec)
//   outPacked[vecIndex*laneCount + lane] = U(icLane, pos) for the given (ocVec,o).
static WeightData packWinogradF43WeightsV2(
    int inChannels,
    int outChannels,
    int laneCount,
    const WeightData& weightsIOKO,
    WeightLayout layout)
{
    const int K = 3;
    if (laneCount != 4 && laneCount != 8)
        throw KernelValidationException("packWinogradF43WeightsV2: laneCount must be 4 or 8");
    const int icVecCount = (laneCount == 8) ? (inChannels + 7) / 8 : (inChannels / 4);
    const int ocVecCount = outChannels / 4;

    const int vecCount = 36 * icVecCount * ocVecCount * 4;
    size_t elemSize = sizeof(float);

    size_t expectedCount = (size_t)K * K * inChannels * outChannels;
    if (weightsIOKO.getSize() != expectedCount * getElementTypeSize(weightsIOKO.elementType))
        throw KernelValidationException("packWinogradF43WeightsV2: input size mismatch");

    Slang::List<uint8_t> packedBytes;
    packedBytes.setCount((Index)vecCount * laneCount * elemSize);
    WeightData outPacked(ElementType::Float32, _Move(packedBytes));

    // G matrix for Winograd F(4,3)
    const float G[6][3] = {
        {1.0f / 4, 0, 0},
        {-1.0f / 6, -1.0f / 6, -1.0f / 6},
        {-1.0f / 6, 1.0f / 6, -1.0f / 6},
        {1.0f / 24, 1.0f / 12, 1.0f / 6},
        {1.0f / 24, -1.0f / 12, 1.0f / 6},
        {0, 0, 1},
    };

    const uint8_t* src = weightsIOKO.getData();
    float* dst = reinterpret_cast<float*>(outPacked.getData());
    auto getW = [&](int ic, int ky, int kx, int oc) -> float
    {
        int idx = 0;
        if (layout == WeightLayout::IKKO)
        {
            idx = ((ic * K + ky) * K + kx) * outChannels + oc;
        }
        else
        {
            idx = ((oc * inChannels + ic) * K + ky) * K + kx;
        }
        return readElementAsFloat(src + (size_t)idx * elemSize, weightsIOKO.elementType);
    };

    for (int icVec = 0; icVec < icVecCount; ++icVec)
    {
        for (int ocVec = 0; ocVec < ocVecCount; ++ocVec)
        {
            for (int o = 0; o < 4; ++o)
            {
                int oc = ocVec * 4 + o;

                float Uvals[8][36];
                for (int lane = 0; lane < laneCount; ++lane)
                {
                    int ic = icVec * laneCount + lane;
                    if (ic >= inChannels || oc >= outChannels)
                    {
                        for (int pos = 0; pos < 36; ++pos)
                            Uvals[lane][pos] = 0.0f;
                        continue;
                    }

                    float g[3][3];
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx)
                            g[ky][kx] = getW(ic, ky, kx, oc);

                    // temp = G * g  (6x3)
                    float temp[6][3];
                    for (int r = 0; r < 6; ++r)
                        for (int c = 0; c < 3; ++c)
                            temp[r][c] = G[r][0] * g[0][c] + G[r][1] * g[1][c] + G[r][2] * g[2][c];

                    // U = temp * G^T (6x6)
                    for (int py = 0; py < 6; ++py)
                    {
                        for (int px = 0; px < 6; ++px)
                        {
                            float U = temp[py][0] * G[px][0] + temp[py][1] * G[px][1] +
                                      temp[py][2] * G[px][2];
                            Uvals[lane][py * 6 + px] = U;
                        }
                    }
                }

                for (int pos = 0; pos < 36; ++pos)
                {
                    int vecIndex = (((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4 + o);
                    int base = vecIndex * laneCount;
                    for (int lane = 0; lane < laneCount; ++lane)
                        dst[base + lane] = Uvals[lane][pos];
                }
            }
        }
    }
    return outPacked;
}


static float readElementAsFloat(const uint8_t* src, ElementType elementType)
{
    switch (elementType)
    {
    case ElementType::Float32:
        return *reinterpret_cast<const float*>(src);
    case ElementType::Float16:
        return halfToFloat(*reinterpret_cast<const uint16_t*>(src));
    case ElementType::BFloat16:
        return bfloat16ToFloat(*reinterpret_cast<const uint16_t*>(src));
    default:
        throw TypeMismatchException("readElementAsFloat: unsupported element type");
    }
}

static SlangResult readConv2dParamsFromSafeTensors(
    SafeTensorsReader& reader,
    UnownedStringSlice weightName,
    UnownedStringSlice biasName,
    WeightData& weights,
    WeightData& biases,
    bool& hasBias)
{
    // Read and permute weights from [OutCh, InCh, K, K] to [InCh, K, K, OutCh]
    const SafeTensorInfo* weightInfo = reader.getTensorInfo(weightName);
    if (!weightInfo)
        return SLANG_FAIL;
    weights = reader.getTensorData(weightName);

    hasBias = false;
    biases.ownedStorage.setCount(0);
    biases.data = nullptr;
    biases.size = 0;
    if (biasName.getLength() > 0 && reader.hasTensor(biasName))
    {
        const SafeTensorInfo* biasInfo = reader.getTensorInfo(biasName);
        if (!biasInfo)
            return SLANG_FAIL;
        biases.elementType = biasInfo->dtype;
        biases = reader.getTensorData(biasName);
        hasBias = true;
    }
    return SLANG_OK;
}

static SlangResult createBiasTensor(
    InferencingContext* context,
    ElementType targetType,
    int outChannels,
    const WeightData* biasesData,
    RefPtr<TensorImpl>& biasesTensor)
{
    int outChannelsAligned4 = (outChannels + 3) & ~3;
    ElementType srcType = biasesData ? biasesData->elementType : targetType;
    size_t elemSize = getElementTypeSize(srcType);
    if (elemSize == 0)
        return SLANG_FAIL;

    Slang::List<uint8_t> paddedBytes;
    paddedBytes.setCount((Index)outChannelsAligned4 * elemSize);
    memset(paddedBytes.getBuffer(), 0, paddedBytes.getCount());
    WeightData padded(srcType, _Move(paddedBytes));

    if (biasesData && biasesData->getSize() > 0)
    {
        size_t srcCount = biasesData->getSize() / elemSize;
        size_t copyCount = Slang::Math::Min<size_t>((size_t)outChannels, srcCount);
        memcpy(padded.getData(), biasesData->getData(), copyCount * elemSize);
    }

    biasesTensor = context->uploadOrConvertTensor(padded, targetType, "conv2d_biases");
    if (!biasesTensor)
        return SLANG_FAIL;
    return SLANG_OK;
}

SlangResult WinogradConv2DKernel::loadParams(
    const WeightData& weights,
    const WeightData* biases,
    WeightLayout layout)
{
    SLANG_RETURN_ON_FAIL(
        createBiasTensor(context, desc.elementType, desc.outChannels, biases, biasesTensor));

    bool useCmWeights =
        (desc.elementType == ElementType::Float16 || desc.elementType == ElementType::BFloat16) &&
        context->isTensorCoreEnabled() && winogradDomainGemmCmPipelines.getCount() > 0;
    int laneCount = useCmWeights ? 8 : 4;
    auto packedWino =
        packWinogradF43WeightsV2(desc.inChannels, desc.outChannels, laneCount, weights, layout);
    winogradWeightsPackedTensor =
        context->uploadOrConvertTensor(packedWino, desc.elementType, "conv2d_winograd_weights");
    if (!winogradWeightsPackedTensor)
        return SLANG_FAIL;
    winogradWeightsPackedForCm = useCmWeights;
    return SLANG_OK;
}

SlangResult GemmConv2DKernel::loadParams(
    const WeightData& weights,
    const WeightData* biases,
    WeightLayout layout)
{
    SLANG_RETURN_ON_FAIL(
        createBiasTensor(context, desc.elementType, desc.outChannels, biases, biasesTensor));

    auto packed =
        packGemmConvV2Weights(desc.kernelSize, desc.inChannels, desc.outChannels, weights, layout);
    weightsPackedTensorV2 =
        context->uploadOrConvertTensor(packed, desc.elementType, "conv2d_weights_packed_v2");
    if (!weightsPackedTensorV2)
        return SLANG_FAIL;
    return SLANG_OK;
}

SlangResult GemmCoopMatConv2DKernel::loadParams(
    const WeightData& weights,
    const WeightData* biases,
    WeightLayout layout)
{
    SLANG_RETURN_ON_FAIL(
        createBiasTensor(context, desc.elementType, desc.outChannels, biases, biasesTensor));

    int kernelSize = desc.kernelSize;

    // Determine source and destination shapes based on layout
    Shape sourceShape = (layout == WeightLayout::OIKK)
                            ? Shape(desc.outChannels, desc.inChannels, kernelSize, kernelSize)
                            : Shape(desc.inChannels, kernelSize, kernelSize, desc.outChannels);

    Shape destShape;
    const int* perm;
    const char* cmName;

    if (desc.layout == TensorLayout::NHWC)
    {
        static const int kPermNhwcOikk[4] = {0, 2, 3, 1}; // [O, I, K, K] -> [O, K, K, I]
        static const int kPermNhwcIkko[4] = {3, 1, 2, 0}; // [I, K, K, O] -> [O, K, K, I]
        destShape = Shape(desc.outChannels, kernelSize, kernelSize, desc.inChannels);
        perm = (layout == WeightLayout::OIKK) ? kPermNhwcOikk : kPermNhwcIkko;
        cmName = "conv2d_weights_packed_cm_nhwc";
    }
    else
    {
        static const int kPermNchwOikk[4] = {0, 1, 2, 3}; // [O, I, K, K] -> [O, I, K, K]
        static const int kPermNchwIkko[4] = {3, 0, 1, 2}; // [I, K, K, O] -> [O, I, K, K]
        destShape = Shape(desc.outChannels, desc.inChannels, kernelSize, kernelSize);
        perm = (layout == WeightLayout::OIKK) ? kPermNchwOikk : kPermNchwIkko;
        cmName = "conv2d_weights_packed_cm_nchw";
    }

    // Allocate destination tensor with the desired element type
    weightsPackedTensorCm = context->createTensor(desc.elementType, destShape, 0, nullptr, cmName);
    if (!weightsPackedTensorCm)
        return SLANG_FAIL;

    // Blit performs upload + permutation + type conversion in one GPU dispatch
    context
        ->blit(weightsPackedTensorCm->getView(), weights, sourceShape, makeConstArrayView(perm, 4));

    return SLANG_OK;
}

// ============================================================================
// LinearConv2DKernel (1x1 conv via LinearKernel)
// ============================================================================

LinearConv2DKernel::LinearConv2DKernel(
    InferencingContext* ctx,
    ElementType elementType,
    const Conv2DKernelDescInternal& d)
    : Conv2DKernelImplBase(ctx, elementType, d)
{
    if (this->desc.layout == TensorLayout::Unknown)
        this->desc.layout = TensorLayout::NHWC;
    if (this->desc.layout != TensorLayout::NHWC)
        throw KernelValidationException("LinearConv2DKernel requires NHWC layout.");
    if (this->desc.kernelSize != 1 || this->desc.stride != 1 || this->desc.padding != 0)
        throw KernelValidationException(
            "LinearConv2DKernel requires kernel=1, stride=1, padding=0.");

    // Pick buffer indices for shape expressions that don't collide with
    // any buffer nodes already compiled from desc.inputExpr/outputExpr.
    int32_t nextIdx = 0;
    for (auto* bn : inputProgram.bufferNodes)
        nextIdx = Slang::Math::Max(nextIdx, (int32_t)(bn->sequenceNumber + 1));
    for (auto* bn : outputProgram.bufferNodes)
        nextIdx = Slang::Math::Max(nextIdx, (int32_t)(bn->sequenceNumber + 1));
    inputShapeExpr = ExprImpl(ctx->getOrCreateBufferExprNode(nextIdx));
    outputShapeExpr = ExprImpl(ctx->getOrCreateBufferExprNode(nextIdx + 1));

    ExprImpl compactedInput = compact(desc.inputExpr, 0, 3, 4);
    SinkExprImpl reshapedSink = reshape(desc.sinkExpr, outputShapeExpr, 4);

    linearKernel = new LinearKernel(
        ctx,
        desc.elementType,
        desc.elementType,
        compactedInput,
        desc.outputExpr,
        reshapedSink,
        desc.inChannels,
        desc.outChannels,
        0,
        0,
        0,
        false);
}

SlangResult LinearConv2DKernel::loadParams(
    const WeightData& weights,
    const WeightData* biases,
    WeightLayout layout)
{
    if (desc.kernelSize != 1)
        return SLANG_FAIL;

    size_t elemSize = getElementTypeSize(weights.elementType);
    if (elemSize == 0)
        return SLANG_FAIL;
    size_t expectedCount = (size_t)desc.inChannels * (size_t)desc.outChannels;
    if (weights.getSize() != expectedCount * elemSize)
        return SLANG_FAIL;

    Shape destShape(desc.inChannels, desc.outChannels);
    weightsTensor =
        context->createTensor(desc.elementType, destShape, 0, nullptr, "conv2d_linear_weights");
    if (!weightsTensor)
        return SLANG_FAIL;

    const int* perm = nullptr;
    Shape sourceShape;
    if (layout == WeightLayout::OIKK)
    {
        sourceShape = Shape(desc.outChannels, desc.inChannels);
        perm = kTransposePerm2;
    }
    else
    {
        sourceShape = Shape(desc.inChannels, desc.outChannels);
        perm = kIdentityPerm2;
    }
    context->blit(weightsTensor->getView(), weights, sourceShape, makeConstArrayView(perm, 2));

    if (biases && biases->getSize() > 0)
    {
        biasesTensor =
            context->uploadOrConvertTensor(*biases, desc.elementType, "conv2d_linear_biases");
    }
    else
    {
        biasesTensor = nullptr;
    }

    linearKernel->weightsTensor = weightsTensor;
    linearKernel->biasesTensor = biasesTensor;
    return SLANG_OK;
}

void LinearConv2DKernel::queueExecute(
    InferencingTask& task,
    EvalContext& evalCtx,
    TensorView output)
{
    if (desc.layout != TensorLayout::NHWC)
        throw KernelValidationException("LinearConv2DKernel requires NHWC layout.");

    validateTensorElementType(output, "output", storageElementType, "Conv2D");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(
            evalCtx.getBufferInput(bufferNode->sequenceNumber),
            "input",
            desc.elementType,
            "Conv2D");

    Shape inputShape = inputProgram.resolveShape(evalCtx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("LinearConv2DKernel: Input shape must be rank-4.");

    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int inputChannels = inputShape[3];
    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("LinearConv2DKernel: Input channel count mismatch.");

    int outputWidth = inputWidth;
    int outputHeight = inputHeight;

    if (output.shape.getRank() != 4)
        throw ShapeMismatchException("LinearConv2DKernel: Output shape must be rank-4.");
    if (output.shape[0] != batchSize || output.shape[1] != outputHeight ||
        output.shape[2] != outputWidth || output.shape[3] != desc.outChannels)
    {
        throw ShapeMismatchException("LinearConv2DKernel: Output shape mismatch for NHWC layout.");
    }

    if (inputProgram.bufferNodes.getCount() == 0)
        throw WeightNotExistException("LinearConv2DKernel: input expr has no buffers.");
    auto& origInput = evalCtx.getBufferInput(inputProgram.bufferNodes[0]->sequenceNumber);
    if (!origInput)
        throw WeightNotExistException("LinearConv2DKernel: missing input buffer.");

    // Build a local TensorView array for the linear sub-context.
    // Extra slots for inputShapeExpr and outputShapeExpr (created at nextIdx, nextIdx+1).
    int32_t inputShapeSeq = static_cast<BufferNode*>(inputShapeExpr.node.get())->sequenceNumber;
    int32_t outputShapeSeq = static_cast<BufferNode*>(outputShapeExpr.node.get())->sequenceNumber;
    int32_t localCount = (int32_t)evalCtx.bufferInputs.getCount();
    if (inputShapeSeq + 1 > localCount)
        localCount = inputShapeSeq + 1;
    if (outputShapeSeq + 1 > localCount)
        localCount = outputShapeSeq + 1;
    List<TensorView> localBuffers;
    localBuffers.setCount((Index)localCount);
    for (Index i = 0; i < evalCtx.bufferInputs.getCount(); i++)
        localBuffers[(Index)i] = evalCtx.bufferInputs[i];

    // Flatten input to 2D for the linear kernel
    Shape flatShape(batchSize * inputHeight * inputWidth, inputChannels);
    TensorView inputShapeView(origInput.bufferView, origInput.elementType, flatShape);
    localBuffers[(Index)inputShapeSeq] = inputShapeView;
    localBuffers[(Index)outputShapeSeq] = output;

    // Flatten output expression buffer inputs to 2D so packing matches the 2D Program type.
    for (auto bufferNode : outputProgram.bufferNodes)
    {
        auto seq = bufferNode->sequenceNumber;
        if (seq < 0 || seq >= localCount)
            continue;
        const auto& view = localBuffers[(Index)seq];
        if (!view || view.shape.getRank() != 4)
            continue;
        int b = view.shape[0];
        int h = view.shape[1];
        int w = view.shape[2];
        int c = view.shape[3];
        Shape outFlatShape(b * h * w, c);
        TensorView flatView(view.bufferView, view.elementType, outFlatShape);
        localBuffers[(Index)seq] = flatView;
    }

    EvalContext linearCtx;
    linearCtx.bufferInputs = makeConstArrayView(localBuffers.getBuffer(), (Index)localCount);
    linearCtx.uniformConstants = evalCtx.uniformConstants;

    if (!linearKernel)
        throw WeightNotExistException("LinearConv2DKernel: linear kernel is missing.");
    linearKernel->weightsTensor = weightsTensor;
    linearKernel->biasesTensor = biasesTensor;
    linearKernel->queueExecuteImpl(task, output, linearCtx, LinearAlgorithm::Auto);
}

struct Conv2DKernelParams
{
    rhi::DeviceAddress weights;
    rhi::DeviceAddress biases;
    rhi::DeviceAddress inputImage;
    rhi::DeviceAddress outputImage;
    int inputImageWidth;
    int inputImageHeight;
    int outputImageWidth;
    int outputImageHeight;
    int padding;
    int batchSize;
};

void GemmConv2DKernel::queueExecute(InferencingTask& task, EvalContext& ctx, TensorView output)
{
    if (desc.layout != TensorLayout::NHWC)
        throw KernelValidationException("GemmConv2DKernel requires NHWC layout.");

    validateTensorElementType(output, "output", storageElementType, "Conv2D");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(
            ctx.getBufferInput(bufferNode->sequenceNumber),
            "input",
            desc.elementType,
            "Conv2D");

    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("GemmConv2DKernel: Input shape must be rank-4.");

    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int inputChannels = inputShape[3];
    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("GemmConv2DKernel: Input channel count mismatch.");

    int outputWidth = (inputWidth + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputHeight = (inputHeight + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;

    if (output.shape.getRank() != 4)
        throw ShapeMismatchException("GemmConv2DKernel: Output shape must be rank-4.");
    if (output.shape[0] != batchSize || output.shape[1] != outputHeight ||
        output.shape[2] != outputWidth || output.shape[3] != desc.outChannels)
    {
        throw ShapeMismatchException("GemmConv2DKernel: Output shape mismatch for NHWC layout.");
    }

    executeGemmConv(task, ctx, output, desc.padding);
}

void WinogradConv2DKernel::queueExecute(InferencingTask& task, EvalContext& ctx, TensorView output)
{
    if (desc.layout != TensorLayout::NHWC)
        throw KernelValidationException("WinogradConv2DKernel requires NHWC layout.");
    if (desc.padding != 1)
        throw KernelValidationException("WinogradConv2DKernel requires padding=1.");
    if (!winogradWeightsPackedTensor)
        throw WeightNotExistException("WinogradConv2DKernel: packed weights are missing.");

    validateTensorElementType(output, "output", storageElementType, "Conv2D");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(
            ctx.getBufferInput(bufferNode->sequenceNumber),
            "input",
            desc.elementType,
            "Conv2D");

    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("WinogradConv2DKernel: Input shape must be rank-4.");

    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int inputChannels = inputShape[3];
    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("WinogradConv2DKernel: Input channel count mismatch.");

    int outputWidth = (inputWidth + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputHeight = (inputHeight + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;

    if (output.shape.getRank() != 4)
        throw ShapeMismatchException("WinogradConv2DKernel: Output shape must be rank-4.");
    if (output.shape[0] != batchSize || output.shape[1] != outputHeight ||
        output.shape[2] != outputWidth || output.shape[3] != desc.outChannels)
    {
        throw ShapeMismatchException(
            "WinogradConv2DKernel: Output shape mismatch for NHWC layout.");
    }

    executeWinogradConv(task, ctx, output, desc.padding);
}

void GemmCoopMatConv2DKernel::queueExecute(
    InferencingTask& task,
    EvalContext& ctx,
    TensorView output)
{
    if (!context->isTensorCoreEnabled())
        throw KernelValidationException("GemmCoopMatConv2DKernel requires tensor cores enabled.");

    validateTensorElementType(output, "output", storageElementType, "Conv2D");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(
            ctx.getBufferInput(bufferNode->sequenceNumber),
            "input",
            desc.elementType,
            "Conv2D");

    auto inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("GemmCoopMatConv2DKernel: Input shape must be rank-4.");

    int batchSize = inputShape[0];
    int inputHeight = 0;
    int inputWidth = 0;
    int inputChannels = 0;
    if (desc.layout == TensorLayout::NHWC)
    {
        inputHeight = inputShape[1];
        inputWidth = inputShape[2];
        inputChannels = inputShape[3];
    }
    else
    {
        inputChannels = inputShape[1];
        inputHeight = inputShape[2];
        inputWidth = inputShape[3];
    }
    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("GemmCoopMatConv2DKernel: Input channel count mismatch.");

    int outputWidth = (inputWidth + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputHeight = (inputHeight + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;

    if (output.shape.getRank() != 4)
        throw ShapeMismatchException("GemmCoopMatConv2DKernel: Output shape must be rank-4.");
    if (desc.layout == TensorLayout::NHWC)
    {
        if (output.shape[0] != batchSize || output.shape[1] != outputHeight ||
            output.shape[2] != outputWidth || output.shape[3] != desc.outChannels)
        {
            throw ShapeMismatchException(
                "GemmCoopMatConv2DKernel: Output shape mismatch for NHWC layout.");
        }
    }
    else
    {
        if (output.shape[0] != batchSize || output.shape[1] != desc.outChannels ||
            output.shape[2] != outputHeight || output.shape[3] != outputWidth)
        {
            throw ShapeMismatchException(
                "GemmCoopMatConv2DKernel: Output shape mismatch for NCHW layout.");
        }
    }

    if (!weightsPackedTensorCm)
        throw WeightNotExistException("GemmCoopMatConv2DKernel: packed weights are missing.");
    if (!gemmCoopMatPipeline)
        throw WeightNotExistException("GemmCoopMatConv2DKernel: pipeline is not available.");

    executeGemmCoopMat(task, ctx, output);
}

// ============================================================================
// GEMM-style tiled convolution with register blocking
// ============================================================================
// Uses shared memory for both weights and input for maximum data reuse.
// Register blocking: each thread computes THREAD_OH x THREAD_OW x TILE_OC outputs.
// Tile parameters are stored in gemmConfig and used at dispatch time.

void GemmConv2DKernel::executeGemmConv(
    InferencingTask& task,
    EvalContext& ctx,
    TensorView output,
    int padding)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "Conv2D");

    // Get input shape from the input expression
    Shape inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("GemmConv2DKernel: Input shape must be [B, H, W, C].");

    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int inputChannels = inputShape[3];

    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("GemmConv2DKernel: Input channel count mismatch.");

    // Compute output dimensions
    int outputHeight = (inputHeight + padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputWidth = (inputWidth + padding * 2 - desc.kernelSize) / desc.stride + 1;

    // Pack parameters (ConvolutionParams struct)
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input/output expressions and sink
    // Set kernelOutputShape for outputExpr to resolve kernelOutput() shape
    ctx.kernelOutputShape = Shape(batchSize, outputHeight, outputWidth, desc.outChannels);
    inputProgram.pack(writer, ctx);
    outputProgram.pack(writer, ctx);

    SinkExprEvalContext sinkContext;
    sinkContext.outputBuffer = output;
    sinkContext.logicalShape = Shape(batchSize, outputHeight, outputWidth, desc.outChannels);
    desc.sinkExpr.node->pack(writer, sinkContext);

    // Pack weight/bias pointers
    // For `gemmConvolution_v2`, `ConvolutionParams.weights` is interpreted as the packed v2 weights
    // buffer.
    if (!weightsPackedTensorV2)
        throw WeightNotExistException(
            "GemmConv2DKernel: gemmConvolution_v2 selected but weights are missing.");
    writer.writePointer(weightsPackedTensorV2->getView().getDeviceAddress());
    writer.writePointer(biasesTensor->getView().getDeviceAddress()); // bias
    // Pack dimension parameters
    writer.write<int>(inputWidth);
    writer.write<int>(inputHeight);
    writer.write<int>(outputWidth);
    writer.write<int>(outputHeight);
    writer.write<int>(padding);
    writer.write<int>(batchSize);
    writer.endStruct();

    // Select pipeline and tile sizes.
    bool useSmallSpatialPipeline = (outputWidth <= 8 && outputHeight <= 8);

    const GemmTileConfig& config = useSmallSpatialPipeline ? gemmSmallSpatialConfig : gemmConfig;
    int tileOH = config.tileOH;
    int tileOW = config.tileOW;
    int tileOC = config.tileOC;

    auto& pipeline = useSmallSpatialPipeline ? gemmSmallSpatialPipeline : gemmPipeline;

    uint32_t tgx = 0;
    uint32_t tgy = 0;
    uint32_t tgz = 0;

    // Dispatch: tile sizes from selected config
    int numOCTiles = (desc.outChannels + tileOC - 1) / tileOC;
    tgx = (outputWidth + tileOW - 1) / tileOW;
    tgy = (outputHeight + tileOH - 1) / tileOH;
    tgz = batchSize * numOCTiles;

    const char* labelOverride = nullptr;
    String label;
    if (task.context->isCollectingPerfMeasurements())
    {
        label =
            (StringBuilder() << "gemmConvolution_v2"
                             << " OHxOW=" << outputHeight << "x" << outputWidth
                             << " in=" << desc.inChannels << " out=" << desc.outChannels << " k="
                             << desc.kernelSize << " s=" << desc.stride << " tile=" << tileOH << "x"
                             << tileOW << " oc=" << tileOC << " ic=" << config.tileIC
                             << " th=" << config.threadOH << " tw=" << config.threadOW
                             << " T=" << getSlangElementTypeName(desc.elementType));
        labelOverride = label.getBuffer();
    }

    task.dispatchKernel(pipeline, tgx, tgy, tgz, paramData, labelOverride);
}

void GemmCoopMatConv2DKernel::executeGemmCoopMat(
    InferencingTask& task,
    EvalContext& ctx,
    TensorView output)
{
    if ((desc.elementType != ElementType::Float16 && desc.elementType != ElementType::BFloat16) ||
        !context->isTensorCoreEnabled())
        throw TypeMismatchException(
            "GemmCoopMatConv2DKernel: requires Float16 or BFloat16 and tensor cores enabled.");

    // Get input shape from the input expression
    Shape inputShape = inputProgram.resolveShape(ctx);
    if (inputShape.getRank() != 4)
        throw ShapeMismatchException("GemmCoopMatConv2DKernel: Input shape must be rank-4.");

    int batchSize = inputShape[0];
    int inputHeight = 0;
    int inputWidth = 0;
    int inputChannels = 0;
    if (desc.layout == TensorLayout::NHWC)
    {
        inputHeight = inputShape[1];
        inputWidth = inputShape[2];
        inputChannels = inputShape[3];
    }
    else
    {
        inputChannels = inputShape[1];
        inputHeight = inputShape[2];
        inputWidth = inputShape[3];
    }
    if (inputChannels != desc.inChannels)
        throw ShapeMismatchException("GemmCoopMatConv2DKernel: Input channel count mismatch.");

    int outputHeight = (inputHeight + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputWidth = (inputWidth + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;

    // Pack parameters (Conv2dCmParams struct)
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input/output expressions and sink.
    Shape kernelOutputShape = (desc.layout == TensorLayout::NCHW)
                                  ? Shape(batchSize, desc.outChannels, outputHeight, outputWidth)
                                  : Shape(batchSize, outputHeight, outputWidth, desc.outChannels);
    ctx.kernelOutputShape = kernelOutputShape;
    inputProgram.pack(writer, ctx);
    outputProgram.pack(writer, ctx);

    SinkExprEvalContext sinkContext;
    sinkContext.outputBuffer = output;
    sinkContext.logicalShape = kernelOutputShape;
    desc.sinkExpr.node->pack(writer, sinkContext);

    // Pack weight/bias pointers
    if (!weightsPackedTensorCm)
        throw WeightNotExistException("GemmCoopMatConv2DKernel: packed weights are missing.");
    rhi::DeviceAddress knlAddr = weightsPackedTensorCm->getView().getDeviceAddress();
    writer.writePointer(rhi::DeviceAddress(0)); // dst_data (unused with ISink)
    writer.writePointer(knlAddr);               // knl_data
    writer.writePointer(rhi::DeviceAddress(0)); // src_data (unused with IExpr)

    // Pack dimension parameters (ggml-style)
    writer.write<uint32_t>((uint32_t)desc.outChannels);
    writer.write<uint32_t>((uint32_t)desc.inChannels);
    writer.write<uint32_t>((uint32_t)batchSize);
    writer.write<uint32_t>((uint32_t)inputWidth);
    writer.write<uint32_t>((uint32_t)inputHeight);
    writer.write<uint32_t>((uint32_t)outputWidth);
    writer.write<uint32_t>((uint32_t)outputHeight);

    uint32_t nb01 = 0, nb02 = 0, nb03 = 0;
    if (desc.layout == TensorLayout::NHWC)
    {
        nb01 = (uint32_t)desc.inChannels;
        nb02 = (uint32_t)(desc.kernelSize * desc.inChannels);
        nb03 = (uint32_t)(desc.kernelSize * desc.kernelSize * desc.inChannels);
    }
    else
    {
        nb01 = (uint32_t)desc.kernelSize;
        nb02 = (uint32_t)(desc.kernelSize * desc.kernelSize);
        nb03 = (uint32_t)(desc.inChannels * desc.kernelSize * desc.kernelSize);
    }
    writer.write<uint32_t>(nb01);
    writer.write<uint32_t>(nb02);
    writer.write<uint32_t>(nb03);

    uint32_t nb11 = 0, nb12 = 0, nb13 = 0;
    if (desc.layout == TensorLayout::NHWC)
    {
        nb11 = (uint32_t)desc.inChannels;
        nb12 = (uint32_t)(inputWidth * desc.inChannels);
        nb13 = (uint32_t)(inputHeight * inputWidth * desc.inChannels);
    }
    else
    {
        nb11 = (uint32_t)inputWidth;
        nb12 = (uint32_t)(inputHeight * inputWidth);
        nb13 = (uint32_t)(desc.inChannels * inputHeight * inputWidth);
    }
    writer.write<uint32_t>(nb11);
    writer.write<uint32_t>(nb12);
    writer.write<uint32_t>(nb13);

    uint32_t nb1 = 0, nb2 = 0, nb3 = 0;
    if (desc.layout == TensorLayout::NHWC)
    {
        nb1 = (uint32_t)desc.outChannels;
        nb2 = (uint32_t)(outputWidth * desc.outChannels);
        nb3 = (uint32_t)(outputHeight * outputWidth * desc.outChannels);
    }
    else
    {
        nb1 = (uint32_t)outputWidth;
        nb2 = (uint32_t)(outputHeight * outputWidth);
        nb3 = (uint32_t)(desc.outChannels * outputHeight * outputWidth);
    }
    writer.write<uint32_t>(nb1);
    writer.write<uint32_t>(nb2);
    writer.write<uint32_t>(nb3);

    // Pack fastdiv constants for output indexing
    uint32_t OWmp = 0, OWL = 0, OWOHmp = 0, OWOHL = 0;
    computeFastDiv((uint32_t)outputWidth, OWmp, OWL);
    computeFastDiv((uint32_t)(outputWidth * outputHeight), OWOHmp, OWOHL);
    writer.write<uint32_t>(OWmp);
    writer.write<uint32_t>(OWL);
    writer.write<uint32_t>(OWOHmp);
    writer.write<uint32_t>(OWOHL);
    writer.writePointer(biasesTensor->getView().getDeviceAddress()); // bias
    writer.endStruct();


    // Dispatch: match ggml_conv tiling (x = K blocks, y/z = NPQ blocks)
    uint32_t bsK = (uint32_t)tcConfig.tileOC;
    uint32_t bsNPQ = (uint32_t)(tcConfig.tileOH * tcConfig.tileOW);
    uint32_t numKBlocks = (desc.outChannels + bsK - 1) / bsK;
    uint32_t npq = (uint32_t)(batchSize * outputWidth * outputHeight);
    uint32_t numNPQBlocks = (npq + bsNPQ - 1) / bsNPQ;
    uint32_t groupY = std::min(numNPQBlocks, 512u);
    uint32_t groupZ = (numNPQBlocks + 512 - 1) / 512;

    auto pipeline = gemmCoopMatPipeline;
    if (!pipeline)
        throw WeightNotExistException("GemmCoopMatConv2DKernel: pipeline is not available.");
    const char* labelOverride = nullptr;
    String label;
    if (task.context->isCollectingPerfMeasurements())
    {
        label =
            (StringBuilder() << (desc.layout == TensorLayout::NCHW ? "conv2d_cm_nchw"
                                                                   : "conv2d_cm_nhwc")
                             << " OHxOW=" << outputHeight << "x" << outputWidth
                             << " in=" << desc.inChannels << " out=" << desc.outChannels
                             << " k=" << desc.kernelSize << " s=" << desc.stride
                             << " BS_K=" << tcConfig.tileOC << " BS_KR=" << tcConfig.tileK
                             << " BS_NPQ=" << (tcConfig.tileOH * tcConfig.tileOW));
        labelOverride = label.getBuffer();
    }

    task.dispatchKernel(pipeline, numKBlocks, groupY, groupZ, paramData, labelOverride);
}

// ============================================================================
// Winograd F(4x4, 3x3) Convolution
// ============================================================================
// Reduces multiplications from 9 to ~2.25 per output for 3x3 stride=1 convs.
// Requires pre-transformed weights (computed in transformWeightsToWinograd).

void WinogradConv2DKernel::executeWinogradConv(
    InferencingTask& task,
    EvalContext& ctx,
    TensorView output,
    int padding)
{
    // V/M intermediates are scratch allocations. We scope them to this enqueue window so
    // subsequent scratch allocations (from later enqueued kernels) can reuse memory safely.
    InferencingContext::ScratchScope scratchScope(task.context);

    auto inputShape = inputProgram.resolveShape(ctx);
    int batchSize = inputShape[0];
    int inputHeight = inputShape[1];
    int inputWidth = inputShape[2];
    int outputWidth = (inputWidth + padding * 2 - desc.kernelSize) / desc.stride + 1;
    int outputHeight = (inputHeight + padding * 2 - desc.kernelSize) / desc.stride + 1;

    // Set kernelOutputShape for outputExpr
    ctx.kernelOutputShape = Shape(batchSize, outputHeight, outputWidth, desc.outChannels);

    int icVecCount = desc.inChannels / 4;
    int icVecPairCount = (desc.inChannels + 7) / 8;
    int ocVecCount = desc.outChannels / 4;
    int numTilesH = (outputHeight + 3) / 4;
    int numTilesW = (outputWidth + 3) / 4;
    int numTiles = batchSize * numTilesH * numTilesW;

    const WinogradCmPipelineVariant* cmVariant = nullptr;
    bool useCmGemm = false;
    if (desc.elementType == ElementType::Float16 && context->isTensorCoreEnabled() &&
        winogradDomainGemmCmPipelines.getCount() > 0)
    {
        if (winogradCmVariantOverride >= 0 &&
            winogradCmVariantOverride < (int)winogradDomainGemmCmPipelines.getCount())
        {
            cmVariant = &winogradDomainGemmCmPipelines[(Index)winogradCmVariantOverride];
        }
        else
        {
            cmVariant = pickWinogradCmVariant(
                numTiles,
                desc.outChannels,
                desc.inChannels,
                winogradDomainGemmCmPipelines);
        }
        useCmGemm = (cmVariant && cmVariant->pipeline);
    }
    if (useCmGemm &&
        (!winogradInputPipelineCm || !winogradWeightsPackedTensor || !winogradWeightsPackedForCm))
        useCmGemm = false;

    // Winograd nonfused intermediates:
    // - V (default): 36 * icVecCount * numTiles float4/half4
    // - V (CM): 36 * icVecPairCount * numTiles half8
    // - M: 36 * ocVecCount * numTiles float4/half4
    size_t vScalarCount = 0;
    if (useCmGemm)
        vScalarCount = (size_t)36 * (size_t)icVecPairCount * (size_t)numTiles * 8;
    else
        vScalarCount = (size_t)36 * (size_t)icVecCount * (size_t)numTiles * 4;

    // Allocate intermediates as 1D buffers (we interpret the layout manually in shaders).
    size_t mVecCount = (size_t)36 * (size_t)ocVecCount * (size_t)numTiles;
    size_t mScalarCount = mVecCount * 4;

    if (vScalarCount > (size_t)INT_MAX || mScalarCount > (size_t)INT_MAX)
        throw KernelValidationException(
            "WinogradConv2DKernel: Winograd intermediate buffer is too large.");

    size_t vBytes = vScalarCount * getElementTypeSize(desc.elementType);
    size_t mBytes = mScalarCount * getElementTypeSize(desc.elementType);

    // Scratch intermediates (1D). Kernels interpret layouts manually.
    TensorView winogradV =
        task.context->allocScratchTensor(desc.elementType, Shape((int)vScalarCount), "winograd_V");
    TensorView winogradM =
        task.context->allocScratchTensor(desc.elementType, Shape((int)mScalarCount), "winograd_M");

    // Build parameter data for WinogradNonFusedParams struct (see `convolution.slang`)
    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack input/output expressions and sink
    inputProgram.pack(writer, ctx);
    outputProgram.pack(writer, ctx);

    SinkExprEvalContext sinkContext;
    sinkContext.outputBuffer = output;
    sinkContext.logicalShape = Shape(batchSize, outputHeight, outputWidth, desc.outChannels);
    desc.sinkExpr.node->pack(writer, sinkContext);

    writer.writePointer(
        winogradWeightsPackedTensor->getView().getDeviceAddress()); // weightsU (packed)
    writer.writePointer(
        biasesTensor->getView().getDeviceAddress());   // bias (padded to multiple of 4)
    writer.writePointer(winogradV.getDeviceAddress()); // V
    writer.writePointer(winogradM.getDeviceAddress()); // M
    writer.write<int>(inputWidth);
    writer.write<int>(inputHeight);
    writer.write<int>(outputWidth);
    writer.write<int>(outputHeight);
    writer.write<int>(padding);
    writer.write<int>(batchSize);
    writer.write<int>(numTilesH);
    writer.write<int>(numTilesW);
    writer.write<int>(numTiles);
    writer.endStruct();

    List<uint8_t> paramDataCm;
    if (useCmGemm)
    {
        ParameterWriter writerCm(paramDataCm, getLayoutRules(context->getDeviceType()));
        writerCm.beginStruct();
        writerCm.writePointer(winogradV.getDeviceAddress());
        writerCm.writePointer(winogradWeightsPackedTensor->getView().getDeviceAddress());
        writerCm.writePointer(winogradM.getDeviceAddress());
        writerCm.write<int>(numTiles);
        writerCm.write<int>(desc.inChannels);
        writerCm.write<int>(desc.outChannels);
        writerCm.endStruct();
    }

    // Dispatch nonfused Winograd pipeline.
    // Kernel 1: input -> V
    const bool doLabels = task.context->isCollectingPerfMeasurements();
    String label1, label2, label3;
    const char* l1 = nullptr;
    const char* l2 = nullptr;
    const char* l3 = nullptr;
    if (doLabels)
    {
        auto tName = getSlangElementTypeName(desc.elementType);
        label1 =
            (StringBuilder() << (useCmGemm ? "winogradInputTransformBlock16_cm"
                                           : "winogradInputTransformBlock16")
                             << " outHxW=" << outputHeight << "x" << outputWidth
                             << " in=" << desc.inChannels << " out=" << desc.outChannels
                             << " tiles=" << numTiles << " T=" << tName);
        if (useCmGemm)
        {
            label2 =
                (StringBuilder() << "winogradDomainGemmF43_cm"
                                 << " outHxW=" << outputHeight << "x" << outputWidth
                                 << " in=" << desc.inChannels << " out=" << desc.outChannels
                                 << " tiles=" << numTiles << " tile=" << cmVariant->tileM << "x"
                                 << cmVariant->tileN << " k=" << cmVariant->tileK
                                 << " wg=" << cmVariant->wgSize);
        }
        else
        {
            label2 =
                (StringBuilder() << "winogradDomainGemmF43"
                                 << " outHxW=" << outputHeight << "x" << outputWidth
                                 << " in=" << desc.inChannels << " out=" << desc.outChannels
                                 << " tiles=" << numTiles << " T=" << tName);
        }
        label3 =
            (StringBuilder() << "winogradOutputTransformBlock16"
                             << " outHxW=" << outputHeight << "x" << outputWidth
                             << " in=" << desc.inChannels << " out=" << desc.outChannels
                             << " tiles=" << numTiles << " T=" << tName);
        l1 = label1.getBuffer();
        l2 = label2.getBuffer();
        l3 = label3.getBuffer();
    }

    if (useCmGemm)
    {
        task.dispatchKernel(
            winogradInputPipelineCm,
            (uint32_t)((numTilesW + 3) / 4),
            (uint32_t)((numTilesH + 3) / 4),
            (uint32_t)batchSize * (uint32_t)icVecPairCount,
            paramData,
            l1);
    }
    else
    {
        task.dispatchKernel(
            winogradInputPipeline,
            (uint32_t)((numTilesW + 3) / 4),
            (uint32_t)((numTilesH + 3) / 4),
            (uint32_t)batchSize * (uint32_t)icVecCount,
            paramData,
            l1);
    }

    // Kernel 2: V + weightsU -> M
    if (useCmGemm)
    {
        uint32_t tileM = (uint32_t)cmVariant->tileM;
        uint32_t tileN = (uint32_t)cmVariant->tileN;
        task.dispatchKernel(
            cmVariant->pipeline,
            (uint32_t)((numTiles + (int)tileM - 1) / (int)tileM),
            (uint32_t)((desc.outChannels + (int)tileN - 1) / (int)tileN),
            36,
            paramDataCm,
            l2);
    }
    else
    {
        task.dispatchKernel(
            winogradDomainGemmPipeline,
            (uint32_t)((numTiles + 31) / 32),
            (uint32_t)((ocVecCount + 15) / 16),
            36,
            paramData,
            l2);
    }

    // Kernel 3: M -> output sink
    task.dispatchKernel(
        winogradOutputPipeline,
        (uint32_t)((numTilesW + 3) / 4),
        (uint32_t)((numTilesH + 3) / 4),
        (uint32_t)batchSize * (uint32_t)ocVecCount,
        paramData,
        l3);
}

static bool hasConcreteKernelParams(const Conv2DKernelDescInternal& desc)
{
    return desc.kernelSize > 0 && desc.stride > 0 && desc.inChannels > 0 && desc.outChannels > 0 &&
           desc.layout != TensorLayout::Unknown;
}

static TensorLayout inferLayoutFromShape(
    const Shape& inputShape,
    const Conv2DKernelDescInternal& desc)
{
    if (desc.layout != TensorLayout::Unknown)
        return desc.layout;
    if (inputShape.getRank() != 4)
        return TensorLayout::NHWC;
    if (desc.inChannels > 0)
    {
        if (inputShape[1] == desc.inChannels)
            return TensorLayout::NCHW;
        if (inputShape[3] == desc.inChannels)
            return TensorLayout::NHWC;
    }
    return TensorLayout::NHWC;
}

// getElementType() is implemented in Conv2DKernelImplBase

Conv2DKernel::Conv2DKernel(InferencingContext* context, Conv2DKernelDescInternal desc)
    : context(context), elementType(desc.elementType), baseDesc(desc)
{
    if (baseDesc.kernelSize <= 0)
        throw KernelValidationException("Conv2DKernel: kernelSize must be > 0.");
    if (baseDesc.inChannels <= 0)
        throw KernelValidationException("Conv2DKernel: inChannels must be > 0.");
    if (baseDesc.outChannels <= 0)
        throw KernelValidationException("Conv2DKernel: outChannels must be > 0.");
    if (baseDesc.stride <= 0)
        baseDesc.stride = 1;

    if (baseDesc.algorithm == ConvolutionAlgorithm::Auto && baseDesc.h > 0 && baseDesc.w > 0)
    {
        int outputWidth =
            (baseDesc.w + baseDesc.padding * 2 - baseDesc.kernelSize) / baseDesc.stride + 1;
        int outputHeight =
            (baseDesc.h + baseDesc.padding * 2 - baseDesc.kernelSize) / baseDesc.stride + 1;
        baseDesc.algorithm = resolveAlgorithm(baseDesc, outputWidth, outputHeight);
    }

    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(baseDesc.inputExpr, &globalRegCounter, 4);
    outputProgram = compileExprToOutputProgram(baseDesc.outputExpr, &globalRegCounter, 4);
    inputProgram.name = baseDesc.name + ".inputProgram";
    outputProgram.name = baseDesc.name + ".outputProgram";

    if (baseDesc.algorithm != ConvolutionAlgorithm::Auto && hasConcreteKernelParams(baseDesc))
    {
        getOrCreateKernel(baseDesc);
    }
}

void Conv2DKernel::queueExecuteImpl(InferencingTask& task, EvalContext& evalCtx, TensorView output)
{
    Conv2DKernelDescInternal desc = resolveDescForExecution(evalCtx, baseDesc.algorithm);
    auto kernel = getOrCreateKernel(desc);
    materializePendingWeights(kernel.get());
    kernel->queueExecute(task, evalCtx, output);
}

Conv2DKernelDescInternal Conv2DKernel::resolveDescForExecution(
    const EvalContext& ctx,
    ConvolutionAlgorithm algorithmOverride) const
{
    Conv2DKernelDescInternal desc = baseDesc;
    if (desc.kernelSize == 0 || desc.stride == 0 || desc.inChannels == 0 || desc.outChannels == 0)
        throw KernelValidationException("Conv2DKernel: missing kernel parameters.");
    if (desc.inputExpr.node)
    {
        Shape inputShape = desc.inputExpr.node->resolveShape(ctx);
        desc.layout = inferLayoutFromShape(inputShape, desc);
        int actualN = inputShape[0];
        int actualH = (desc.layout == TensorLayout::NHWC) ? inputShape[1] : inputShape[2];
        int actualW = (desc.layout == TensorLayout::NHWC) ? inputShape[2] : inputShape[3];
        if (desc.n != 0 && desc.n != actualN)
            throw KernelValidationException("Conv2DKernel: inputExpr batch size mismatch.");
        if (desc.h != 0 && desc.h != actualH)
            throw KernelValidationException("Conv2DKernel: inputExpr height mismatch.");
        if (desc.w != 0 && desc.w != actualW)
            throw KernelValidationException("Conv2DKernel: inputExpr width mismatch.");
        desc.n = (desc.n == 0) ? actualN : desc.n;
        desc.h = (desc.h == 0) ? actualH : desc.h;
        desc.w = (desc.w == 0) ? actualW : desc.w;
    }
    if (desc.algorithm == ConvolutionAlgorithm::Auto &&
        algorithmOverride != ConvolutionAlgorithm::Auto)
        desc.algorithm = algorithmOverride;
    if (desc.algorithm == ConvolutionAlgorithm::Auto && desc.h > 0 && desc.w > 0)
    {
        int outputWidth = (desc.w + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
        int outputHeight = (desc.h + desc.padding * 2 - desc.kernelSize) / desc.stride + 1;
        desc.algorithm = resolveAlgorithm(desc, outputWidth, outputHeight);
    }
    return desc;
}

ConvolutionAlgorithm Conv2DKernel::resolveAlgorithm(
    const Conv2DKernelDescInternal& desc,
    int outputWidth,
    int outputHeight) const
{
    if (desc.algorithm != ConvolutionAlgorithm::Auto)
        return desc.algorithm;
    bool channelAligned = ((desc.inChannels & 3) == 0) && ((desc.outChannels & 3) == 0);
    bool floatLike =
        (desc.elementType == ElementType::Float32) || (desc.elementType == ElementType::Float16);
    bool linearEligible = (desc.layout == TensorLayout::NHWC) && (desc.kernelSize == 1) &&
                          (desc.stride == 1) && (desc.padding == 0) && floatLike;
    bool winogradEligible = (desc.layout == TensorLayout::NHWC) && (desc.kernelSize == 3) &&
                            (desc.stride == 1) && (desc.padding == 1) && channelAligned &&
                            floatLike;
    bool highChannelCount = (desc.inChannels > 128) || (desc.outChannels > 128);
    bool smallSpatial = (outputWidth <= 32) && (outputHeight <= 32);
    bool coopMatAllowed =
        (desc.elementType == ElementType::Float16 || desc.elementType == ElementType::BFloat16) &&
        context->isTensorCoreEnabled() && !desc.disableCoopMat;
    ConvolutionAlgorithm gemmAlgorithm =
        coopMatAllowed ? ConvolutionAlgorithm::GemmCoopMat : ConvolutionAlgorithm::Gemm;
    if (linearEligible)
        return ConvolutionAlgorithm::Linear;
    return (winogradEligible && highChannelCount && smallSpatial) ? ConvolutionAlgorithm::Winograd
                                                                  : gemmAlgorithm;
}

RefPtr<Conv2DKernelImplBase> Conv2DKernel::getOrCreateKernel(const Conv2DKernelDescInternal& desc)
{
    if (auto found = kernelCache.tryGetValue(desc))
        return *found;

    TensorLayout layout = (desc.layout == TensorLayout::Unknown) ? TensorLayout::NHWC : desc.layout;
    RefPtr<Conv2DKernelImplBase> kernel;
    switch (desc.algorithm)
    {
    case ConvolutionAlgorithm::Winograd:
        if (layout != TensorLayout::NHWC)
            throw KernelValidationException("Conv2DKernel: Winograd requires NHWC layout.");
        kernel = new WinogradConv2DKernel(context, elementType, desc);
        break;
    case ConvolutionAlgorithm::GemmCoopMat:
        kernel = new GemmCoopMatConv2DKernel(context, elementType, desc);
        break;
    case ConvolutionAlgorithm::Gemm:
        kernel = new GemmConv2DKernel(context, elementType, desc);
        break;
    case ConvolutionAlgorithm::Linear:
        kernel = new LinearConv2DKernel(context, elementType, desc);
        break;
    case ConvolutionAlgorithm::Auto:
    default:
        throw KernelValidationException(
            "Conv2DKernel: algorithm must be resolved before kernel creation.");
    }

    kernelCache.add(desc, kernel);
    return kernel;
}

void Conv2DKernel::materializePendingWeights(Conv2DKernelImplBase* kernel)
{
    if (!pendingWeights || !kernel)
        return;
    const WeightData* biasPtr = pendingBiases ? &pendingBiases : nullptr;
    kernel->loadParams(pendingWeights, biasPtr, pendingLayout);
    pendingWeights = WeightData();
    pendingBiases = WeightData();
}

// ============================================================================
// IKernel overrides
// ============================================================================

static const ParameterInfo kConv2DParams[] = {
    {ParameterName::Weight, true, ".weight"},
    {ParameterName::Bias, false, ".bias"},
};
static const uint32_t kConv2DParamCount = sizeof(kConv2DParams) / sizeof(kConv2DParams[0]);

SlangResult Conv2DKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount =
        mergeSlotCount(countProgramInputSlots(inputProgram), countProgramInputSlots(outputProgram));
    return SLANG_OK;
}

SlangResult Conv2DKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = mergeSlotCount(
        countProgramUniformConstantSlots(inputProgram),
        countProgramUniformConstantSlots(outputProgram));
    return SLANG_OK;
}

SlangResult Conv2DKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = kConv2DParamCount;
    return SLANG_OK;
}

SlangResult Conv2DKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    if (index >= kConv2DParamCount)
        return SLANG_E_INVALID_ARG;
    *outInfo = kConv2DParams[index];
    return SLANG_OK;
}

SlangResult Conv2DKernel::loadParams(
    IWeightFile* file,
    const WeightBinding* bindings,
    uint32_t bindingCount)
{
    if (!file || !bindings)
        return SLANG_E_INVALID_ARG;
    try
    {
        String error;
        SLANG_RETURN_ON_FAIL(validateBindingRoles(
            bindings,
            bindingCount,
            kConv2DParams,
            kConv2DParamCount,
            "Conv2DKernel",
            error));

        const char* weightName = findBinding(bindings, bindingCount, ParameterName::Weight);
        const char* biasName = findBinding(bindings, bindingCount, ParameterName::Bias);
        if (!weightName)
            return SLANG_E_INVALID_ARG;

        auto* reader = getReader(file);
        UnownedStringSlice wSlice(weightName);
        UnownedStringSlice bSlice = biasName ? UnownedStringSlice(biasName) : UnownedStringSlice();

        WeightData weights;
        WeightData biases;
        bool hasBias = false;
        SLANG_RETURN_ON_FAIL(
            readConv2dParamsFromSafeTensors(*reader, wSlice, bSlice, weights, biases, hasBias));

        pendingWeights = weights;
        pendingWeights.ensureOwned();
        if (hasBias)
        {
            pendingBiases = biases;
            pendingBiases.ensureOwned();
        }
        pendingLayout = WeightLayout::OIKK;

        if (baseDesc.algorithm != ConvolutionAlgorithm::Auto && hasConcreteKernelParams(baseDesc))
        {
            auto kernel = getOrCreateKernel(baseDesc);
            materializePendingWeights(kernel.get());
        }

        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        setLastError(context, e.what());
        return SLANG_FAIL;
    }
}

SlangResult Conv2DKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output)
        return SLANG_E_INVALID_ARG;
    try
    {
        EvalContext ctx;
        ctx.bufferInputs = ConstArrayView<TensorView>(inputs, inputCount);
        ctx.uniformConstants = ConstArrayView<float>(uniformConstants, uniformConstantCount);
        queueExecuteImpl(*asTask(task), ctx, *output);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        setLastError(context, e.what());
        return SLANG_FAIL;
    }
}

} // namespace mlkl
