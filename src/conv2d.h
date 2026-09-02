// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "elementwise.h"
#include "slang-hash.h"

namespace mlkl
{

// ConvolutionAlgorithm and TensorLayout are defined in <mlkl/mlkl-com.h>.

enum class WeightLayout
{
    IKKO, // [in, ky, kx, out]
    OIKK  // [out, in, ky, kx]
};

struct Conv2DKernelDescInternal
{
    // 0 means "auto/unknown"
    int kernelSize = 0;
    int stride = 0;
    int padding = 0;
    int inChannels = 0;
    int outChannels = 0;
    int n = 0;
    int h = 0;
    int w = 0;

    bool disableCoopMat = false;
    ConvolutionAlgorithm algorithm = ConvolutionAlgorithm::Auto;
    TensorLayout layout = TensorLayout::Unknown;
    ElementType elementType = ElementType::Float32;

    ExprImpl outputExpr = kernelOutput();
    ExprImpl inputExpr;
    SinkExprImpl sinkExpr = bufferSink();
    String name = "conv2d";

    Conv2DKernelDescInternal& withKernelSize(int v)
    {
        kernelSize = v;
        return *this;
    }
    Conv2DKernelDescInternal& withStride(int v)
    {
        stride = v;
        return *this;
    }
    Conv2DKernelDescInternal& withPadding(int v)
    {
        padding = v;
        return *this;
    }
    Conv2DKernelDescInternal& withChannels(int inCh, int outCh)
    {
        inChannels = inCh;
        outChannels = outCh;
        return *this;
    }
    Conv2DKernelDescInternal& withInputShape(int nVal, int hVal, int wVal)
    {
        n = nVal;
        h = hVal;
        w = wVal;
        return *this;
    }
    Conv2DKernelDescInternal& withAlgorithm(ConvolutionAlgorithm algo)
    {
        algorithm = algo;
        return *this;
    }
    Conv2DKernelDescInternal& withElementType(ElementType elemType)
    {
        elementType = elemType;
        return *this;
    }
    Conv2DKernelDescInternal& withLayout(TensorLayout v)
    {
        layout = v;
        return *this;
    }
    Conv2DKernelDescInternal& disableTensorCore(bool disable = true)
    {
        disableCoopMat = disable;
        return *this;
    }
    Conv2DKernelDescInternal& withExpressions(ExprImpl inExpr, ExprImpl outExpr, SinkExprImpl sink)
    {
        inputExpr = inExpr;
        outputExpr = outExpr;
        sinkExpr = sink;
        return *this;
    }
    Conv2DKernelDescInternal& withName(String nVal)
    {
        name = nVal;
        return *this;
    }

    HashCode getHashCode() const
    {
        HashCode sinkHash = (HashCode)(intptr_t)(sinkExpr.node.get());
        return Slang::combineHash(
            Slang::getHashCode(kernelSize),
            Slang::getHashCode(stride),
            Slang::getHashCode(padding),
            Slang::getHashCode(inChannels),
            Slang::getHashCode(outChannels),
            Slang::getHashCode(n),
            Slang::getHashCode(h),
            Slang::getHashCode(w),
            Slang::getHashCode((int)disableCoopMat),
            Slang::getHashCode((int)algorithm),
            Slang::getHashCode((int)layout),
            Slang::getHashCode((int)elementType),
            inputExpr.getHashCode(),
            outputExpr.getHashCode(),
            sinkHash);
    }

    bool operator==(const Conv2DKernelDescInternal& other) const
    {
        return kernelSize == other.kernelSize && stride == other.stride &&
               padding == other.padding && inChannels == other.inChannels &&
               outChannels == other.outChannels && n == other.n && h == other.h && w == other.w &&
               disableCoopMat == other.disableCoopMat && algorithm == other.algorithm &&
               layout == other.layout && elementType == other.elementType &&
               inputExpr == other.inputExpr && outputExpr == other.outputExpr &&
               sinkExpr.node == other.sinkExpr.node;
    }
};

// GEMM convolution tile configuration for tuning/experimentation
struct GemmTileConfig
{
    int tileOH = 16;  // Output spatial tile height
    int tileOW = 16;  // Output spatial tile width
    int tileOC = 16;  // Output channels per block
    int tileIC = 8;   // Input channels per K-iteration
    int threadOH = 1; // Spatial rows per thread (register blocking)
    int threadOW = 1; // Spatial cols per thread (register blocking)

    // Default configuration (current best for general case)
    static GemmTileConfig defaultConfig() { return GemmTileConfig{}; }

    // Configuration name for logging
    String getName() const
    {
        StringBuilder sb;
        sb << "OH" << tileOH << "_OW" << tileOW << "_OC" << tileOC << "_IC" << tileIC;
        return sb.produceString();
    }

    // Compute thread block size
    int getBlockSize() const { return (tileOW / threadOW) * (tileOH / threadOH); }
};

// CoopMat tuning parameters for tensor-core conv.
// Note: CoopMat shapes are constrained by backend support.
// Common shapes (m16n16k16, m8n32k16, m32n8k16) require:
//   M = tileOH * tileOW, N = tileOC, K = tileK
struct CoopMatTcConfig
{
    int tileOH = 8;    // M = tileOH * tileOW (ggml conv2d_mm default: 128)
    int tileOW = 16;   // M = tileOH * tileOW
    int tileOC = 128;  // N (BS_K)
    int tileK = 16;    // K (BS_CRS)
    int subgroups = 8; // Warps per CTA (WG_SIZE = 256)

    static CoopMatTcConfig defaultConfig() { return CoopMatTcConfig{}; }

    String getName() const
    {
        StringBuilder sb;
        sb << "M" << (tileOH * tileOW) << "_N" << tileOC << "_K" << tileK << "_SG" << subgroups;
        return sb.produceString();
    }
};

// Base class with common functionality for all conv2d kernel implementations
class Conv2DKernelImplBase : public RefObject
{
public:
    Conv2DKernelImplBase(
        InferencingContext* context,
        ElementType elementType,
        const Conv2DKernelDescInternal& desc);

    ElementType getElementType() const { return desc.elementType; }
    virtual SlangResult loadParams(
        const WeightData& weights,
        const WeightData* biases,
        WeightLayout layout) = 0;
    virtual void queueExecute(InferencingTask& task, EvalContext& evalCtx, TensorView output) = 0;

public:
    InferencingContext* context = nullptr;
    ProgramNode inputProgram;
    ProgramNode outputProgram;
    Conv2DKernelDescInternal desc;
    ElementType storageElementType = ElementType::Unknown;
    RefPtr<TensorImpl> biasesTensor;
};

class WinogradConv2DKernel : public Conv2DKernelImplBase
{
public:
    struct WinogradCmPipelineVariant
    {
        int tileM;
        int tileN;
        int tileK;
        int wgSize;
        ComPtr<rhi::IComputePipeline> pipeline;
    };

    WinogradConv2DKernel(
        InferencingContext* context,
        ElementType elementType,
        const Conv2DKernelDescInternal& desc);

    int getWinogradCmVariantCount() const;
    const WinogradCmPipelineVariant* getWinogradCmVariant(int index) const;
    void setWinogradCmVariantOverride(int index);

    SlangResult loadParams(const WeightData& weights, const WeightData* biases, WeightLayout layout)
        override;
    void queueExecute(InferencingTask& task, EvalContext& evalCtx, TensorView output) override;

private:
    ComPtr<rhi::IComputePipeline> winogradInputPipeline;
    ComPtr<rhi::IComputePipeline> winogradInputPipelineCm;
    ComPtr<rhi::IComputePipeline> winogradDomainGemmPipeline;
    ComPtr<rhi::IComputePipeline> winogradOutputPipeline;
    List<WinogradCmPipelineVariant> winogradDomainGemmCmPipelines;
    int winogradCmVariantOverride = -1;
    RefPtr<TensorImpl> winogradWeightsPackedTensor;
    bool winogradWeightsPackedForCm = false;

    void createWinogradPipelines();
    void executeWinogradConv(
        InferencingTask& task,
        EvalContext& ctx,
        TensorView output,
        int padding);
};

class GemmConv2DKernel : public Conv2DKernelImplBase
{
public:
    GemmConv2DKernel(
        InferencingContext* context,
        ElementType elementType,
        const Conv2DKernelDescInternal& desc);

    SlangResult loadParams(const WeightData& weights, const WeightData* biases, WeightLayout layout)
        override;
    void queueExecute(InferencingTask& task, EvalContext& evalCtx, TensorView output) override;

private:
    GemmTileConfig gemmConfig;
    GemmTileConfig gemmSmallSpatialConfig;
    ComPtr<rhi::IComputePipeline> gemmPipeline;
    ComPtr<rhi::IComputePipeline> gemmSmallSpatialPipeline;
    RefPtr<TensorImpl> weightsPackedTensorV2;

    ComPtr<rhi::IComputePipeline> createGemmPipelineWithConfig(const GemmTileConfig& config);
    void executeGemmConv(InferencingTask& task, EvalContext& ctx, TensorView output, int padding);
};

class GemmCoopMatConv2DKernel : public Conv2DKernelImplBase
{
public:
    GemmCoopMatConv2DKernel(
        InferencingContext* context,
        ElementType elementType,
        const Conv2DKernelDescInternal& desc);

    SlangResult loadParams(const WeightData& weights, const WeightData* biases, WeightLayout layout)
        override;
    void queueExecute(InferencingTask& task, EvalContext& evalCtx, TensorView output) override;

private:
    CoopMatTcConfig tcConfig;
    ComPtr<rhi::IComputePipeline> gemmCoopMatPipeline;
    RefPtr<TensorImpl> weightsPackedTensorCm;

    ComPtr<rhi::IComputePipeline> createGemmCoopMatPipeline();
    void executeGemmCoopMat(InferencingTask& task, EvalContext& ctx, TensorView output);
};

class LinearKernel;

class LinearConv2DKernel : public Conv2DKernelImplBase
{
public:
    LinearConv2DKernel(
        InferencingContext* context,
        ElementType elementType,
        const Conv2DKernelDescInternal& desc);

    SlangResult loadParams(const WeightData& weights, const WeightData* biases, WeightLayout layout)
        override;
    void queueExecute(InferencingTask& task, EvalContext& evalCtx, TensorView output) override;

private:
    RefPtr<LinearKernel> linearKernel;
    RefPtr<TensorImpl> weightsTensor;
    ExprImpl inputShapeExpr;
    ExprImpl outputShapeExpr;
};

class Conv2DKernel : public KernelBase
{
public:
    Conv2DKernel(InferencingContext* context, Conv2DKernelDescInternal desc);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterInfo(uint32_t index, ParameterInfo* outInfo) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadParams(
        IWeightFile* file, const WeightBinding* bindings, uint32_t bindingCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task, const TensorView* output, const TensorView* inputs,
        uint32_t inputCount, const float* uniformConstants,
        uint32_t uniformConstantCount, const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }

private:
    void queueExecuteImpl(InferencingTask& task, EvalContext& evalCtx, TensorView output);

    Conv2DKernelDescInternal resolveDescForExecution(
        const EvalContext& ctx,
        ConvolutionAlgorithm algorithmOverride) const;
    ConvolutionAlgorithm resolveAlgorithm(
        const Conv2DKernelDescInternal& desc,
        int outputWidth,
        int outputHeight) const;
    RefPtr<Conv2DKernelImplBase> getOrCreateKernel(const Conv2DKernelDescInternal& desc);
    void materializePendingWeights(Conv2DKernelImplBase* kernel);

    InferencingContext* context = nullptr;
    ElementType elementType = ElementType::Float32;
    Conv2DKernelDescInternal baseDesc;

public:
    WeightData pendingWeights;
    WeightData pendingBiases;
    WeightLayout pendingLayout = WeightLayout::IKKO;

private:
    ProgramNode inputProgram;
    ProgramNode outputProgram;
    Dictionary<Conv2DKernelDescInternal, RefPtr<Conv2DKernelImplBase>> kernelCache;
};

} // namespace mlkl
