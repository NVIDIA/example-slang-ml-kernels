// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file mlkl-com.h
/// @brief MLKL COM DLL public interface.
///
/// This header defines the COM-based interface for the MLKL kernel library.
/// It depends only on slang.h and slang-rhi.h.
///
/// @par Object Lifetime
///
/// All objects created by an IContext must be released BEFORE the context
/// itself is released. Releasing the context while any child object is
/// still alive is undefined behavior.
///
/// Release all ITask, IKernel, ITensor, IExprNode, and ISinkNode objects
/// in any order, then release the IContext last.
///
/// IWeightFile objects may be released as soon as all loadParams() calls
/// that use them have returned. They do not need to outlive the kernels.
///
/// Scratch TensorViews (returned by allocScratchTensor) do not need
/// explicit release -- they are invalidated by popAllocScope() or
/// context destruction. Do not use a scratch TensorView after its
/// enclosing scope has been popped.

#pragma once

#include <slang.h>
#include <slang-rhi.h>

#ifdef MLKL_DYNAMIC
#   ifdef MLKL_EXPORT
#       define MLKL_API SLANG_DLL_EXPORT
#   elif defined(_MSC_VER)
#       define MLKL_API __declspec(dllimport)
#   else
#       define MLKL_API
#   endif
#else
#   define MLKL_API
#endif

namespace mlkl
{

// ============================================================================
// POD Types (single source of truth -- used by both public API and internals)
// ============================================================================

/// Element data type for tensors.
enum class ElementType : int32_t
{
    Unknown = 0,
    Float16,
    Float32,
    BFloat16,
    FloatE4M3,
    FloatE5M2,
    Int8,
    Int16,
    Int32,
    UInt8,
    UInt16,
    UInt32,
};

/// Returns the byte size of a single element of the given type.
inline size_t getElementTypeSize(ElementType t)
{
    switch (t)
    {
    case ElementType::Float32:
    case ElementType::Int32:
    case ElementType::UInt32:
        return 4;
    case ElementType::Float16:
    case ElementType::BFloat16:
    case ElementType::Int16:
    case ElementType::UInt16:
        return 2;
    case ElementType::Int8:
    case ElementType::UInt8:
    case ElementType::FloatE4M3:
    case ElementType::FloatE5M2:
        return 1;
    default:
        return 0;
    }
}

/// Tensor shape (up to 8 dimensions).
struct Shape
{
    int dims[8] = {};
    int rank = 0;

    Shape() = default;
    Shape(int d0) : dims{d0}, rank(1) {}
    Shape(int d0, int d1) : dims{d0, d1}, rank(2) {}
    Shape(int d0, int d1, int d2) : dims{d0, d1, d2}, rank(3) {}
    Shape(int d0, int d1, int d2, int d3) : dims{d0, d1, d2, d3}, rank(4) {}
    Shape(int d0, int d1, int d2, int d3, int d4) : dims{d0, d1, d2, d3, d4}, rank(5) {}
    Shape(int d0, int d1, int d2, int d3, int d4, int d5) : dims{d0, d1, d2, d3, d4, d5}, rank(6) {}
    Shape(int d0, int d1, int d2, int d3, int d4, int d5, int d6) : dims{d0, d1, d2, d3, d4, d5, d6}, rank(7) {}
    Shape(int d0, int d1, int d2, int d3, int d4, int d5, int d6, int d7)
        : dims{d0, d1, d2, d3, d4, d5, d6, d7}, rank(8) {}

    /// Construct from a pointer + count (for interop with array views).
    Shape(const int* d, int count)
    {
        rank = count < 8 ? count : 8;
        for (int i = 0; i < rank; i++)
            dims[i] = d[i];
    }


    bool isScalar() const { return rank == 0; }
    int getRank() const { return rank; }
    int operator[](int i) const { return dims[i]; }
    int& operator[](int i) { return dims[i]; }

    /// Pointer to the dims array.
    const int* data() const { return dims; }
    int* data() { return dims; }

    /// Total number of elements in the tensor.
    bool tryGetElementCount(size_t& outCount) const
    {
        if (rank < 0 || rank > 8)
            return false;
        if (isScalar())
        {
            outCount = 1;
            return true;
        }

        size_t n = 1;
        for (int i = 0; i < rank; i++)
        {
            if (dims[i] < 0)
                return false;

            size_t dim = (size_t)dims[i];
            if (dim == 0)
            {
                n = 0;
                continue;
            }
            if (n > (size_t)-1 / dim)
                return false;
            n *= dim;
        }

        outCount = n;
        return true;
    }

    size_t getElementCount() const
    {
        size_t n = 0;
        return tryGetElementCount(n) ? n : 0;
    }

    /// Returns the tail shape starting from the given dimension.
    Shape tail(int startDim) const
    {
        Shape result;
        for (int i = startDim; i < rank; ++i)
            result.dims[result.rank++] = dims[i];
        return result;
    }

    /// Returns the head shape up to the given dimension count.
    Shape head(int dimCount) const
    {
        Shape result;
        int n = dimCount < rank ? dimCount : rank;
        for (int i = 0; i < n; ++i)
            result.dims[result.rank++] = dims[i];
        return result;
    }

    bool operator==(const Shape& o) const
    {
        if (rank != o.rank)
            return false;
        for (int i = 0; i < rank; i++)
            if (dims[i] != o.dims[i])
                return false;
        return true;
    }
    bool operator!=(const Shape& o) const { return !(*this == o); }

    /// Two shapes are compatible if either is scalar or they are equal.
    bool isCompatibleWith(const Shape& o) const
    {
        if (isScalar() || o.isScalar())
            return true;
        return *this == o;
    }
};

/// Sub-allocation view into a GPU buffer.
/// Lightweight value type -- does not own the buffer.
struct BufferView
{
    rhi::IBuffer* buffer = nullptr;
    size_t offset = 0;
    size_t size = 0;

    BufferView() = default;
    BufferView(rhi::IBuffer* buf, size_t off, size_t sz)
        : buffer(buf), offset(off), size(sz)
    {
    }
    BufferView(rhi::IBuffer* buf)
        : buffer(buf), offset(0), size(buf ? buf->getDesc().size : 0)
    {
    }

    BufferView tail(size_t tailOffset) const
    {
        return BufferView(buffer, offset + tailOffset, size - tailOffset);
    }
    BufferView head(size_t headSize) const
    {
        return BufferView(buffer, offset, headSize);
    }
    BufferView firstHalf() const { return head(size / 2); }
    BufferView secondHalf() const { return tail(size / 2); }
    uint64_t getDeviceAddress() const { return buffer->getDeviceAddress() + offset; }
    explicit operator bool() const { return buffer != nullptr && size > 0; }
};

/// Lightweight view of a GPU tensor sub-allocation.
/// Value type -- copy freely, does not own the underlying buffer.
class TensorView
{
public:
    BufferView bufferView;
    ElementType elementType = ElementType::Float32;
    Shape shape = {};

    TensorView() = default;
    TensorView(BufferView bv, ElementType elementType, Shape shape)
        : bufferView(bv), elementType(elementType), shape(shape)
    {
    }

    operator bool() const { return bufferView.buffer != nullptr && bufferView.size > 0; }
    uint64_t getDeviceAddress() const { return bufferView.getDeviceAddress(); }
    size_t getElementSize() const { return getElementTypeSize(elementType); }
    size_t getBufferSize() const { return shape.getElementCount() * getElementSize(); }
    BufferView getBufferView() const { return bufferView; }

    TensorView reshape(const Shape& newShape) const
    {
        return TensorView(bufferView, elementType, newShape);
    }

    /// Slice along the first dimension.
    TensorView slice(int index, int count) const
    {
        size_t sliceElementCount = 1;
        for (int i = 1; i < shape.getRank(); i++)
            sliceElementCount *= shape.dims[i];
        size_t sliceSizeInBytes = sliceElementCount * getElementSize();

        BufferView slicedBV(bufferView.buffer,
                            bufferView.offset + index * sliceSizeInBytes,
                            count * sliceSizeInBytes);
        Shape newShape;
        newShape.dims[newShape.rank++] = count;
        for (int i = 1; i < shape.getRank(); i++)
            newShape.dims[newShape.rank++] = shape.dims[i];
        return TensorView(slicedBV, elementType, newShape);
    }

    /// Ensure the tensor has the given rank by prepending singleton dims.
    TensorView ensureRank(int targetRank) const
    {
        if (shape.getRank() >= targetRank)
            return *this;
        Shape newShape;
        int dimsToAdd = targetRank - shape.getRank();
        for (int i = 0; i < dimsToAdd; i++)
            newShape.dims[newShape.rank++] = 1;
        for (int i = 0; i < shape.getRank(); i++)
            newShape.dims[newShape.rank++] = shape.dims[i];
        return TensorView(bufferView, elementType, newShape);
    }

    /// Remove leading singleton dimensions.
    TensorView squeezeFront(int count = 1) const
    {
        Shape newShape;
        for (int i = count; i < shape.getRank(); i++)
            newShape.dims[newShape.rank++] = shape.dims[i];
        return TensorView(bufferView, elementType, newShape);
    }

    /// Offset by N elements along the last dimension.
    TensorView offsetLastDim(int dimOffset) const
    {
        TensorView result = *this;
        result.bufferView.offset += (size_t)dimOffset * getElementSize();
        return result;
    }
};

// ============================================================================
// Forward declarations
// ============================================================================

class IContext;
class IKernel;
class ITask;
class IExprNode;
class ISinkNode;
class ITensor;
class IWeightFile;

// ============================================================================
// Enums
// ============================================================================

/// Unary operations for expression nodes.
enum class UnaryOp : int32_t
{
    Neg,
    Exp,
    Log,
    Sin,
    Cos,
    Abs,
    Sqrt,
    Relu,
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
    Floor,
    Ceil,
    Rsqrt,
};

/// Binary operations for expression nodes.
enum class BinaryOp : int32_t
{
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Pow,
};

/// Supported weight file formats.
enum class WeightFileType : int32_t
{
    Safetensors = 0,
};

/// Convolution algorithm selection.
enum class ConvolutionAlgorithm : int32_t
{
    Auto,        ///< Heuristic selection.
    Gemm,        ///< GEMM-style tiled convolution.
    Winograd,    ///< Winograd F(4x4, 3x3) for 3x3 stride=1 convolutions.
    GemmCoopMat, ///< CoopMat tensor-core convolution.
    Linear,      ///< Linear 1x1 conv mapped to LinearKernel.
};

/// Tensor memory layout.
enum class TensorLayout : int32_t
{
    Unknown, ///< Layout not specified (auto-detect).
    NHWC,    ///< Batch, Height, Width, Channels.
    NCHW,    ///< Batch, Channels, Height, Width.
};

/// Discriminator for kernel types (used with createKernel).
enum class KernelType : int32_t
{
    Linear = 0,
    ParallelLinear,
    Elementwise,
    Conv2D,
    TransposedConv2D,
    FlashAttention,
    BatchGemm,
    Softmax,
    LayerNorm,
    RMSNorm,
    GroupNorm,
    Permute,
    SinusoidalEmbedding,
    Rope,
    TypeConversion,
};

/// Discriminator for dynamic parameter structs.
enum class DynParamType : uint32_t
{
    None = 0,
    Linear,
    FlashAttention,
    BatchGemm,
    Rope,
    SinusoidalEmbedding,
};

// ============================================================================
// Weight Loading Types
// ============================================================================

/// Well-known parameter roles for IKernel::loadParams() binding.
/// Each kernel documents which roles it accepts.
enum class ParameterName : int32_t
{
    Weight = 0,       ///< Primary weight tensor (linear, conv).
    Bias,             ///< Bias tensor (linear, conv).
    Gamma,            ///< Scale/gamma parameter (layer-norm, rms-norm, group-norm).
    Beta,             ///< Shift/beta parameter (layer-norm, group-norm).
    WeightScale,      ///< Per-tensor weight quantization scale (FP8 linear).
    BiasScale,        ///< Per-tensor bias quantization scale.
    InputScale,       ///< Input activation quantization scale (FP8 linear).
    OutputScale,      ///< Output activation quantization scale (FP8 linear).
};

/// Tensor metadata and data pointer returned by IWeightFile::getWeightInfo().
struct WeightInfo
{
    ElementType  elementType;  ///< Data type of the tensor.
    Shape        shape;        ///< Tensor dimensions.
    const void*  data;         ///< Read-only pointer to raw data (valid for IWeightFile lifetime).
    uint64_t     dataSize;     ///< Size of data in bytes.
};

/// Maps a kernel parameter role to a named tensor in an IWeightFile.
struct WeightBinding
{
    ParameterName role;        ///< Which kernel parameter to bind.
    const char*   tensorName;  ///< Tensor name in the weight file.
};

/// Maps a kernel parameter role to a GPU tensor view or scalar constant.
/// If view.bufferView.buffer is non-null, the kernel reads parameter data from
/// the GPU tensor view.  If it is null, the kernel uses constantValue instead
/// (useful for scalar parameters like FP8 quantization scales).
struct WeightTensorViewBinding
{
    ParameterName role;          ///< Which kernel parameter to bind.
    TensorView    view;          ///< GPU tensor view containing the parameter data.
    float         constantValue; ///< Scalar constant (used when view.bufferView.buffer == nullptr).
};

/// Metadata for a kernel parameter role, returned by IKernel::getParameterInfo().
struct ParameterInfo
{
    ParameterName role;            ///< e.g., Weight, Bias, Gamma, ...
    bool          required;        ///< true if loadParams fails without it.
    const char*   defaultSuffix;   ///< PyTorch naming suffix, e.g., ".weight", ".bias".
};

// ============================================================================
// Dynamic Parameter Structs
// ============================================================================

/// Common header for all dynamic parameter structs.
/// Every DynParam struct must begin with these two fields.
struct DynParamHeader
{
    DynParamType structType;  ///< Identifies the struct type.
    uint32_t     structSize;  ///< sizeof(ThisStruct) for versioning.
};

/// Per-call parameters for LinearKernel (when useScales = true).
struct LinearDynParams
{
    DynParamType structType  = DynParamType::Linear;
    uint32_t     structSize  = sizeof(LinearDynParams);
    float inputScale  = 1.0f;  ///< Pre-quantization input scale.
    float weightScale = 1.0f;  ///< Weight quantization scale.
    float outputScale = 1.0f;  ///< Post-dequantization output scale.
};

/// Per-call parameters for FlashAttentionKernel.
struct FlashAttentionDynParams
{
    DynParamType structType  = DynParamType::FlashAttention;
    uint32_t     structSize  = sizeof(FlashAttentionDynParams);
    uint32_t seqLenQ    = 0;      ///< Query sequence length.
    uint32_t seqLenKV   = 0;      ///< Key/Value sequence length.
    uint32_t numHeadsQ  = 0;      ///< Number of query heads.
    uint32_t numHeadsKV = 0;      ///< Number of KV heads (GQA when < numHeadsQ).
    uint32_t batchSize  = 1;      ///< Batch size.
    float    scale      = 0.0f;   ///< Softmax scale (0 = 1/sqrt(headDim)).
    bool     isCausal   = false;  ///< Enable causal masking.
};

/// Per-call parameters for BatchGemmKernel.
struct BatchGemmDynParams
{
    DynParamType structType  = DynParamType::BatchGemm;
    uint32_t     structSize  = sizeof(BatchGemmDynParams);
    float alpha = 1.0f;
    float beta  = 0.0f;
};

/// Per-call parameters for RopeKernel.
struct RopeDynParams
{
    DynParamType structType  = DynParamType::Rope;
    uint32_t     structSize  = sizeof(RopeDynParams);
    uint32_t seqLen        = 0;        ///< Sequence length.
    uint32_t startPos      = 0;        ///< Starting position offset (srcSeqOffset).
    uint32_t headDim       = 0;        ///< Head dimension.
    uint32_t numHeads      = 0;        ///< Number of heads.
    float    theta         = 10000.0f; ///< RoPE theta.
    uint32_t seqLenY       = 1;        ///< Y-axis sequence length (2D RoPE).
    uint32_t axisDim0      = 0;        ///< Multi-axis dimension 0.
    uint32_t axisDim1      = 0;        ///< Multi-axis dimension 1.
    uint32_t axisDim2      = 0;        ///< Multi-axis dimension 2.
    uint32_t axisDim3      = 0;        ///< Multi-axis dimension 3.
    bool     useInterleaved = false;   ///< Use interleaved RoPE layout.
    uint32_t srcSeqStride  = 0;        ///< Source sequence stride.
    float    coordScaleX   = 1.0f;     ///< Coordinate scale X (for scaled RoPE).
    float    coordScaleY   = 1.0f;     ///< Coordinate scale Y (for scaled RoPE).
    float    tCoord        = 0.0f;     ///< Temporal coordinate.
};

/// Per-call parameters for SinusoidalEmbeddingKernel.
struct SinusoidalEmbeddingDynParams
{
    DynParamType structType  = DynParamType::SinusoidalEmbedding;
    uint32_t     structSize  = sizeof(SinusoidalEmbeddingDynParams);
    float    timestep  = 0.0f;    ///< Timestep value for the embedding.
    uint32_t batchSize = 1;       ///< Batch size.
};

// ============================================================================
// Kernel Descriptor Structs
// ============================================================================

/// Descriptor for creating a LinearKernel.
struct LinearKernelDesc
{
    ElementType inputElementType  = ElementType::Float16;
    ElementType weightElementType = ElementType::Float16;
    IExprNode*  inputExpr  = nullptr;  ///< Input expression (e.g., silu(exprBuffer(0))).
    IExprNode*  outputExpr = nullptr;  ///< Epilogue fusion expr (nullptr = none).
    ISinkNode*  sinkExpr   = nullptr;  ///< Output sink (nullptr = contiguous).
    int32_t     inputVectorLength  = 0;
    int32_t     outputVectorLength = 0;
    int32_t     tileM = 0;  ///< 0 = auto-select.
    int32_t     tileN = 0;
    int32_t     tileK = 0;
    bool        useScales = false;  ///< Enable per-tensor quantization scales.
};

/// Descriptor for creating an ElementwiseKernel.
struct ElementwiseKernelDesc
{
    ElementType elementType = ElementType::Float16;
    IExprNode*  rootExpr    = nullptr;  ///< Root of the expression tree.
    int32_t     rank        = 0;        ///< Tensor rank.
    ISinkNode*  sinkExpr    = nullptr;  ///< Output sink (nullptr = contiguous).
};

/// Descriptor for creating a Conv2DKernel.
struct Conv2DKernelDesc
{
    ElementType          elementType  = ElementType::Float32;
    ConvolutionAlgorithm algorithm    = ConvolutionAlgorithm::Auto;
    TensorLayout         layout       = TensorLayout::Unknown;
    int32_t     kernelSize  = 0;      ///< Convolution kernel size (0 = auto).
    int32_t     stride      = 0;      ///< Stride (0 = auto).
    int32_t     padding     = 0;      ///< Padding.
    int32_t     inChannels  = 0;      ///< Input channels.
    int32_t     outChannels = 0;      ///< Output channels.
    int32_t     n           = 0;      ///< Batch size (0 = auto).
    int32_t     h           = 0;      ///< Input height (0 = auto).
    int32_t     w           = 0;      ///< Input width (0 = auto).
    bool        disableCoopMat = false; ///< Force-disable CoopMat path.
    IExprNode*  inputExpr   = nullptr; ///< Input expression (nullptr = default buffer).
    IExprNode*  outputExpr  = nullptr; ///< Epilogue fusion expression (nullptr = identity).
    ISinkNode*  sinkExpr    = nullptr; ///< Output sink (nullptr = contiguous).
};

/// Descriptor for creating a TransposedConv2DKernel.
struct TransposedConv2DKernelDesc
{
    ElementType elementType  = ElementType::Float32;
    int32_t     tileSize     = 16;     ///< Tile size for dispatch.
    int32_t     kernelSize   = 0;      ///< Convolution kernel size.
    int32_t     stride       = 0;      ///< Stride.
    int32_t     padding      = 0;      ///< Padding (reduces output spatial dims).
    int32_t     inChannels   = 0;      ///< Input channels.
    int32_t     outChannels  = 0;      ///< Output channels.
    IExprNode*  inputExpr    = nullptr; ///< Input expression (nullptr = default buffer).
    IExprNode*  outputExpr   = nullptr; ///< Epilogue fusion expression (nullptr = identity).
    ISinkNode*  sinkExpr     = nullptr; ///< Output sink (nullptr = contiguous).
};

/// Descriptor for creating a FlashAttentionKernel.
struct FlashAttentionKernelDesc
{
    ElementType elementType = ElementType::Float16;
    int32_t     headDim     = 0;
    int32_t     numHeads    = 0;
    bool        causal      = false;
    ISinkNode*  sinkExpr    = nullptr; ///< Output sink (e.g., permute {0,2,1,3}).
};

/// Descriptor for creating a BatchGemmKernel.
struct BatchGemmKernelDesc
{
    ElementType elementType = ElementType::Float16;
    int32_t     M = 0;
    int32_t     N = 0;
    int32_t     K = 0;
    bool        transposeB = false;
};

/// Descriptor for creating a SoftmaxKernel.
struct SoftmaxKernelDesc
{
    ElementType elementType = ElementType::Float16;
    int32_t     axis        = -1;
};

/// Descriptor for creating a LayerNormKernel.
struct LayerNormKernelDesc
{
    ElementType elementType = ElementType::Float16;
    IExprNode*  inputExpr   = nullptr;
    ISinkNode*  sinkExpr    = nullptr;
    int32_t     normDim     = 0;
    float       epsilon     = 1e-5f;
};

/// Descriptor for creating an RMSNormKernel.
struct RMSNormKernelDesc
{
    ElementType elementType = ElementType::Float16;
    IExprNode*  inputExpr   = nullptr;
    ISinkNode*  sinkExpr    = nullptr;
    int32_t     normDim     = 0;
    float       epsilon     = 1e-5f;
};

/// Descriptor for creating a GroupNormKernel.
struct GroupNormKernelDesc
{
    ElementType elementType = ElementType::Float16;
    int32_t     numGroups   = 0;
    int32_t     numChannels = 0;
    float       epsilon     = 1e-5f;
    IExprNode*  inputExpr   = nullptr; ///< Input expression (e.g., concat(buf0, buf1, 3)).
    ISinkNode*  sinkExpr    = nullptr; ///< Output sink (nullptr = contiguous).
};

/// Descriptor for creating a ParallelLinearKernel.
/// Batches multiple linear projections (e.g., Q/K/V) into a single dispatch.
struct ParallelLinearKernelDesc
{
    ElementType inputElementType  = ElementType::Float16;
    ElementType weightElementType = ElementType::Float16;
    IExprNode*  inputExpr  = nullptr;  ///< Input expression (nullptr = default buffer).
    IExprNode*  outputExpr = nullptr;  ///< Epilogue fusion expression (nullptr = identity).
    ISinkNode*  sinkExpr   = nullptr;  ///< Output sink (nullptr = contiguous).
    int32_t     inFeatures     = 0;    ///< Input feature size.
    int32_t     outFeatures    = 0;    ///< Output feature size per partition.
    int32_t     numPartitions  = 0;    ///< Number of parallel projections (e.g., 3 for Q/K/V).
    int32_t     tileM = 0;  ///< 0 = auto-select.
    int32_t     tileN = 0;
    int32_t     tileK = 0;
    bool        useScales = false;  ///< Enable per-tensor quantization scales.
};

// ReduceKernel is an internal helper used by norm kernels; it is not
// exposed through the COM API.  Use LayerNorm / RMSNorm / GroupNorm instead.

/// Descriptor for creating a RopeKernel.
struct RopeKernelDesc
{
    ElementType elementType = ElementType::Float16;
    int32_t     headDim     = 0;
    float       theta       = 10000.0f;
    ISinkNode*  sinkExpr    = nullptr;  ///< Output sink (nullptr = contiguous buffer).
};

/// Descriptor for creating a SinusoidalEmbeddingKernel.
struct SinusoidalEmbeddingKernelDesc
{
    ElementType elementType   = ElementType::Float16;
    int32_t     embeddingDim  = 0;
    float       maxPeriod     = 10000.0f;
    bool        flipSinToCos  = true;
};

// ============================================================================
// COM Interfaces
// ============================================================================

/// Opaque handle to an expression node in the computation graph.
/// Used to build fused input/output expressions for kernels.
/// Buffer nodes carry an index for positional input binding.
/// UniformConstant nodes carry an index for positional scalar binding.
class IExprNode : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xb1a2c3d4, 0xe5f6, 0x4a7b, {0x8c, 0x9d, 0x0e, 0x1f, 0x2a, 0x3b, 0x4c, 0x5d});
public:
    /// Returns the buffer-slot index for buffer leaf nodes.
    /// Returns -1 for non-buffer nodes (unary, binary, etc.).
    virtual SLANG_NO_THROW int32_t SLANG_MCALL getBufferIndex() = 0;

    /// Returns the uniform-constant-slot index for uniform constant leaf nodes.
    /// Returns -1 for non-uniform-constant nodes.
    virtual SLANG_NO_THROW int32_t SLANG_MCALL getUniformConstantIndex() = 0;
};

/// Opaque handle to a sink expression node.
/// Defines how output data is written back to memory.
class ISinkNode : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xc2b3d4e5, 0xf6a7, 0x4b8c, {0x9d, 0xae, 0x1f, 0x20, 0x3b, 0x4c, 0x5d, 0x6e});
};

/// Persistent GPU tensor handle (owns the buffer).
class ITensor : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xd3c4e5f6, 0xa7b8, 0x4c9d, {0xae, 0xbf, 0x20, 0x31, 0x4c, 0x5d, 0x6e, 0x7f});
public:
    /// Get a TensorView describing this tensor.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL getView(TensorView* outView) = 0;
};

/// Command recording handle.
class ITask : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xe4d5f6a7, 0xb8c9, 0x4dae, {0xbf, 0xc0, 0x31, 0x42, 0x5d, 0x6e, 0x7f, 0x80});
public:
    /// Submit the recorded command buffer to the GPU and wait for completion.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL execute() = 0;
};

/// Opaque handle to a loaded weight file.
/// Created by IContext::loadWeightsFromFile(). The DLL manages the
/// underlying reader; the caller just passes this handle to
/// IKernel::loadParams().
///
/// An IWeightFile may be released immediately after all loadParams()
/// calls that reference it have returned. It does not need to be kept
/// alive for the lifetime of the kernels that loaded from it.
class IWeightFile : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xf5e6a7b8, 0xc9da, 0x4ebf, {0xc0, 0xd1, 0x42, 0x53, 0x6e, 0x7f, 0x80, 0x91});
public:
    /// Query a tensor by name.
    /// Returns SLANG_E_NOT_FOUND if the tensor doesn't exist.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        getWeightInfo(const char* name, WeightInfo* outInfo) = 0;
};

/// Unified kernel interface.
/// All kernel types (Linear, Conv2D, FlashAttention, etc.) implement this.
class IKernel : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xa6b7c8d9, 0xeafb, 0x4fc0, {0xd1, 0xe2, 0x53, 0x64, 0x7f, 0x80, 0x91, 0xa2});
public:
    /// Returns how many buffer-input slots this kernel expects.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        getInputSlotCount(uint32_t* outCount) = 0;

    /// Returns how many uniform-constant slots this kernel expects.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        getUniformConstantSlotCount(uint32_t* outCount) = 0;

    /// Returns how many parameter roles this kernel accepts for loadParams().
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        getParameterCount(uint32_t* outCount) = 0;

    /// Returns metadata for the i-th parameter role.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        getParameterInfo(uint32_t index, ParameterInfo* outInfo) = 0;

    /// Load parameters by binding named tensors to kernel parameter roles.
    /// @param file         Weight file to read from.
    /// @param bindings     Array mapping roles to tensor names.
    /// @param bindingCount Number of entries in @p bindings.
    /// Returns SLANG_E_NOT_AVAILABLE if the kernel has no loadable weights.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        loadParams(IWeightFile* file, const WeightBinding* bindings,
                   uint32_t bindingCount) = 0;

    /// Load parameters from GPU tensor views or scalar constants.
    /// @param bindings      Array of tensor-view or scalar bindings.
    /// @param bindingCount  Number of entries in @p bindings.
    /// Returns SLANG_E_NOT_AVAILABLE if the kernel doesn't support this.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        loadParamFromTensorView(const WeightTensorViewBinding* bindings,
                                uint32_t bindingCount) = 0;

    /// Queue a kernel dispatch.
    /// @param task                  Active command recording task.
    /// @param output                Where the kernel writes its result.
    /// @param inputs                Array of TensorViews, indexed by buffer-slot index.
    /// @param inputCount            Number of entries in @p inputs.
    /// @param uniformConstants      Array of float scalars, indexed by uniform-constant-slot index.
    ///                              nullptr if the kernel has no uniform constants.
    /// @param uniformConstantCount  Number of entries in @p uniformConstants.
    /// @param dynamicParams         Optional kernel-type-specific POD (see DynParamType).
    ///                              Must start with a DynParamHeader. nullptr if unused.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        queueExecute(
            ITask*            task,
            const TensorView* output,
            const TensorView* inputs,
            uint32_t          inputCount,
            const float*      uniformConstants,
            uint32_t          uniformConstantCount,
            const void*       dynamicParams) = 0;
};

/// Central factory and resource manager.
class IContext : public ISlangUnknown
{
    SLANG_COM_INTERFACE(0xb7c8d9ea, 0xfb0c, 0x40d1, {0xe2, 0xf3, 0x64, 0x75, 0x80, 0x91, 0xa2, 0xb3});
public:
    // -- Error retrieval --

    /// Retrieve the last error message from the most recent failed call.
    /// The returned string is valid until the next call on this context.
    /// Returns nullptr if no error has occurred.
    virtual SLANG_NO_THROW const char* SLANG_MCALL getLastError() = 0;

    // -- Expression factories --

    /// Create a generic buffer expression node at the given input slot index.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprBuffer(int32_t index, IExprNode** out) = 0;

    /// Create a contiguous buffer expression node.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprContiguousBuffer(int32_t index, IExprNode** out) = 0;

    /// Create a strided buffer expression node.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprStridedBuffer(int32_t index, IExprNode** out) = 0;

    /// Create a compile-time constant expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprConstant(float value, IExprNode** out) = 0;

    /// Create a runtime uniform constant expression at the given slot index.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprUniformConstant(int32_t index, IExprNode** out) = 0;

    /// Create a kernel-output expression (for epilogue fusion).
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprKernelOutput(IExprNode** out) = 0;

    /// Create a unary operation expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprUnary(UnaryOp op, IExprNode* inner, IExprNode** out) = 0;

    /// Create a binary operation expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprBinary(BinaryOp op, IExprNode* left, IExprNode* right, IExprNode** out) = 0;

    /// Create a broadcast expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprBroadcast(IExprNode* inner, IExprNode* targetShapeOf, IExprNode** out) = 0;

    /// Create a permute expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprPermute(IExprNode* inner, const int32_t* dims, uint32_t dimCount, IExprNode** out) = 0;

    /// Create a transpose expression (swaps two dimensions).
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprTranspose(IExprNode* inner, int32_t dim0, int32_t dim1, IExprNode** out) = 0;

    /// Create a reshape expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprReshape(IExprNode* inner, IExprNode* targetShapeExpr,
                    int32_t targetRank, int32_t innerRank,
                    bool areDimsPowOf2, IExprNode** out) = 0;

    /// Create a slice expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprSlice(IExprNode* inner, int32_t axis, int32_t start, int32_t count, IExprNode** out) = 0;

    /// Create a concatenation expression.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprConcat(IExprNode* left, IExprNode* right, int32_t axis, IExprNode** out) = 0;

    /// Create a gather expression.
    /// @param indicesElementType Element type of the indices buffer. Pass ElementType::Unknown
    ///        to infer from context, or e.g. ElementType::Int32 for integer token IDs.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprGather(IExprNode* table, IExprNode* indices,
                   ElementType indicesElementType, IExprNode** out) = 0;

    /// Create an index expression that returns the coordinate along the given axis.
    /// @param shapeRef provides the shape/rank context (same role as exprBroadcast's targetShapeOf).
    /// @param axis the axis whose coordinate to return.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprIndex(IExprNode* shapeRef, int32_t axis, IExprNode** out) = 0;

    /// Create a duplicate (tile) expression that repeats data along a dimension.
    /// E.g., duplicate(input, 0, 2) with input [1,H,W,C] -> output [2,H,W,C].
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprDuplicate(IExprNode* inner, int32_t axis, int32_t count, IExprNode** out) = 0;

    /// Create a nearest-neighbor upsample expression.
    /// Upsamples the spatial dimensions (heightDim, widthDim) by the given factor.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        exprUpsample(IExprNode* inner, uint32_t factor,
                     uint32_t heightDim, uint32_t widthDim, IExprNode** out) = 0;

    // -- Sink factories --

    /// Create a buffer sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkBuffer(ElementType storageType, ISinkNode** out) = 0;

    /// Create a contiguous buffer sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkContiguousBuffer(ElementType storageType, ISinkNode** out) = 0;

    /// Create a strided buffer sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkStridedBuffer(ElementType storageType, ISinkNode** out) = 0;

    /// Create a subregion sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkSubregion(int32_t totalElements, ElementType storageType, ISinkNode** out) = 0;

    /// Create a permute sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkPermute(ISinkNode* child, const int32_t* dims, uint32_t dimCount, ISinkNode** out) = 0;

    /// Create a reshape sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkReshape(ISinkNode* child, IExprNode* targetShapeExpr,
                    int32_t targetRank, bool areDimsPowOf2, ISinkNode** out) = 0;

    /// Create an offset sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkOffset(ISinkNode* child, int32_t dimIndex, IExprNode* offsetExpr,
                   int32_t physicalDimSize, ISinkNode** out) = 0;

    /// Create a partition sink.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        sinkPartition(ISinkNode* child, uint32_t dimIndex, uint32_t partitionSize, ISinkNode** out) = 0;

    // -- Kernel factories --

    /// Create a LinearKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createLinearKernel(const LinearKernelDesc* desc, IKernel** out) = 0;

    /// Create an ElementwiseKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createElementwiseKernel(const ElementwiseKernelDesc* desc, IKernel** out) = 0;

    /// Create a Conv2DKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createConv2DKernel(const Conv2DKernelDesc* desc, IKernel** out) = 0;

    /// Create a TransposedConv2DKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createTransposedConv2DKernel(const TransposedConv2DKernelDesc* desc, IKernel** out) = 0;

    /// Create a FlashAttentionKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createFlashAttentionKernel(const FlashAttentionKernelDesc* desc, IKernel** out) = 0;

    /// Create a BatchGemmKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createBatchGemmKernel(const BatchGemmKernelDesc* desc, IKernel** out) = 0;

    /// Create a SoftmaxKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createSoftmaxKernel(const SoftmaxKernelDesc* desc, IKernel** out) = 0;

    /// Create a LayerNormKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createLayerNormKernel(const LayerNormKernelDesc* desc, IKernel** out) = 0;

    /// Create an RMSNormKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createRMSNormKernel(const RMSNormKernelDesc* desc, IKernel** out) = 0;

    /// Create a GroupNormKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createGroupNormKernel(const GroupNormKernelDesc* desc, IKernel** out) = 0;

    /// Create a ParallelLinearKernel (batched multi-projection).
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createParallelLinearKernel(const ParallelLinearKernelDesc* desc, IKernel** out) = 0;

    /// Create a RopeKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createRopeKernel(const RopeKernelDesc* desc, IKernel** out) = 0;

    /// Create a SinusoidalEmbeddingKernel.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createSinusoidalEmbeddingKernel(
            const SinusoidalEmbeddingKernelDesc* desc, IKernel** out) = 0;

    // -- Resource management --

    /// Create a command recording task.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createTask(ITask** out) = 0;

    /// Create a persistent GPU tensor, optionally initialized with data.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        createTensor(ElementType elementType, const Shape* shape,
                     const void* data, uint64_t dataSize,
                     const char* label, ITensor** out) = 0;

    /// Load a weight file, returning an opaque handle.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        loadWeightsFromFile(WeightFileType type, const char* path, IWeightFile** out) = 0;

    /// Load a named tensor from a weight file as a persistent GPU tensor.
    /// Converts element type automatically if the file's type differs from targetType.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        loadWeightAsTensor(IWeightFile* weights, const char* name,
                           ElementType targetType, const char* label,
                           ITensor** out) = 0;

    /// Allocate a scratch tensor (scoped lifetime via push/popAllocScope).
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        allocScratchTensor(ElementType elementType, const Shape* shape,
                           const char* label, TensorView* out) = 0;

    /// Push a scratch allocator scope.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL pushAllocScope() = 0;

    /// Pop the most recent scratch allocator scope, freeing scratch allocations.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL popAllocScope() = 0;

    /// Fill a tensor with a constant value.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        fill(ITask* task, const TensorView* view, float value) = 0;

    /// Fill a tensor with random values from a normal distribution.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        fillRandom(ITask* task, const TensorView* view,
                   uint32_t seed, float mean, float stddev) = 0;

    /// Read tensor data back as float32 values.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        readTensorAsFloat(const TensorView* view, float* outData,
                          uint64_t maxFloats, uint64_t* outCount) = 0;

    /// CPU-side element type conversion.
    /// Converts `count` elements from srcType to destType.
    /// dest must have room for count * getElementTypeSize(destType) bytes.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        convertElementType(
            void* dest, uint64_t destSizeInBytes, ElementType destType,
            const void* src, uint64_t srcSizeInBytes, ElementType srcType,
            uint64_t count) = 0;

    /// Copy tensor with optional type conversion.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        copyTensor(ITask* task, const TensorView* dest, const TensorView* source) = 0;

    /// Blit (subregion copy with offsets, permutation, and type conversion).
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        blit(ITask* task,
             const TensorView* dest,   const int32_t* destOffset,   uint32_t destOffsetCount,
             const TensorView* source, const int32_t* sourceOffset, uint32_t sourceOffsetCount,
             const Shape* sourceSize,
             const int32_t* permutation, uint32_t permutationCount,
             bool preserveOutOfBounds) = 0;

    /// Get the underlying RHI device.
    virtual SLANG_NO_THROW rhi::IDevice* SLANG_MCALL getDevice() = 0;

    // -- Profiling & diagnostics --

    /// Returns true if cooperative-matrix / tensor-core path is enabled.
    virtual SLANG_NO_THROW bool SLANG_MCALL isTensorCoreEnabled() = 0;

    /// Enable or disable GPU kernel timing collection.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL
        setCollectPerfMeasurements(bool enable) = 0;

    /// Print collected kernel timing measurements to stdout and reset.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL printPerfMeasurements() = 0;

    /// Print scratch-memory / GPU-memory statistics to stdout.
    virtual SLANG_NO_THROW SlangResult SLANG_MCALL printMemoryStats() = 0;
};

// ============================================================================
// Context creation descriptor and entry point
// ============================================================================

/// Configuration for context creation.
struct ContextDesc
{
    uint64_t        scratchPoolSize = 1024ULL * 1024 * 1024;  ///< Default 1 GB.
    rhi::DeviceType deviceType      = rhi::DeviceType::Vulkan;
    bool            useTensorCore   = true;
    const char*     shaderCachePath = nullptr;  ///< nullptr = no disk cache.
    rhi::IDevice*   existingDevice  = nullptr;  ///< Use an existing device (nullptr = create new).
};

/// Create an MLKL inferencing context.
extern "C" MLKL_API SlangResult mlklCreateContext(
    const ContextDesc* desc, IContext** outContext);

} // namespace mlkl
