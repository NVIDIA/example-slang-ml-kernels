// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "exceptions.h"
#include "inference-context.h"
#include "kernel-base.h"

#include <initializer_list>

namespace mlkl
{

// BinaryOp and UnaryOp are defined in <mlkl/mlkl-com.h> (included via tensor.h).
String getSlangBinaryOpName(BinaryOp op);
String getSlangUnaryOpName(UnaryOp op);

class ExprNode;
class ProgramNode;
class ExprTransformer; // Forward declare for visitor pattern
struct ExprImpl;       // Forward declare for accept() return type

struct EvalContext
{
    ConstArrayView<TensorView> bufferInputs;
    ConstArrayView<float> uniformConstants;
    Shape kernelOutputShape; // Shape for kernelOutput() nodes, set by kernel

    const TensorView& getBufferInput(int32_t index) const
    {
        if (index < 0 || index >= bufferInputs.getCount())
            throw RuntimeErrorException("EvalContext::getBufferInput: index out of bounds");
        return bufferInputs[index];
    }
    float getUniformConstant(int32_t index) const
    {
        if (index < 0 || index >= uniformConstants.getCount())
            throw RuntimeErrorException("EvalContext::getUniformConstant: index out of bounds");
        return uniformConstants[index];
    }
    const TensorView* tryGetBufferInput(int32_t index) const
    {
        if (index < 0 || index >= bufferInputs.getCount())
            return nullptr;
        return &bufferInputs[index];
    }

    EvalContext() = default;
};

struct ResolvedShapeAndType
{
    Shape shape;
    ElementType elementType = ElementType::Float32;
};

struct SinkExprEvalContext
{
    Shape logicalShape; // The shape provided by the kernel (e.g., [B, H, S, D])
    TensorView outputBuffer;
    ConstArrayView<TensorView> bufferInputs;
    ConstArrayView<float> uniformConstants;

    float getUniformConstant(int32_t index) const
    {
        if (index < 0 || index >= uniformConstants.getCount())
            throw RuntimeErrorException(
                "SinkExprEvalContext::getUniformConstant: index out of bounds");
        return uniformConstants[index];
    }
};

enum class StructLayoutRules
{
    CStyle, // CUDA: full C struct layout (field align + start pad + end pad)
    Scalar, // Vulkan: field alignment + start padding, NO struct end padding
};

inline StructLayoutRules getLayoutRules(rhi::DeviceType deviceType)
{
    return StructLayoutRules::CStyle;
    /*
    deviceType == rhi::DeviceType::CUDA ? StructLayoutRules::CStyle
                                               : StructLayoutRules::Scalar;
                                               */
}

struct ParameterWriter
{
    List<uint8_t>& buffer;
    StructLayoutRules layoutRules;
    Index maxAlignment = 1;

    ParameterWriter(List<uint8_t>& buf, StructLayoutRules rules)
        : buffer(buf), layoutRules(rules)
    {
    }

    struct StructInfo
    {
        Index prevMaxAlign; // parent's maxAlignment to restore
        Index startOffset;  // buffer position when this struct began (= virtual base)
    };
    List<StructInfo> structStack;

    void beginStruct()
    {
        structStack.add({maxAlignment, buffer.getCount()});
        maxAlignment = 1;
    }

    void endStruct()
    {
        auto info = structStack.getLast();
        Index structAlign = maxAlignment;
        Index myStart = info.startOffset;
        Index prevMaxAlign = info.prevMaxAlign;

        // 1. End padding (CStyle only - Scalar layout skips trailing struct padding)
        if (layoutRules == StructLayoutRules::CStyle)
        {
            Index relEnd = buffer.getCount() - myStart;
            Index alignedRelEnd = (relEnd + structAlign - 1) / structAlign * structAlign;
            for (Index i = relEnd; i < alignedRelEnd; i++)
                buffer.add(0);
        }

        // 2. Start padding (align struct start in parent's virtual space)
        Index parentBase =
            structStack.getCount() > 1 ? structStack[structStack.getCount() - 2].startOffset : 0;
        Index parentVPos = myStart - parentBase;
        Index alignedPVPos = (parentVPos + structAlign - 1) / structAlign * structAlign;
        Index startPad = alignedPVPos - parentVPos;

        if (startPad > 0)
        {
            Index contentSize = buffer.getCount() - myStart;
            buffer.setCount(buffer.getCount() + startPad);
            memmove(
                buffer.getBuffer() + myStart + startPad,
                buffer.getBuffer() + myStart,
                contentSize);
            memset(buffer.getBuffer() + myStart, 0, startPad);
        }

        // 3. Pop and propagate alignment to parent
        structStack.removeLast();
        maxAlignment = Slang::Math::Max(prevMaxAlign, structAlign);
    }

    template<typename T>
    void write(const T& val)
    {
        align(alignof(T));
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&val);
        buffer.addRange(ptr, sizeof(T));
    }

    void writePointer(uint64_t addr) { write(addr); }

    void writeBytes(const void* src, size_t size)
    {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(src);
        buffer.addRange(ptr, size);
    }

    void finish() { align(maxAlignment); }

    void align(size_t alignment)
    {
        maxAlignment = Slang::Math::Max(maxAlignment, Index(alignment));
        Index base = structStack.getCount() > 0 ? structStack.getLast().startOffset : 0;
        Index relPos = buffer.getCount() - base;
        Index alignedRelPos = (relPos + alignment - 1) / alignment * alignment;
        for (Index i = relPos; i < alignedRelPos; i++)
            buffer.add(0);
    }
};


struct ExprRankInfo
{
    Slang::Dictionary<ExprNode*, int> mapNodeToRank;
};

struct ExprCompileInfo
{
    ExprRankInfo rankInfo;
    ElementType elementType;
};

class ExprNode : public IExprNode, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    IExprNode* getInterface(const SlangUUID& uuid)
    {
        if (uuid == IExprNode::getTypeGuid())
            return static_cast<IExprNode*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<IExprNode*>(this);
        return nullptr;
    }

    virtual ~ExprNode() = default;

    // -- IExprNode --
    SLANG_NO_THROW int32_t SLANG_MCALL getBufferIndex() override { return -1; }
    SLANG_NO_THROW int32_t SLANG_MCALL getUniformConstantIndex() override { return -1; }

    // Returns the Slang type name for this expression node, parameterized by element type.
    // @param elemType The element type (e.g., ElementType::Float32, ElementType::Float16)
    virtual String getSlangTypeName(const ExprCompileInfo& compileInfo) const = 0;

    virtual Shape resolveShape(const EvalContext& ctx) const = 0;

    virtual ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const = 0;

    // Packs the DATA required for this node's DEFINITION in the shader.
    // - BufferNode: Packs T* (pointer to element type)
    // - ConstantNode: Packs float (always float for simplicity)
    // - BroadcastNode: Packs Rank/Shape/Strides (Inner is Reg<ID>, so size 0)
    // - BinaryNode: Packs NOTHING (Operands are Reg<ID>, so size 0)
    virtual void pack(ParameterWriter& writer, const EvalContext& ctx) const = 0;

    virtual size_t getAlignment() const { return sizeof(int32_t); }
    virtual String toString(int maxLevel = 0) const { return "ExprImpl"; }
    virtual String toStringWithContext(const EvalContext* ctx, int maxLevel = 0) const
    {
        SLANG_UNUSED(ctx);
        return toString(maxLevel);
    }
};


struct ExprImpl
{
    RefPtr<ExprNode> node;

    ExprImpl() = default;
    ExprImpl(ExprNode* n)
        : node(n)
    {
    }
    ExprImpl(const RefPtr<ExprNode>& n)
        : node(n)
    {
    }

    ExprNode* operator->() { return node; }
    const ExprNode* operator->() const { return node; }
    operator bool() const { return node != nullptr; }
    HashCode getHashCode() const { return node ? node.getHashCode() : 0; }
    bool operator==(const ExprImpl& other) const { return node == other.node; }
};


// SinkExprImpl represent transformations on the output shape.
// Maps to `ISink` in Slang.
class SinkExprNode : public ISinkNode, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    ISinkNode* getInterface(const SlangUUID& uuid)
    {
        if (uuid == ISinkNode::getTypeGuid())
            return static_cast<ISinkNode*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<ISinkNode*>(this);
        return nullptr;
    }

    // Returns the Slang type name for this sink node, parameterized by element type.
    // @param elemType The element type the kernel produces (e.g., Float32 for compute).
    // @param rank The logical rank entering this sink node.
    // @param storageDefault When not Unknown, used instead of elemType as the fallback
    //        storage type for sinks without an explicit storage element type. This allows
    //        the kernel's compute type (elemType) to differ from the output storage format.
    virtual String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const = 0;

    // Recursive Top-Down shape resolution:
    // Takes the logical shape entering THIS node and returns the
    // physical shape of the final terminal buffer.
    virtual Shape resolvePhysicalShape(const Shape& logicalShape) const = 0;

    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const = 0;
    virtual size_t getParameterAlignment() const { return sizeof(int32_t); }
    virtual String toString(int maxLevel = 0) const { return "Sink"; }
    virtual String toStringWithContext(const SinkExprEvalContext* ctx, int maxLevel = 0) const
    {
        SLANG_UNUSED(ctx);
        return toString(maxLevel);
    }
};

struct SinkExprImpl
{
    RefPtr<SinkExprNode> node;
    SinkExprImpl() = default;
    SinkExprImpl(SinkExprNode* n)
        : node(n)
    {
    }
};

class BufferNode;
class UniformConstantNode;

class ProgramNode : public ExprNode
{
public:
    List<RefPtr<ExprNode>> linearNodes;
    List<BufferNode*> bufferNodes;
    List<UniformConstantNode*> uniformConstantNodes;
    int resultRegID = -1;
    Dictionary<ExprNode*, int> nodeToRegID;
    int outputRank = 0;
    ExprRankInfo exprRankInfo;
    String name;
    // The original root of the expression compiled into this ProgramNode.
    // Used for trivial-leaf fast paths (avoid wrapping leaf nodes into Program<...>).
    ExprNode* rootNode = nullptr;
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    String getSlangTypeName(ElementType elemType) const;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    virtual size_t getAlignment() const override;
    void validateBufferRanks(const EvalContext& ctx) const;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel > 0 && rootNode)
            return rootNode->toString(maxLevel - 1);
        return name.getLength() ? name : "Program";
    }
};

class LeafNode : public ExprNode
{
};

class BufferNode : public LeafNode
{
public:
    uint64_t sequenceNumber; // To identify the buffer at runtime
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        int rank = 0;
        if (!compileInfo.rankInfo.mapNodeToRank.tryGetValue((ExprNode*)this, rank))
        {
            throw KernelValidationException("BufferNode: Rank not found");
        }
        if (rank <= 0)
            throw KernelValidationException("BufferNode: Illegal rank");
        StringBuilder sb;
        sb << "ContiguousBufferView<" << getSlangElementTypeName(compileInfo.elementType) << ", "
           << rank << ">";
        return sb.produceString();
    }
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    virtual void pack(ParameterWriter& writer, const EvalContext& ctx) const override = 0;
    size_t getAlignment() const override { return sizeof(void*); }
    String toString(int maxLevel = 0) const override { return "Buffer"; }
};

// General strided buffer leaf (explicit opt-in via stridedBuffer()).
class StridedBufferNode : public BufferNode
{
public:
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        int rank = 0;
        if (!compileInfo.rankInfo.mapNodeToRank.tryGetValue((ExprNode*)this, rank))
        {
            throw KernelValidationException("BufferNode: Rank not found");
        }
        if (rank <= 0)
            throw KernelValidationException("BufferNode: Illegal rank");
        StringBuilder sb;
        sb << "StridedBufferView<" << getSlangElementTypeName(compileInfo.elementType) << ", "
           << rank << ">";
        return sb.produceString();
    }
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override { return "StridedBuf"; }
};

// Dense (contiguous last dimension) input buffer leaf.
// Selected by C++ as the default for buffer() to avoid stride==1 branching in shader code.
class ContiguousBufferNode : public BufferNode
{
public:
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        int rank = 0;
        if (!compileInfo.rankInfo.mapNodeToRank.tryGetValue((ExprNode*)this, rank))
        {
            throw KernelValidationException("BufferNode: Rank not found");
        }
        if (rank <= 0)
            throw KernelValidationException("BufferNode: Illegal rank");
        StringBuilder sb;
        sb << "ContiguousBufferView<" << getSlangElementTypeName(compileInfo.elementType) << ", "
           << rank << ">";
        return sb.produceString();
    }
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override { return "Buffer"; }
};

class ConstantNode : public LeafNode
{
    float value;

public:
    ConstantNode(float v)
        : value(v)
    {
    }
    float getValue() const { return value; }
    Shape resolveShape(const EvalContext&) const override { return Shape(); }
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override
    {
        return {resolveShape(ctx), expectedElementType};
    }
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        return String("ConstantView<") + getSlangElementTypeName(compileInfo.elementType) + ">";
    }
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override { return "Const"; }
};

// Represents a runtime constant provided via EvalContext::uniformConstants
class UniformConstantNode : public LeafNode
{
public:
    uint32_t sequenceNumber = 0; // Positional index for COM binding

    UniformConstantNode() = default;

    // -- IExprNode --
    SLANG_NO_THROW int32_t SLANG_MCALL getUniformConstantIndex() override
    {
        return (int32_t)sequenceNumber;
    }

    Shape resolveShape(const EvalContext&) const override { return Shape(); }

    // Reuses the Slang-side "ConstantView" struct
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        return String("ConstantView<") + getSlangElementTypeName(compileInfo.elementType) + ">";
    }
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override
    {
        return {resolveShape(ctx), expectedElementType};
    }

    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override { return "UConst"; }
};

class BroadcastNode : public ExprNode
{
public:
    ExprImpl inner;
    ExprImpl targetShapeOf;

    // Cached linear order of the inner DAG
    RefPtr<ProgramNode> innerProgram;

    BroadcastNode(ExprImpl inner, ExprImpl targetShape);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Bcast";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Bcast(") + innerLabel + ")";
    }
};

class PermuteNode : public ExprNode
{
public:
    ExprImpl inner;
    List<int> dims; // Permutation

    RefPtr<ProgramNode> innerProgram;

    PermuteNode(ExprImpl inner, ArrayView<int> dims);
    PermuteNode(ExprImpl inner, const std::initializer_list<int>& dims);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    void validateDims();
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Permute";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Perm(") + innerLabel + ")";
    }
};

class ReshapeNode : public ExprNode
{
public:
    ExprImpl inner;
    ExprImpl targetShapeExpr;
    int targetRank = 0;
    int innerRank = 0;
    bool areDimsPowOf2 = false;

    RefPtr<ProgramNode> innerProgram;

    ReshapeNode(
        ExprImpl inner,
        ExprImpl targetShapeExpr,
        int targetRank,
        int innerRank,
        bool areDimsPowOf2);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toStringWithContext(const EvalContext* ctx, int maxLevel = 0) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Reshape";
        ExprNode* innerNode = inner.node.Ptr();
        if (auto contig = dynamic_cast<ContiguousBufferNode*>(innerNode))
            return contig->toString(maxLevel - 1);
        if (auto strided = dynamic_cast<StridedBufferNode*>(innerNode))
            return strided->toString(maxLevel - 1);
        String innerLabel = innerNode ? innerNode->toString(maxLevel - 1) : String("null");
        return String("Reshape(") + innerLabel + ")";
    }
};

class CompactNode : public ExprNode
{
public:
    ExprImpl inner;
    int firstDim = 0;
    int dimCount = 0;
    int innerRank = 0;

    RefPtr<ProgramNode> innerProgram;

    CompactNode(ExprImpl inner, int firstDim, int dimCount, int innerRank);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toStringWithContext(const EvalContext* ctx, int maxLevel = 0) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Compact";
        ExprNode* innerNode = inner.node.Ptr();
        if (auto contig = dynamic_cast<ContiguousBufferNode*>(innerNode))
            return contig->toString(maxLevel - 1);
        if (auto strided = dynamic_cast<StridedBufferNode*>(innerNode))
            return strided->toString(maxLevel - 1);
        String innerLabel = innerNode ? innerNode->toString(maxLevel - 1) : String("null");
        return String("Compact(") + innerLabel + ")";
    }
};

class TransposeNode : public ExprNode
{
public:
    ExprImpl inner;
    int dim0;
    int dim1;

    RefPtr<ProgramNode> innerProgram;

    TransposeNode(ExprImpl inner, int d0, int d1);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Transpose";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Trans(") + innerLabel + ")";
    }
};

class IndexNode : public ExprNode
{
public:
    ExprImpl like; // Shape reference
    uint32_t axis;

    IndexNode(ExprImpl like, uint32_t axis = 0);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Index";
        String innerLabel = like.node ? like.node->toString(maxLevel - 1) : String("null");
        return String("Index(") + innerLabel + ")";
    }
};

class GatherNode : public ExprNode
{
public:
    ExprImpl table;
    ExprImpl indices;
    bool indicesElementTypeOverride = false;
    ElementType indicesElementType = ElementType::Float32;

    // We cache the program for table/indices dependencies
    RefPtr<ProgramNode> tableProgram;
    RefPtr<ProgramNode> indicesProgram;

    GatherNode(ExprImpl table, ExprImpl indices);
    GatherNode(ExprImpl table, ExprImpl indices, ElementType indicesElementType);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Gather";
        String tableLabel = table.node ? table.node->toString(maxLevel - 1) : String("null");
        String indicesLabel = indices.node ? indices.node->toString(maxLevel - 1) : String("null");
        return String("Gather(") + tableLabel + "," + indicesLabel + ")";
    }
};

class ConcatNode : public ExprNode
{
public:
    ExprImpl left;
    ExprImpl right;
    int axis; // Concatenation axis (always a compile-time constant).

    // Compiled inner programs
    RefPtr<ProgramNode> leftProgram;
    RefPtr<ProgramNode> rightProgram;

    ConcatNode(ExprImpl left, ExprImpl right, int axis);

    int getAxis() const { return axis; }
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Concat";
        String leftLabel = left.node ? left.node->toString(maxLevel - 1) : String("null");
        String rightLabel = right.node ? right.node->toString(maxLevel - 1) : String("null");
        return String("Concat(") + leftLabel + "," + rightLabel + ")";
    }
};

// Slice along a specific axis: extracts a contiguous range [start, start+size) along axis
class SliceNode : public ExprNode
{
public:
    ExprImpl inner;
    int axis;  // Which axis to slice (can be negative for from-end indexing)
    int start; // Start index along the axis
    int size;  // Number of elements to take

    RefPtr<ProgramNode> innerProgram;

    SliceNode(ExprImpl inner, int axis, int start, int size);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toStringWithContext(const EvalContext* ctx, int maxLevel = 0) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Slice";
        ExprNode* innerNode = inner.node.Ptr();
        if ((axis == 0 || axis == -1))
        {
            if (auto contig = dynamic_cast<ContiguousBufferNode*>(innerNode))
                return contig->toString(maxLevel - 1);
            if (auto strided = dynamic_cast<StridedBufferNode*>(innerNode))
                return strided->toString(maxLevel - 1);
        }
        String innerLabel = innerNode ? innerNode->toString(maxLevel - 1) : String("null");
        return String("Slice(") + innerLabel + ")";
    }
};

class DuplicateNode : public ExprNode
{
public:
    ExprImpl inner;
    int dim;   // Which dimension to duplicate
    int times; // How many times to duplicate (output dim = input dim * times)

    RefPtr<ProgramNode> innerProgram;

    DuplicateNode(ExprImpl inner, int dim, int times);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Duplicate";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Dup(") + innerLabel + ")";
    }
};

class UpsampleNode : public ExprNode
{
public:
    ExprImpl inner;
    uint32_t factor;    // Upsampling factor (e.g., 2 for 2x)
    uint32_t heightDim; // Which dimension is height (default: 1 for NHWC)
    uint32_t widthDim;  // Which dimension is width (default: 2 for NHWC)

    RefPtr<ProgramNode> innerProgram;

    UpsampleNode(ExprImpl inner, uint32_t factor, uint32_t heightDim = 1, uint32_t widthDim = 2);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Upsample";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Up(") + innerLabel + ")";
    }
};

// ============================================================================
// Im2Col - Transforms input tensor for convolution via GEMM
// ============================================================================
//
// Transforms [N, H, W, IC] input into [1, IC*KH*KW, N*OH*OW] matrix for GEMM.
// The leading 1 makes this compatible with BatchGemmKernel's [B, K, N] shape.
// When used with weight matrix [1, OC, IC*KH*KW], the GEMM produces [1, OC, N*OH*OW].
//
// K-dimension ordering is IC-minor for optimal memory coalescing with NHWC:
//   row = kh * KW * IC + kw * IC + ic
// This ensures consecutive K values access consecutive memory addresses.
//
// Two overloads:
// 1. Static: all parameters as uint32_t (uses constant() internally)
// 2. Dynamic: some params as ExprImpl (can be uniformConstant() for runtime binding)
//
// Usage (static):
//   ExprImpl im2colExpr = im2col(buffer(), kH, kW, stride, stride, pad, pad, H, W, IC, N);
//
// Usage (dynamic - for reusable kernels):
//   ExprImpl inputHExpr = uniformConstant();  // etc.
//   ExprImpl im2colExpr = im2col(buffer(), kH, kW, stride, stride, pad, pad, IC,
//                            inputHExpr, inputWExpr, outputHExpr, outputWExpr, batchExpr);
//   // At queueExecute, bind the uniformConstants to actual values via EvalContext
//
class Im2ColNode : public ExprNode
{
public:
    ExprImpl inner;

    // Fixed convolution parameters (always compile-time constants)
    uint32_t kernelH, kernelW;
    uint32_t strideH, strideW;
    uint32_t inputC;

    // Variable parameters as ExprImpl (can be constant() or uniformConstant())
    ExprImpl padHExpr, padWExpr;
    ExprImpl inputHExpr, inputWExpr;
    ExprImpl outputHExpr, outputWExpr;
    ExprImpl batchSizeExpr;

    RefPtr<ProgramNode> innerProgram;

    Im2ColNode(
        ExprImpl inner,
        uint32_t kernelH,
        uint32_t kernelW,
        uint32_t strideH,
        uint32_t strideW,
        uint32_t inputC,
        ExprImpl padH,
        ExprImpl padW,
        ExprImpl inputH,
        ExprImpl inputW,
        ExprImpl outputH,
        ExprImpl outputW,
        ExprImpl batchSize);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "Im2Col";
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Im2Col(") + innerLabel + ")";
    }
};

class BinaryNode : public ExprNode
{
public:
    ExprImpl left;
    ExprImpl right;
    BinaryOp op;
    Shape shape;

    BinaryNode(ExprImpl l, ExprImpl r, BinaryOp op);

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;

    void pack(ParameterWriter& writer, const EvalContext& ctx) const override;
    String toString(int maxLevel = 0) const override
    {
        String opName = getSlangBinaryOpName(op);
        if (maxLevel <= 0)
            return String("Bin:") + opName;
        String leftLabel = left.node ? left.node->toString(maxLevel - 1) : String("null");
        String rightLabel = right.node ? right.node->toString(maxLevel - 1) : String("null");
        return String("Bin:") + opName + "(" + leftLabel + "," + rightLabel + ")";
    }
};

class UnaryNode : public ExprNode
{
public:
    ExprImpl inner;
    UnaryOp op;

    UnaryNode(ExprImpl inner, UnaryOp op)
        : inner(inner), op(op)
    {
    }

    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override;
    Shape resolveShape(const EvalContext& ctx) const override;
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override;

    // Normal pack does nothing (Register operands)
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override {}
    String toString(int maxLevel = 0) const override
    {
        String opName = getSlangUnaryOpName(op);
        if (maxLevel <= 0)
            return String("Un:") + opName;
        String innerLabel = inner.node ? inner.node->toString(maxLevel - 1) : String("null");
        return String("Un:") + opName + "(" + innerLabel + ")";
    }
};

class KernelOutputNode : public LeafNode
{
public:
    Shape resolveShape(const EvalContext& ctx) const override
    {
        // Return kernel output shape if set by the kernel
        return ctx.kernelOutputShape;
    }
    String getSlangTypeName(const ExprCompileInfo& compileInfo) const override
    {
        return String("KernelOutput<") + getSlangElementTypeName(compileInfo.elementType) + ">";
    }
    ResolvedShapeAndType resolveShapeAndType(
        const EvalContext& ctx,
        ElementType expectedElementType) const override
    {
        return {resolveShape(ctx), expectedElementType};
    }
    void pack(ParameterWriter& writer, const EvalContext& ctx) const override {}
    String toString(int maxLevel = 0) const override { return "KernelOut"; }
};

class BufferSinkNode : public SinkExprNode
{
public:
    BufferSinkNode(ElementType storageType = ElementType::Unknown)
        : storageElementType(storageType)
    {
    }

    ElementType getStorageElementType() const { return storageElementType; }

    Shape resolvePhysicalShape(const Shape& logicalOutputShape) const override
    {
        // The leaf represents the final memory. Its physical shape IS the logical
        // shape that reached it after all transformations.
        return logicalOutputShape;
    }
    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override { return sizeof(void*); }
    String toString(int maxLevel = 0) const override { return "SinkBuf"; }

private:
    ElementType storageElementType = ElementType::Unknown;
};

// General strided sink leaf (explicit opt-in via stridedBufferSink()).
class StridedBufferSinkNode : public BufferSinkNode
{
public:
    StridedBufferSinkNode(ElementType storageType = ElementType::Unknown)
        : BufferSinkNode(storageType)
    {
    }

    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override
    {
        StringBuilder sb;
        ElementType fallback = (storageDefault != ElementType::Unknown) ? storageDefault : elemType;
        ElementType storageType =
            getStorageElementType() == ElementType::Unknown ? fallback : getStorageElementType();
        sb << "StridedBufferSink<" << getSlangElementTypeName(elemType) << ", "
           << getSlangElementTypeName(storageType) << ", " << rank << ">";
        return sb.produceString();
    }
    String toString(int maxLevel = 0) const override { return "SinkStrided"; }
};

// Subregion sink: writes to a sub-region of a larger pre-allocated buffer.
// Like StridedBufferSinkNode, strides are computed from the output buffer's physical shape.
// Unlike StridedBufferSinkNode/BufferSinkNode, the output buffer may be larger than the
// logical output (the kernel only writes to a sub-region).
// The caller sets the byte offset on the output TensorView before calling queueExecute
// to position the write within the combined buffer.
// totalElements: total element count of the physical buffer, used by resolvePhysicalShape.
//   Use -1 if the caller always pre-allocates (resolvePhysicalShape will throw).
class SubregionBufferSinkNode : public BufferSinkNode
{
public:
    int totalElements;

    SubregionBufferSinkNode(int totalElements = -1, ElementType storageType = ElementType::Unknown)
        : BufferSinkNode(storageType), totalElements(totalElements)
    {
    }

    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override
    {
        StringBuilder sb;
        ElementType fallback = (storageDefault != ElementType::Unknown) ? storageDefault : elemType;
        ElementType storageType =
            getStorageElementType() == ElementType::Unknown ? fallback : getStorageElementType();
        sb << "StridedBufferSink<" << getSlangElementTypeName(elemType) << ", "
           << getSlangElementTypeName(storageType) << ", " << rank << ">";
        return sb.produceString();
    }
    String toString(int maxLevel = 0) const override { return "SinkSubregion"; }

    Shape resolvePhysicalShape(const Shape& logicalShape) const override
    {
        if (totalElements < 0)
        {
            throw ShapeMismatchException(
                "SubregionBufferSinkNode::resolvePhysicalShape: total element count unknown. "
                "Pre-allocate the output buffer.");
        }
        return Shape(totalElements);
    }

    void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override
    {
        // Only require matching rank. Sizes may differ (we're writing a sub-region).
        if (evalCtx.logicalShape.getRank() != evalCtx.outputBuffer.shape.getRank())
        {
            throw ShapeMismatchException(
                String("SubregionBufferSink: Logical shape rank (") +
                String(evalCtx.logicalShape.getRank()) +
                ") does not match output buffer shape rank (" +
                String(evalCtx.outputBuffer.shape.getRank()) + ").");
        }

        writer.beginStruct();
        writer.writePointer(evalCtx.outputBuffer.getDeviceAddress());

        // Strides from the physical buffer shape (which may be larger than logical).
        auto strides = computeDenseStrides(evalCtx.outputBuffer.shape);
        uint32_t strideArr[8] = {0};
        for (int i = 0; i < (int)evalCtx.logicalShape.getRank(); ++i)
            strideArr[i] = (uint32_t)strides[i];
        writer.writeBytes(strideArr, sizeof(strideArr));
        writer.endStruct();
    }
};

// Dense (contiguous last dimension) output sink leaf.
class ContiguousBufferSinkNode : public BufferSinkNode
{
public:
    ContiguousBufferSinkNode(ElementType storageType = ElementType::Unknown)
        : BufferSinkNode(storageType)
    {
    }

    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override
    {
        StringBuilder sb;
        ElementType fallback = (storageDefault != ElementType::Unknown) ? storageDefault : elemType;
        ElementType storageType =
            getStorageElementType() == ElementType::Unknown ? fallback : getStorageElementType();
        sb << "ContiguousBufferSink<" << getSlangElementTypeName(elemType) << ", "
           << getSlangElementTypeName(storageType) << ", " << rank << ">";
        return sb.produceString();
    }
    String toString(int maxLevel = 0) const override { return "SinkBuf"; }
};

// Offsets one dimension's coordinate before forwarding to child sink.
// Used to write into a sub-region of a larger tensor (e.g., writing img data
// at sequence offset txtSeqLen within a combined [txt,img] tensor).
class OffsetSinkNode : public SinkExprNode
{
public:
    SinkExprImpl child;
    int dimIndex;        // Which dimension to offset (0-based)
    ExprImpl offsetExpr; // Runtime expression for the offset value
    int physicalDimSize; // Total size of the offset dimension in the physical buffer.
                         // Use kUnknownPhysicalDim if not known (resolvePhysicalShape will throw).

    static constexpr int kUnknownPhysicalDim = -1;

public:
    OffsetSinkNode(
        SinkExprImpl child,
        int dimIndex,
        ExprImpl offsetExpr,
        int physicalDimSize = kUnknownPhysicalDim);
    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override;
    Shape resolvePhysicalShape(const Shape& logicalShape) const override;
    void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "SinkOffset";
        String childLabel = child.node ? child.node->toString(maxLevel - 1) : String("null");
        return String("SinkOffset(dim=") + String(dimIndex) + ", " + childLabel + ")";
    }
};

class PermuteSinkNode : public SinkExprNode
{
public:
    SinkExprImpl child;
    List<int> dims; // Permutation mapping
public:
    PermuteSinkNode(SinkExprImpl child, const std::initializer_list<int>& dims);
    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override;
    Shape resolvePhysicalShape(const Shape& logicalOutputShape) const override;
    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "SinkPerm";
        String childLabel = child.node ? child.node->toString(maxLevel - 1) : String("null");
        return String("SinkPerm(") + childLabel + ")";
    }
};

// Logically reshapes the output without changing actual phyical layout.
class ReshapeSinkNode : public SinkExprNode
{
public:
    SinkExprImpl child;
    ExprImpl targetShapeExpr; // Expression producing the target shape
    int targetRank = 0;
    bool areDimsPowOf2 = false;

public:
    ReshapeSinkNode(
        SinkExprImpl child,
        ExprImpl targetShapeExpr,
        int targetRank,
        bool areDimsPowOf2);
    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override;
    Shape resolvePhysicalShape(const Shape& logicalOutputShape) const override;
    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override;
    String toStringWithContext(const SinkExprEvalContext* ctx, int maxLevel = 0) const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "SinkReshape";
        SinkExprNode* childNode = child.node.Ptr();
        if (dynamic_cast<BufferSinkNode*>(childNode))
            return childNode ? childNode->toString(maxLevel - 1) : String("SinkBuf");
        String childLabel = childNode ? childNode->toString(maxLevel - 1) : String("null");
        return String("SinkReshape(") + childLabel + ")";
    }
};

class PartitionSinkNode : public SinkExprNode
{
public:
    SinkExprImpl child;
    uint32_t dimIndex;      // Which coordinate index to split (e.g., 1 for Column)
    uint32_t partitionSize; // Size of each partition.
public:
    PartitionSinkNode(SinkExprImpl child, uint32_t dimIndex, uint32_t partitionSize);
    Shape getChildLogicalShape(const Shape& logicalShape) const;
    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override;
    Shape resolvePhysicalShape(const Shape& logicalOutputShape) const override;
    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "SinkPart";
        String childLabel = child.node ? child.node->toString(maxLevel - 1) : String("null");
        return String("SinkPart(") + childLabel + ")";
    }
};

// Transforms GEMM output [1, OC, N*OH*OW] → [N, OH, OW, OC] for Conv2D im2col path.
// Decomposes the flattened spatial dimension and permutes channels to last position.
// Parameters outputH and outputW are provided as uniformConstant expressions.
class Conv2DOutputSinkNode : public SinkExprNode
{
public:
    SinkExprImpl child;
    ExprImpl outputHExpr; // uniformConstant for output height
    ExprImpl outputWExpr; // uniformConstant for output width
public:
    Conv2DOutputSinkNode(SinkExprImpl child, ExprImpl outputH, ExprImpl outputW);
    String getSlangTypeName(
        ElementType elemType,
        int rank,
        ElementType storageDefault = ElementType::Unknown) const override;
    Shape resolvePhysicalShape(const Shape& logicalOutputShape) const override;
    virtual void pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const override;
    size_t getParameterAlignment() const override;
    String toString(int maxLevel = 0) const override
    {
        if (maxLevel <= 0)
            return "SinkConv2D";
        String childLabel = child.node ? child.node->toString(maxLevel - 1) : String("null");
        return String("SinkConv2D(") + childLabel + ")";
    }
};

// Represent a static constant value (embedded in the compiled shader).
ExprImpl constant(float v);
// Represent the output of the current kernel before applying any output transformations.
ExprImpl kernelOutput();

// Check if an expression is a raw buffer() with no transformations.
bool isRawBufferExpr(const ExprImpl& expr);

// Check if an expression contains any buffer() nodes.
bool containsBufferNode(const ExprImpl& expr);

// Check if an expression contains kernelOutput() node.
bool containsKernelOutputNode(const ExprImpl& expr);

template<typename T>
class ExprVisitor
{
public:
    virtual ~ExprVisitor() = default;

    // Main entry point - transforms an expression
    T dispatch(ExprNode* node)
    {
        if (!node)
            return T{};

        // Check cache (handles DAG structure)
        if (auto cached = cache.tryGetValue(node))
            return *cached;

        T result;
        if (auto stridedBuffer = dynamic_cast<StridedBufferNode*>(node))
        {
            result = visitStridedBuffer(stridedBuffer);
        }
        else if (auto contiguousBuffer = dynamic_cast<ContiguousBufferNode*>(node))
        {
            result = visitContiguousBuffer(contiguousBuffer);
        }
        else if (auto constant = dynamic_cast<ConstantNode*>(node))
        {
            result = visitConstant(constant);
        }
        else if (auto uniformConstant = dynamic_cast<UniformConstantNode*>(node))
        {
            result = visitUniformConstant(uniformConstant);
        }
        else if (auto kernelOutput = dynamic_cast<KernelOutputNode*>(node))
        {
            result = visitKernelOutput(kernelOutput);
        }
        else if (auto program = dynamic_cast<ProgramNode*>(node))
        {
            result = visitProgram(program);
        }
        else if (auto binary = dynamic_cast<BinaryNode*>(node))
        {
            result = visitBinary(binary);
        }
        else if (auto unary = dynamic_cast<UnaryNode*>(node))
        {
            result = visitUnary(unary);
        }
        else if (auto broadcast = dynamic_cast<BroadcastNode*>(node))
        {
            result = visitBroadcast(broadcast);
        }
        else if (auto permute = dynamic_cast<PermuteNode*>(node))
        {
            result = visitPermute(permute);
        }
        else if (auto reshape = dynamic_cast<ReshapeNode*>(node))
        {
            result = visitReshape(reshape);
        }
        else if (auto compact = dynamic_cast<CompactNode*>(node))
        {
            result = visitCompact(compact);
        }
        else if (auto transpose = dynamic_cast<TransposeNode*>(node))
        {
            result = visitTranspose(transpose);
        }
        else if (auto index = dynamic_cast<IndexNode*>(node))
        {
            result = visitIndex(index);
        }
        else if (auto slice = dynamic_cast<SliceNode*>(node))
        {
            result = visitSlice(slice);
        }
        else if (auto upsample = dynamic_cast<UpsampleNode*>(node))
        {
            result = visitUpsample(upsample);
        }
        else if (auto duplicate = dynamic_cast<DuplicateNode*>(node))
        {
            result = visitDuplicate(duplicate);
        }
        else if (auto im2col = dynamic_cast<Im2ColNode*>(node))
        {
            result = visitIm2Col(im2col);
        }
        else if (auto concat = dynamic_cast<ConcatNode*>(node))
        {
            result = visitConcat(concat);
        }
        else if (auto gather = dynamic_cast<GatherNode*>(node))
        {
            result = visitGather(gather);
        }
        else
        {
            throw RuntimeErrorException("Unknown ExprNode type in dispatch");
        }
        cache[node] = result;
        return result;
    }

    // Override to customize specific node types
    //
    // Leaf nodes (no children):
    virtual T visitStridedBuffer(StridedBufferNode* node) = 0;
    virtual T visitContiguousBuffer(ContiguousBufferNode* node) = 0;
    virtual T visitConstant(ConstantNode* node) = 0;
    virtual T visitUniformConstant(UniformConstantNode* node) = 0;
    virtual T visitKernelOutput(KernelOutputNode* node) = 0;
    virtual T visitProgram(ProgramNode* node) = 0;
    // Binary nodes (left, right children):
    virtual T visitBinary(BinaryNode* node) = 0;
    // Unary nodes (inner child):
    virtual T visitUnary(UnaryNode* node) = 0;
    virtual T visitBroadcast(BroadcastNode* node) = 0;
    virtual T visitPermute(PermuteNode* node) = 0;
    virtual T visitReshape(ReshapeNode* node) = 0;
    virtual T visitCompact(CompactNode* node) = 0;
    virtual T visitTranspose(TransposeNode* node) = 0;
    virtual T visitIndex(IndexNode* node) = 0;
    virtual T visitSlice(SliceNode* node) = 0;
    virtual T visitUpsample(UpsampleNode* node) = 0;
    virtual T visitDuplicate(DuplicateNode* node) = 0;
    virtual T visitIm2Col(Im2ColNode* node) = 0;
    // Multi-child nodes:
    virtual T visitConcat(ConcatNode* node) = 0;
    virtual T visitGather(GatherNode* node) = 0;

private:
    Dictionary<ExprNode*, T> cache; // Handle DAG, avoid redundant work
};


// ============================================================================
// ExprTransformer: Copy-on-modify expression visitor
// ============================================================================
// Base class for expression transformations. Traverses the expression tree
// and creates modified copies when needed, with proper sharing of unchanged subtrees.
//
// Usage: Subclass and override visitX methods for nodes you want to transform.
// Default behavior: recursively transform children, return original if unchanged.
//
// Example - substitute kernelOutput() with a replacement:
//   class KernelOutputSubstituter : public ExprTransformer {
//       ExprImpl replacement;
//   public:
//       KernelOutputSubstituter(ExprImpl r) : replacement(r) {}
//   protected:
//       ExprImpl visitKernelOutput(KernelOutputNode*) override { return replacement; }
//   };

class ExprTransformer : public ExprVisitor<ExprImpl>
{
public:
    virtual ~ExprTransformer() = default;

    // Main entry point - transforms an expression
    ExprImpl transform(const ExprImpl& expr);

    // Override to customize specific node types
    // Default: recursively transform children, reconstruct if any changed
    // Made public for visitor pattern (called from ExprNode::accept())
    //
    // Leaf nodes (no children):
    virtual ExprImpl visitStridedBuffer(StridedBufferNode* node) override;
    virtual ExprImpl visitContiguousBuffer(ContiguousBufferNode* node) override;
    virtual ExprImpl visitConstant(ConstantNode* node) override;
    virtual ExprImpl visitUniformConstant(UniformConstantNode* node) override;
    virtual ExprImpl visitKernelOutput(KernelOutputNode* node) override;
    virtual ExprImpl visitProgram(ProgramNode* node) override;
    // Binary nodes (left, right children):
    virtual ExprImpl visitBinary(BinaryNode* node) override;
    // Unary nodes (inner child):
    virtual ExprImpl visitUnary(UnaryNode* node) override;
    virtual ExprImpl visitBroadcast(BroadcastNode* node) override;
    virtual ExprImpl visitPermute(PermuteNode* node) override;
    virtual ExprImpl visitReshape(ReshapeNode* node) override;
    virtual ExprImpl visitCompact(CompactNode* node) override;
    virtual ExprImpl visitTranspose(TransposeNode* node) override;
    virtual ExprImpl visitIndex(IndexNode* node) override;
    virtual ExprImpl visitSlice(SliceNode* node) override;
    virtual ExprImpl visitUpsample(UpsampleNode* node) override;
    virtual ExprImpl visitDuplicate(DuplicateNode* node) override;
    virtual ExprImpl visitIm2Col(Im2ColNode* node) override;
    // Multi-child nodes:
    virtual ExprImpl visitConcat(ConcatNode* node) override;
    virtual ExprImpl visitGather(GatherNode* node) override;
};


// Substitute all kernelOutput() nodes in expr with replacement.
// Used to compose output expressions: substituteKernelOutput(silu(kernelOutput()), kernelOutput() +
// bias) produces silu(kernelOutput() + bias).
ExprImpl substituteKernelOutput(const ExprImpl& expr, const ExprImpl& replacement);

// Validates that an output expression is well-formed.
// An output expression should reference kernelOutput() if it references buffer().
// Returns true if valid, false if likely a mistake (has buffer() but no kernelOutput()).
bool isValidOutputExpr(const ExprImpl& expr);

ExprImpl broadcast(ExprImpl inner, ExprImpl shapeOf);
ExprImpl concat(ExprImpl left, ExprImpl right, int axis);
ExprImpl permute(ExprImpl inner, ArrayView<int> dims);
ExprImpl permute(ExprImpl inner, const std::initializer_list<int>& dims);
ExprImpl reshape(
    ExprImpl inner,
    ExprImpl targetShapeExpr,
    int targetRank,
    int innerRank,
    bool areDimsPowOf2 = false);
ExprImpl compact(ExprImpl inner, int firstDim, int dimCount, int innerRank);
ExprImpl gather(ExprImpl table, ExprImpl indices);
ExprImpl gather(ExprImpl table, ExprImpl indices, ElementType indicesElementType);
ExprImpl transpose(ExprImpl inner, int dim0, int dim1);
ExprImpl index(ExprImpl like, uint32_t axis = 0);

// Slice along a specific axis: extracts [start, start+size) along axis
// axis can be negative (-1 = last axis, -2 = second-to-last, etc.)
ExprImpl slice(ExprImpl inner, int axis, int start, int size);

// Convenience: slice along the last dimension
ExprImpl sliceLastDim(ExprImpl inner, int start, int size);

// Duplicate (tile) a dimension by a constant factor
// E.g., duplicate(input, 0, 2) with input [1, H, W, C] → output [2, H, W, C]
// The data is replicated along the specified dimension
ExprImpl duplicate(ExprImpl inner, int dim, int times);

// Upsample spatial dimensions by the given factor (nearest-neighbor)
// Assumes NHWC layout by default (heightDim=1, widthDim=2)
ExprImpl upsample(ExprImpl inner, uint32_t factor, uint32_t heightDim = 1, uint32_t widthDim = 2);

// Convenience: 2x nearest-neighbor upsampling (most common case)
inline ExprImpl upsample2x(ExprImpl inner)
{
    return upsample(inner, 2);
}

// Im2col transformation for convolution via GEMM
// Transforms [N, H, W, IC] input into [1, IC*KH*KW, N*OH*OW] matrix
// where OH = (H + 2*padH - kernelH) / strideH + 1
//       OW = (W + 2*padW - kernelW) / strideW + 1
//
// K-dimension uses IC-minor ordering for optimal NHWC coalescing:
//   row = kh * KW * IC + kw * IC + ic
//
// Use with BatchGemmKernel where:
//   A = weight reshaped to [1, OC, IC*KH*KW]
//   B = im2col(input, ...) = [1, IC*KH*KW, N*OH*OW]
//   Output = A @ B = [1, OC, N*OH*OW]

// Static variant: all parameters known at construction
ExprImpl im2col(
    ExprImpl inner,
    uint32_t kernelH,
    uint32_t kernelW,
    uint32_t strideH,
    uint32_t strideW,
    uint32_t padH,
    uint32_t padW,
    uint32_t inputH,
    uint32_t inputW,
    uint32_t inputC,
    uint32_t batchSize);

// Dynamic variant: some params as ExprImpl (can be uniformConstant for runtime binding)
// This allows creating the GEMM kernel once and reusing it for different input sizes.
ExprImpl im2col(
    ExprImpl inner,
    uint32_t kernelH,
    uint32_t kernelW,
    uint32_t strideH,
    uint32_t strideW,
    uint32_t inputC,
    ExprImpl padH,
    ExprImpl padW,
    ExprImpl inputH,
    ExprImpl inputW,
    ExprImpl outputH,
    ExprImpl outputW,
    ExprImpl batchSize);

// Represent the output buffer that the kernel writes to.
SinkExprImpl bufferSink(ElementType storageType = ElementType::Unknown);
// Represent a dense output buffer (contiguous last dim).
SinkExprImpl contiguousBufferSink(ElementType storageType = ElementType::Unknown);
// Represent a general strided output sink (fallback).
SinkExprImpl stridedBufferSink(ElementType storageType = ElementType::Unknown);
// Subregion sink: writes to a sub-region of a pre-allocated buffer.
// Strides are computed from the output buffer's physical shape, allowing writes
// to interior sub-regions of larger tensors. The caller must set the byte offset
// on the output TensorView before calling queueExecute.
// totalElements: total element count of the full buffer (-1 = caller pre-allocates).
SinkExprImpl subregionSink(int totalElements = -1, ElementType storageType = ElementType::Unknown);
// Resolve the storage element type for a sink expression.
ElementType resolveSinkStorageElementType(const SinkExprImpl& sinkExpr, ElementType defaultType);

// Represent a permutation transformation (reorders dimensions) on the output buffer.
SinkExprImpl permute(SinkExprImpl child, const std::initializer_list<int>& dims);

// Logically reshape output to match the target shape (no physical layout change).
SinkExprImpl reshape(
    SinkExprImpl child,
    ExprImpl targetShapeExpr,
    int targetRank,
    bool areDimsPowOf2 = false);

// Transforms GEMM output [1, OC, N*OH*OW] → [N, OH, OW, OC] for Conv2D im2col path.
// Decomposes the flattened spatial dimension and permutes channels to last position.
SinkExprImpl conv2DOutputSink(SinkExprImpl child, ExprImpl outputH, ExprImpl outputW);

// Represent a partitioning transformation on the output buffer. The logical output
// tensor of the kernel is split into partitions of size `partitionSize` along dimension
// `dimIndex`, and each partition becomes a new outer-most dimension in the physical output buffer.
// For example, if a kernel produces the following 2D tensor:
//   row0: [1 2 3 4]
//   row1: [5 6 7 8]
// Then applying partition(bufferSink(), 1, 2) would split dimension 1 into partitions
// of size 2 (columns):
//   partition 0:
//     row0: [1 2]
//     row1: [5 6]
//   partition 1:
//     row0: [3 4]
//     row1: [7 8]
// The partitions would be laid out in the physical buffer as:
//   partition 0, row0: [1 2]
//   partition 0, row1: [5 6]
//   partition 1, row0: [3 4]
//   partition 1, row1: [7 8]
// In short, the final physical shape would be
// [originalDim1/partitionSize, originalDim0, partitionSize].
SinkExprImpl partition(SinkExprImpl child, uint32_t dimIndex, uint32_t partitionSize);

// Offset one dimension's coordinate before forwarding to child sink.
// physicalDimSize: total size of the offset dimension in the physical buffer.
//   Use OffsetSinkNode::kUnknownPhysicalDim if not needed (resolvePhysicalShape will throw).
SinkExprImpl offsetSink(
    SinkExprImpl child,
    int dimIndex,
    ExprImpl offsetExpr,
    int physicalDimSize = OffsetSinkNode::kUnknownPhysicalDim);

ExprImpl min(ExprImpl l, ExprImpl r);
ExprImpl max(ExprImpl l, ExprImpl r);

ExprImpl neg(ExprImpl i); // -ExprImpl
ExprImpl exp(ExprImpl i);
ExprImpl log(ExprImpl i);
ExprImpl sin(ExprImpl i);
ExprImpl cos(ExprImpl i);
ExprImpl abs(ExprImpl i);
ExprImpl sqrt(ExprImpl i);
ExprImpl pow(ExprImpl base, ExprImpl exponent);
ExprImpl floor(ExprImpl i);
ExprImpl ceil(ExprImpl i);
ExprImpl rsqrt(ExprImpl i);

// Activations

// Represent the ReLU activation function, f(x) = max(0, x)
ExprImpl relu(ExprImpl i);
// Represent the Sigmoid activation function, f(x) = 1 / (1 + exp(-x))
ExprImpl sigmoid(ExprImpl i);
// Represent the Tanh activation function, f(x) = tanh(x)
ExprImpl tanh(ExprImpl i);
// Represent the SiLU (Swish) activation function, f(x) = x * sigmoid(x)
ExprImpl silu(ExprImpl i);
// Represent the GELU activation function, f(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
ExprImpl gelu(ExprImpl i);

// QuickGELU activation (used by CLIP): f(x) = x * sigmoid(1.702 * x)
// This is a faster approximation of GELU used in OpenAI's CLIP model.
ExprImpl quickGelu(ExprImpl x);

// Operator Overload for Negation
inline ExprImpl operator-(ExprImpl i)
{
    return neg(i);
}

ExprImpl operator+(ExprImpl l, ExprImpl r);
ExprImpl operator-(ExprImpl l, ExprImpl r);
ExprImpl operator*(ExprImpl l, ExprImpl r);
ExprImpl operator/(ExprImpl l, ExprImpl r);

inline ExprImpl operator*(ExprImpl l, float r)
{
    return l * constant(r);
}
inline ExprImpl operator+(ExprImpl l, float r)
{
    return l + constant(r);
}
inline ExprImpl operator-(ExprImpl l, float r)
{
    return l - constant(r);
}
inline ExprImpl operator/(ExprImpl l, float r)
{
    return l / constant(r);
}
inline ExprImpl operator*(float l, ExprImpl r)
{
    return constant(l) * r;
}
inline ExprImpl operator+(float l, ExprImpl r)
{
    return constant(l) + r;
}

// --- Composite Helpers (No new shader code needed!) ---

// clamp(x, min, max) -> min(max(x, min_val), max_val)
inline ExprImpl clamp(ExprImpl x, ExprImpl minVal, ExprImpl maxVal)
{
    return min(max(x, minVal), maxVal);
}

inline ExprImpl clamp(ExprImpl x, float minVal, float maxVal)
{
    return clamp(x, constant(minVal), constant(maxVal));
}

// lerp(a, b, t) -> a + (b - a) * t
inline ExprImpl lerp(ExprImpl a, ExprImpl b, ExprImpl t)
{
    return a + (b - a) * t;
}

// leakyRelu(x, alpha) -> max(x, x * alpha)
inline ExprImpl leakyRelu(ExprImpl x, float alpha)
{
    return max(x, x * alpha);
}

// =========================================================================
// 6. Kernel Wrapper
// =========================================================================
//
// Standalone elementwise operation kernel.
//
// FUSION OPPORTUNITY: Many elementwise ops can be fused into other kernels!
//
// Instead of:
//   ElementwiseKernel siluKernel(ctx, ElementType::Float32, silu(buffer()), rank, SinkExprImpl());
//   // ... execute via COM queueExecute ...
//   conv.queueExecute(task, convOut, siluOut, padding);
//
// Prefer (fused into conv input):
//   LegacyConv2DKernel conv(ctx, ..., silu(buffer()), kernelOutput(), bufferSink());
//   conv.queueExecute(task, convOut, normOut, padding);
//
// Common fusable operations:
// - silu(), relu(), gelu() -> fuse into Conv2D/Linear input expression
// - clamp() -> fuse into Conv2D/Linear output expression
// - upsample2x() -> fuse into Conv2D input expression
// - a + b (residual) -> consider if one input can write directly
// - permute() -> use transpose() in BatchGemm expressions
//
// Only use standalone ElementwiseKernel when:
// - The result is consumed by multiple downstream kernels
// - The adjacent kernel doesn't support expression fusion
// - Complex expression trees that span multiple operations

class ElementwiseKernel : public KernelBase
{
    ComPtr<rhi::IComputePipeline> pipeline;
    ExprImpl root;
    InferencingContext* context;
    ElementType elementType;
    int knownRank;
    SinkExprImpl outputSink; // Optional: when set, writes via sink instead of flat buffer.

    ProgramNode program;

public:
    // Create an elementwise kernel with the specified element type and optional sink expression.
    // When a sink is provided, the kernel writes via the sink (e.g., strided/subregion writes)
    // instead of a flat contiguous output buffer.
    // Pass SinkExprImpl() (empty) to use the default contiguous buffer sink.
    ElementwiseKernel(
        InferencingContext* ctx,
        ElementType elementType,
        ExprImpl rootNode,
        int knownRank,
        SinkExprImpl sinkExpr);

    // -- IKernel overrides --
    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* task,
        const TensorView* output,
        const TensorView* inputs,
        uint32_t inputCount,
        const float* uniformConstants,
        uint32_t uniformConstantCount,
        const void* dynamicParams) override;

    ElementType getElementType() const { return elementType; }

private:
    void queueExecuteImpl(InferencingTask& task, EvalContext& ctx, TensorView output);
};

// Propgate the tensor rank from the root node to leaf nodes, and store
// the propagated rank in the leaf nodes. Returning a map from node to rank.
void propagateRankFromRootToLeaf(ExprRankInfo& info, ExprImpl root, int rootRank);

// Propgate the tensor rank from the leaf nodes to the root node, and store
// the propagated rank in the root node. Returning the propagated rank of the root node.
int propagateRankFromLeafToRoot(ExprRankInfo& info, ExprImpl root, int leafRank);

// Propgate the tensor rank from the root node to the sink node, and store
// the propagated rank in the sink node. Returning new ExprImpl tree with
// sink node updated to have the propagated rank.
SinkExprImpl propagateRankFromRootToSink(ExprImpl root, int rootRank);

enum class ProgramKind
{
    Input,
    Output,
};

ProgramNode compileExprToProgram(
    ProgramKind kind,
    ExprImpl root,
    int* globalRegCounter,
    int knownRank);

inline ProgramNode compileExprToInputProgram(ExprImpl root, int* globalRegCounter, int knownRank)
{
    return compileExprToProgram(ProgramKind::Input, root, globalRegCounter, knownRank);
}

inline ProgramNode compileExprToOutputProgram(ExprImpl root, int* globalRegCounter, int knownRank)
{
    return compileExprToProgram(ProgramKind::Output, root, globalRegCounter, knownRank);
}

} // namespace mlkl
