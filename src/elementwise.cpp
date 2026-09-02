// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "elementwise.h"

#include "fastdiv.h"
#include "kernel-base.h"
#include "kernel-com-bridge.h"

#include <mutex>
#include <set>

namespace mlkl
{

static bool isPowerOfTwo(int value);
static uint32_t log2OfPowerOfTwo(int value);

static BufferNode* tryGetBufferNode(ExprNode* node, bool& useContiguous)
{
    if (auto contig = dynamic_cast<ContiguousBufferNode*>(node))
    {
        useContiguous = true;
        return contig;
    }
    if (auto strided = dynamic_cast<StridedBufferNode*>(node))
    {
        useContiguous = false;
        return strided;
    }
    return nullptr;
}

struct FusedBufferViewInfo
{
    BufferNode* bufferNode = nullptr;
    Shape outputShape;
    uint64_t baseOffsetElems = 0;
    bool useContiguous = false;
    bool hasCustomStrides = false;
    Slang::Array<uint32_t, 8> customStrides = {};
    int customStrideCount = 0;
};

static void packFusedBufferView(
    ParameterWriter& writer,
    const EvalContext& ctx,
    const FusedBufferViewInfo& info)
{
    writer.beginStruct();
    bool hasAddr = false;
    if (auto* tvp = ctx.tryGetBufferInput(info.bufferNode->sequenceNumber))
    {
        if (*tvp)
        {
            uint64_t baseAddr = tvp->getDeviceAddress();
            uint64_t offsetBytes = info.baseOffsetElems * tvp->getElementSize();
            writer.writePointer(baseAddr + offsetBytes);
            hasAddr = true;
        }
    }
    if (!hasAddr)
    {
        writer.writePointer(0);
    }

    if (info.hasCustomStrides)
    {
        writer.writeBytes(
            info.customStrides.getBuffer(),
            info.customStrideCount * sizeof(uint32_t));
        writer.endStruct();
        return;
    }

    int rank = info.outputShape.getRank();
    auto strides = computeDenseStrides(info.outputShape);
    if (info.useContiguous)
    {
        if (rank > 1)
            writer.writeBytes(strides.getBuffer(), (rank - 1) * sizeof(uint32_t));
    }
    else
    {
        writer.writeBytes(strides.getBuffer(), rank * sizeof(uint32_t));
    }
    writer.endStruct();
}

static bool tryGetFusedReshapeView(
    const ReshapeNode& node,
    const EvalContext& ctx,
    FusedBufferViewInfo& outInfo)
{
    bool useContiguous = false;
    auto* bufferNode = tryGetBufferNode(node.inner.node.Ptr(), useContiguous);
    if (!bufferNode)
        return false;

    Shape targetShape = node.targetShapeExpr->resolveShape(ctx);
    Shape innerShape = node.inner.node->resolveShape(ctx);
    if (targetShape.getRank() != node.targetRank || innerShape.getRank() != node.innerRank)
        return false;
    if (innerShape.getElementCount() != targetShape.getElementCount())
        return false;

    outInfo.bufferNode = bufferNode;
    outInfo.outputShape = targetShape;
    outInfo.baseOffsetElems = 0;
    outInfo.useContiguous = useContiguous;
    return true;
}

static bool tryGetFusedCompactView(
    const CompactNode& node,
    const EvalContext& ctx,
    FusedBufferViewInfo& outInfo)
{
    bool useContiguous = false;
    auto* bufferNode = tryGetBufferNode(node.inner.node.Ptr(), useContiguous);
    if (!bufferNode)
        return false;

    Shape outputShape = node.resolveShape(ctx);
    if (outputShape.getRank() <= 0)
        return false;

    outInfo.bufferNode = bufferNode;
    outInfo.outputShape = outputShape;
    outInfo.baseOffsetElems = 0;
    outInfo.useContiguous = useContiguous;
    return true;
}

static bool tryGetFusedSliceView(
    const SliceNode& node,
    const EvalContext& ctx,
    FusedBufferViewInfo& outInfo)
{
    bool useContiguous = false;
    auto* bufferNode = tryGetBufferNode(node.inner.node.Ptr(), useContiguous);
    if (!bufferNode)
        return false;

    Shape innerShape = node.inner.node->resolveShape(ctx);
    int trueAxis = node.axis;
    if (trueAxis < 0)
        trueAxis += innerShape.getRank();
    if (trueAxis < 0 || trueAxis >= innerShape.getRank())
        return false;
    if (trueAxis != 0 && trueAxis != innerShape.getRank() - 1)
        return false;

    Shape outputShape = node.resolveShape(ctx);
    auto innerStrides = computeDenseStrides(innerShape);
    uint64_t baseOffsetElems = (uint64_t)node.start * innerStrides[trueAxis];

    outInfo.bufferNode = bufferNode;
    outInfo.outputShape = outputShape;
    outInfo.baseOffsetElems = baseOffsetElems;
    outInfo.useContiguous = useContiguous;
    outInfo.hasCustomStrides = false;
    outInfo.customStrideCount = 0;

    if (trueAxis == innerShape.getRank() - 1)
    {
        outInfo.useContiguous = false;
        outInfo.hasCustomStrides = true;
        outInfo.customStrideCount = innerShape.getRank();
        outInfo.customStrides.setCount(innerStrides.getCount());
        for (int i = 0; i < outInfo.customStrideCount; ++i)
            outInfo.customStrides[i] = (uint32_t)innerStrides[i];
    }

    return true;
}

// =========================================================================
// Global Pipeline Cache
// =========================================================================

struct ContextPipelineCache
{
    Dictionary<String, ComPtr<rhi::IComputePipeline>> pipelines;
};

static std::mutex gCacheMutex;
static Dictionary<InferencingContext*, ContextPipelineCache> gPipelineCache;

// =========================================================================
// Helpers
// =========================================================================

String getSlangBinaryOpName(BinaryOp op)
{
    switch (op)
    {
    case BinaryOp::Add:
        return "Add";
    case BinaryOp::Sub:
        return "Sub";
    case BinaryOp::Mul:
        return "Mul";
    case BinaryOp::Div:
        return "Div";
    case BinaryOp::Min:
        return "Min";
    case BinaryOp::Max:
        return "Max";
    case BinaryOp::Pow:
        return "Pow";
    default:
        return "Unknown";
    }
}

String getSlangUnaryOpName(UnaryOp op)
{
    switch (op)
    {
    case UnaryOp::Neg:
        return "Neg";
    case UnaryOp::Exp:
        return "Exp";
    case UnaryOp::Log:
        return "Log";
    case UnaryOp::Sin:
        return "Sin";
    case UnaryOp::Cos:
        return "Cos";
    case UnaryOp::Abs:
        return "Abs";
    case UnaryOp::Sqrt:
        return "Sqrt";
    case UnaryOp::Relu:
        return "Relu";
    case UnaryOp::Sigmoid:
        return "Sigmoid";
    case UnaryOp::Tanh:
        return "Tanh";
    case UnaryOp::Silu:
        return "Silu";
    case UnaryOp::Gelu:
        return "Gelu";
    case UnaryOp::Floor:
        return "Floor";
    case UnaryOp::Ceil:
        return "Ceil";
    case UnaryOp::Rsqrt:
        return "Rsqrt";
    default:
        return "Unknown";
    }
}

String genExprType(
    ExprNode* node,
    const Dictionary<ExprNode*, int>& mapNodeToId,
    const ExprCompileInfo& compileInfo);
String genDefType(
    ExprNode* node,
    const Dictionary<ExprNode*, int>& mapNodeToId,
    const ExprCompileInfo& compileInfo);
ProgramNode compileExprToProgram(ProgramKind kind, ExprImpl root, int* globalRegCounter, int knownRank);

static void validateElementTypeMatch(ElementType actual, ElementType expected, const char* context)
{
    if (actual != expected)
    {
        String message = String("ElementwiseKernel: ") + context +
                         " element type mismatch. Expected " + getSlangElementTypeName(expected) +
                         " but got " + getSlangElementTypeName(actual);
        throw TypeMismatchException(message);
    }
}

// =========================================================================
// Node Implementations
// =========================================================================

// --- BufferNode ---

Shape BufferNode::resolveShape(const EvalContext& ctx) const
{
    if (auto* tv = ctx.tryGetBufferInput(sequenceNumber))
        return tv->shape;
    return Shape();
}

ResolvedShapeAndType BufferNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    auto& tv = ctx.getBufferInput(sequenceNumber);
    validateElementTypeMatch(tv.elementType, expectedElementType, "input");
    return {tv.shape, tv.elementType};
}

void StridedBufferNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    TensorView tv;
    bool hasAddr = false;
    if (auto* tvp = ctx.tryGetBufferInput(sequenceNumber))
    {
        tv = *tvp;
        if (tv)
        {
            writer.writePointer(tv.getDeviceAddress());
            hasAddr = true;
        }
    }
    if (!hasAddr)
    {
        writer.writePointer(0);
    }
    int shapeRank = tv.shape.getRank();
    auto strides = computeDenseStrides(tv.shape);
    writer.writeBytes(strides.getBuffer(), shapeRank * sizeof(uint32_t));
    writer.endStruct();
}

void ContiguousBufferNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    TensorView tv;
    bool hasAddr = false;
    if (auto* tvp = ctx.tryGetBufferInput(sequenceNumber))
    {
        tv = *tvp;
        if (tv)
        {
            writer.writePointer(tv.getDeviceAddress());
            hasAddr = true;
        }
    }
    if (!hasAddr)
    {
        writer.writePointer(0);
    }

    // Pack dense strides (last stride is 1). This is the same packing as the legacy BufferView,
    // but the Slang type can skip stride==1 branching in vec4 loads/stores.
    int shapeRank = tv.shape.getRank();
    auto strides = computeDenseStrides(tv.shape);
    if (shapeRank > 1)
        writer.writeBytes(strides.getBuffer(), (shapeRank - 1) * sizeof(uint32_t));
    writer.endStruct();
}

// --- ConstantNode ---
void ConstantNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    writer.write(value);
    writer.endStruct();
}

// --- UniformConstantNode ---
void UniformConstantNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    if (sequenceNumber >= 0 && sequenceNumber < ctx.uniformConstants.getCount())
    {
        writer.write(ctx.getUniformConstant(sequenceNumber));
        writer.endStruct();
        return;
    }
    writer.write(0.0f);
    writer.endStruct();
}


// --- BroadcastNode ---

BroadcastNode::BroadcastNode(ExprImpl inner, ExprImpl targetShape)
    : inner(inner), targetShapeOf(targetShape)
{
}

String BroadcastNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Broadcast<" + elemTypeName + ", " + innerProgram->getSlangTypeName(compileInfo) + ">";
}

Shape BroadcastNode::resolveShape(const EvalContext& ctx) const
{
    auto outputShape = targetShapeOf->resolveShape(ctx);
    auto inputShape = inner->resolveShape(ctx);

    // 1. Allow scalars (Rank 0 broadcasts to anything)
    if (inputShape.isScalar())
        return outputShape;

    // 2. Allow Inner Rank <= Target Rank
    if (inputShape.getRank() != outputShape.getRank())
    {
        throw ShapeMismatchException("BroadcastNode: rank mismatch!");
    }

    // 3. Right-Aligned Compatibility Check
    int rankDiff = outputShape.getRank() - inputShape.getRank();

    for (int i = 0; i < inputShape.getRank(); i++)
    {
        // Map Inner[i] to Output[i + rankDiff]
        int inDim = inputShape[i];
        int outDim = outputShape[i + rankDiff];

        // Standard Broadcasting Rule: Dims must match or one must be 1
        if (inDim != outDim && inDim != 1)
        {
            // Optional: You might allow outDim=1 if inDim!=1?
            // Usually broadcasting allows 1 -> N, but not N -> M.
            throw ShapeMismatchException("BroadcastNode: Dimension mismatch");
        }
    }

    return outputShape;
}

ResolvedShapeAndType BroadcastNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner->resolveShapeAndType(ctx, expectedElementType);
    if (targetShapeOf)
        targetShapeOf->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void BroadcastNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // Pack parameters for the inner program first.
    innerProgram->pack(writer, ctx);

    // We compute metadata at runtime based on shapes
    Shape innerShape = inner.node->resolveShape(ctx);
    const Shape& targetShape = targetShapeOf->resolveShape(ctx);

    int rankDiff = targetShape.getRank() - innerShape.getRank();

    // Compute innerStrides: 0 means broadcast (zero out coord), 1 means pass through
    // When a dimension is broadcast (inner dim = 1, target dim > 1), we set stride to 0
    // When dimensions match, we set stride to 1 (pass through the coord)
    uint32_t innerStrides[8] = {0};

    for (int i = 0; i < targetShape.getRank(); i++)
    {
        int innerIdx = i - rankDiff;
        if (innerIdx >= 0 && innerIdx < innerShape.getRank())
        {
            int iDim = innerShape[innerIdx];
            int tDim = targetShape[i];
            // If dimensions match, pass through; if inner is 1 (broadcast), zero out
            innerStrides[i] = (iDim == tDim) ? 1 : 0;
        }
        else
        {
            // Dimension doesn't exist in inner (leading dims from rank difference)
            innerStrides[i] = 0;
        }
    }

    // Pack Metadata
    uint32_t rank = (uint32_t)targetShape.getRank();
    writer.write(rank);

    writer.writeBytes(innerStrides, sizeof(innerStrides));
    writer.endStruct();
}

// --- PermuteNode ---

PermuteNode::PermuteNode(ExprImpl inner, ArrayView<int> dims)
    : inner(inner), dims(dims)
{
    validateDims();
}

PermuteNode::PermuteNode(ExprImpl inner, const std::initializer_list<int>& dims)
    : inner(inner)
{
    for (auto d : dims)
        this->dims.add(d);
    validateDims();
}


String PermuteNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Permute<" + elemTypeName + ", " + innerProgram->getSlangTypeName(compileInfo) + ">";
}

IndexNode::IndexNode(ExprImpl like, uint32_t axis)
    : like(like), axis(axis)
{
}

String IndexNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Index<" + elemTypeName + ">";
}

Shape IndexNode::resolveShape(const EvalContext& ctx) const
{
    return like.node->resolveShape(ctx);
}

ResolvedShapeAndType IndexNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    like.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void IndexNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    writer.write(axis);
    writer.endStruct();
}

Shape PermuteNode::resolveShape(const EvalContext& ctx) const
{
    Shape innerShape = inner.node->resolveShape(ctx);
    if (innerShape.isScalar())
        return innerShape;
    if (innerShape.getRank() != dims.getCount())
        throw ShapeMismatchException("Permute: Rank mismatch with permutation indices");

    List<int> newDims;
    for (int i : dims)
    {
        if (i < 0 || i >= innerShape.getRank())
            throw ShapeMismatchException("Permute: Invalid dimension index");
        newDims.add(innerShape[i]);
    }
    return Shape(newDims.getBuffer(), (int)newDims.getCount());
}

ResolvedShapeAndType PermuteNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void PermuteNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    innerProgram->pack(writer, ctx);
    Shape innerShape = inner.node->resolveShape(ctx);
    Shape outShape = resolveShape(ctx);

    uint32_t rank = (uint32_t)outShape.getRank();
    writer.write(rank);

    // Build permutation map: permMap[i] = j means output coord[i] maps to inner coord[j]
    // This is exactly the dims array we already have.
    uint32_t permMap[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 0; i < (int)dims.getCount(); ++i)
    {
        permMap[i] = (uint32_t)dims[i];
    }

    writer.writeBytes(permMap, sizeof(permMap));
    writer.endStruct();
}

void PermuteNode::validateDims()
{
    Index maxRank = dims.getCount();
    if (maxRank > 8)
        throw ShapeMismatchException("Permute: Max rank supported is 8");

    Array<bool, 8> seen;
    seen.setCount(maxRank);
    for (Index i = 0; i < seen.getCount(); i++)
        seen[i] = false;
    for (auto d : dims)
    {
        if (d < 0 || d >= maxRank)
            throw ShapeMismatchException("Permute: Dimension index out of range");
        if (seen[d])
            throw ShapeMismatchException("Permute: Duplicate dimension index");
        seen[d] = true;
    }
}

// --- ReshapeNode ---

ReshapeNode::ReshapeNode(
    ExprImpl inner,
    ExprImpl targetShapeExpr,
    int targetRank,
    int innerRank,
    bool areDimsPowOf2)
    : inner(inner)
    , targetShapeExpr(targetShapeExpr)
    , targetRank(targetRank)
    , innerRank(innerRank)
    , areDimsPowOf2(areDimsPowOf2)
{
}

String ReshapeNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    bool useContiguous = false;
    if (tryGetBufferNode(inner.node.Ptr(), useContiguous))
    {
        String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
        const char* viewName = useContiguous ? "ContiguousBufferView" : "StridedBufferView";
        return StringBuilder() << viewName << "<" << elemTypeName << ", " << targetRank << ">";
    }
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Reshape<" + elemTypeName + ", " + innerProgram->getSlangTypeName(compileInfo) + ", " +
           String(innerRank) + ", " + String(targetRank) + ", " +
           (areDimsPowOf2 ? "true" : "false") + ">";
}

Shape ReshapeNode::resolveShape(const EvalContext& ctx) const
{
    Shape targetShape = targetShapeExpr->resolveShape(ctx);
    Shape innerShape = inner->resolveShape(ctx);

    if (targetShape.getRank() != targetRank)
        throw ShapeMismatchException("Reshape: target shape rank mismatch.");
    if (innerRank > 0 && innerShape.getRank() != innerRank)
        throw ShapeMismatchException("Reshape: inner shape rank mismatch.");
    if (innerShape.getElementCount() != targetShape.getElementCount())
        throw ShapeMismatchException("Reshape: element count mismatch.");
    return targetShape;
}

ResolvedShapeAndType ReshapeNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void ReshapeNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    FusedBufferViewInfo fusedInfo;
    if (tryGetFusedReshapeView(*this, ctx, fusedInfo))
    {
        packFusedBufferView(writer, ctx, fusedInfo);
        return;
    }

    writer.beginStruct();
    logInfo(
        "Reshape pack: start=%zu (maxAlign=%zu)\n",
        writer.buffer.getCount(),
        writer.maxAlignment);
    innerProgram->pack(writer, ctx);
    logInfo(
        "Reshape pack: after innerProgram=%zu (maxAlign=%zu)\n",
        writer.buffer.getCount(),
        writer.maxAlignment);

    Shape targetShape = targetShapeExpr->resolveShape(ctx);
    Shape innerShape = inner.node->resolveShape(ctx);

    if (targetShape.getRank() != targetRank)
        throw ShapeMismatchException("Reshape: target shape rank mismatch.");
    if (innerShape.getRank() != innerRank)
        throw ShapeMismatchException("Reshape: inner shape rank mismatch.");
    if (innerShape.getElementCount() != targetShape.getElementCount())
        throw ShapeMismatchException("Reshape: element count mismatch.");

    bool dimsPow2 = true;
    for (int i = 0; i < innerShape.getRank(); ++i)
    {
        if (!isPowerOfTwo(innerShape[i]))
        {
            dimsPow2 = false;
            break;
        }
    }
    for (int i = 0; i < targetShape.getRank(); ++i)
    {
        if (!isPowerOfTwo(targetShape[i]))
        {
            dimsPow2 = false;
            break;
        }
    }
    if (areDimsPowOf2 && !dimsPow2)
    {
        throw ShapeMismatchException(
            "Reshape: areDimsPowOf2 is true but shapes are not powers of two.");
    }

    uint32_t sourceDims[8] = {};
    uint32_t sourceMp[8] = {};
    uint32_t sourceL[8] = {};
    uint32_t targetDims[8] = {};
    uint32_t targetMp[8] = {};
    uint32_t targetL[8] = {};
    for (int i = 0; i < innerShape.getRank(); ++i)
    {
        uint32_t dim = (uint32_t)innerShape[i];
        sourceDims[i] = dim;
        computeFastDiv(dim, sourceMp[i], sourceL[i]);
    }
    for (int i = 0; i < targetShape.getRank(); ++i)
    {
        uint32_t dim = (uint32_t)targetShape[i];
        targetDims[i] = dim;
        computeFastDiv(dim, targetMp[i], targetL[i]);
    }

    writer.writeBytes(sourceDims, innerShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(sourceMp, innerShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(sourceL, innerShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetDims, targetShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetMp, targetShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetL, targetShape.getRank() * sizeof(uint32_t));
    logInfo(
        "Reshape pack: after dims=%zu (maxAlign=%zu)\n",
        writer.buffer.getCount(),
        writer.maxAlignment);
    writer.endStruct();
}

String ReshapeNode::toStringWithContext(const EvalContext* ctx, int maxLevel) const
{
    if (!ctx || maxLevel <= 0)
        return toString(maxLevel);

    try
    {
        FusedBufferViewInfo fusedInfo;
        if (tryGetFusedReshapeView(*this, *ctx, fusedInfo))
        {
            return fusedInfo.useContiguous ? String("Buffer") : String("StridedBuf");
        }
    }
    catch (...)
    {
    }
    return toString(maxLevel);
}

// --- CompactNode ---

CompactNode::CompactNode(ExprImpl inner, int firstDim, int dimCount, int innerRank)
    : inner(inner), firstDim(firstDim), dimCount(dimCount), innerRank(innerRank)
{
}

String CompactNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    bool useContiguous = false;
    int outputRank = innerRank > 0 ? (innerRank - dimCount + 1) : 0;
    if (outputRank > 0 && tryGetBufferNode(inner.node.Ptr(), useContiguous))
    {
        String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
        const char* viewName = useContiguous ? "ContiguousBufferView" : "StridedBufferView";
        return StringBuilder() << viewName << "<" << elemTypeName << ", " << outputRank << ">";
    }
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Compact<" + elemTypeName + ", " + innerProgram->getSlangTypeName(compileInfo) + ", " +
           String(innerRank) + ", " + String(firstDim) + ", " + String(dimCount) + ">";
}

Shape CompactNode::resolveShape(const EvalContext& ctx) const
{
    Shape innerShape = inner->resolveShape(ctx);
    if (innerRank > 0 && innerShape.getRank() != innerRank)
        throw ShapeMismatchException("Compact: inner shape rank mismatch.");
    if (firstDim < 0 || dimCount <= 0)
        throw ShapeMismatchException("Compact: invalid firstDim/dimCount.");
    if (firstDim + dimCount > innerShape.getRank())
        throw ShapeMismatchException("Compact: compact range out of bounds.");

    List<int> outDims;
    for (int i = 0; i < firstDim; ++i)
        outDims.add(innerShape[i]);
    int compacted = 1;
    for (int i = 0; i < dimCount; ++i)
        compacted *= innerShape[firstDim + i];
    outDims.add(compacted);
    for (int i = firstDim + dimCount; i < innerShape.getRank(); ++i)
        outDims.add(innerShape[i]);
    return Shape(outDims.getBuffer(), (int)outDims.getCount());
}

ResolvedShapeAndType CompactNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void CompactNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    FusedBufferViewInfo fusedInfo;
    if (tryGetFusedCompactView(*this, ctx, fusedInfo))
    {
        packFusedBufferView(writer, ctx, fusedInfo);
        return;
    }

    writer.beginStruct();
    innerProgram->pack(writer, ctx);

    Shape innerShape = inner.node->resolveShape(ctx);
    if (innerRank > 0 && innerShape.getRank() != innerRank)
        throw ShapeMismatchException("Compact: inner shape rank mismatch.");
    if (firstDim < 0 || dimCount <= 0)
        throw ShapeMismatchException("Compact: invalid firstDim/dimCount.");
    if (firstDim + dimCount > innerShape.getRank())
        throw ShapeMismatchException("Compact: compact range out of bounds.");

    uint32_t compactDims[8] = {};
    uint32_t compactMp[8] = {};
    uint32_t compactL[8] = {};
    for (int i = 0; i < dimCount; ++i)
    {
        uint32_t dim = (uint32_t)innerShape[firstDim + i];
        compactDims[i] = dim;
        computeFastDiv(dim, compactMp[i], compactL[i]);
    }
    writer.writeBytes(compactDims, dimCount * sizeof(uint32_t));
    writer.writeBytes(compactMp, dimCount * sizeof(uint32_t));
    writer.writeBytes(compactL, dimCount * sizeof(uint32_t));
    writer.endStruct();
}

String CompactNode::toStringWithContext(const EvalContext* ctx, int maxLevel) const
{
    if (!ctx || maxLevel <= 0)
        return toString(maxLevel);

    try
    {
        FusedBufferViewInfo fusedInfo;
        if (tryGetFusedCompactView(*this, *ctx, fusedInfo))
        {
            return fusedInfo.useContiguous ? String("Buffer") : String("StridedBuf");
        }
    }
    catch (...)
    {
    }
    return toString(maxLevel);
}

// --- GatherNode ---

GatherNode::GatherNode(ExprImpl table, ExprImpl indices)
    : table(table), indices(indices)
{
}

GatherNode::GatherNode(ExprImpl table, ExprImpl indices, ElementType indicesElementType)
    : table(table)
    , indices(indices)
    , indicesElementTypeOverride(true)
    , indicesElementType(indicesElementType)
{
}

String GatherNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    // Gather<T, TableProgram, IndexT, IndicesProgram>
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    ElementType indexElemType =
        indicesElementTypeOverride ? indicesElementType : compileInfo.elementType;
    String indexElemTypeName = getSlangElementTypeName(indexElemType);
    ExprCompileInfo indexCompileInfo = compileInfo;
    indexCompileInfo.elementType = indexElemType;
    return "Gather<" + elemTypeName + ", " + tableProgram->getSlangTypeName(compileInfo) + ", " +
           indexElemTypeName + ", " + indicesProgram->getSlangTypeName(indexCompileInfo) + ">";
}

Shape GatherNode::resolveShape(const EvalContext& ctx) const
{
    Shape tableShape = table.node->resolveShape(ctx);
    Shape idxShape = indices.node->resolveShape(ctx);

    // Basic Embedding Validation:
    // Table should be [NumClasses, Dim]
    // Indices should be [Batch]
    // Output is [Batch, Dim]

    if (tableShape.getRank() != 2)
        throw ShapeMismatchException("Gather: Table must be 2D");
    if (idxShape.getRank() != 1)
        throw ShapeMismatchException("Gather: Indices must be 1D");

    return Shape{idxShape[0], tableShape[1]};
}

ResolvedShapeAndType GatherNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    auto tableResolved = table.node->resolveShapeAndType(ctx, expectedElementType);
    validateElementTypeMatch(tableResolved.elementType, expectedElementType, "gather table");

    ElementType indexType = indicesElementTypeOverride ? indicesElementType : expectedElementType;
    auto indicesResolved = indices.node->resolveShapeAndType(ctx, indexType);
    validateElementTypeMatch(indicesResolved.elementType, indexType, "gather indices");

    Shape tableShape = tableResolved.shape;
    Shape idxShape = indicesResolved.shape;
    if (tableShape.getRank() != 2)
        throw ShapeMismatchException("Gather: Table must be 2D");
    if (idxShape.getRank() != 1)
        throw ShapeMismatchException("Gather: Indices must be 1D");
    return {Shape{idxShape[0], tableShape[1]}, expectedElementType};
}

void GatherNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // Pack dependencies - no additional fields needed since coords are passed directly
    tableProgram->pack(writer, ctx);
    indicesProgram->pack(writer, ctx);
    writer.endStruct();
}

// --- TransposeNode ---

TransposeNode::TransposeNode(ExprImpl inner, int d0, int d1)
    : inner(inner), dim0(d0), dim1(d1)
{
}

String TransposeNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return "Transpose<" + elemTypeName + ", " + innerProgram->getSlangTypeName(compileInfo) + ">";
}

Shape TransposeNode::resolveShape(const EvalContext& ctx) const
{
    Shape s = inner.node->resolveShape(ctx);
    int rank = s.getRank();

    // Handle negative indices
    int d0 = dim0 < 0 ? rank + dim0 : dim0;
    int d1 = dim1 < 0 ? rank + dim1 : dim1;

    if (d0 < 0 || d0 >= rank || d1 < 0 || d1 >= rank)
        throw ShapeMismatchException("Transpose: Invalid dimension index");

    // Swap dimensions
    List<int> newDims;
    for (int i = 0; i < rank; i++)
        newDims.add(s[i]);
    std::swap(newDims[d0], newDims[d1]);

    return Shape(newDims.getBuffer(), (int)newDims.getCount());
}

void TransposeNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // First, pack the innerProgram in the main linear list.
    innerProgram->pack(writer, ctx);

    Shape innerShape = inner.node->resolveShape(ctx);
    int rank = innerShape.getRank();

    int d0 = dim0 < 0 ? rank + dim0 : dim0;
    int d1 = dim1 < 0 ? rank + dim1 : dim1;

    // Only need to pack the two dimension indices to swap
    writer.write((uint32_t)d0);
    writer.write((uint32_t)d1);
    writer.endStruct();
}

// --- ConcatNode ---

ConcatNode::ConcatNode(ExprImpl left, ExprImpl right, int axis)
    : left(left), right(right), axis(axis)
{
}

String ConcatNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return StringBuilder() << "Concat<" << elemTypeName << ", "
                           << leftProgram->getSlangTypeName(compileInfo) << ", "
                           << rightProgram->getSlangTypeName(compileInfo) << ">";
}

Shape ConcatNode::resolveShape(const EvalContext& ctx) const
{
    Shape l = left.node->resolveShape(ctx);
    Shape r = right.node->resolveShape(ctx);

    if (l.getRank() != r.getRank())
        throw ShapeMismatchException("Concat: Rank mismatch");

    // Handle negative axis
    int trueAxis = getAxis();
    if (trueAxis < 0)
        trueAxis += l.getRank();

    if (trueAxis < 0 || trueAxis >= l.getRank())
        throw ShapeMismatchException("Concat: Invalid axis");

    List<int> dims;
    for (int i = 0; i < l.getRank(); i++)
    {
        if (i == trueAxis)
        {
            dims.add(l[i] + r[i]);
        }
        else
        {
            if (l[i] != r[i])
                throw ShapeMismatchException("Concat: Dimension mismatch off-axis");
            dims.add(l[i]);
        }
    }
    return Shape(dims.getBuffer(), (int)dims.getCount());
}

ResolvedShapeAndType Im2ColNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    padHExpr.node->resolveShapeAndType(ctx, expectedElementType);
    padWExpr.node->resolveShapeAndType(ctx, expectedElementType);
    inputHExpr.node->resolveShapeAndType(ctx, expectedElementType);
    inputWExpr.node->resolveShapeAndType(ctx, expectedElementType);
    outputHExpr.node->resolveShapeAndType(ctx, expectedElementType);
    outputWExpr.node->resolveShapeAndType(ctx, expectedElementType);
    batchSizeExpr.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

ResolvedShapeAndType DuplicateNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

ResolvedShapeAndType SliceNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

ResolvedShapeAndType ConcatNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    left.node->resolveShapeAndType(ctx, expectedElementType);
    right.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

ResolvedShapeAndType TransposeNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void ConcatNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // 1. Pack Inner Programs
    leftProgram->pack(writer, ctx);
    rightProgram->pack(writer, ctx);

    // 2. Resolve Shapes
    Shape lShape = left.node->resolveShape(ctx);

    int trueAxis = getAxis();

    if (trueAxis < 0)
        trueAxis += lShape.getRank();

    // 3. Pack Scalars (Axis, Split Point)
    // Axis
    writer.write((uint32_t)trueAxis);
    // Split Point (Size of Left at Axis)
    writer.write((uint32_t)lShape[trueAxis]);
    writer.endStruct();
}

// =========================================================================
// SLICE NODE
// =========================================================================

SliceNode::SliceNode(ExprImpl inner, int axis, int start, int size)
    : inner(inner), axis(axis), start(start), size(size)
{
}

String SliceNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    int innerRank = 0;
    if (compileInfo.rankInfo.mapNodeToRank.tryGetValue(inner.node.Ptr(), innerRank))
    {
        int trueAxis = axis;
        if (trueAxis < 0)
            trueAxis += innerRank;
        if (trueAxis >= 0 && trueAxis < innerRank && (trueAxis == 0 || trueAxis == innerRank - 1))
        {
            bool useContiguous = false;
            if (tryGetBufferNode(inner.node.Ptr(), useContiguous))
            {
                String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
                const char* viewName = nullptr;
                if (trueAxis == innerRank - 1)
                {
                    viewName = "StridedBufferView";
                }
                else
                {
                    viewName = useContiguous ? "ContiguousBufferView" : "StridedBufferView";
                }
                return StringBuilder()
                       << viewName << "<" << elemTypeName << ", " << innerRank << ">";
            }
        }
    }
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return StringBuilder() << "Slice<" << elemTypeName << ", "
                           << innerProgram->getSlangTypeName(compileInfo) << ">";
}

Shape SliceNode::resolveShape(const EvalContext& ctx) const
{
    Shape innerShape = inner.node->resolveShape(ctx);

    // Handle negative axis
    int trueAxis = axis;
    if (trueAxis < 0)
        trueAxis += innerShape.getRank();

    if (trueAxis < 0 || trueAxis >= innerShape.getRank())
        throw ShapeMismatchException("Slice: Invalid axis");

    // Validate bounds
    int dimSize = innerShape[trueAxis];
    if (start < 0 || start >= dimSize || start + size > dimSize)
        throw ShapeMismatchException("Slice: Out of bounds");

    // Build output shape with sliced dimension
    Shape result;
    for (int i = 0; i < innerShape.getRank(); i++)
    {
        if (i == trueAxis)
        {
            result.dims[result.rank++] = size;
        }
        else
        {
            result.dims[result.rank++] = innerShape[i];
        }
    }
    return result;
}

void SliceNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    FusedBufferViewInfo fusedInfo;
    if (tryGetFusedSliceView(*this, ctx, fusedInfo))
    {
        packFusedBufferView(writer, ctx, fusedInfo);
        return;
    }

    writer.beginStruct();
    // Pack inner program
    innerProgram->pack(writer, ctx);

    // Resolve true axis
    Shape innerShape = inner.node->resolveShape(ctx);
    int trueAxis = axis;
    if (trueAxis < 0)
        trueAxis += innerShape.getRank();

    // Pack axis and start offset
    writer.write((uint32_t)trueAxis);
    writer.write((uint32_t)start);
    writer.endStruct();
}

String SliceNode::toStringWithContext(const EvalContext* ctx, int maxLevel) const
{
    if (!ctx || maxLevel <= 0)
        return toString(maxLevel);

    try
    {
        FusedBufferViewInfo fusedInfo;
        if (tryGetFusedSliceView(*this, *ctx, fusedInfo))
        {
            return fusedInfo.useContiguous ? String("Buffer") : String("StridedBuf");
        }
    }
    catch (...)
    {
    }
    return toString(maxLevel);
}

// =========================================================================
// DUPLICATE NODE
// =========================================================================

DuplicateNode::DuplicateNode(ExprImpl inner, int dim, int times)
    : inner(inner), dim(dim), times(times)
{
}

String DuplicateNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return StringBuilder() << "Duplicate<" << elemTypeName << ", "
                           << innerProgram->getSlangTypeName(compileInfo) << ">";
}

Shape DuplicateNode::resolveShape(const EvalContext& ctx) const
{
    Shape innerShape = inner.node->resolveShape(ctx);

    // Handle negative dim
    int trueDim = dim;
    if (trueDim < 0)
        trueDim += innerShape.getRank();

    if (trueDim < 0 || trueDim >= innerShape.getRank())
        throw ShapeMismatchException("Duplicate: Invalid dimension");

    // Build output shape with duplicated dimension
    Shape result;
    for (int i = 0; i < innerShape.getRank(); i++)
    {
        if (i == trueDim)
        {
            result.dims[result.rank++] = innerShape[i] * times;
        }
        else
        {
            result.dims[result.rank++] = innerShape[i];
        }
    }
    return result;
}

void DuplicateNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // Pack inner program
    innerProgram->pack(writer, ctx);

    // Resolve true dim
    Shape innerShape = inner.node->resolveShape(ctx);
    int trueDim = dim;
    if (trueDim < 0)
        trueDim += innerShape.getRank();

    // Compute stride for the duplicated dimension
    // For input [1, H, W, C] with dim=0, the stride is H*W*C
    int stride = 1;
    for (int i = trueDim + 1; i < innerShape.getRank(); i++)
    {
        stride *= innerShape[i];
    }

    // Pack: dim, originalSize, stride
    writer.write((uint32_t)trueDim);
    writer.write((uint32_t)innerShape[trueDim]);
    writer.write((uint32_t)stride);
    writer.endStruct();
}

// =========================================================================
// UPSAMPLE NODE
// =========================================================================

UpsampleNode::UpsampleNode(ExprImpl inner, uint32_t factor, uint32_t heightDim, uint32_t widthDim)
    : inner(inner), factor(factor), heightDim(heightDim), widthDim(widthDim)
{
}

String UpsampleNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return StringBuilder() << "Upsample<" << elemTypeName << ", "
                           << innerProgram->getSlangTypeName(compileInfo) << ", " << factor << ", "
                           << heightDim << ", " << widthDim << ">";
}

Shape UpsampleNode::resolveShape(const EvalContext& ctx) const
{
    Shape innerShape = inner.node->resolveShape(ctx);

    // Upsample the spatial dimensions
    Shape result;
    for (int i = 0; i < innerShape.getRank(); i++)
    {
        if (i == (int)heightDim || i == (int)widthDim)
        {
            result.dims[result.rank++] = innerShape[i] * factor;
        }
        else
        {
            result.dims[result.rank++] = innerShape[i];
        }
    }
    return result;
}

ResolvedShapeAndType UpsampleNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void UpsampleNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    innerProgram->pack(writer, ctx);
    writer.endStruct();
}

ExprImpl upsample(ExprImpl inner, uint32_t factor, uint32_t heightDim, uint32_t widthDim)
{
    return new UpsampleNode(inner, factor, heightDim, widthDim);
}

// ============================================================================
// Im2ColNode Implementation
// ============================================================================

// Helper to resolve an ExprImpl to uint32_t (works for both constant and uniformConstant)
static uint32_t resolveExprToUint(ExprImpl expr, const EvalContext& ctx)
{
    // Try as ConstantNode first
    if (auto* constNode = dynamic_cast<ConstantNode*>(expr.node.Ptr()))
    {
        return (uint32_t)constNode->getValue();
    }

    // Try as UniformConstantNode (lookup in context)
    if (auto* ucNode = dynamic_cast<UniformConstantNode*>(expr.node.Ptr()))
    {
        return (uint32_t)ctx.getUniformConstant(ucNode->sequenceNumber);
    }

    throw KernelValidationException("Im2ColNode: Cannot resolve expression to uint32_t");
}

Im2ColNode::Im2ColNode(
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
    ExprImpl batchSize)
    : inner(inner)
    , kernelH(kernelH)
    , kernelW(kernelW)
    , strideH(strideH)
    , strideW(strideW)
    , inputC(inputC)
    , padHExpr(padH)
    , padWExpr(padW)
    , inputHExpr(inputH)
    , inputWExpr(inputW)
    , outputHExpr(outputH)
    , outputWExpr(outputW)
    , batchSizeExpr(batchSize)
{
}

String Im2ColNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return StringBuilder() << "Im2Col<" << elemTypeName << ", "
                           << innerProgram->getSlangTypeName(compileInfo) << ">";
}

Shape Im2ColNode::resolveShape(const EvalContext& ctx) const
{
    // Output shape is [1, K, N] where:
    //   K = IC * KH * KW (reduction dimension for GEMM)
    //   N = Batch * OH * OW (all batches and spatial positions flattened together)
    //
    // NOTE: The leading 1 is intentional and NOT the input batch size!
    // We flatten the input batch dimension into the column dimension (N = Batch * OH * OW),
    // so one large GEMM processes all batch elements together. This is more efficient than
    // doing Batch separate smaller GEMMs. The batch index is recovered in the Slang eval()
    // by decoding: n = col / (OH * OW).
    //
    // The leading 1 is just the GEMM batch dimension required by BatchGemmKernel's [B,K,N] API.
    uint32_t kSize = inputC * kernelH * kernelW;
    uint32_t oh = resolveExprToUint(outputHExpr, ctx);
    uint32_t ow = resolveExprToUint(outputWExpr, ctx);
    uint32_t batch = resolveExprToUint(batchSizeExpr, ctx);
    uint32_t spatialSize = batch * oh * ow;
    return Shape(1, kSize, spatialSize);
}

void Im2ColNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    writer.beginStruct();
    // 1. Pack inner program
    innerProgram->pack(writer, ctx);

    // 2. Pack im2col parameters (fixed)
    writer.write(kernelH);
    writer.write(kernelW);
    writer.write(strideH);
    writer.write(strideW);

    // 3. Pack variable parameters (resolved from ExprImpl)
    writer.write(resolveExprToUint(padHExpr, ctx));
    writer.write(resolveExprToUint(padWExpr, ctx));
    writer.write(resolveExprToUint(inputHExpr, ctx));
    writer.write(resolveExprToUint(inputWExpr, ctx));
    writer.write(inputC);
    writer.write(resolveExprToUint(outputHExpr, ctx));
    writer.write(resolveExprToUint(outputWExpr, ctx));
    writer.write(resolveExprToUint(batchSizeExpr, ctx));
    writer.endStruct();
}

// Static variant: converts uint32_t to constant() expressions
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
    uint32_t batchSize)
{
    uint32_t outputH = (inputH + 2 * padH - kernelH) / strideH + 1;
    uint32_t outputW = (inputW + 2 * padW - kernelW) / strideW + 1;

    return new Im2ColNode(
        inner,
        kernelH,
        kernelW,
        strideH,
        strideW,
        inputC,
        constant((float)padH),
        constant((float)padW),
        constant((float)inputH),
        constant((float)inputW),
        constant((float)outputH),
        constant((float)outputW),
        constant((float)batchSize));
}

// Dynamic variant: accepts ExprImpl directly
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
    ExprImpl batchSize)
{
    return new Im2ColNode(
        inner,
        kernelH,
        kernelW,
        strideH,
        strideW,
        inputC,
        padH,
        padW,
        inputH,
        inputW,
        outputH,
        outputW,
        batchSize);
}

// =========================================================================
// BUFFER SINK (The Terminal Node)
// =========================================================================

void BufferSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    // Verify that the logical shape matches the output buffer shape.
    if (evalCtx.logicalShape != evalCtx.outputBuffer.shape)
    {
        throw ShapeMismatchException(
            "BufferSink: Logical shape does not match output buffer shape.");
    }

    writer.beginStruct();
    writer.writePointer(evalCtx.outputBuffer.getDeviceAddress());

    uint32_t rank = (uint32_t)evalCtx.logicalShape.getRank();

    // Calculate and write physical strides based on the buffer's physical shape.
    auto strides = computeDenseStrides(evalCtx.outputBuffer.shape);

    uint32_t strideArr[8] = {0};
    for (int i = 0; i < (int)rank; ++i)
    {
        strideArr[i] = (uint32_t)strides[i];
    }
    writer.writeBytes(strideArr, sizeof(strideArr));
    writer.endStruct();
}

// =========================================================================
// PERMUTE SINK (The Address Transformer)
// =========================================================================


PermuteSinkNode::PermuteSinkNode(SinkExprImpl child, const std::initializer_list<int>& dims)
    : child(child)
{
    for (auto d : dims)
        this->dims.add(d);
}

static bool tryFoldPermuteSinkToStridedBuffer(
    const PermuteSinkNode& node,
    const SinkExprEvalContext& evalCtx,
    Slang::Array<uint32_t, 8>& outStrides,
    int& outRank)
{
    if (!dynamic_cast<BufferSinkNode*>(node.child.node.Ptr()))
        return false;

    outRank = evalCtx.logicalShape.getRank();
    if (node.dims.getCount() != outRank)
        return false;

    int invMap[8] = {};
    for (int i = 0; i < outRank; ++i)
        invMap[i] = -1;
    for (int i = 0; i < outRank; ++i)
    {
        int d = node.dims[i];
        if (d < 0 || d >= outRank || invMap[d] >= 0)
            return false;
        invMap[d] = i;
    }
    for (int i = 0; i < outRank; ++i)
    {
        if (invMap[i] < 0)
            return false;
    }

    auto physStrides = computeDenseStrides(evalCtx.outputBuffer.shape);
    outStrides.setCount(physStrides.getCount());
    for (int i = 0; i < outRank; ++i)
        outStrides[i] = physStrides[invMap[i]];
    return true;
}

String PermuteSinkNode::getSlangTypeName(ElementType elemType, int rank, ElementType storageDefault)
    const
{
    String elemTypeName = getSlangElementTypeName(elemType);
    if (auto bufferSink = dynamic_cast<BufferSinkNode*>(child.node.Ptr()))
    {
        ElementType fallback = (storageDefault != ElementType::Unknown) ? storageDefault : elemType;
        ElementType storageType = bufferSink->getStorageElementType() == ElementType::Unknown
                                      ? fallback
                                      : bufferSink->getStorageElementType();
        StringBuilder sb;
        sb << "StridedBufferSink<" << elemTypeName << ", " << getSlangElementTypeName(storageType)
           << ", " << rank << ">";
        return sb.produceString();
    }
    // Detect special case: only two dimension are swapped in the permutation.
    // Use the simpler SwapDimSink instead for better performance.
    if (dims.getCount() == rank)
    {
        int dim0 = -1;
        int dim1 = -1;
        for (int i = 0; i < rank; ++i)
        {
            if (dims[i] != i)
            {
                if (dim0 < 0)
                    dim0 = i;
                else if (dim1 < 0)
                    dim1 = i;
                else
                {
                    dim0 = -1;
                    dim1 = -1;
                    break;
                }
            }
        }
        if (dim0 >= 0 && dim1 >= 0 && dims[dim0] == dim1 && dims[dim1] == dim0)
        {
            bool preservedContiguity = dims[rank - 1] == (rank - 1);
            StringBuilder sb;
            sb << "SwapDimSink<" << elemTypeName << ", "
               << child.node->getSlangTypeName(elemType, rank, storageDefault) << ", "
               << (preservedContiguity ? "true" : "false") << ", " << rank << ", " << dim0 << ", "
               << dim1 << ">";
            return sb.produceString();
        }
    }

    StringBuilder sb;
    sb << "PermuteSink<" << elemTypeName << ", "
       << child.node->getSlangTypeName(elemType, rank, storageDefault) << ", " << rank;
    for (int d : dims)
    {
        sb << ", IntConst<" << d << ">";
    }
    sb << ">";
    return sb.produceString();
}

Shape PermuteSinkNode::resolvePhysicalShape(const Shape& logicalShape) const
{
    // 1. "Peel" or transform the current logical shape into the child's space.
    // E.g., incoming [B, H, S, D] with dims {0, 2, 1, 3} -> transformed [B, S, H, D]
    ShortList<int, 8> transformedDims;
    for (int i = 0; i < dims.getCount(); ++i)
    {
        transformedDims.add(logicalShape[dims[i]]);
    }
    auto transformedDimsView = transformedDims.getArrayView();
    Shape transformedShape(transformedDimsView.getBuffer(), (int)transformedDims.getCount());

    // 2. Delegate to child to find the ultimate physical layout
    return child.node->resolvePhysicalShape(transformedShape);
}

// Alignment is the max of child and local uints (4)
size_t PermuteSinkNode::getParameterAlignment() const
{
    return std::max((size_t)4, child.node->getParameterAlignment());
}

void PermuteSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    Slang::Array<uint32_t, 8> foldedStrides = {};
    int foldRank = 0;
    if (tryFoldPermuteSinkToStridedBuffer(*this, evalCtx, foldedStrides, foldRank))
    {
        writer.beginStruct();
        writer.writePointer(evalCtx.outputBuffer.getDeviceAddress());
        uint32_t strideArr[8] = {0};
        for (int i = 0; i < foldRank; ++i)
            strideArr[i] = foldedStrides[i];
        writer.writeBytes(strideArr, sizeof(strideArr));
        writer.endStruct();
        return;
    }

    writer.beginStruct();
    // 1. Transform the logical shape for the child
    // e.g., if parent is [2, 3] and we swap {1, 0}, child sees [3, 2]
    List<int> childDims;
    for (int d : dims)
    {
        // dims is our permutation map
        childDims.add(evalCtx.logicalShape[d]);
    }
    Shape childLogicalShape(childDims.getBuffer(), (int)childDims.getCount());

    // 2. Update Context and pass down
    SinkExprEvalContext childCtx = evalCtx;
    childCtx.logicalShape = childLogicalShape;
    child.node->pack(writer, childCtx);
    writer.endStruct();
}

// =========================================================================
// RESHAPE SINK
// =========================================================================

static bool isPowerOfTwo(int value)
{
    return value > 0 && ((value & (value - 1)) == 0);
}

static uint32_t log2OfPowerOfTwo(int value)
{
    uint32_t result = 0;
    while (value > 1)
    {
        value >>= 1;
        ++result;
    }
    return result;
}

ReshapeSinkNode::ReshapeSinkNode(
    SinkExprImpl child,
    ExprImpl targetShapeExpr,
    int targetRank,
    bool areDimsPowOf2)
    : child(child)
    , targetShapeExpr(targetShapeExpr)
    , targetRank(targetRank)
    , areDimsPowOf2(areDimsPowOf2)
{
}

enum class FoldedSinkKind
{
    None,
    Contiguous,
    Strided
};

static FoldedSinkKind tryGetReshapeSinkFoldKind(
    const ReshapeSinkNode& node,
    const SinkExprEvalContext& evalCtx)
{
    if (auto contig = dynamic_cast<ContiguousBufferSinkNode*>(node.child.node.Ptr()))
    {
        SLANG_UNUSED(contig);
        return FoldedSinkKind::Contiguous;
    }
    if (auto strided = dynamic_cast<StridedBufferSinkNode*>(node.child.node.Ptr()))
    {
        SLANG_UNUSED(strided);
        return FoldedSinkKind::Strided;
    }
    if (auto subregion = dynamic_cast<SubregionBufferSinkNode*>(node.child.node.Ptr()))
    {
        SLANG_UNUSED(subregion);
        return FoldedSinkKind::Strided;
    }
    return FoldedSinkKind::None;
}

String ReshapeSinkNode::getSlangTypeName(ElementType elemType, int rank, ElementType storageDefault)
    const
{
    String elemTypeName = getSlangElementTypeName(elemType);
    ElementType fallback = (storageDefault != ElementType::Unknown) ? storageDefault : elemType;
    if (auto contig = dynamic_cast<ContiguousBufferSinkNode*>(child.node.Ptr()))
    {
        ElementType storageType = contig->getStorageElementType() == ElementType::Unknown
                                      ? fallback
                                      : contig->getStorageElementType();
        StringBuilder sb;
        sb << "ContiguousBufferSink<" << elemTypeName << ", "
           << getSlangElementTypeName(storageType) << ", " << rank << ">";
        return sb.produceString();
    }
    if (auto strided = dynamic_cast<StridedBufferSinkNode*>(child.node.Ptr()))
    {
        ElementType storageType = strided->getStorageElementType() == ElementType::Unknown
                                      ? fallback
                                      : strided->getStorageElementType();
        StringBuilder sb;
        sb << "StridedBufferSink<" << elemTypeName << ", " << getSlangElementTypeName(storageType)
           << ", " << rank << ">";
        return sb.produceString();
    }
    if (auto subregion = dynamic_cast<SubregionBufferSinkNode*>(child.node.Ptr()))
    {
        ElementType storageType = subregion->getStorageElementType() == ElementType::Unknown
                                      ? fallback
                                      : subregion->getStorageElementType();
        StringBuilder sb;
        sb << "StridedBufferSink<" << elemTypeName << ", " << getSlangElementTypeName(storageType)
           << ", " << rank << ">";
        return sb.produceString();
    }
    StringBuilder sb;
    sb << "ReshapeSink<" << elemTypeName << ", "
       << child.node->getSlangTypeName(elemType, targetRank, storageDefault) << ", " << rank << ", "
       << targetRank << ", " << (areDimsPowOf2 ? "true" : "false") << ">";
    return sb.produceString();
}

Shape ReshapeSinkNode::resolvePhysicalShape(const Shape& logicalOutputShape) const
{
    return child.node->resolvePhysicalShape(logicalOutputShape);
}

size_t ReshapeSinkNode::getParameterAlignment() const
{
    return std::max((size_t)4, child.node->getParameterAlignment());
}

void ReshapeSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    EvalContext ctx;
    ctx.bufferInputs = evalCtx.bufferInputs;
    ctx.uniformConstants = evalCtx.uniformConstants;

    Shape targetShape = targetShapeExpr.node->resolveShape(ctx);
    if (targetShape.getRank() != targetRank)
    {
        throw ShapeMismatchException("ReshapeSink: target shape rank mismatch.");
    }

    if (evalCtx.logicalShape.getElementCount() != targetShape.getElementCount())
    {
        throw ShapeMismatchException("ReshapeSink: element count mismatch.");
    }

    bool dimsPow2 = true;
    for (int i = 0; i < evalCtx.logicalShape.getRank(); ++i)
    {
        if (!isPowerOfTwo(evalCtx.logicalShape[i]))
        {
            dimsPow2 = false;
            break;
        }
    }
    for (int i = 0; i < targetShape.getRank(); ++i)
    {
        if (!isPowerOfTwo(targetShape[i]))
        {
            dimsPow2 = false;
            break;
        }
    }

    if (areDimsPowOf2 && !dimsPow2)
    {
        throw ShapeMismatchException(
            "ReshapeSink: areDimsPowOf2 is true but shapes are not powers of two.");
    }

    FoldedSinkKind foldKind = tryGetReshapeSinkFoldKind(*this, evalCtx);
    if (foldKind != FoldedSinkKind::None)
    {
        bool isSubregion = dynamic_cast<SubregionBufferSinkNode*>(child.node.Ptr()) != nullptr;
        if (!isSubregion &&
            evalCtx.outputBuffer.shape.getElementCount() != evalCtx.logicalShape.getElementCount())
        {
            throw ShapeMismatchException("ReshapeSink: output buffer size mismatch.");
        }

        writer.beginStruct();
        writer.writePointer(evalCtx.outputBuffer.getDeviceAddress());

        // For subregion sinks, compute strides from the output buffer's physical shape
        // (which may be larger than the logical shape). For normal sinks, use logical shape.
        uint32_t rank = (uint32_t)evalCtx.logicalShape.getRank();
        auto strides = isSubregion ? computeDenseStrides(evalCtx.outputBuffer.shape)
                                   : computeDenseStrides(evalCtx.logicalShape);
        if (foldKind == FoldedSinkKind::Contiguous)
        {
            uint32_t strideArr[8] = {0};
            int count = std::min((int)rank, 8);
            for (int i = 0; i < count; ++i)
                strideArr[i] = (uint32_t)strides[i];
            writer.writeBytes(strideArr, sizeof(strideArr));
        }
        else
        {
            uint32_t strideArr[8] = {0};
            for (int i = 0; i < (int)rank; ++i)
                strideArr[i] = (uint32_t)strides[i];
            writer.writeBytes(strideArr, sizeof(strideArr));
        }
        writer.endStruct();
        return;
    }

    writer.beginStruct();
    SinkExprEvalContext childCtx = evalCtx;
    childCtx.logicalShape = targetShape;

    child.node->pack(writer, childCtx);

    writer.align(sizeof(uint32_t));

    uint32_t logicalDims[8] = {};
    uint32_t logicalMp[8] = {};
    uint32_t logicalL[8] = {};
    uint32_t targetDims[8] = {};
    uint32_t targetMp[8] = {};
    uint32_t targetL[8] = {};

    for (int i = 0; i < evalCtx.logicalShape.getRank(); ++i)
    {
        uint32_t dim = (uint32_t)evalCtx.logicalShape[i];
        logicalDims[i] = dim;
        computeFastDiv(dim, logicalMp[i], logicalL[i]);
    }
    for (int i = 0; i < targetShape.getRank(); ++i)
    {
        uint32_t dim = (uint32_t)targetShape[i];
        targetDims[i] = dim;
        computeFastDiv(dim, targetMp[i], targetL[i]);
    }

    writer.writeBytes(logicalDims, evalCtx.logicalShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(logicalMp, evalCtx.logicalShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(logicalL, evalCtx.logicalShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetDims, targetShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetMp, targetShape.getRank() * sizeof(uint32_t));
    writer.writeBytes(targetL, targetShape.getRank() * sizeof(uint32_t));
    writer.endStruct();
}

String ReshapeSinkNode::toStringWithContext(const SinkExprEvalContext* ctx, int maxLevel) const
{
    if (!ctx || maxLevel <= 0)
        return toString(maxLevel);
    FoldedSinkKind foldKind = tryGetReshapeSinkFoldKind(*this, *ctx);
    if (foldKind == FoldedSinkKind::Contiguous)
        return "SinkBuf";
    if (foldKind == FoldedSinkKind::Strided)
        return "SinkStrided";
    return toString(maxLevel);
}

// =========================================================================
// PARTITION SINK
// =========================================================================

// =========================================================================
// OFFSET SINK
// =========================================================================

OffsetSinkNode::OffsetSinkNode(SinkExprImpl child, int dimIndex, ExprImpl offsetExpr, int physicalDimSize)
    : child(child), dimIndex(dimIndex), offsetExpr(offsetExpr), physicalDimSize(physicalDimSize)
{
}

String OffsetSinkNode::getSlangTypeName(ElementType elemType, int rank, ElementType storageDefault)
    const
{
    StringBuilder sb;
    sb << "OffsetSink<" << getSlangElementTypeName(elemType) << ", "
       << child.node->getSlangTypeName(elemType, rank, storageDefault) << ", " << dimIndex << ">";
    return sb.produceString();
}

Shape OffsetSinkNode::resolvePhysicalShape(const Shape& logicalShape) const
{
    if (physicalDimSize == kUnknownPhysicalDim)
    {
        throw KernelValidationException(
            "OffsetSinkNode::resolvePhysicalShape: physical dimension size is unknown. "
            "Provide physicalDimSize at construction or pre-allocate the output buffer.");
    }
    Shape expanded = logicalShape;
    expanded.dims[dimIndex] = physicalDimSize;
    return child.node->resolvePhysicalShape(expanded);
}

size_t OffsetSinkNode::getParameterAlignment() const
{
    return std::max((size_t)4, child.node->getParameterAlignment());
}

void OffsetSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    writer.beginStruct();
    // Expand the logical shape at the offset dimension so the child (BufferSink)
    // sees the full physical dimension size and computes correct strides.
    Shape expandedShape = evalCtx.logicalShape;
    expandedShape.dims[dimIndex] = evalCtx.outputBuffer.shape[dimIndex];

    SinkExprEvalContext childCtx = evalCtx;
    childCtx.logicalShape = expandedShape;
    child.node->pack(writer, childCtx);

    // Resolve and write the runtime offset value
    auto resolveInt = [&](ExprImpl expr) -> int
    {
        if (auto* constNode = dynamic_cast<ConstantNode*>(expr.node.Ptr()))
            return (int)constNode->getValue();
        if (auto* ucNode = dynamic_cast<UniformConstantNode*>(expr.node.Ptr()))
            return (int)evalCtx.getUniformConstant(ucNode->sequenceNumber);
        throw KernelValidationException("OffsetSinkNode: Cannot resolve offset expression");
    };
    writer.write<int>(resolveInt(offsetExpr));
    writer.endStruct();
}

SinkExprImpl offsetSink(SinkExprImpl child, int dimIndex, ExprImpl offsetExpr, int physicalDimSize)
{
    return SinkExprImpl(new OffsetSinkNode(child, dimIndex, offsetExpr, physicalDimSize));
}

// =========================================================================
// PARTITION SINK
// =========================================================================

PartitionSinkNode::PartitionSinkNode(SinkExprImpl child, uint32_t dimIndex, uint32_t partitionSize)
    : child(child), dimIndex(dimIndex), partitionSize(partitionSize)
{
}

String PartitionSinkNode::getSlangTypeName(
    ElementType elemType,
    int rank,
    ElementType storageDefault) const
{
    String elemTypeName = getSlangElementTypeName(elemType);
    StringBuilder sb;
    sb << "PartitionSink<" << elemTypeName << ", "
       << child.node->getSlangTypeName(elemType, rank + 1, storageDefault) << "," << rank << ","
       << dimIndex << "," << partitionSize << ">";
    return sb.produceString();
}

Shape PartitionSinkNode::getChildLogicalShape(const Shape& logicalShape) const
{
    // Transform the incoming logical shape into the "Partitioned" layout
    // Logical [M, W] -> Physical [N, M, S]
    int rank = logicalShape.getRank();
    ShortList<int, 8> partitionedDims;

    int partitionCount = logicalShape[dimIndex] / partitionSize;
    // Insert the "Partition ID" as the new outermost dimension (Dim
    if (logicalShape[dimIndex] % partitionSize != 0)
    {
        throw ShapeMismatchException(
            "PartitionSink: Dimension size not divisible by partition size");
    }
    partitionedDims.add(partitionCount);

    for (int i = 0; i < rank; ++i)
    {
        if (i == (int)dimIndex)
        {
            // The split dimension is reduced to the size of a single partition
            partitionedDims.add(partitionSize);
        }
        else
        {
            partitionedDims.add(logicalShape[i]);
        }
    }

    auto partitionedView = partitionedDims.getArrayView();
    Shape partitionedShape(partitionedView.getBuffer(), (int)partitionedDims.getCount());
    return partitionedShape;
}

Shape PartitionSinkNode::resolvePhysicalShape(const Shape& logicalShape) const
{

    Shape partitionedShape = getChildLogicalShape(logicalShape);

    // Ask the child to resolve its physical shape based on this new layout
    // If the child is a Permute, it will swap these new 3D dims.
    // If the child is a BufferSink, it will accept this 3D shape as final.
    return child.node->resolvePhysicalShape(partitionedShape);
}

// Alignment is the max of child and local uints (4)
size_t PartitionSinkNode::getParameterAlignment() const
{
    return std::max((size_t)4, child.node->getParameterAlignment());
}

void PartitionSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    writer.beginStruct();
    Shape childLogicalShape = getChildLogicalShape(evalCtx.logicalShape);

    // Update Context and pass down
    SinkExprEvalContext childCtx = evalCtx;
    childCtx.logicalShape = childLogicalShape;
    child.node->pack(writer, childCtx);
    writer.endStruct();
}

// --- Conv2DOutputSinkNode ---
// Transforms [1, OC, N*OH*OW] → [N, OH, OW, OC]

Conv2DOutputSinkNode::Conv2DOutputSinkNode(SinkExprImpl child, ExprImpl outputH, ExprImpl outputW)
    : child(child), outputHExpr(outputH), outputWExpr(outputW)
{
}

String Conv2DOutputSinkNode::getSlangTypeName(
    ElementType elemType,
    int rank,
    ElementType storageDefault) const
{
    return String("Conv2DOutputSink<") + getSlangElementTypeName(elemType) + ", " +
           child.node->getSlangTypeName(elemType, rank + 1, storageDefault) + ">";
}

Shape Conv2DOutputSinkNode::resolvePhysicalShape(const Shape& logicalOutputShape) const
{
    // Logical shape: [1, OC, N*OH*OW]
    // Physical shape: [N, OH, OW, OC]
    // We can't compute this without knowing OH, OW, which are runtime values.
    // For now, delegate to child - the actual shape resolution happens at pack time.
    return child.node->resolvePhysicalShape(logicalOutputShape);
}

void Conv2DOutputSinkNode::pack(ParameterWriter& writer, const SinkExprEvalContext& evalCtx) const
{
    writer.beginStruct();
    // Resolve OH, OW to compute the transformed shape
    auto resolveUint = [&](ExprImpl expr) -> uint32_t
    {
        if (auto* constNode = dynamic_cast<ConstantNode*>(expr.node.Ptr()))
            return (uint32_t)constNode->getValue();
        if (auto* ucNode = dynamic_cast<UniformConstantNode*>(expr.node.Ptr()))
            return (uint32_t)evalCtx.getUniformConstant(ucNode->sequenceNumber);
        throw KernelValidationException("Conv2DOutputSinkNode: Cannot resolve expression");
    };

    uint32_t outputH = resolveUint(outputHExpr);
    uint32_t outputW = resolveUint(outputWExpr);

    // Input logical shape: [1, OC, N*OH*OW]
    // Output physical shape: [N, OH, OW, OC]
    // Compute N from the flattened dimension
    int oc = evalCtx.logicalShape[1];
    int flattenedSpatial = evalCtx.logicalShape[2]; // N * OH * OW
    int spatialSize = (int)(outputH * outputW);
    int batchSize = flattenedSpatial / spatialSize;

    // Create child context with transformed shape [N, OH, OW, OC]
    SinkExprEvalContext childCtx = evalCtx;
    childCtx.logicalShape = Shape(batchSize, (int)outputH, (int)outputW, oc);

    // Pass down to child with transformed shape
    child.node->pack(writer, childCtx);

    // Write OH, OW for the shader
    writer.write(outputH);
    writer.write(outputW);
    writer.endStruct();
}

size_t Conv2DOutputSinkNode::getParameterAlignment() const
{
    return child.node->getParameterAlignment();
}

SinkExprImpl conv2DOutputSink(SinkExprImpl child, ExprImpl outputH, ExprImpl outputW)
{
    return new Conv2DOutputSinkNode(child, outputH, outputW);
}

// --- BinaryNode ---
BinaryNode::BinaryNode(ExprImpl l, ExprImpl r, BinaryOp op)
    : left(l), right(r), op(op)
{
}

String BinaryNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return getSlangBinaryOpName(op) + "<" + elemTypeName + ", " +
           left.node->getSlangTypeName(compileInfo) + ", " +
           right.node->getSlangTypeName(compileInfo) + ">";
}

Shape BinaryNode::resolveShape(const EvalContext& ctx) const
{
    Shape l = left.node->resolveShape(ctx);
    Shape r = right.node->resolveShape(ctx);
    if (!l.isCompatibleWith(r))
    {
        throw ShapeMismatchException("BinaryNode: Operand shapes are not compatible");
    }
    if (!l.isScalar())
        return l;
    return r;
}

ResolvedShapeAndType BinaryNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    left.node->resolveShapeAndType(ctx, expectedElementType);
    right.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

void BinaryNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    // Operands are Reg<ID>, size 0. Nothing to pack!
}

// --- UnaryNode ---

String UnaryNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    return getSlangUnaryOpName(op) + "<" + elemTypeName + ", " +
           inner.node->getSlangTypeName(compileInfo) + ">";
}

Shape UnaryNode::resolveShape(const EvalContext& ctx) const
{
    // Shape passes through Unary ops unchanged
    return inner.node->resolveShape(ctx);
}

ResolvedShapeAndType UnaryNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    inner.node->resolveShapeAndType(ctx, expectedElementType);
    return {resolveShape(ctx), expectedElementType};
}

// --- ProgramNode ---

String ProgramNode::getSlangTypeName(ElementType elemType) const
{
    return getSlangTypeName(ExprCompileInfo{exprRankInfo, elemType});
}

String ProgramNode::getSlangTypeName(const ExprCompileInfo& compileInfo) const
{
    ExprCompileInfo subCompileInfo;
    subCompileInfo.elementType = compileInfo.elementType;
    subCompileInfo.rankInfo = exprRankInfo;
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);

    // Trivial-leaf fast path:
    // If the program is just a single leaf node (buffer/constant/kernelOutput/etc),
    // we can pass that leaf type directly to kernels and avoid the Reg/Eval/Program wrapper.
    // This eliminates overhead in "identity" cases while keeping the general Program path intact.
    if (linearNodes.getCount() == 1 && rootNode && linearNodes[0].Ptr() == rootNode)
    {
        if (dynamic_cast<LeafNode*>(rootNode))
        {
            return rootNode->getSlangTypeName(subCompileInfo);
        }
    }

    StringBuilder typeBuilder;
    typeBuilder << "Program<" << elemTypeName << ", " << resultRegID;

    // Append Statements
    for (ExprNode* node : linearNodes)
    {
        auto id = nodeToRegID.tryGetValue(node);
        if (!id)
            throw KernelValidationException("ProgramNode: Node missing in nodeToRegID map");
        String defType = genDefType(node, nodeToRegID, subCompileInfo);
        typeBuilder << ", Eval<" << elemTypeName << ", " << *id << ", " << defType << ">";
    }

    typeBuilder << ">";
    return typeBuilder.toString();
}

Shape ProgramNode::resolveShape(const EvalContext& ctx) const
{
    if (linearNodes.getCount() == 0)
        return Shape();
    return linearNodes.getLast()->resolveShape(ctx);
}

ResolvedShapeAndType ProgramNode::resolveShapeAndType(
    const EvalContext& ctx,
    ElementType expectedElementType) const
{
    if (linearNodes.getCount() == 0)
        return {Shape(), expectedElementType};
    return linearNodes.getLast()->resolveShapeAndType(ctx, expectedElementType);
}

size_t ProgramNode::getAlignment() const
{
    size_t alignment = 1;
    for (ExprNode* node : linearNodes)
    {
        alignment = Math::Max(alignment, node->getAlignment());
    }
    return alignment;
}

void ProgramNode::pack(ParameterWriter& writer, const EvalContext& ctx) const
{
    validateBufferRanks(ctx);
    // If this ProgramNode is actually a single leaf node (see getSlangTypeName fast path),
    // pack only that leaf's parameters to match the leaf Slang type layout.
    if (linearNodes.getCount() == 1 && rootNode && linearNodes[0].Ptr() == rootNode)
    {
        if (dynamic_cast<LeafNode*>(rootNode))
        {
            rootNode->pack(writer, ctx);
            return;
        }
    }

    // General Program<...> packing.
    writer.beginStruct();
    for (ExprNode* node : linearNodes)
    {
        node->pack(writer, ctx);
    }
    writer.endStruct();
}

void ProgramNode::validateBufferRanks(const EvalContext& ctx) const
{
    for (auto bufferNode : bufferNodes)
    {
        auto* tvp = ctx.tryGetBufferInput(bufferNode->sequenceNumber);
        if (!tvp || !*tvp)
            continue;
        auto& tv = *tvp;
        auto expectedRank = exprRankInfo.mapNodeToRank.tryGetValue(bufferNode);
        if (!expectedRank)
            continue;
        int actualRank = tv.shape.getRank();
        if (actualRank != *expectedRank)
        {
            StringBuilder sb;
            String programLabel = name.getLength() ? name : String("program");
            sb << "ProgramNode: " << programLabel << " buffer rank mismatch. Expected "
               << *expectedRank << " but got " << actualRank;
            throw ShapeMismatchException(sb.produceString());
        }
    }
}

// [Factories]
ExprImpl constant(float v)
{
    return ExprImpl(new ConstantNode(v));
}
ExprImpl kernelOutput()
{
    return ExprImpl(new KernelOutputNode());
}
ExprImpl broadcast(ExprImpl inner, ExprImpl shapeOf)
{
    return ExprImpl(new BroadcastNode(inner, shapeOf));
}
ExprImpl permute(ExprImpl inner, ArrayView<int> dims)
{
    return ExprImpl(new PermuteNode(inner, dims));
}
ExprImpl permute(ExprImpl inner, const std::initializer_list<int>& dims)
{
    return ExprImpl(new PermuteNode(inner, dims));
}
ExprImpl reshape(ExprImpl inner, ExprImpl targetShapeExpr, int targetRank, int innerRank, bool areDimsPowOf2)
{
    return ExprImpl(new ReshapeNode(inner, targetShapeExpr, targetRank, innerRank, areDimsPowOf2));
}
ExprImpl compact(ExprImpl inner, int firstDim, int dimCount, int innerRank)
{
    return ExprImpl(new CompactNode(inner, firstDim, dimCount, innerRank));
}
ExprImpl gather(ExprImpl table, ExprImpl indices)
{
    return ExprImpl(new GatherNode(table, indices));
}
ExprImpl gather(ExprImpl table, ExprImpl indices, ElementType indicesElementType)
{
    return ExprImpl(new GatherNode(table, indices, indicesElementType));
}
ExprImpl transpose(ExprImpl inner, int dim0, int dim1)
{
    return ExprImpl(new TransposeNode(inner, dim0, dim1));
}

ExprImpl index(ExprImpl like, uint32_t axis)
{
    return ExprImpl(new IndexNode(like, axis));
}
ExprImpl concat(ExprImpl left, ExprImpl right, int axis)
{
    return ExprImpl(new ConcatNode(left, right, axis));
}

ExprImpl slice(ExprImpl inner, int axis, int start, int size)
{
    return ExprImpl(new SliceNode(inner, axis, start, size));
}

ExprImpl sliceLastDim(ExprImpl inner, int start, int size)
{
    return slice(inner, -1, start, size);
}

ExprImpl duplicate(ExprImpl inner, int dim, int times)
{
    return ExprImpl(new DuplicateNode(inner, dim, times));
}

static ElementType resolveSinkStorageElementTypeImpl(
    const SinkExprNode* node,
    ElementType defaultType)
{
    if (!node)
        return defaultType;
    if (auto bufferSink = dynamic_cast<const BufferSinkNode*>(node))
    {
        ElementType storageType = bufferSink->getStorageElementType();
        return storageType == ElementType::Unknown ? defaultType : storageType;
    }
    if (auto permuteSink = dynamic_cast<const PermuteSinkNode*>(node))
        return resolveSinkStorageElementTypeImpl(permuteSink->child.node.Ptr(), defaultType);
    if (auto reshapeSink = dynamic_cast<const ReshapeSinkNode*>(node))
        return resolveSinkStorageElementTypeImpl(reshapeSink->child.node.Ptr(), defaultType);
    if (auto partitionSink = dynamic_cast<const PartitionSinkNode*>(node))
        return resolveSinkStorageElementTypeImpl(partitionSink->child.node.Ptr(), defaultType);
    if (auto conv2dSink = dynamic_cast<const Conv2DOutputSinkNode*>(node))
        return resolveSinkStorageElementTypeImpl(conv2dSink->child.node.Ptr(), defaultType);
    return defaultType;
}

ElementType resolveSinkStorageElementType(const SinkExprImpl& sinkExpr, ElementType defaultType)
{
    return resolveSinkStorageElementTypeImpl(sinkExpr.node.Ptr(), defaultType);
}

// Represent the output buffer that the kernel will write into.
SinkExprImpl bufferSink(ElementType storageType)
{
    return SinkExprImpl(new ContiguousBufferSinkNode(storageType));
}

SinkExprImpl contiguousBufferSink(ElementType storageType)
{
    return SinkExprImpl(new ContiguousBufferSinkNode(storageType));
}

SinkExprImpl stridedBufferSink(ElementType storageType)
{
    return SinkExprImpl(new StridedBufferSinkNode(storageType));
}

SinkExprImpl subregionSink(int totalElements, ElementType storageType)
{
    return SinkExprImpl(new SubregionBufferSinkNode(totalElements, storageType));
}

SinkExprImpl permute(SinkExprImpl child, const std::initializer_list<int>& dims)
{
    return SinkExprImpl(new PermuteSinkNode(child, dims));
}

SinkExprImpl reshape(SinkExprImpl child, ExprImpl targetShapeExpr, int targetRank, bool areDimsPowOf2)
{
    return SinkExprImpl(new ReshapeSinkNode(child, targetShapeExpr, targetRank, areDimsPowOf2));
}

SinkExprImpl partition(SinkExprImpl child, uint32_t dimIndex, uint32_t partitionSize)
{
    return SinkExprImpl(new PartitionSinkNode(child, dimIndex, partitionSize));
}

ExprImpl min(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Min));
}
ExprImpl max(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Max));
}

ExprImpl neg(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Neg));
}
ExprImpl exp(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Exp));
}
ExprImpl log(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Log));
}
ExprImpl sin(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Sin));
}
ExprImpl cos(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Cos));
}
ExprImpl abs(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Abs));
}
ExprImpl sqrt(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Sqrt));
}

ExprImpl relu(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Relu));
}
ExprImpl sigmoid(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Sigmoid));
}
ExprImpl tanh(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Tanh));
}
ExprImpl silu(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Silu));
}
ExprImpl gelu(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Gelu));
}
ExprImpl quickGelu(ExprImpl x)
{
    return x * sigmoid(constant(1.702f) * x);
}
ExprImpl pow(ExprImpl base, ExprImpl exponent)
{
    return ExprImpl(new BinaryNode(base, exponent, BinaryOp::Pow));
}
ExprImpl floor(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Floor));
}
ExprImpl ceil(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Ceil));
}
ExprImpl rsqrt(ExprImpl i)
{
    return ExprImpl(new UnaryNode(i, UnaryOp::Rsqrt));
}
ExprImpl operator+(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Add));
}
ExprImpl operator-(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Sub));
}
ExprImpl operator*(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Mul));
}
ExprImpl operator/(ExprImpl l, ExprImpl r)
{
    return ExprImpl(new BinaryNode(l, r, BinaryOp::Div));
}


// =========================================================================
// SSA Type Generator
// =========================================================================

struct SSAGenContext
{
    Dictionary<ExprNode*, int> regIDs;
    List<ExprNode*> topoOrder;
    std::set<ExprNode*> visited;
    int* globalRegCounter = nullptr;
};

template<typename Func>
void visitAllExpr(HashSet<ExprNode*>& visited, ExprNode* node, Func f)
{
    if (visited.contains(node))
        return;
    visited.add(node);
    f(node);
    if (auto b = dynamic_cast<BinaryNode*>(node))
    {
        visitAllExpr(visited, b->left.node, f);
        visitAllExpr(visited, b->right.node, f);
    }
    else if (auto u = dynamic_cast<UnaryNode*>(node))
    {
        visitAllExpr(visited, u->inner.node, f);
    }
    else if (auto br = dynamic_cast<BroadcastNode*>(node))
    {
        visitAllExpr(visited, br->inner.node, f);
        visitAllExpr(visited, br->targetShapeOf.node, f);
    }
    else if (auto p = dynamic_cast<PermuteNode*>(node))
    {
        visitAllExpr(visited, p->inner.node, f);
    }
    else if (auto r = dynamic_cast<ReshapeNode*>(node))
    {
        visitAllExpr(visited, r->inner.node, f);
        visitAllExpr(visited, r->targetShapeExpr.node, f);
    }
    else if (auto cpt = dynamic_cast<CompactNode*>(node))
    {
        visitAllExpr(visited, cpt->inner.node, f);
    }
    else if (auto t = dynamic_cast<TransposeNode*>(node))
    {
        visitAllExpr(visited, t->inner.node, f);
    }
    else if (auto i = dynamic_cast<IndexNode*>(node))
    {
        visitAllExpr(visited, i->like.node, f);
    }
    else if (auto c = dynamic_cast<ConcatNode*>(node))
    {
        visitAllExpr(visited, c->left.node, f);
        visitAllExpr(visited, c->right.node, f);
    }
    else if (auto s = dynamic_cast<SliceNode*>(node))
    {
        visitAllExpr(visited, s->inner.node, f);
    }
    else if (auto g = dynamic_cast<GatherNode*>(node))
    {
        visitAllExpr(visited, g->table.node, f);
        visitAllExpr(visited, g->indices.node, f);
    }
    else if (auto up = dynamic_cast<UpsampleNode*>(node))
    {
        visitAllExpr(visited, up->inner.node, f);
    }
    else if (auto dup = dynamic_cast<DuplicateNode*>(node))
    {
        visitAllExpr(visited, dup->inner.node, f);
    }
    else if (auto im2col = dynamic_cast<Im2ColNode*>(node))
    {
        visitAllExpr(visited, im2col->inner.node, f);
        visitAllExpr(visited, im2col->padHExpr.node, f);
        visitAllExpr(visited, im2col->padWExpr.node, f);
        visitAllExpr(visited, im2col->inputHExpr.node, f);
        visitAllExpr(visited, im2col->inputWExpr.node, f);
        visitAllExpr(visited, im2col->outputHExpr.node, f);
        visitAllExpr(visited, im2col->outputWExpr.node, f);
        visitAllExpr(visited, im2col->batchSizeExpr.node, f);
    }
    else if (auto leaf = dynamic_cast<LeafNode*>(node))
    {
    }
    else
    {
        throw RuntimeErrorException("Unknown ExprNode type in visitAllExpr");
    }
}

void topoVisit(ExprNode* node, SSAGenContext& ctx, ProgramKind kind, int knownRank)
{
    if (ctx.visited.count(node))
        return;

    if (auto b = dynamic_cast<BinaryNode*>(node))
    {
        topoVisit(b->left.node, ctx, kind, knownRank);
        topoVisit(b->right.node, ctx, kind, knownRank);
    }
    else if (auto u = dynamic_cast<UnaryNode*>(node))
    {
        topoVisit(u->inner.node, ctx, kind, knownRank);
    }
    else if (auto br = dynamic_cast<BroadcastNode*>(node))
    {
        // Local SSA generation for the inner graph
        RefPtr<ProgramNode> innerProgram = new ProgramNode();
        *innerProgram = compileExprToProgram(kind, br->inner, ctx.globalRegCounter, knownRank);
        br->innerProgram = innerProgram;
    }
    else if (auto p = dynamic_cast<PermuteNode*>(node))
    {
        RefPtr<ProgramNode> innerProgram = new ProgramNode();
        *innerProgram = compileExprToProgram(kind, p->inner, ctx.globalRegCounter, knownRank);
        p->innerProgram = innerProgram;
    }
    else if (auto r = dynamic_cast<ReshapeNode*>(node))
    {
        RefPtr<ProgramNode> innerProgram = new ProgramNode();
        int innerRank = r->innerRank > 0 ? r->innerRank : knownRank;
        *innerProgram = compileExprToProgram(kind, r->inner, ctx.globalRegCounter, innerRank);
        r->innerProgram = innerProgram;
    }
    else if (auto cpt = dynamic_cast<CompactNode*>(node))
    {
        RefPtr<ProgramNode> innerProgram = new ProgramNode();
        int innerRank = cpt->innerRank > 0 ? cpt->innerRank : knownRank + cpt->dimCount - 1;
        *innerProgram = compileExprToProgram(kind, cpt->inner, ctx.globalRegCounter, innerRank);
        cpt->innerProgram = innerProgram;
    }
    else if (auto t = dynamic_cast<TransposeNode*>(node))
    {
        RefPtr<ProgramNode> innerProgram = new ProgramNode();
        *innerProgram = compileExprToProgram(kind, t->inner, ctx.globalRegCounter, knownRank);
        t->innerProgram = innerProgram;
    }
    else if (auto i = dynamic_cast<IndexNode*>(node))
    {
        // Leaf-like node: no child program compilation needed.
    }
    else if (auto c = dynamic_cast<ConcatNode*>(node))
    {
        // Concat creates TWO inner programs for conditional execution
        c->leftProgram = new ProgramNode();
        *c->leftProgram = compileExprToProgram(kind, c->left, ctx.globalRegCounter, knownRank);

        c->rightProgram = new ProgramNode();
        *c->rightProgram = compileExprToProgram(kind, c->right, ctx.globalRegCounter, knownRank);
    }
    else if (auto s = dynamic_cast<SliceNode*>(node))
    {
        // Re-compile inner program for proper register numbering
        s->innerProgram = new ProgramNode();
        *s->innerProgram = compileExprToProgram(kind, s->inner, ctx.globalRegCounter, knownRank);
    }
    else if (auto g = dynamic_cast<GatherNode*>(node))
    {
        // Compile sub-programs for both inputs.
        // Gather always uses a rank-2 table and rank-1 indices, regardless of parent rank.
        g->tableProgram = new ProgramNode();
        *g->tableProgram = compileExprToProgram(kind, g->table, ctx.globalRegCounter, 2);

        g->indicesProgram = new ProgramNode();
        *g->indicesProgram = compileExprToProgram(kind, g->indices, ctx.globalRegCounter, 1);
    }
    else if (auto up = dynamic_cast<UpsampleNode*>(node))
    {
        // Inner program is already compiled in the constructor
        // Just re-compile if needed for proper register numbering
        up->innerProgram = new ProgramNode();
        *up->innerProgram = compileExprToProgram(kind, up->inner, ctx.globalRegCounter, knownRank);
    }
    else if (auto dup = dynamic_cast<DuplicateNode*>(node))
    {
        // Inner program is already compiled in the constructor
        // Just re-compile if needed for proper register numbering
        dup->innerProgram = new ProgramNode();
        *dup->innerProgram =
            compileExprToProgram(kind, dup->inner, ctx.globalRegCounter, knownRank);
    }
    else if (auto im2col = dynamic_cast<Im2ColNode*>(node))
    {
        // Inner program is already compiled in the constructor
        // Just re-compile if needed for proper register numbering.
        // Im2Col always evaluates its inner at rank 4 (NHWC).
        im2col->innerProgram = new ProgramNode();
        *im2col->innerProgram = compileExprToProgram(kind, im2col->inner, ctx.globalRegCounter, 4);
    }
    ctx.visited.insert(node);
    ctx.topoOrder.add(node);
    ctx.regIDs[node] = (*ctx.globalRegCounter)++;
}

class CompileExprCloner : public ExprTransformer
{
public:
    ExprImpl visitBroadcast(BroadcastNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        ExprImpl newTarget = transform(node->targetShapeOf);
        return ExprImpl(new BroadcastNode(newInner, newTarget));
    }

    ExprImpl visitPermute(PermuteNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new PermuteNode(newInner, node->dims.getArrayView()));
    }

    ExprImpl visitReshape(ReshapeNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        ExprImpl newTarget = transform(node->targetShapeExpr);
        return ExprImpl(new ReshapeNode(
            newInner,
            newTarget,
            node->targetRank,
            node->innerRank,
            node->areDimsPowOf2));
    }

    ExprImpl visitCompact(CompactNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new CompactNode(newInner, node->firstDim, node->dimCount, node->innerRank));
    }

    ExprImpl visitTranspose(TransposeNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new TransposeNode(newInner, node->dim0, node->dim1));
    }

    ExprImpl visitConcat(ConcatNode* node) override
    {
        ExprImpl newLeft = transform(node->left);
        ExprImpl newRight = transform(node->right);
        return ExprImpl(new ConcatNode(newLeft, newRight, node->axis));
    }

    ExprImpl visitSlice(SliceNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new SliceNode(newInner, node->axis, node->start, node->size));
    }

    ExprImpl visitGather(GatherNode* node) override
    {
        ExprImpl newTable = transform(node->table);
        ExprImpl newIndices = transform(node->indices);
        if (node->indicesElementTypeOverride)
            return ExprImpl(new GatherNode(newTable, newIndices, node->indicesElementType));
        return ExprImpl(new GatherNode(newTable, newIndices));
    }

    ExprImpl visitUpsample(UpsampleNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new UpsampleNode(newInner, node->factor, node->heightDim, node->widthDim));
    }

    ExprImpl visitDuplicate(DuplicateNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        return ExprImpl(new DuplicateNode(newInner, node->dim, node->times));
    }

    ExprImpl visitIm2Col(Im2ColNode* node) override
    {
        ExprImpl newInner = transform(node->inner);
        ExprImpl newPadH = transform(node->padHExpr);
        ExprImpl newPadW = transform(node->padWExpr);
        ExprImpl newInputH = transform(node->inputHExpr);
        ExprImpl newInputW = transform(node->inputWExpr);
        ExprImpl newOutputH = transform(node->outputHExpr);
        ExprImpl newOutputW = transform(node->outputWExpr);
        ExprImpl newBatch = transform(node->batchSizeExpr);
        return ExprImpl(new Im2ColNode(
            newInner,
            node->kernelH,
            node->kernelW,
            node->strideH,
            node->strideW,
            node->inputC,
            newPadH,
            newPadW,
            newInputH,
            newInputW,
            newOutputH,
            newOutputW,
            newBatch));
    }
};

static ExprImpl cloneExprForCompile(const ExprImpl& root)
{
    CompileExprCloner cloner;
    return cloner.transform(root);
}


class TopDownRankPropagator : public ExprVisitor<int>
{
public:
    int knownRank = 0;
    ExprRankInfo* rankInfo = nullptr;

public:
    int visitProgram(ProgramNode* node) override
    {
        if (node && node->rootNode)
            propagateRankFromRootToLeaf(node->exprRankInfo, ExprImpl(node->rootNode), knownRank);
        return knownRank;
    }

    int visitContiguousBuffer(ContiguousBufferNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        if (knownRank == 0)
            throw KernelValidationException("ContiguousBufferNode cannot have rank 0");
        return knownRank;
    }

    int visitStridedBuffer(StridedBufferNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        return knownRank;
    }

    int visitGather(GatherNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->table.node);
        propagateRankFromRootToLeaf(*rankInfo, node->indices, 1);
        if (node->tableProgram)
            dispatch(node->tableProgram.Ptr());
        if (node->indicesProgram)
            dispatch(node->indicesProgram.Ptr());
        return knownRank;
    }

    int visitConstant(ConstantNode* node) override
    {
        rankInfo->mapNodeToRank[node] = 0;
        return 0;
    }

    int visitUniformConstant(UniformConstantNode* node) override
    {
        rankInfo->mapNodeToRank[node] = 0;
        return 0;
    }
    int visitKernelOutput(KernelOutputNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        return knownRank;
    }

    int visitIm2Col(Im2ColNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        propagateRankFromRootToLeaf(*rankInfo, node->inner, knownRank + 1);
        propagateRankFromRootToLeaf(*rankInfo, node->padHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->padWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->inputHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->inputWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->outputHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->outputWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->batchSizeExpr, 0);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitBinary(BinaryNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->left.node);
        dispatch(node->right.node);
        return knownRank;
    }

    int visitUnary(UnaryNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        return knownRank;
    }

    int visitBroadcast(BroadcastNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        dispatch(node->targetShapeOf.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitPermute(PermuteNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitReshape(ReshapeNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        int innerRank = node->innerRank > 0 ? node->innerRank : knownRank;
        propagateRankFromRootToLeaf(*rankInfo, node->inner, innerRank);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitCompact(CompactNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        int innerRank = node->innerRank > 0 ? node->innerRank : knownRank + node->dimCount - 1;
        propagateRankFromRootToLeaf(*rankInfo, node->inner, innerRank);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitTranspose(TransposeNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitIndex(IndexNode* node) override
    {
        rankInfo->mapNodeToRank[node] = 0;
        dispatch(node->like.node);
        return knownRank;
    }

    int visitSlice(SliceNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitUpsample(UpsampleNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitDuplicate(DuplicateNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->inner.node);
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return knownRank;
    }

    int visitConcat(ConcatNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        dispatch(node->left.node);
        dispatch(node->right.node);
        if (node->leftProgram)
            dispatch(node->leftProgram.Ptr());
        if (node->rightProgram)
            dispatch(node->rightProgram.Ptr());
        return knownRank;
    }
};

void propagateRankFromRootToLeaf(ExprRankInfo& info, ExprImpl root, int leafRank)
{
    TopDownRankPropagator propagator;
    propagator.rankInfo = &info;
    propagator.knownRank = leafRank;
    propagator.dispatch(root.node);
}

class BottomUpRankPropagator : public ExprVisitor<int>
{
public:
    int knownRank = 0;
    ExprRankInfo* rankInfo = nullptr;

    int visitProgram(ProgramNode* node) override
    {
        if (!node || !node->rootNode)
            return 0;
        int innerRank = dispatch(node->rootNode);
        ExprRankInfo localRankInfo;
        propagateRankFromRootToLeaf(localRankInfo, ExprImpl(node->rootNode), innerRank);
        node->exprRankInfo = _Move(localRankInfo);
        rankInfo->mapNodeToRank[node] = innerRank;
        return innerRank;
    }

    int visitKernelOutput(KernelOutputNode* node) override
    {
        rankInfo->mapNodeToRank[node] = knownRank;
        return knownRank;
    }

    int visitConstant(ConstantNode* node) override { return 0; }

    int visitUniformConstant(UniformConstantNode* node) override { return 0; }

    int visitStridedBuffer(StridedBufferNode* node) override
    {
        if (auto rank = rankInfo->mapNodeToRank.tryGetValue(node))
            return *rank;
        return 0;
    }

    int visitContiguousBuffer(ContiguousBufferNode* node) override
    {
        if (auto rank = rankInfo->mapNodeToRank.tryGetValue(node))
            return *rank;
        return 0;
    }

    int visitBinaryWithCoercion(ExprNode* leftNode, ExprNode* rightNode)
    {
        int leftRank = dispatch(leftNode);
        int rightRank = dispatch(rightNode);
        if (leftRank == rightRank)
            return leftRank;
        if (leftRank == 0 && rightRank != 0)
        {
            propagateRankFromRootToLeaf(*rankInfo, ExprImpl(leftNode), rightRank);
            return rightRank;
        }
        else if (leftRank != 0 && rightRank == 0)
        {
            propagateRankFromRootToLeaf(*rankInfo, ExprImpl(rightNode), leftRank);
            return leftRank;
        }
        else
        {
            throw ShapeMismatchException("BinaryNode: Operand ranks are not compatible");
        }
    }

    int visitBinary(BinaryNode* node) override
    {
        int rank = visitBinaryWithCoercion(node->left.node, node->right.node);
        rankInfo->mapNodeToRank[node] = rank;
        return rank;
    }

    int visitUnary(UnaryNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = innerRank;
        return innerRank;
    }

    int visitBroadcast(BroadcastNode* node) override
    {
        int rank = visitBinaryWithCoercion(node->inner.node, node->targetShapeOf.node);
        rankInfo->mapNodeToRank[node] = rank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return rank;
    }

    int visitPermute(PermuteNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = innerRank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return innerRank;
    }

    int visitReshape(ReshapeNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        if (node->innerRank > 0 && innerRank != node->innerRank)
            throw KernelValidationException("Reshape: inner rank mismatch during inference.");
        rankInfo->mapNodeToRank[node] = node->targetRank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return node->targetRank;
    }

    int visitCompact(CompactNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        int expectedRank = node->innerRank > 0 ? node->innerRank : innerRank;
        if (innerRank != expectedRank)
            throw KernelValidationException("Compact: inner rank mismatch during inference.");
        int outputRank = innerRank - node->dimCount + 1;
        rankInfo->mapNodeToRank[node] = outputRank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return outputRank;
    }

    int visitTranspose(TransposeNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = innerRank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return innerRank;
    }

    int visitIndex(IndexNode* node) override
    {
        dispatch(node->like.node);
        rankInfo->mapNodeToRank[node] = 0;
        return 0;
    }

    int visitSlice(SliceNode* node) override
    {
        int innerRank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = innerRank;
        return innerRank;
    }

    int visitGather(GatherNode* node) override
    {
        propagateRankFromRootToLeaf(*rankInfo, node->indices, 1);
        int tableRank = dispatch(node->table.node);
        if (tableRank == 0)
        {
            propagateRankFromRootToLeaf(*rankInfo, node->table, 2);
            tableRank = 2;
        }
        if (tableRank != 2)
            throw ShapeMismatchException("GatherNode: Table must be rank 2.");
        rankInfo->mapNodeToRank[node] = 2;
        if (node->tableProgram)
            dispatch(node->tableProgram.Ptr());
        if (node->indicesProgram)
            dispatch(node->indicesProgram.Ptr());
        return 2;
    }

    int visitUpsample(UpsampleNode* node) override
    {
        int rank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = rank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return rank;
    }

    int visitDuplicate(DuplicateNode* node) override
    {
        int rank = dispatch(node->inner.node);
        rankInfo->mapNodeToRank[node] = rank;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return rank;
    }

    int visitIm2Col(Im2ColNode* node) override
    {
        propagateRankFromRootToLeaf(*rankInfo, node->inner, 4);
        propagateRankFromRootToLeaf(*rankInfo, node->padHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->padWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->inputHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->inputWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->outputHExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->outputWExpr, 0);
        propagateRankFromRootToLeaf(*rankInfo, node->batchSizeExpr, 0);
        rankInfo->mapNodeToRank[node] = 3;
        if (node->innerProgram)
            dispatch(node->innerProgram.Ptr());
        return 3;
    }

    int visitConcat(ConcatNode* node) override
    {
        int rank = visitBinaryWithCoercion(node->left.node, node->right.node);
        rankInfo->mapNodeToRank[node] = rank;
        if (node->leftProgram)
            dispatch(node->leftProgram.Ptr());
        if (node->rightProgram)
            dispatch(node->rightProgram.Ptr());
        return rank;
    }
};

int propagateRankFromLeafToRoot(ExprRankInfo& info, ExprImpl root, int knownLeafRank)
{
    BottomUpRankPropagator propagator;
    propagator.knownRank = knownLeafRank;
    propagator.rankInfo = &info;
    return propagator.dispatch(root.node);
}

ProgramNode compileExprToProgram(ProgramKind kind, ExprImpl root, int* globalRegCounter, int knownRank)
{
    ProgramNode program;
    ExprImpl compiledRoot = cloneExprForCompile(root);

    if (kind == ProgramKind::Input)
    {
        propagateRankFromRootToLeaf(program.exprRankInfo, compiledRoot, knownRank);
        program.outputRank = knownRank;
    }
    else
    {
        program.outputRank =
            propagateRankFromLeafToRoot(program.exprRankInfo, compiledRoot, knownRank);
        propagateRankFromRootToLeaf(program.exprRankInfo, compiledRoot, program.outputRank);
    }

    SSAGenContext ssaCtx;
    ssaCtx.globalRegCounter = globalRegCounter;
    topoVisit(compiledRoot.node, ssaCtx, kind, knownRank);
    HashSet<ExprNode*> visited;
    List<BufferNode*> bufferNodes;
    List<UniformConstantNode*> uniformConstantNodes;
    visitAllExpr(
        visited,
        compiledRoot.node,
        [&](ExprNode* node)
        {
            if (auto bufferNode = as<BufferNode>(node))
            {
                bufferNodes.add(bufferNode);
            }
            else if (auto ucNode = as<UniformConstantNode>(node))
            {
                uniformConstantNodes.add(ucNode);
            }
        });
    bufferNodes.sort([](BufferNode* b1, BufferNode* b2)
                     { return b1->sequenceNumber < b2->sequenceNumber; });
    uniformConstantNodes.sort([](UniformConstantNode* a, UniformConstantNode* b)
                              { return a->sequenceNumber < b->sequenceNumber; });

    int resultReg = ssaCtx.regIDs[compiledRoot.node];
    program.rootNode = compiledRoot.node.Ptr();
    for (auto node : ssaCtx.topoOrder)
    {
        program.linearNodes.add(node);
    }
    program.resultRegID = ssaCtx.regIDs[compiledRoot.node];
    program.nodeToRegID = _Move(ssaCtx.regIDs);
    program.bufferNodes = _Move(bufferNodes);
    program.uniformConstantNodes = _Move(uniformConstantNodes);
    return _Move(program);
}

String genDefType(
    ExprNode* node,
    const Dictionary<ExprNode*, int>& mapNodeToId,
    const ExprCompileInfo& compileInfo)
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    if (auto b = dynamic_cast<BinaryNode*>(node))
    {
        return getSlangBinaryOpName(b->op) + "<" + elemTypeName + ", " +
               genExprType(b->left.node, mapNodeToId, compileInfo) + ", " +
               genExprType(b->right.node, mapNodeToId, compileInfo) + ">";
    }
    else if (auto u = dynamic_cast<UnaryNode*>(node))
    {
        return getSlangUnaryOpName(u->op) + "<" + elemTypeName + ", " +
               genExprType(u->inner.node, mapNodeToId, compileInfo) + ">";
    }
    return node->getSlangTypeName(compileInfo);
}

String genExprType(
    ExprNode* node,
    const Dictionary<ExprNode*, int>& mapNodeToId,
    const ExprCompileInfo& compileInfo)
{
    String elemTypeName = getSlangElementTypeName(compileInfo.elementType);
    if (auto it = mapNodeToId.tryGetValue(node))
    {
        // Visited node -> Use Register
        StringBuilder sb;
        sb << "Reg<" << elemTypeName << ", " << *it << ">";
        return sb.produceString();
    }
    // CHANGE: Not visited (child of Broadcast) -> Generate full definition (Inline)
    return genDefType(node, mapNodeToId, compileInfo);
}

// =========================================================================
// Pipeline Implementation
// =========================================================================

ElementwiseKernel::ElementwiseKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ExprImpl rootNode,
    int knownRank,
    SinkExprImpl sinkExpr)
    : context(ctx)
    , elementType(elementType)
    , knownRank(knownRank)
    , root(rootNode)
    , outputSink(sinkExpr.node ? sinkExpr : contiguousBufferSink(elementType))
{
    int globalRegCounter = 0;
    program = compileExprToInputProgram(root, &globalRegCounter, knownRank);

    String elemTypeName = getSlangElementTypeName(elementType);
    String finalProgramType = program.getSlangTypeName(elementType);
    String sinkTypeName = outputSink.node->getSlangTypeName(elementType, knownRank);

    String typeArgs[] = {elemTypeName, finalProgramType, sinkTypeName, String(knownRank)};
    pipeline = ctx->createComputePipeline("materialize", makeArrayView(typeArgs));
}


void ElementwiseKernel::queueExecuteImpl(InferencingTask& task, EvalContext& ctx, TensorView output)
{
    // Validate element types
    validateTensorElementType(output, "output", elementType, "ElementwiseKernel");
    ResolvedShapeAndType resolved = root.node->resolveShapeAndType(ctx, elementType);
    validateElementTypeMatch(resolved.elementType, elementType, "output");
    Shape resultShape = resolved.shape;
    size_t count = resultShape.getElementCount();

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    writer.beginStruct();

    // Pack sink parameters (handles both contiguous and subregion writes)
    SinkExprEvalContext sinkCtx;
    sinkCtx.outputBuffer = output;
    sinkCtx.logicalShape = resultShape;
    sinkCtx.bufferInputs = ctx.bufferInputs;
    sinkCtx.uniformConstants = ctx.uniformConstants;
    outputSink.node->pack(writer, sinkCtx);

    writer.write((uint32_t)count);

    // Pack shape + fastdiv constants (sized to knownRank)
    for (int i = 0; i < knownRank; ++i)
        writer.write((uint32_t)resultShape[i]);
    for (int i = 0; i < knownRank; ++i)
    {
        uint32_t mp, L;
        computeFastDiv((uint32_t)resultShape[i], mp, L);
        writer.write(mp);
    }
    for (int i = 0; i < knownRank; ++i)
    {
        uint32_t mp, L;
        computeFastDiv((uint32_t)resultShape[i], mp, L);
        writer.write(L);
    }

    program.pack(writer, ctx);
    writer.endStruct();

    uint32_t groups = (uint32_t)((count + 255) / 256);
    task.dispatchKernel(
        pipeline,
        groups,
        1,
        1,
        paramData.getBuffer(),
        (uint32_t)paramData.getCount());
}

bool isRawBufferExpr(const ExprImpl& expr)
{
    return dynamic_cast<BufferNode*>(expr.node.Ptr()) != nullptr;
}

bool containsBufferNode(const ExprImpl& expr)
{
    HashSet<ExprNode*> visited;
    bool found = false;
    visitAllExpr(
        visited,
        expr.node,
        [&](ExprNode* node)
        {
            if (dynamic_cast<BufferNode*>(node))
                found = true;
        });
    return found;
}

bool containsKernelOutputNode(const ExprImpl& expr)
{
    HashSet<ExprNode*> visited;
    bool found = false;
    visitAllExpr(
        visited,
        expr.node,
        [&](ExprNode* node)
        {
            if (dynamic_cast<KernelOutputNode*>(node))
                found = true;
        });
    return found;
}

// ============================================================================
// ExprTransformer implementation
// ============================================================================

ExprImpl ExprTransformer::transform(const ExprImpl& expr)
{
    if (!expr.node)
        return expr;
    return dispatch(expr.node);
}

// Leaf nodes: return as-is by default
ExprImpl ExprTransformer::visitStridedBuffer(StridedBufferNode* node)
{
    return ExprImpl(node);
}
ExprImpl ExprTransformer::visitContiguousBuffer(ContiguousBufferNode* node)
{
    return ExprImpl(node);
}
ExprImpl ExprTransformer::visitConstant(ConstantNode* node)
{
    return ExprImpl(node);
}
ExprImpl ExprTransformer::visitUniformConstant(UniformConstantNode* node)
{
    return ExprImpl(node);
}
ExprImpl ExprTransformer::visitKernelOutput(KernelOutputNode* node)
{
    return ExprImpl(node);
}
ExprImpl ExprTransformer::visitProgram(ProgramNode* node)
{
    return ExprImpl(node);
}

// Binary node
ExprImpl ExprTransformer::visitBinary(BinaryNode* node)
{
    ExprImpl newLeft = transform(node->left);
    ExprImpl newRight = transform(node->right);

    if (newLeft.node == node->left.node && newRight.node == node->right.node)
        return ExprImpl(node);

    return ExprImpl(new BinaryNode(newLeft, newRight, node->op));
}

// Unary node
ExprImpl ExprTransformer::visitUnary(UnaryNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return ExprImpl(new UnaryNode(newInner, node->op));
}

// Broadcast node
ExprImpl ExprTransformer::visitBroadcast(BroadcastNode* node)
{
    ExprImpl newInner = transform(node->inner);
    ExprImpl newTarget = transform(node->targetShapeOf);

    if (newInner.node == node->inner.node && newTarget.node == node->targetShapeOf.node)
        return ExprImpl(node);

    return broadcast(newInner, newTarget);
}

// Permute node
ExprImpl ExprTransformer::visitPermute(PermuteNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return permute(newInner, node->dims.getArrayView());
}

ExprImpl ExprTransformer::visitReshape(ReshapeNode* node)
{
    ExprImpl newInner = transform(node->inner);
    ExprImpl newTarget = transform(node->targetShapeExpr);

    if (newInner.node == node->inner.node && newTarget.node == node->targetShapeExpr.node)
        return ExprImpl(node);

    return reshape(newInner, newTarget, node->targetRank, node->innerRank, node->areDimsPowOf2);
}

ExprImpl ExprTransformer::visitCompact(CompactNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return compact(newInner, node->firstDim, node->dimCount, node->innerRank);
}

// Transpose node
ExprImpl ExprTransformer::visitTranspose(TransposeNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return transpose(newInner, node->dim0, node->dim1);
}

ExprImpl ExprTransformer::visitIndex(IndexNode* node)
{
    ExprImpl newLike = transform(node->like);
    if (newLike.node == node->like.node)
        return ExprImpl(node);
    return index(newLike, node->axis);
}

// Concat node
ExprImpl ExprTransformer::visitConcat(ConcatNode* node)
{
    ExprImpl newLeft = transform(node->left);
    ExprImpl newRight = transform(node->right);

    if (newLeft.node == node->left.node && newRight.node == node->right.node)
        return ExprImpl(node);

    return concat(newLeft, newRight, node->axis);
}

// Slice node
ExprImpl ExprTransformer::visitSlice(SliceNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return slice(newInner, node->axis, node->start, node->size);
}

// Gather node
ExprImpl ExprTransformer::visitGather(GatherNode* node)
{
    ExprImpl newTable = transform(node->table);
    ExprImpl newIndices = transform(node->indices);

    if (newTable.node == node->table.node && newIndices.node == node->indices.node)
        return ExprImpl(node);

    return gather(newTable, newIndices);
}

// Upsample node
ExprImpl ExprTransformer::visitUpsample(UpsampleNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return upsample(newInner, node->factor, node->heightDim, node->widthDim);
}

// Duplicate node
ExprImpl ExprTransformer::visitDuplicate(DuplicateNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return duplicate(newInner, node->dim, node->times);
}

// Im2Col node
ExprImpl ExprTransformer::visitIm2Col(Im2ColNode* node)
{
    ExprImpl newInner = transform(node->inner);

    if (newInner.node == node->inner.node)
        return ExprImpl(node);

    return im2col(
        newInner,
        node->kernelH,
        node->kernelW,
        node->strideH,
        node->strideW,
        node->inputC,
        node->padHExpr,
        node->padWExpr,
        node->inputHExpr,
        node->inputWExpr,
        node->outputHExpr,
        node->outputWExpr,
        node->batchSizeExpr);
}

// ============================================================================
// KernelOutput substitution using ExprTransformer
// ============================================================================

class KernelOutputSubstituter : public ExprTransformer
{
    ExprImpl replacement;

public:
    KernelOutputSubstituter(const ExprImpl& r)
        : replacement(r)
    {
    }

protected:
    ExprImpl visitKernelOutput(KernelOutputNode*) override { return replacement; }
};

ExprImpl substituteKernelOutput(const ExprImpl& expr, const ExprImpl& replacement)
{
    return KernelOutputSubstituter(replacement).transform(expr);
}

bool isValidOutputExpr(const ExprImpl& expr)
{
    // An output expression that contains buffer() but no kernelOutput() is likely a mistake.
    // Valid cases:
    //   - kernelOutput()                    (just the kernel output)
    //   - clamp(kernelOutput(), -1, 1)      (transformed kernel output)
    //   - buffer() + kernelOutput()         (kernel output combined with input - valid but rare)
    // Invalid case:
    //   - buffer()                          (input expression, not output!)
    //   - silu(buffer())                    (input expression, not output!)
    if (containsBufferNode(expr) && !containsKernelOutputNode(expr))
        return false;
    return true;
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult ElementwiseKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramInputSlots(program);
    return SLANG_OK;
}

SlangResult ElementwiseKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = countProgramUniformConstantSlots(program);
    return SLANG_OK;
}

SlangResult ElementwiseKernel::queueExecute(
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
