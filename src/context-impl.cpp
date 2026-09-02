// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "context-impl.h"

#include "batch-gemm.h"
#include "conv2d.h"
#include "half.h"
#include "elementwise.h"
#include "flash-attention.h"
#include "group-norm.h"
#include "layer-norm.h"
#include "linear.h"
#include "rms-norm.h"
#include "rope.h"
#include "softmax.h"
#include "tensor-impl.h"
#include "time-embed.h"
#include "transposed-conv2d.h"
#include "weight-file-impl.h"

namespace mlkl
{

// ============================================================================
// Helper casts: COM interfaces → internal types
// ============================================================================

static ExprNode* asExprNode(IExprNode* node)
{
    return static_cast<ExprNode*>(node);
}

static SinkExprNode* asSinkNode(ISinkNode* node)
{
    return static_cast<SinkExprNode*>(node);
}

static InferencingTask* asTask(ITask* task)
{
    return static_cast<InferencingTask*>(task);
}

// ============================================================================
// Expression factories
// ============================================================================

SlangResult ContextImpl::exprBuffer(int32_t index, IExprNode** out)
{
    // exprBuffer is an alias for exprContiguousBuffer.
    return exprContiguousBuffer(index, out);
}

SlangResult ContextImpl::exprContiguousBuffer(int32_t index, IExprNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto& cache = m_ctx->m_cachedContiguousBufferNodes;
        if (index >= cache.getCount())
            cache.setCount(index + 1);
        if (!cache[index])
        {
            auto* node = new ContiguousBufferNode();
            node->sequenceNumber = index;
            cache[index] = node; // ComPtr takes ownership
        }
        *out = cache[index];
        (*out)->addRef();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprStridedBuffer(int32_t index, IExprNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto& cache = m_ctx->m_cachedStridedBufferNodes;
        if (index >= cache.getCount())
            cache.setCount(index + 1);
        if (!cache[index])
        {
            auto* node = new StridedBufferNode();
            node->sequenceNumber = index;
            cache[index] = node; // ComPtr takes ownership
        }
        *out = cache[index];
        (*out)->addRef();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprConstant(float value, IExprNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new ConstantNode(value);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprUniformConstant(int32_t index, IExprNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto& cache = m_ctx->m_cachedUniformConstantNodes;
        if (index >= cache.getCount())
            cache.setCount(index + 1);
        if (!cache[index])
        {
            auto* node = new UniformConstantNode();
            node->sequenceNumber = index;
            cache[index] = node; // ComPtr takes ownership
        }
        *out = cache[index];
        (*out)->addRef();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

// Note: cachedBuffer(), cachedStridedBuffer(), cachedUniformConstant() are now
// inlined in context-impl.h, delegating to InferencingContext::getOrCreate*ExprNode().

SlangResult ContextImpl::exprKernelOutput(IExprNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new KernelOutputNode();
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprUnary(UnaryOp op, IExprNode* inner, IExprNode** out)
{
    if (!out || !inner)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new UnaryNode(ExprImpl(asExprNode(inner)), op);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprBinary(BinaryOp op, IExprNode* left, IExprNode* right, IExprNode** out)
{
    if (!out || !left || !right)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new BinaryNode(ExprImpl(asExprNode(left)), ExprImpl(asExprNode(right)), op);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprBroadcast(IExprNode* inner, IExprNode* target, IExprNode** out)
{
    if (!out || !inner || !target)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new BroadcastNode(ExprImpl(asExprNode(inner)), ExprImpl(asExprNode(target)));
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprPermute(
    IExprNode* inner,
    const int32_t* dims,
    uint32_t dimCount,
    IExprNode** out)
{
    if (!out || !inner || !dims)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node =
            new PermuteNode(ExprImpl(asExprNode(inner)), ArrayView<int>((int*)dims, dimCount));
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprTranspose(
    IExprNode* inner,
    int32_t dim0,
    int32_t dim1,
    IExprNode** out)
{
    if (!out || !inner)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new TransposeNode(ExprImpl(asExprNode(inner)), dim0, dim1);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprReshape(
    IExprNode* inner,
    IExprNode* target,
    int32_t targetRank,
    int32_t innerRank,
    bool areDimsPowOf2,
    IExprNode** out)
{
    if (!out || !inner || !target)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new ReshapeNode(
            ExprImpl(asExprNode(inner)),
            ExprImpl(asExprNode(target)),
            targetRank,
            innerRank,
            areDimsPowOf2);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprSlice(
    IExprNode* inner,
    int32_t axis,
    int32_t start,
    int32_t count,
    IExprNode** out)
{
    if (!out || !inner)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new SliceNode(ExprImpl(asExprNode(inner)), axis, start, count);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprConcat(
    IExprNode* left,
    IExprNode* right,
    int32_t axis,
    IExprNode** out)
{
    if (!out || !left || !right)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new ConcatNode(ExprImpl(asExprNode(left)), ExprImpl(asExprNode(right)), axis);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprGather(
    IExprNode* table,
    IExprNode* indices,
    ElementType indicesElementType,
    IExprNode** out)
{
    if (!out || !table || !indices)
        return SLANG_E_INVALID_ARG;
    try
    {
        GatherNode* node;
        if (indicesElementType != ElementType::Unknown)
            node = new GatherNode(
                ExprImpl(asExprNode(table)),
                ExprImpl(asExprNode(indices)),
                indicesElementType);
        else
            node = new GatherNode(ExprImpl(asExprNode(table)), ExprImpl(asExprNode(indices)));
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprIndex(IExprNode* shapeRef, int32_t axis, IExprNode** out)
{
    if (!out || !shapeRef)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new IndexNode(ExprImpl(asExprNode(shapeRef)), (uint32_t)axis);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprDuplicate(
    IExprNode* inner,
    int32_t axis,
    int32_t count,
    IExprNode** out)
{
    if (!out || !inner)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new DuplicateNode(ExprImpl(asExprNode(inner)), axis, count);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::exprUpsample(
    IExprNode* inner,
    uint32_t factor,
    uint32_t heightDim,
    uint32_t widthDim,
    IExprNode** out)
{
    if (!out || !inner)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* node = new UpsampleNode(ExprImpl(asExprNode(inner)), factor, heightDim, widthDim);
        node->addRef();
        *out = node;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

// ============================================================================
// Sink factories
// ============================================================================

SlangResult ContextImpl::sinkBuffer(ElementType storageType, ISinkNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = bufferSink(storageType);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkContiguousBuffer(ElementType storageType, ISinkNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = contiguousBufferSink(storageType);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkStridedBuffer(ElementType storageType, ISinkNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = stridedBufferSink(storageType);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkSubregion(
    int32_t totalElements,
    ElementType storageType,
    ISinkNode** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = subregionSink(totalElements, storageType);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkPermute(
    ISinkNode* child,
    const int32_t* dims,
    uint32_t dimCount,
    ISinkNode** out)
{
    if (!out || !child || !dims)
        return SLANG_E_INVALID_ARG;
    try
    {
        // PermuteSinkNode constructor takes initializer_list<int>, so we
        // construct with an empty list and then populate the dims directly.
        auto* node = new PermuteSinkNode(SinkExprImpl(asSinkNode(child)), {});
        node->dims.clear();
        for (uint32_t i = 0; i < dimCount; i++)
            node->dims.add((int)dims[i]);
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkReshape(
    ISinkNode* child,
    IExprNode* targetShapeExpr,
    int32_t targetRank,
    bool areDimsPowOf2,
    ISinkNode** out)
{
    if (!out || !child || !targetShapeExpr)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = reshape(
            SinkExprImpl(asSinkNode(child)),
            ExprImpl(asExprNode(targetShapeExpr)),
            targetRank,
            areDimsPowOf2);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkOffset(
    ISinkNode* child,
    int32_t dimIndex,
    IExprNode* offsetExpr,
    int32_t physicalDimSize,
    ISinkNode** out)
{
    if (!out || !child || !offsetExpr)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = offsetSink(
            SinkExprImpl(asSinkNode(child)),
            dimIndex,
            ExprImpl(asExprNode(offsetExpr)),
            physicalDimSize);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::sinkPartition(
    ISinkNode* child,
    uint32_t dimIndex,
    uint32_t partitionSize,
    ISinkNode** out)
{
    if (!out || !child)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl se = partition(SinkExprImpl(asSinkNode(child)), dimIndex, partitionSize);
        SinkExprNode* node = se.node;
        node->addRef();
        *out = static_cast<ISinkNode*>(node);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

// ============================================================================
// Kernel factories
// ============================================================================

SlangResult ContextImpl::createLinearKernel(const LinearKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        ExprImpl outputExpr =
            desc->outputExpr ? ExprImpl(asExprNode(desc->outputExpr)) : kernelOutput();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new LinearKernel(
            m_ctx,
            desc->inputElementType,
            desc->weightElementType,
            inputExpr,
            outputExpr,
            sink,
            desc->inputVectorLength,
            desc->outputVectorLength,
            desc->tileM,
            desc->tileN,
            desc->tileK,
            desc->useScales);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createElementwiseKernel(const ElementwiseKernelDesc* desc, IKernel** out)
{
    if (!out || !desc || !desc->rootExpr)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl root = ExprImpl(asExprNode(desc->rootExpr));

        SinkExprImpl sink;
        if (desc->sinkExpr)
            sink = SinkExprImpl(asSinkNode(desc->sinkExpr));
        ElementwiseKernel* kernel =
            new ElementwiseKernel(m_ctx, desc->elementType, root, desc->rank, sink);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createConv2DKernel(const Conv2DKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Convert the public Conv2DKernelDesc to the internal descriptor.
        Conv2DKernelDescInternal internalDesc;
        internalDesc.elementType = desc->elementType;
        internalDesc.algorithm = desc->algorithm;
        internalDesc.layout = desc->layout;
        internalDesc.kernelSize = desc->kernelSize;
        internalDesc.stride = desc->stride;
        internalDesc.padding = desc->padding;
        internalDesc.inChannels = desc->inChannels;
        internalDesc.outChannels = desc->outChannels;
        internalDesc.n = desc->n;
        internalDesc.h = desc->h;
        internalDesc.w = desc->w;
        internalDesc.disableCoopMat = desc->disableCoopMat;
        // Always override expressions to use cached buffer nodes (the default
        // member initializer in Conv2DKernelDescInternal calls the internal
        // buffer() which creates uncached nodes).
        internalDesc.inputExpr =
            desc->inputExpr ? ExprImpl(static_cast<ExprNode*>(desc->inputExpr)) : cachedBuffer();
        internalDesc.outputExpr =
            desc->outputExpr ? ExprImpl(static_cast<ExprNode*>(desc->outputExpr)) : kernelOutput();
        internalDesc.sinkExpr = desc->sinkExpr
                                    ? SinkExprImpl(static_cast<SinkExprNode*>(desc->sinkExpr))
                                    : bufferSink();

        auto* kernel = new Conv2DKernel(m_ctx, internalDesc);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createTransposedConv2DKernel(
    const TransposedConv2DKernelDesc* desc,
    IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        ExprImpl outputExpr =
            desc->outputExpr ? ExprImpl(asExprNode(desc->outputExpr)) : kernelOutput();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new TransposedConv2DKernel(
            m_ctx,
            desc->elementType,
            desc->tileSize,
            desc->kernelSize,
            desc->stride,
            desc->inChannels,
            desc->outChannels,
            inputExpr,
            outputExpr,
            sink,
            "conv2d");
        kernel->padding = desc->padding;
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createFlashAttentionKernel(
    const FlashAttentionKernelDesc* desc,
    IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Use cached buffer expressions for Q, K, V inputs.
        ExprImpl qExpr = cachedBuffer(0);
        ExprImpl kExpr = cachedBuffer(1);
        ExprImpl vExpr = cachedBuffer(2);

        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new FlashAttentionKernel(
            m_ctx,
            desc->elementType,
            desc->elementType,
            qExpr,
            kExpr,
            vExpr,
            kernelOutput(),
            0, // br = auto
            0, // bc = auto
            desc->headDim,
            sink,
            FlashAttentionAlgorithm::Auto,
            desc->causal);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createBatchGemmKernel(const BatchGemmKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Use cached buffer expressions for A, B, C inputs.
        ExprImpl aExpr = cachedBuffer(0);
        ExprImpl bExpr = cachedBuffer(1);
        ExprImpl cExpr = cachedBuffer(2);

        ExprImpl B = desc->transposeB ? ExprImpl(new TransposeNode(bExpr, -1, -2)) : bExpr;

        auto* kernel = new BatchGemmKernel(
            m_ctx,
            desc->elementType,
            aExpr,
            B,
            cExpr,
            bufferSink(),
            kernelOutput());
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createSoftmaxKernel(const SoftmaxKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* kernel = new SoftmaxKernel(m_ctx, desc->elementType, cachedBuffer(), bufferSink());
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createLayerNormKernel(const LayerNormKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new LayerNormKernel(
            m_ctx,
            desc->elementType,
            inputExpr,
            sink,
            desc->normDim,
            desc->epsilon);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createRMSNormKernel(const RMSNormKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new RMSNormKernel(
            m_ctx,
            desc->elementType,
            inputExpr,
            sink,
            desc->normDim,
            desc->epsilon);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createGroupNormKernel(const GroupNormKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new GroupNormKernel(
            m_ctx,
            desc->elementType,
            inputExpr,
            sink,
            desc->numChannels,
            desc->numGroups,
            desc->epsilon);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createParallelLinearKernel(
    const ParallelLinearKernelDesc* desc,
    IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        ExprImpl inputExpr =
            desc->inputExpr ? ExprImpl(asExprNode(desc->inputExpr)) : cachedBuffer();
        ExprImpl outputExpr =
            desc->outputExpr ? ExprImpl(asExprNode(desc->outputExpr)) : kernelOutput();
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : bufferSink();

        auto* kernel = new ParallelLinearKernel(
            m_ctx,
            desc->inputElementType,
            desc->weightElementType,
            inputExpr,
            outputExpr,
            sink,
            desc->inFeatures,
            desc->outFeatures,
            desc->numPartitions,
            desc->tileM,
            desc->tileN,
            desc->tileK,
            desc->useScales);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createRopeKernel(const RopeKernelDesc* desc, IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        SinkExprImpl sink =
            desc->sinkExpr ? SinkExprImpl(asSinkNode(desc->sinkExpr)) : SinkExprImpl();
        auto* kernel = new RopeKernel(m_ctx, desc->elementType, sink);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createSinusoidalEmbeddingKernel(
    const SinusoidalEmbeddingKernelDesc* desc,
    IKernel** out)
{
    if (!out || !desc)
        return SLANG_E_INVALID_ARG;
    try
    {
        auto* kernel = new SinusoidalEmbeddingKernel(
            m_ctx,
            desc->elementType,
            desc->embeddingDim,
            desc->maxPeriod,
            desc->flipSinToCos);
        kernel->addRef();
        *out = static_cast<IKernel*>(kernel);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

// ============================================================================
// Resource management
// ============================================================================

SlangResult ContextImpl::createTask(ITask** out)
{
    if (!out)
        return SLANG_E_INVALID_ARG;
    try
    {
        InferencingTask taskValue = m_ctx->createTask();
        auto* task = new InferencingTask(_Move(taskValue.encoder), taskValue.context);
        task->addRef();
        *out = static_cast<ITask*>(task);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::createTensor(
    ElementType elementType,
    const Shape* shape,
    const void* data,
    uint64_t dataSize,
    const char* label,
    ITensor** out)
{
    if (!out || !shape)
        return SLANG_E_INVALID_ARG;
    try
    {
        RefPtr<TensorImpl> tensor =
            m_ctx->createTensor(elementType, *shape, (size_t)dataSize, data, label);
        auto* impl = new TensorComImpl(tensor);
        impl->addRef();
        *out = static_cast<ITensor*>(impl);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::loadWeightsFromFile(
    WeightFileType type,
    const char* path,
    IWeightFile** out)
{
    if (!out || !path)
        return SLANG_E_INVALID_ARG;
    if (type != WeightFileType::Safetensors)
        return SLANG_E_NOT_IMPLEMENTED;
    try
    {
        RefPtr<SafeTensorsReader> reader = new SafeTensorsReader();
        SlangResult res = reader->load(String(path));
        if (SLANG_FAILED(res))
            return res;

        auto* impl = new WeightFileImpl(reader);
        impl->addRef();
        *out = static_cast<IWeightFile*>(impl);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::loadWeightAsTensor(
    IWeightFile* weights,
    const char* name,
    ElementType targetType,
    const char* label,
    ITensor** out)
{
    if (!weights || !name || !out)
        return SLANG_E_INVALID_ARG;
    try
    {
        WeightInfo info;
        SLANG_RETURN_ON_FAIL(weights->getWeightInfo(name, &info));

        // Create tensor in the file's native type with the original data.
        Slang::ComPtr<ITensor> tensor;
        SLANG_RETURN_ON_FAIL(createTensor(
            info.elementType,
            &info.shape,
            info.data,
            info.dataSize,
            label,
            tensor.writeRef()));

        // If types match, return directly.
        if (info.elementType == targetType)
        {
            *out = tensor.detach();
            return SLANG_OK;
        }

        // Otherwise create a second tensor and convert on GPU.
        Slang::ComPtr<ITensor> converted;
        SLANG_RETURN_ON_FAIL(
            createTensor(targetType, &info.shape, nullptr, 0, label, converted.writeRef()));

        Slang::ComPtr<ITask> task;
        SLANG_RETURN_ON_FAIL(createTask(task.writeRef()));
        TensorView srcView, dstView;
        tensor->getView(&srcView);
        converted->getView(&dstView);
        SLANG_RETURN_ON_FAIL(copyTensor(task, &dstView, &srcView));
        task->execute();

        *out = converted.detach();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::allocScratchTensor(
    ElementType elementType,
    const Shape* shape,
    const char* label,
    TensorView* out)
{
    if (!out || !shape)
        return SLANG_E_INVALID_ARG;
    try
    {
        *out = m_ctx->allocScratchTensor(elementType, *shape, label);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::pushAllocScope()
{
    m_ctx->pushAllocScope();
    return SLANG_OK;
}

SlangResult ContextImpl::popAllocScope()
{
    m_ctx->popAllocScope();
    return SLANG_OK;
}

SlangResult ContextImpl::fill(ITask* task, const TensorView* view, float value)
{
    if (!task || !view)
        return SLANG_E_INVALID_ARG;
    try
    {
        m_ctx->fill(*asTask(task), *view, value);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::fillRandom(
    ITask* task,
    const TensorView* view,
    uint32_t seed,
    float mean,
    float stddev)
{
    if (!task || !view)
        return SLANG_E_INVALID_ARG;
    try
    {
        m_ctx->fillRandom(*asTask(task), *view, seed, mean, stddev);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::readTensorAsFloat(
    const TensorView* view,
    float* outData,
    uint64_t maxFloats,
    uint64_t* outCount)
{
    if (!view || !outData)
        return SLANG_E_INVALID_ARG;
    try
    {
        List<float> data = m_ctx->readTensorAsFloat(*view);
        uint64_t count = (uint64_t)data.getCount();
        if (count > maxFloats)
            count = maxFloats;
        memcpy(outData, data.getBuffer(), count * sizeof(float));
        if (outCount)
            *outCount = count;
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::convertElementType(
    void* dest,
    uint64_t destSizeInBytes,
    ElementType destType,
    const void* src,
    uint64_t srcSizeInBytes,
    ElementType srcType,
    uint64_t count)
{
    if (!dest || !src || count == 0)
        return SLANG_E_INVALID_ARG;

    size_t srcElemSize = getElementTypeSize(srcType);
    size_t destElemSize = getElementTypeSize(destType);
    if (srcSizeInBytes < count * srcElemSize)
        return SLANG_E_BUFFER_TOO_SMALL;
    if (destSizeInBytes < count * destElemSize)
        return SLANG_E_BUFFER_TOO_SMALL;

    try
    {
        // Fast path: same type, just copy.
        if (srcType == destType)
        {
            memcpy(dest, src, count * srcElemSize);
            return SLANG_OK;
        }

        // Convert src -> float intermediate.
        List<float> floatBuf;
        floatBuf.setCount((Index)count);
        float* f = floatBuf.getBuffer();

        switch (srcType)
        {
        case ElementType::Float32:
            memcpy(f, src, count * sizeof(float));
            break;
        case ElementType::Float16:
            {
                auto* s = (const uint16_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = halfToFloat(s[i]);
                break;
            }
        case ElementType::BFloat16:
            {
                auto* s = (const uint16_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = bfloat16ToFloat(s[i]);
                break;
            }
        case ElementType::Int8:
            {
                auto* s = (const int8_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        case ElementType::Int16:
            {
                auto* s = (const int16_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        case ElementType::Int32:
            {
                auto* s = (const int32_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        case ElementType::UInt8:
            {
                auto* s = (const uint8_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        case ElementType::UInt16:
            {
                auto* s = (const uint16_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        case ElementType::UInt32:
            {
                auto* s = (const uint32_t*)src;
                for (uint64_t i = 0; i < count; i++)
                    f[i] = (float)s[i];
                break;
            }
        default:
            m_ctx->setLastError("convertElementType: unsupported source element type");
            return SLANG_E_NOT_IMPLEMENTED;
        }

        // Convert float intermediate -> dest.
        switch (destType)
        {
        case ElementType::Float32:
            memcpy(dest, f, count * sizeof(float));
            break;
        case ElementType::Float16:
            {
                auto* d = (uint16_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = floatToHalf(f[i]);
                break;
            }
        case ElementType::BFloat16:
            {
                auto* d = (uint16_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = floatToBFloat16(f[i]);
                break;
            }
        case ElementType::Int8:
            {
                auto* d = (int8_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (int8_t)f[i];
                break;
            }
        case ElementType::Int16:
            {
                auto* d = (int16_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (int16_t)f[i];
                break;
            }
        case ElementType::Int32:
            {
                auto* d = (int32_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (int32_t)f[i];
                break;
            }
        case ElementType::UInt8:
            {
                auto* d = (uint8_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (uint8_t)f[i];
                break;
            }
        case ElementType::UInt16:
            {
                auto* d = (uint16_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (uint16_t)f[i];
                break;
            }
        case ElementType::UInt32:
            {
                auto* d = (uint32_t*)dest;
                for (uint64_t i = 0; i < count; i++)
                    d[i] = (uint32_t)f[i];
                break;
            }
        default:
            m_ctx->setLastError("convertElementType: unsupported destination element type");
            return SLANG_E_NOT_IMPLEMENTED;
        }

        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::copyTensor(ITask* task, const TensorView* dest, const TensorView* source)
{
    if (!task || !dest || !source)
        return SLANG_E_INVALID_ARG;
    try
    {
        m_ctx->copyTensor(*asTask(task), *dest, *source);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::blit(
    ITask* task,
    const TensorView* dest,
    const int32_t* destOffset,
    uint32_t destOffsetCount,
    const TensorView* source,
    const int32_t* sourceOffset,
    uint32_t sourceOffsetCount,
    const Shape* sourceSize,
    const int32_t* permutation,
    uint32_t permutationCount,
    bool preserveOutOfBounds)
{
    if (!task || !dest || !source || !sourceSize)
        return SLANG_E_INVALID_ARG;
    try
    {
        m_ctx->blit(
            *asTask(task),
            *dest,
            Slang::ConstArrayView<int>((const int*)destOffset, (Index)destOffsetCount),
            *source,
            Slang::ConstArrayView<int>((const int*)sourceOffset, (Index)sourceOffsetCount),
            *sourceSize,
            Slang::ConstArrayView<int>((const int*)permutation, (Index)permutationCount),
            preserveOutOfBounds);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

rhi::IDevice* ContextImpl::getDevice()
{
    return m_ctx->getDevice();
}

// ============================================================================
// Profiling & diagnostics
// ============================================================================

bool ContextImpl::isTensorCoreEnabled()
{
    return m_ctx->isTensorCoreEnabled();
}

SlangResult ContextImpl::setCollectPerfMeasurements(bool enable)
{
    try
    {
        m_ctx->setCollectPerfMeasurements(enable);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::printPerfMeasurements()
{
    try
    {
        m_ctx->printPerfMeasurements();
        m_ctx->resetPerfMeasurements();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

SlangResult ContextImpl::printMemoryStats()
{
    try
    {
        m_ctx->printMemoryStats();
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        m_ctx->setLastError(e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        m_ctx->setLastError(e.what());
        return SLANG_FAIL;
    }
}

} // namespace mlkl
