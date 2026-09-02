// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-com-object.h"
#include "elementwise.h"
#include "inference-context.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

using namespace Slang;

struct ExprImpl; // Forward declare for cachedBuffer() etc.

// ============================================================================
// ContextImpl -- COM wrapper around InferencingContext.
//
// Implements IContext by delegating to InferencingContext. This keeps the
// IContext COM surface area separate from the internal engine class, which
// has a large number of existing public methods and templates.
//
// Created by mlklCreateContext().
// ============================================================================

class ContextImpl : public IContext, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    IContext* getInterface(const SlangUUID& uuid)
    {
        if (uuid == IContext::getTypeGuid())
            return static_cast<IContext*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<IContext*>(this);
        return nullptr;
    }

    // -- Construction --

    ContextImpl(RefPtr<InferencingContext> ctx)
        : m_ctx(_Move(ctx))
    {
    }

    /// Access the underlying InferencingContext (internal use only).
    InferencingContext* getInternalContext() const { return m_ctx; }

    // ====================================================================
    // IContext implementation
    // ====================================================================

    // -- Error retrieval --

    SLANG_NO_THROW const char* SLANG_MCALL getLastError() override { return m_ctx->getLastError(); }

    // -- Expression factories (stubs) --

    SLANG_NO_THROW SlangResult SLANG_MCALL exprBuffer(int32_t index, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprContiguousBuffer(int32_t index, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprStridedBuffer(int32_t index, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL exprConstant(float value, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprUniformConstant(int32_t index, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL exprKernelOutput(IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprUnary(UnaryOp op, IExprNode* inner, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprBinary(BinaryOp op, IExprNode* left, IExprNode* right, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprBroadcast(IExprNode* inner, IExprNode* targetShapeOf, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprPermute(IExprNode* inner, const int32_t* dims, uint32_t dimCount, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprTranspose(IExprNode* inner, int32_t dim0, int32_t dim1, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL exprReshape(
        IExprNode* inner,
        IExprNode* targetShapeExpr,
        int32_t targetRank,
        int32_t innerRank,
        bool areDimsPowOf2,
        IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprSlice(IExprNode* inner, int32_t axis, int32_t start, int32_t count, IExprNode** out)
        override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprConcat(IExprNode* left, IExprNode* right, int32_t axis, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL exprGather(
        IExprNode* table,
        IExprNode* indices,
        ElementType indicesElementType,
        IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprIndex(IExprNode* shapeRef, int32_t axis, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    exprDuplicate(IExprNode* inner, int32_t axis, int32_t count, IExprNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL exprUpsample(
        IExprNode* inner,
        uint32_t factor,
        uint32_t heightDim,
        uint32_t widthDim,
        IExprNode** out) override;

    // -- Sink factories (stubs) --

    SLANG_NO_THROW SlangResult SLANG_MCALL
    sinkBuffer(ElementType storageType, ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    sinkContiguousBuffer(ElementType storageType, ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    sinkStridedBuffer(ElementType storageType, ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    sinkSubregion(int32_t totalElements, ElementType storageType, ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    sinkPermute(ISinkNode* child, const int32_t* dims, uint32_t dimCount, ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL sinkReshape(
        ISinkNode* child,
        IExprNode* targetShapeExpr,
        int32_t targetRank,
        bool areDimsPowOf2,
        ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL sinkOffset(
        ISinkNode* child,
        int32_t dimIndex,
        IExprNode* offsetExpr,
        int32_t physicalDimSize,
        ISinkNode** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL sinkPartition(
        ISinkNode* child,
        uint32_t dimIndex,
        uint32_t partitionSize,
        ISinkNode** out) override;

    // -- Kernel factories (stubs) --

    SLANG_NO_THROW SlangResult SLANG_MCALL
    createLinearKernel(const LinearKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createElementwiseKernel(const ElementwiseKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createConv2DKernel(const Conv2DKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createTransposedConv2DKernel(const TransposedConv2DKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createFlashAttentionKernel(const FlashAttentionKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createBatchGemmKernel(const BatchGemmKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createSoftmaxKernel(const SoftmaxKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createLayerNormKernel(const LayerNormKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createRMSNormKernel(const RMSNormKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createGroupNormKernel(const GroupNormKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createParallelLinearKernel(const ParallelLinearKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    createRopeKernel(const RopeKernelDesc* desc, IKernel** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL createSinusoidalEmbeddingKernel(
        const SinusoidalEmbeddingKernelDesc* desc,
        IKernel** out) override;

    // -- Resource management --

    SLANG_NO_THROW SlangResult SLANG_MCALL createTask(ITask** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL createTensor(
        ElementType elementType,
        const Shape* shape,
        const void* data,
        uint64_t dataSize,
        const char* label,
        ITensor** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    loadWeightsFromFile(WeightFileType type, const char* path, IWeightFile** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL loadWeightAsTensor(
        IWeightFile* weights,
        const char* name,
        ElementType targetType,
        const char* label,
        ITensor** out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL allocScratchTensor(
        ElementType elementType,
        const Shape* shape,
        const char* label,
        TensorView* out) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL pushAllocScope() override;
    SLANG_NO_THROW SlangResult SLANG_MCALL popAllocScope() override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    fill(ITask* task, const TensorView* view, float value) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    fillRandom(ITask* task, const TensorView* view, uint32_t seed, float mean, float stddev)
        override;
    SLANG_NO_THROW SlangResult SLANG_MCALL readTensorAsFloat(
        const TensorView* view,
        float* outData,
        uint64_t maxFloats,
        uint64_t* outCount) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL convertElementType(
        void* dest,
        uint64_t destSizeInBytes,
        ElementType destType,
        const void* src,
        uint64_t srcSizeInBytes,
        ElementType srcType,
        uint64_t count) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL
    copyTensor(ITask* task, const TensorView* dest, const TensorView* source) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL blit(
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
        bool preserveOutOfBounds) override;
    SLANG_NO_THROW rhi::IDevice* SLANG_MCALL getDevice() override;

    // -- Profiling & diagnostics --
    SLANG_NO_THROW bool SLANG_MCALL isTensorCoreEnabled() override;
    SLANG_NO_THROW SlangResult SLANG_MCALL setCollectPerfMeasurements(bool enable) override;
    SLANG_NO_THROW SlangResult SLANG_MCALL printPerfMeasurements() override;
    SLANG_NO_THROW SlangResult SLANG_MCALL printMemoryStats() override;

private:
    RefPtr<InferencingContext> m_ctx;

    // Internal helpers that return cached ExprImpl.
    // Delegates to InferencingContext::getOrCreate*ExprNode().
    ExprImpl cachedBuffer(int32_t index = 0)
    {
        return ExprImpl(m_ctx->getOrCreateBufferExprNode(index));
    }
    ExprImpl cachedStridedBuffer(int32_t index = 0)
    {
        return ExprImpl(m_ctx->getOrCreateStridedBufferExprNode(index));
    }
    ExprImpl cachedUniformConstant(int32_t index = 0)
    {
        return ExprImpl(m_ctx->getOrCreateUniformConstantExprNode(index));
    }
};

} // namespace mlkl
