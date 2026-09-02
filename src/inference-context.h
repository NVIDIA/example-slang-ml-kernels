// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "blit.h"
#include "core/slang-com-object.h"
#include "core/slang-crypto.h"
#include "exceptions.h"
#include "external/slang-rhi/include/slang-rhi.h"
#include "fill.h"
#include "shader-cache.h"
#include "slang.h"
#include "stack-allocator.h"
#include "tensor.h"
#include "type-conversion.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

using namespace Slang;

class ExprNode;

// Define this to 1 to enable intermediate mode that runs kernels synchronously
// at each queueExecute for easier debugging.
#define IMMEDIATE_MODE 0

class InferencingContext;

// Create a device with the same defaults used by InferencingContext.
Slang::ComPtr<rhi::IDevice> createDefaultDevice(
    FileShaderCache* shaderCache,
    bool useTensorCore,
    rhi::DeviceType deviceType = rhi::DeviceType::Vulkan);

class InferencingTask : public ITask, public ComBaseObject
{
public:
    SLANG_COM_BASE_IUNKNOWN_ALL
    ITask* getInterface(const SlangUUID& uuid)
    {
        if (uuid == ITask::getTypeGuid())
            return static_cast<ITask*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<ITask*>(this);
        return nullptr;
    }

public:
    ComPtr<rhi::ICommandEncoder> encoder;
    InferencingContext* context;
    List<ComPtr<rhi::IShaderObject>> kernelParamObjects;
    List<ComPtr<rhi::IBuffer>> buffers;
    ComPtr<rhi::IShaderObject> createKernelParamObject(slang::TypeLayoutReflection* typeLayout);

public:
    InferencingTask(ComPtr<rhi::ICommandEncoder>&& encoder, InferencingContext* context)
        : encoder(Slang::_Move(encoder)), context(context)
    {
    }

    void dispatchKernel(
        rhi::IComputePipeline* pipeline,
        uint32_t threadGroupCountX,
        uint32_t threadGroupCountY,
        uint32_t threadGroupCountZ,
        const void* paramData,
        size_t paramDataSize,
        const char* labelOverride = nullptr);

    template<typename TParams>
    void dispatchKernel(
        rhi::IComputePipeline* pipeline,
        uint32_t threadGroupCountX,
        uint32_t threadGroupCountY,
        uint32_t threadGroupCountZ,
        const TParams& paramData)
    {
        dispatchKernel(
            pipeline,
            threadGroupCountX,
            threadGroupCountY,
            threadGroupCountZ,
            &paramData,
            sizeof(TParams),
            nullptr);
    }

    void dispatchKernel(
        rhi::IComputePipeline* pipeline,
        uint32_t threadGroupCountX,
        uint32_t threadGroupCountY,
        uint32_t threadGroupCountZ,
        const List<uint8_t>& paramData)
    {
        dispatchKernel(
            pipeline,
            threadGroupCountX,
            threadGroupCountY,
            threadGroupCountZ,
            paramData.getBuffer(),
            (size_t)paramData.getCount(),
            nullptr);
    }

    void dispatchKernel(
        rhi::IComputePipeline* pipeline,
        uint32_t threadGroupCountX,
        uint32_t threadGroupCountY,
        uint32_t threadGroupCountZ,
        const List<uint8_t>& paramData,
        const char* labelOverride)
    {
        dispatchKernel(
            pipeline,
            threadGroupCountX,
            threadGroupCountY,
            threadGroupCountZ,
            paramData.getBuffer(),
            (size_t)paramData.getCount(),
            labelOverride);
    }
    // ITask::execute() -- submit and wait for GPU completion.
    SLANG_NO_THROW SlangResult SLANG_MCALL execute() override;
};

// ============================================================================
// GPU Performance Measurement
// ============================================================================
//
// When enabled, timestamps are inserted before/after each kernel dispatch.
// After task.execute(), call printPerfMeasurements() to see timing breakdown.
//
// Usage:
//   ctx->setCollectPerfMeasurements(true);
//   // ... run inference ...
//   ctx->printPerfMeasurements();
//   ctx->resetPerfMeasurements();  // Clear for next run
//

struct KernelPerfEntry
{
    String name;
    double totalTimeMs = 0.0;
    uint32_t callCount = 0;

    double avgTimeMs() const { return callCount > 0 ? totalTimeMs / callCount : 0.0; }
};

class InferencingContext : public RefObject
{
private:
    ComPtr<rhi::IDevice> device;
    ComPtr<slang::ISession> slangSession;
    ComPtr<slang::IModule> slangModule;
    Dictionary<SHA1::Digest, ComPtr<rhi::IComputePipeline>> pipelineCache;
    RefPtr<StackAllocator> allocator;
    RefPtr<FileShaderCache> shaderCache;
    RefPtr<TypeConversionKernel> typeConversionKernel;
    RefPtr<BlitKernel> blitKernel;
    RefPtr<FillKernel> fillKernelInstance;
    void initWithDevice(size_t defaultPageSize);
    bool useTensorCore = true;

    // Runtime device probe (subgroup/wave size).
    // 0 means unknown / probe failed.
    uint32_t waveSize = 0;
    void probeWaveSize();

    // Performance measurement state
    bool collectPerfMeasurements = false;
    ComPtr<rhi::IQueryPool> queryPool;
    uint64_t timestampFrequency = 0;
    static const uint32_t kMaxTimestampQueries = 65536;

    // Each dispatch records: [startQueryIndex, endQueryIndex, kernelName]
    struct TimestampRecord
    {
        uint32_t startIndex;
        uint32_t endIndex;
        String kernelName;
    };
    List<TimestampRecord> timestampRecords;
    uint32_t nextQueryIndex = 0;

    // Last error message, written by ContextImpl and kernel catch blocks.
    String m_lastError;

public:
    // Cached expression nodes -- indexed by sequenceNumber.
    // Populated lazily by ContextImpl expression factories so that the same
    // index always yields the same ExprNode*, making pointer identity equal
    // to index identity.  Kernels read these at queueExecute time to bind
    // inputs without walking expression / sink trees.
    List<Slang::ComPtr<IExprNode>> m_cachedContiguousBufferNodes;
    List<Slang::ComPtr<IExprNode>> m_cachedStridedBufferNodes;
    List<Slang::ComPtr<IExprNode>> m_cachedUniformConstantNodes;

    // Get-or-create cached expression nodes.  Returns the canonical ExprNode*
    // for the given slot index; pointer identity equals index identity.
    // Callers can wrap the result in ExprImpl(node).
    ExprNode* getOrCreateBufferExprNode(int32_t index = 0);
    ExprNode* getOrCreateStridedBufferExprNode(int32_t index = 0);
    ExprNode* getOrCreateUniformConstantExprNode(int32_t index = 0);

    // Error message accessors -- used by COM boundary catch blocks.
    void setLastError(const String& msg) { m_lastError = msg; }
    void setLastError(const char* msg) { m_lastError = msg; }
    const char* getLastError() const
    {
        return m_lastError.getLength() ? m_lastError.getBuffer() : nullptr;
    }
    InferencingContext(
        rhi::DeviceType deviceType = rhi::DeviceType::Vulkan,
        size_t defaultPageSize = 1024 * 1024 * 1024,
        bool useTensorCore = true);
    InferencingContext(
        rhi::IDevice* device,
        size_t defaultPageSize = 1024 * 1024 * 1024,
        bool useTensorCore = true);
    ComPtr<rhi::IComputePipeline> createComputePipeline(
        const char* entryPointName,
        Slang::ConstArrayView<String> specArgs);
    void diagnoseIfNeeded(slang::IBlob* diagnosticsBlob);

    inline rhi::DeviceType getDeviceType() const { return device->getInfo().deviceType; }
    inline rhi::IDevice* getDevice() const { return device; }
    inline uint32_t getWaveSize() const { return waveSize; }
    inline bool isTensorCoreEnabled() const { return useTensorCore; }

    // Performance measurement controls
    void setCollectPerfMeasurements(bool enable);
    bool isCollectingPerfMeasurements() const { return collectPerfMeasurements; }
    void resetPerfMeasurements();
    void printPerfMeasurements();
    List<KernelPerfEntry> getPerfMeasurements();
    void printMemoryStats();

    // Called by InferencingTask to record timestamps
    void recordKernelTimestamp(rhi::ICommandEncoder* encoder, const char* kernelName, bool isStart);
    uint32_t allocateTimestampQuery();

    StackAllocator* getAllocator() const { return allocator; }

    // Scratch allocator instrumentation helpers
    void resetScratchAllocStats() { allocator->resetStats(); }
    StackAllocator::Stats getScratchAllocStats() const { return allocator->getStats(); }
    StackAllocator::Snapshot getScratchAllocSnapshot() const { return allocator->getSnapshot(); }

    InferencingTask createTask();
    void copyTensor(InferencingTask& task, TensorView dest, TensorView source);
    void blit(
        InferencingTask& task,
        TensorView dest,
        Slang::ConstArrayView<int> destOffset,
        TensorView source,
        Slang::ConstArrayView<int> sourceOffset,
        const Shape& sourceSize,
        Slang::ConstArrayView<int> permutation,
        bool preserveOutOfBounds = false);
    void blit(
        TensorView dest,
        const WeightData& source,
        const Shape& sourceShape,
        Slang::ConstArrayView<int> permutation);

    // Fill every element of dest with a constant value.
    void fill(InferencingTask& task, TensorView dest, float value);

    // Fill dest with Gaussian random noise (mean=0, stddev=1 by default).
    void fillRandom(
        InferencingTask& task,
        TensorView dest,
        uint32_t seed,
        float mean = 0.0f,
        float stddev = 1.0f);

    RefPtr<TensorImpl> uploadOrConvertTensor(
        const WeightData& data,
        ElementType targetType,
        const char* label);
    RefPtr<TensorImpl> uploadOrConvertTensorWithShape(
        const WeightData& data,
        ElementType targetType,
        const Shape& shape,
        const char* label);

    void pushAllocScope() { allocator->push(); }
    void popAllocScope() { allocator->pop(); }

    // RAII helper for scoped scratch allocations.
    // All scratch tensors allocated within the scope are freed when the scope exits.
    //
    // IMPORTANT (subtle): ScratchScope only affects *sub-allocation offsets* in the scratch pool.
    // It does not immediately free GPU buffers. However, ending a scope allows subsequent
    // allocScratchTensor() calls to reuse the same memory regions.
    //
    // This means it is safe to end a scope as soon as you have finished enqueueing all kernels
    // that will access those scratch allocations *and* you will not use those TensorViews again
    // later. It is also unsafe if you end a scope too early and then allocate new scratch that
    // aliases a TensorView that is still needed by later enqueued kernels.
    //
    // Typical safe pattern (scope spans the full enqueue+execute window for the temporaries):
    //   ctx->pushAllocScope();
    //   model.queueExecute(task, output, input);
    //   task.execute();
    //   ctx->popAllocScope();
    //
    // Using ScratchScope inside a queueExecute() is OK *if* the scratch TensorViews do not escape
    // that call (not returned/stored) and their last use is in kernels enqueued within that call.
    // (Because our command stream enforces ordering between dispatches, later kernels won't
    // overwrite those regions before earlier kernels that use them have run.)
    class ScratchScope
    {
        InferencingContext* ctx;

    public:
        ScratchScope(InferencingContext* ctx)
            : ctx(ctx)
        {
            ctx->pushAllocScope();
        }
        ~ScratchScope() { ctx->popAllocScope(); }
        ScratchScope(const ScratchScope&) = delete;
        ScratchScope& operator=(const ScratchScope&) = delete;
    };
    BufferView allocScratchBuffer(size_t size, const char* label = nullptr);

    ComPtr<rhi::IBuffer> createPersistentBuffer(
        const void* data,
        size_t size,
        const char* label = nullptr);

    // ========================================================================
    // TENSOR ALLOCATION METHODS
    // ========================================================================

    // createTensor: Creates a PERSISTENT tensor with optional initial data.
    // - Returns RefPtr<TensorImpl> - caller owns the reference
    // - TensorImpl persists as long as the RefPtr is held
    // - Use for: model weights, input data, output buffers that outlive a single inference call
    //
    // IMPORTANT: Do NOT create tensors with createTensor inside queueExecute() methods!
    // The RefPtr will be destroyed when the function returns, but async GPU commands
    // may still reference the tensor. This causes crashes with INTERMEDIATE_MODE=0.
    // Instead, store such tensors as class members or use allocScratchTensor.
    RefPtr<TensorImpl> createTensor(
        ElementType elementType,
        const Shape& shape,
        size_t initialDataSize,
        const void* initialData = nullptr,
        const char* label = nullptr);

    // allocScratchTensor: Allocates a TEMPORARY tensor from the scratch pool.
    // - Returns TensorView - memory managed by InferencingContext
    // - Memory may be reused after popAllocScope() is called
    // - Use for: intermediate results within queueExecute() methods
    //
    // This is the preferred method for allocating intermediate buffers during
    // inference. The scratch allocator efficiently reuses memory and handles
    // lifetime management automatically.
    TensorView allocScratchTensor(
        ElementType elementType,
        const Shape& shape,
        const char* label = nullptr);

    template<typename T>
    List<T> readBuffer(BufferView buffer)
    {
        List<T> result;
        size_t count = buffer.size / sizeof(T);
        result.setCount(count);
        getDevice()->readBuffer(buffer.buffer, buffer.offset, buffer.size, result.getBuffer());
        return result;
    }

    template<typename T>
    List<T> readBuffer(TensorView tensorView)
    {
        return readBuffer<T>(tensorView.bufferView);
    }

    // Converts tensor data to float32 on GPU, then reads back.
    List<float> readTensorAsFloat(TensorView view);

    template<typename T>
    ComPtr<rhi::IBuffer> createPersistentBuffer(const List<T>& data, const char* label = nullptr)
    {
        return createPersistentBuffer(data.getBuffer(), data.getCount() * sizeof(T), label);
    }

    // Convenience overload of createTensor with typed data.
    // See createTensor() above for usage guidelines and warnings.
    template<typename T>
    RefPtr<TensorImpl> createTensor(
        ElementType elementType,
        const Shape& shape,
        const List<T>& data,
        const char* label = nullptr)
    {
        if (data.getCount() * sizeof(T) !=
            shape.getElementCount() * getElementTypeSize(elementType))
        {
            throw ShapeMismatchException(
                "InferencingContext::createTensor: Data size does not match "
                "shape and element type");
        }
        return createTensor(
            elementType,
            shape,
            data.getCount() * sizeof(T),
            data.getBuffer(),
            label);
    }
};

template<typename... TArgs>
inline void logInfo(const char* format, TArgs... args)
{
    // Verbose logging disabled by default
#if 0
    printf(format, std::forward<TArgs>(args)...);
#else
    (void)format; // Suppress unused parameter warnings
    ((void)args, ...);
#endif
}

} // namespace mlkl
