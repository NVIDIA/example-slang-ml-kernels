// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "inference-context.h"

#include "blit.h"
#include "elementwise.h"
#include "exceptions.h"
#include "fill.h"
#include "mlkl-diagnostics.h"
#include "slang-rhi/shader-cursor.h"
#include "type-conversion.h"

#include <climits>
#include <slang.h>

namespace mlkl
{

Slang::ComPtr<rhi::IDevice> createDefaultDevice(
    FileShaderCache* shaderCache,
    bool useTensorCore,
    rhi::DeviceType deviceType)
{
    rhi::DeviceDesc deviceDesc;
    switch (deviceType)
    {
    default:
        deviceDesc.slang.targetProfile = "sm_6_3";
        break;
    case rhi::DeviceType::Vulkan:
        deviceDesc.slang.targetProfile = "spirv_1_6";
        break;
    }
    List<slang::CompilerOptionEntry> compilerOptionsEntries;
    List<const char*> capabilities;
    capabilities.add("spvGroupNonUniformBallot");
    capabilities.add("spvGroupNonUniformArithmetic");
    if (useTensorCore)
        capabilities.add("spvCooperativeMatrixKHR");
    for (auto cap : capabilities)
    {
        slang::CompilerOptionEntry entry;
        entry.name = slang::CompilerOptionName::Capability;
        slang::CompilerOptionValue value;
        value.kind = slang::CompilerOptionValueKind::String;
        value.stringValue0 = cap;
        entry.value = value;
        compilerOptionsEntries.add(entry);
    }
    slang::CompilerOptionEntry disableWarning41012;
    disableWarning41012.name = slang::CompilerOptionName::DisableWarning;
    disableWarning41012.value.kind = slang::CompilerOptionValueKind::String;
    disableWarning41012.value.stringValue0 = "41012";
    compilerOptionsEntries.add(disableWarning41012);

    slang::CompilerOptionEntry disableShortcircuit;
    disableShortcircuit.name = slang::CompilerOptionName::DisableShortCircuit;
    disableShortcircuit.value.kind = slang::CompilerOptionValueKind::Int;
    disableShortcircuit.value.intValue0 = 1;
    compilerOptionsEntries.add(disableShortcircuit);

    String exePath = Path::getParentDirectory(Path::getExecutablePath()).getBuffer();
    const char* exePathStr = exePath.getBuffer();
    deviceDesc.slang.searchPaths = &exePathStr;
    deviceDesc.slang.searchPathCount = 1;

    deviceDesc.slang.compilerOptionEntries = compilerOptionsEntries.getBuffer();
    deviceDesc.slang.compilerOptionEntryCount = (uint32_t)compilerOptionsEntries.getCount();

    deviceDesc.deviceType = deviceType;

    if (shaderCache)
    {
        deviceDesc.persistentShaderCache = shaderCache;
        deviceDesc.persistentPipelineCache = shaderCache;
    }

    auto device = rhi::getRHI()->createDevice(deviceDesc);
    if (device && deviceType == rhi::DeviceType::CUDA)
        device->setCudaContextCurrent();
    return device;
}

InferencingContext::InferencingContext(
    rhi::DeviceType deviceType,
    size_t defaultPageSize,
    bool useTensorCore)
{
    this->useTensorCore = useTensorCore;
    // Create persistent shader/pipeline cache
    shaderCache = new FileShaderCache();

#if defined(_DEBUG)
    rhi::getRHI()->enableDebugLayers();
#endif
    device = createDefaultDevice(shaderCache, useTensorCore, deviceType);
    if (!device)
        throw RuntimeErrorException("cannot create rhi device.");
    initWithDevice(defaultPageSize);
}

InferencingContext::InferencingContext(
    rhi::IDevice* inDevice,
    size_t defaultPageSize,
    bool useTensorCore)
{
    this->useTensorCore = useTensorCore;
    this->device = inDevice;
    initWithDevice(defaultPageSize);
}

void InferencingContext::initWithDevice(size_t defaultPageSize)
{
    this->slangSession = device->getSlangSession();
    this->allocator = new StackAllocator(this, defaultPageSize);

    ComPtr<ISlangBlob> diagnosticBlob;
    this->slangModule = slangSession->loadModule("mlkl", diagnosticBlob.writeRef());
    diagnoseIfNeeded(diagnosticBlob);

    // Get timestamp frequency for performance measurements
    timestampFrequency = device->getInfo().timestampFrequency;

    // Probe subgroup/wave size once so kernels can specialize safely.
    probeWaveSize();

    // Disable tensor core path if the device doesn't support cooperative matrices
    // or if the wave size isn't 32 (required by the current CoopMat kernel).
    if (useTensorCore && !device->hasFeature(rhi::Feature::CooperativeMatrix))
        useTensorCore = false;
    if (useTensorCore && waveSize != 32)
        useTensorCore = false;

    typeConversionKernel = new TypeConversionKernel(this);
    blitKernel = new BlitKernel(this);
}

void InferencingContext::copyTensor(InferencingTask& task, TensorView dest, TensorView source)
{
    if (!typeConversionKernel)
        typeConversionKernel = new TypeConversionKernel(this);
    typeConversionKernel->queueExecute(task, dest, source);
}

List<float> InferencingContext::readTensorAsFloat(TensorView view)
{
    if (view.elementType == ElementType::Float32)
    {
        return readBuffer<float>(view);
    }

    size_t elementCount = view.shape.getElementCount();
    size_t sizeBytes = elementCount * sizeof(float);
    RefPtr<TensorImpl> staging =
        createTensor(ElementType::Float32, view.shape, sizeBytes, nullptr, "ReadbackFloat32");
    if (!staging)
    {
        return List<float>();
    }

    auto task = createTask();
    copyTensor(task, staging->getView(), view);
    task.execute();
    return readBuffer<float>(staging->getView());
}

void InferencingContext::blit(
    InferencingTask& task,
    TensorView dest,
    Slang::ConstArrayView<int> destOffset,
    TensorView source,
    Slang::ConstArrayView<int> sourceOffset,
    const Shape& sourceSize,
    Slang::ConstArrayView<int> permutation,
    bool preserveOutOfBounds)
{
    if (!blitKernel)
        blitKernel = new BlitKernel(this);
    blitKernel->queueExecute(
        task,
        dest,
        destOffset,
        source,
        sourceOffset,
        sourceSize,
        permutation,
        preserveOutOfBounds);
}

void InferencingContext::blit(
    TensorView dest,
    const WeightData& source,
    const Shape& sourceShape,
    Slang::ConstArrayView<int> permutation)
{
    int rank = sourceShape.getRank();
    if (rank != dest.shape.getRank())
        throw ShapeMismatchException("InferencingContext::blit: rank mismatch.");

    size_t elemSize = getElementTypeSize(source.elementType);
    if (elemSize == 0)
        throw TypeMismatchException("InferencingContext::blit: invalid element type.");
    if (source.getSize() != sourceShape.getElementCount() * elemSize)
        throw ShapeMismatchException("InferencingContext::blit: input byte size mismatch.");

    // Upload source data to a temporary GPU tensor
    RefPtr<TensorImpl> srcTensor = createTensor(
        source.elementType,
        sourceShape,
        source.getSize(),
        source.getData(),
        "blit_staging");
    if (!srcTensor)
        throw RuntimeErrorException("InferencingContext::blit: failed to create staging tensor.");

    Array<int, 8> zeros;
    zeros.setCount(rank);
    memset(zeros.getBuffer(), 0, zeros.getCount() * sizeof(int));

    // Create and execute task synchronously to ensure staging tensor stays alive
    auto task = createTask();
    Slang::ArrayView<int> zeroView(zeros.getBuffer(), zeros.getCount());
    blit(task, dest, zeroView, srcTensor->getView(), zeroView, sourceShape, permutation);
    task.execute();
}

void InferencingContext::fill(InferencingTask& task, TensorView dest, float value)
{
    if (!fillKernelInstance)
        fillKernelInstance = new FillKernel(this);
    fillKernelInstance->fill(task, dest, value);
}

void InferencingContext::fillRandom(
    InferencingTask& task,
    TensorView dest,
    uint32_t seed,
    float mean,
    float stddev)
{
    if (!fillKernelInstance)
        fillKernelInstance = new FillKernel(this);
    fillKernelInstance->fillRandom(task, dest, seed, mean, stddev);
}

RefPtr<TensorImpl> InferencingContext::uploadOrConvertTensor(
    const WeightData& data,
    ElementType targetType,
    const char* label)
{
    size_t elemSize = getElementTypeSize(data.elementType);
    if (elemSize == 0 || (data.getSize() % elemSize) != 0)
        throw RuntimeErrorException("uploadOrConvertTensor: invalid element size or data length");

    size_t elemCount = data.getSize() / elemSize;
    if (elemCount > (size_t)INT_MAX)
        throw RuntimeErrorException("uploadOrConvertTensor: element count exceeds int range");

    Shape shape((int)elemCount);
    RefPtr<TensorImpl> staging =
        createTensor(data.elementType, shape, data.getSize(), data.getData(), label);
    if (!staging)
        return nullptr;

    if (data.elementType == targetType)
        return staging;

    RefPtr<TensorImpl> dest = createTensor(targetType, shape, 0, nullptr, label);
    if (!dest)
        return nullptr;

    auto task = createTask();
    copyTensor(task, dest->getView(), staging->getView());
    task.execute();
    return dest;
}

RefPtr<TensorImpl> InferencingContext::uploadOrConvertTensorWithShape(
    const WeightData& data,
    ElementType targetType,
    const Shape& shape,
    const char* label)
{
    size_t elemSize = getElementTypeSize(data.elementType);
    if (elemSize == 0 || (data.getSize() % elemSize) != 0)
        throw RuntimeErrorException(
            "uploadOrConvertTensorWithShape: invalid element size or data length");
    if (data.getSize() != shape.getElementCount() * elemSize)
        throw ShapeMismatchException("uploadOrConvertTensorWithShape: data length mismatch");

    RefPtr<TensorImpl> staging =
        createTensor(data.elementType, shape, data.getSize(), data.getData(), label);
    if (!staging)
        return nullptr;

    if (data.elementType == targetType)
        return staging;

    RefPtr<TensorImpl> dest = createTensor(targetType, shape, 0, nullptr, label);
    if (!dest)
        return nullptr;

    auto task = createTask();
    copyTensor(task, dest->getView(), staging->getView());
    task.execute();
    return dest;
}

struct ProbeWaveSizeParams
{
    uint64_t out; // uint*
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

void InferencingContext::probeWaveSize()
{
    // Default to "unknown" if anything fails; callers can fall back to conservative behavior.
    waveSize = 0;

    // Skip if the backend doesn't advertise wave ops.
    if (!device->hasFeature(rhi::Feature::WaveOps))
        return;

    auto pipeline = createComputePipeline("probeWaveSize", {});
    if (!pipeline)
        return;

    ScratchScope scope(this);
    // One uint is enough; keep 16 bytes to satisfy typical alignment expectations.
    auto outBuf = allocScratchTensor(ElementType::UInt32, Shape(4), "probe_wave_size_out");

    ProbeWaveSizeParams params = {};
    params.out = outBuf.getDeviceAddress();

    auto task = createTask();
    task.dispatchKernel(pipeline, 1, 1, 1, params);
    task.execute();

    auto data = readBuffer<uint32_t>(outBuf);
    if (data.getCount() > 0 && data[0] > 0)
        waveSize = data[0];
}

ComPtr<rhi::IComputePipeline> InferencingContext::createComputePipeline(
    const char* entryPointName,
    Slang::ConstArrayView<String> specArgs)
{
    DigestBuilder<SHA1> digestBuilder;
    digestBuilder.append(UnownedStringSlice(entryPointName));
    for (auto arg : specArgs)
    {
        digestBuilder.append(arg);
    }
    auto digest = digestBuilder.finalize();
    ComPtr<rhi::IComputePipeline> pipeline;
    if (pipelineCache.tryGetValue(digest, pipeline))
    {
        return pipeline;
    }
    ComPtr<slang::IEntryPoint> entryPoint;
    ComPtr<ISlangBlob> diagnosticBlob;

    slangModule->findAndCheckEntryPoint(
        entryPointName,
        SLANG_STAGE_COMPUTE,
        entryPoint.writeRef(),
        diagnosticBlob.writeRef());
    diagnoseIfNeeded(diagnosticBlob);
    if (!entryPoint)
    {
        reportError("Failed to find entry point '%s'\n", entryPointName);
        return nullptr;
    }
    ComPtr<slang::IComponentType> specializedComponentType;
    List<slang::SpecializationArg> args;
    for (const auto& arg : specArgs)
    {
        args.add(slang::SpecializationArg::fromExpr(arg.getBuffer()));
    }
    entryPoint->specialize(
        args.getBuffer(),
        (SlangInt)args.getCount(),
        specializedComponentType.writeRef(),
        diagnosticBlob.writeRef());
    diagnoseIfNeeded(diagnosticBlob);
    if (!specializedComponentType)
    {
        reportError("Failed to specialize entry point '%s'\n", entryPointName);
        return nullptr;
    }
    ComPtr<slang::IComponentType> linkedComponentType;
    specializedComponentType->link(linkedComponentType.writeRef(), diagnosticBlob.writeRef());
    diagnoseIfNeeded(diagnosticBlob);
    if (!linkedComponentType)
    {
        reportError("Failed to link specialized entry point '%s'\n", entryPointName);
        return nullptr;
    }
    ComPtr<rhi::IShaderProgram> shaderProgram;
    shaderProgram = device->createShaderProgram(linkedComponentType, diagnosticBlob.writeRef());
    diagnoseIfNeeded(diagnosticBlob);
    if (!shaderProgram)
    {
        reportError("Failed to create shader program for entry point '%s'\n", entryPointName);
        return nullptr;
    }
    rhi::ComputePipelineDesc desc = {};
    desc.program = shaderProgram;
    desc.label = entryPointName;
    pipeline = device->createComputePipeline(desc);
    pipelineCache.add(digest, pipeline);
    return pipeline;
}

void InferencingContext::diagnoseIfNeeded(slang::IBlob* diagnosticsBlob)
{
    if (diagnosticsBlob != nullptr)
    {
        reportError("%s", (const char*)diagnosticsBlob->getBufferPointer());
    }
}

InferencingTask InferencingContext::createTask()
{
    InferencingTask task = InferencingTask(
#if !IMMEDIATE_MODE
        device->getQueue(rhi::QueueType::Graphics)->createCommandEncoder(),
#else
        nullptr,
#endif
        this);
    return task;
}

BufferView InferencingContext::allocScratchBuffer(size_t size, const char* label)
{
    auto buffer = allocator->allocate(size);
    if (!buffer)
    {
        reportError("Failed to create buffer of size %zu\n", size);
        return {};
    }
    return buffer;
}

ComPtr<rhi::IBuffer> InferencingContext::createPersistentBuffer(
    const void* data,
    size_t size,
    const char* label)
{
    rhi::BufferDesc bufferDesc = {};
    bufferDesc.size = size;
    bufferDesc.label = label;
    bufferDesc.defaultState = rhi::ResourceState::UnorderedAccess;
    bufferDesc.usage = rhi::BufferUsage::CopySource | rhi::BufferUsage::CopyDestination |
                       rhi::BufferUsage::UnorderedAccess;
    bufferDesc.memoryType = rhi::MemoryType::DeviceLocal;
    auto buffer = device->createBuffer(bufferDesc, data);
    if (!buffer)
    {
        reportError("Failed to create buffer of size %zu\n", size);
        return nullptr;
    }
    return buffer;
}

RefPtr<TensorImpl> InferencingContext::createTensor(
    ElementType elementType,
    const Shape& shape,
    size_t initialDataSize,
    const void* initialData,
    const char* label)
{
    RefPtr<TensorImpl> tensor = new TensorImpl();
    tensor->elementType = elementType;
    tensor->shape = shape;
    size_t bufferSize = tensor->getBufferSize();
    if (initialData != nullptr && bufferSize > initialDataSize)
    {
        reportError(
            "Initial data size %zu is smaller than tensor buffer size %zu\n",
            initialDataSize,
            bufferSize);
        return nullptr;
    }
    tensor->buffer = createPersistentBuffer(initialData, bufferSize, label);
    return tensor;
}

TensorView InferencingContext::allocScratchTensor(
    ElementType elementType,
    const Shape& shape,
    const char* label)
{
    TensorView tensorView = {};
    tensorView.elementType = elementType;
    tensorView.shape = shape;
    size_t bufferSize = tensorView.getBufferSize();
    tensorView.bufferView = allocScratchBuffer(bufferSize, label);
    return tensorView;
}

ComPtr<rhi::IShaderObject> InferencingTask::createKernelParamObject(
    slang::TypeLayoutReflection* typeLayout)
{
    ComPtr<rhi::IShaderObject> obj;
    context->getDevice()->createShaderObjectFromTypeLayout(typeLayout, obj.writeRef());
    if (!obj)
    {
        reportError("%s", "Failed to create kernel parameter object\n");
        return nullptr;
    }
    kernelParamObjects.add(obj);
    return obj;
}

void InferencingTask::dispatchKernel(
    rhi::IComputePipeline* pipeline,
    uint32_t threadGroupCountX,
    uint32_t threadGroupCountY,
    uint32_t threadGroupCountZ,
    const void* paramData,
    size_t paramDataSize,
    const char* labelOverride)
{
#if IMMEDIATE_MODE
    auto queue = context->getDevice()->getQueue(rhi::QueueType::Graphics);
    encoder = queue->createCommandEncoder();
#endif
    // Get kernel name for profiling
    const char* kernelName = labelOverride ? labelOverride : pipeline->getDesc().label;
    if (!kernelName)
        kernelName = "unknown";

    // Write start timestamp if profiling is enabled
    context->recordKernelTimestamp(encoder, kernelName, true);

    auto computeEncoder = encoder->beginComputePass();
    auto rootShaderObject = computeEncoder->bindPipeline(pipeline);
    rhi::ShaderCursor cursor(rootShaderObject->getEntryPoint(0));
    auto pParams = cursor["params"];
    auto typeLayout = pParams.getTypeLayout();
    if (!typeLayout)
    {
        reportError(
            "%s",
            "Failed to get kernel parameter type layout, kernel must have only one uniform "
            "parameter named 'params'\n");
        return;
    }
    auto paramsTypeLayout = typeLayout->getElementTypeLayout();
    auto obj = createKernelParamObject(paramsTypeLayout);
    if (paramsTypeLayout->getStride() != paramDataSize)
    {
        ComPtr<ISlangBlob> nameBlob;
        paramsTypeLayout->getType()->getFullName(nameBlob.writeRef());
        reportError(
            "Kernel parameter %s size mismatch: expected %zu, got %zu\n",
            nameBlob->getBufferPointer(),
            paramsTypeLayout->getStride(),
            paramDataSize);
        return;
    }
    obj->setData(rhi::ShaderOffset(), paramData, paramsTypeLayout->getSize());
    pParams.setObject(obj);
    computeEncoder->dispatchCompute(threadGroupCountX, threadGroupCountY, threadGroupCountZ);
    computeEncoder->end();

    // Write end timestamp *before* the global barrier.
    // The barrier is for correctness/ordering between dispatches, but including it in the
    // per-kernel timing makes the attribution very noisy (it charges synchronization to
    // whichever kernel happened to run before it).
    context->recordKernelTimestamp(encoder, kernelName, false);

    encoder->globalBarrier();

#if IMMEDIATE_MODE
    if (SLANG_FAILED(queue->submit(encoder->finish())))
    {
        reportError("Failed to submit compute command buffer\n");
    }
    if (SLANG_FAILED(queue->waitOnHost()))
    {
        reportError("Failed to wait on compute queue\n");
    }
    encoder = nullptr;
#endif
}

SlangResult InferencingTask::execute()
{
#if !IMMEDIATE_MODE
    auto commandBuffer = encoder->finish();
    auto queue = context->getDevice()->getQueue(rhi::QueueType::Graphics);
    auto result = queue->submit(commandBuffer);
    if (SLANG_FAILED(result))
    {
        reportError("%s", "Failed to submit command buffer\n");
        return result;
    }
    queue->waitOnHost();
#endif
    return SLANG_OK;
}

// ============================================================================
// Performance Measurement Implementation
// ============================================================================

void InferencingContext::setCollectPerfMeasurements(bool enable)
{
    collectPerfMeasurements = enable;

    if (enable && !queryPool)
    {
        // Create query pool on first enable
        rhi::QueryPoolDesc desc = {};
        desc.type = rhi::QueryType::Timestamp;
        desc.count = kMaxTimestampQueries;
        desc.label = "PerfTimestamps";
        if (SLANG_FAILED(device->createQueryPool(desc, queryPool.writeRef())))
        {
            reportError("%s", "Failed to create timestamp query pool\n");
            collectPerfMeasurements = false;
        }
    }
}

void InferencingContext::resetPerfMeasurements()
{
    timestampRecords.clear();
    nextQueryIndex = 0;
    if (queryPool)
    {
        queryPool->reset();
    }
}

uint32_t InferencingContext::allocateTimestampQuery()
{
    if (nextQueryIndex >= kMaxTimestampQueries)
    {
        reportError("Timestamp query pool exhausted (max %u queries)\n", kMaxTimestampQueries);
        return UINT32_MAX;
    }
    return nextQueryIndex++;
}

void InferencingContext::recordKernelTimestamp(
    rhi::ICommandEncoder* encoder,
    const char* kernelName,
    bool isStart)
{
    if (!collectPerfMeasurements || !queryPool)
        return;

    uint32_t queryIndex = allocateTimestampQuery();
    if (queryIndex == UINT32_MAX)
        return;

    encoder->writeTimestamp(queryPool, queryIndex);

    if (isStart)
    {
        // Start of kernel - create new record
        TimestampRecord record;
        record.startIndex = queryIndex;
        record.endIndex = UINT32_MAX; // Will be filled on end
        record.kernelName = kernelName;
        timestampRecords.add(record);
    }
    else
    {
        // End of kernel - update last record
        if (timestampRecords.getCount() > 0)
        {
            timestampRecords.getLast().endIndex = queryIndex;
        }
    }
}

List<KernelPerfEntry> InferencingContext::getPerfMeasurements()
{
    Dictionary<String, KernelPerfEntry> aggregated;

    if (!queryPool || timestampRecords.getCount() == 0 || timestampFrequency == 0)
    {
        return List<KernelPerfEntry>();
    }

    // Read all timestamps
    List<uint64_t> timestamps;
    timestamps.setCount(nextQueryIndex);
    if (SLANG_FAILED(queryPool->getResult(0, nextQueryIndex, timestamps.getBuffer())))
    {
        reportError("%s", "Failed to read timestamp query results\n");
        return List<KernelPerfEntry>();
    }

    // Process each record
    for (const auto& record : timestampRecords)
    {
        if (record.endIndex == UINT32_MAX || record.endIndex >= nextQueryIndex)
            continue;

        uint64_t startTime = timestamps[record.startIndex];
        uint64_t endTime = timestamps[record.endIndex];
        double durationMs = (double)(endTime - startTime) / timestampFrequency * 1000.0;

        KernelPerfEntry* entry = aggregated.tryGetValue(record.kernelName);
        if (entry)
        {
            entry->totalTimeMs += durationMs;
            entry->callCount++;
        }
        else
        {
            KernelPerfEntry newEntry;
            newEntry.name = record.kernelName;
            newEntry.totalTimeMs = durationMs;
            newEntry.callCount = 1;
            aggregated[record.kernelName] = newEntry;
        }
    }

    // Convert to list and sort by total time (descending)
    List<KernelPerfEntry> result;
    for (const auto& kv : aggregated)
    {
        result.add(kv.second);
    }

    // Sort by total time descending
    result.sort([](const KernelPerfEntry& a, const KernelPerfEntry& b)
                { return a.totalTimeMs > b.totalTimeMs; });

    return result;
}

void InferencingContext::printPerfMeasurements()
{
    auto entries = getPerfMeasurements();

    if (entries.getCount() == 0)
    {
        printf("No performance measurements collected.\n");
        return;
    }

    // Calculate totals
    double totalTimeMs = 0.0;
    uint32_t totalCalls = 0;
    for (const auto& e : entries)
    {
        totalTimeMs += e.totalTimeMs;
        totalCalls += e.callCount;
    }

    // Group by "first identifier" (text before the first space).
    struct GroupEntry
    {
        String groupName;
        double totalTimeMs = 0.0;
        uint32_t totalCalls = 0;
        List<KernelPerfEntry> variants;
    };

    auto getGroupKey = [](const String& fullName) -> String
    {
        const char* s = fullName.getBuffer();
        if (!s)
            return String("unknown");
        const char* p = s;
        while (*p && *p != ' ')
            ++p;
        return String(UnownedStringSlice(s, (SlangInt)(p - s)));
    };

    Dictionary<String, GroupEntry> grouped;
    for (const auto& e : entries)
    {
        String key = getGroupKey(e.name);
        GroupEntry* g = grouped.tryGetValue(key);
        if (!g)
        {
            GroupEntry ng;
            ng.groupName = key;
            ng.totalTimeMs = 0.0;
            ng.totalCalls = 0;
            grouped[key] = ng;
            g = grouped.tryGetValue(key);
        }
        g->totalTimeMs += e.totalTimeMs;
        g->totalCalls += e.callCount;
        g->variants.add(e);
    }

    // Build a sorted list of groups.
    List<GroupEntry> groups;
    for (const auto& kv : grouped)
        groups.add(kv.second);
    groups.sort([](const GroupEntry& a, const GroupEntry& b)
                { return a.totalTimeMs > b.totalTimeMs; });

    // ------------------------------------------------------------------------
    // Summary table: one row per group
    // ------------------------------------------------------------------------
    printf("\n=== GPU Kernel Performance (Grouped) ===\n");
    printf("%-30s %10s %8s %10s %6s\n", "KernelGroup", "Total(ms)", "Calls", "Avg(ms)", "%");
    printf("--------------------------------------------------------------------------------\n");
    for (const auto& g : groups)
    {
        double pct = totalTimeMs > 0 ? (g.totalTimeMs / totalTimeMs * 100.0) : 0.0;
        double avg = g.totalCalls > 0 ? (g.totalTimeMs / g.totalCalls) : 0.0;
        printf(
            "%-30s %10.2f %8u %10.3f %5.1f%%\n",
            g.groupName.getBuffer(),
            g.totalTimeMs,
            g.totalCalls,
            avg,
            pct);
    }
    printf("--------------------------------------------------------------------------------\n");
    printf("%-30s %10.2f %8u\n\n", "TOTAL", totalTimeMs, totalCalls);

    // ------------------------------------------------------------------------
    // Breakdown tables: one per group (only if there are multiple variants)
    // ------------------------------------------------------------------------
    for (auto& g : groups)
    {
        if (g.variants.getCount() <= 1)
            continue;

        // Ensure variants are sorted by total time (descending)
        g.variants.sort([](const KernelPerfEntry& a, const KernelPerfEntry& b)
                        { return a.totalTimeMs > b.totalTimeMs; });

        printf("=== %s Breakdown ===\n", g.groupName.getBuffer());
        printf("%-70s %10s %8s %10s %6s\n", "Variant", "Total(ms)", "Calls", "Avg(ms)", "%");
        printf(
            "--------------------------------------------------------------------------------\n");
        for (const auto& e : g.variants)
        {
            double pct = g.totalTimeMs > 0 ? (e.totalTimeMs / g.totalTimeMs * 100.0) : 0.0;
            printf(
                "%-70s %10.2f %8u %10.3f %5.1f%%\n",
                e.name.getBuffer(),
                e.totalTimeMs,
                e.callCount,
                e.avgTimeMs(),
                pct);
        }
        printf(
            "--------------------------------------------------------------------------------\n");
        printf("%-70s %10.2f %8u\n\n", "GROUP TOTAL", g.totalTimeMs, g.totalCalls);
    }
}

void InferencingContext::printMemoryStats()
{
    auto s = getScratchAllocStats();
    printf("\n=== Memory Stats ===\n");
    printf("Scratch allocator (StackAllocator):\n");
    printf("  pages:            current=%zu  peak=%zu\n", s.pageCount, s.peakPageCount);
    printf(
        "  capacity:         current=%.2f MB  peak=%.2f MB\n",
        (double)s.totalCapacityBytes / (1024.0 * 1024.0),
        (double)s.peakTotalCapacityBytes / (1024.0 * 1024.0));
    printf(
        "  used:             current=%.2f MB  peak=%.2f MB\n",
        (double)s.currentUsedBytes / (1024.0 * 1024.0),
        (double)s.peakCurrentUsedBytes / (1024.0 * 1024.0));
    printf(
        "  allocs since reset: calls=%llu  pageAdds=%llu  maxReq=%.2f MB\n",
        (unsigned long long)s.allocCallCount,
        (unsigned long long)s.pageAddCount,
        (double)s.maxSingleRequestBytes / (1024.0 * 1024.0));
}

// ============================================================================
// Cached expression node factories
// ============================================================================

ExprNode* InferencingContext::getOrCreateBufferExprNode(int32_t index)
{
    auto& cache = m_cachedContiguousBufferNodes;
    if (index >= cache.getCount())
        cache.setCount(index + 1);
    if (!cache[index])
    {
        auto* node = new ContiguousBufferNode();
        node->sequenceNumber = index;
        cache[index] = node;
    }
    return static_cast<ExprNode*>(cache[index].get());
}

ExprNode* InferencingContext::getOrCreateStridedBufferExprNode(int32_t index)
{
    auto& cache = m_cachedStridedBufferNodes;
    if (index >= cache.getCount())
        cache.setCount(index + 1);
    if (!cache[index])
    {
        auto* node = new StridedBufferNode();
        node->sequenceNumber = index;
        cache[index] = node;
    }
    return static_cast<ExprNode*>(cache[index].get());
}

ExprNode* InferencingContext::getOrCreateUniformConstantExprNode(int32_t index)
{
    auto& cache = m_cachedUniformConstantNodes;
    if (index >= cache.getCount())
        cache.setCount(index + 1);
    if (!cache[index])
    {
        auto* node = new UniformConstantNode();
        node->sequenceNumber = index;
        cache[index] = node;
    }
    return static_cast<ExprNode*>(cache[index].get());
}

} // namespace mlkl
