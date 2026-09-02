// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Standalone ggml_conv.slang dispatch (no MLKL infra).
// Usage: unit-test.exe --bench-ggml-conv-slang

#include "core/slang-io.h"
#include "external/slang-rhi/include/slang-rhi.h"
#include "external/slang-rhi/include/slang-rhi/shader-cursor.h"
#include "fastdiv.h"
#include "half.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace Slang;
using namespace mlkl;

static const char* getArgValue(int argc, char** argv, const char* key)
{
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], key) == 0)
            return argv[i + 1];
    return nullptr;
}

static uint32_t getArgUInt(int argc, char** argv, const char* key, uint32_t defaultValue)
{
    const char* v = getArgValue(argc, argv, key);
    if (!v)
        return defaultValue;
    uint32_t x = (uint32_t)strtoul(v, nullptr, 10);
    return x ? x : defaultValue;
}

static ComPtr<rhi::IDevice> createVulkanDevice()
{
    rhi::DeviceDesc deviceDesc;
    deviceDesc.slang.targetProfile = "spirv_1_6";
    List<slang::CompilerOptionEntry> compilerOptionsEntries;
    const char* capabilities[] = {
        "spvGroupNonUniformBallot",
        "spvGroupNonUniformShuffle",
        "spvCooperativeMatrixKHR",
        "spvCooperativeMatrixPerElementOperationsNV"};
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
    deviceDesc.slang.compilerOptionEntries = compilerOptionsEntries.getBuffer();
    deviceDesc.slang.compilerOptionEntryCount = (uint32_t)compilerOptionsEntries.getCount();
    deviceDesc.deviceType = rhi::DeviceType::Vulkan;

    String exePath = Path::getParentDirectory(Path::getExecutablePath()).getBuffer();
    String srcPath = Path::combine(exePath, "src").getBuffer();
    String repoRoot = Path::getParentDirectory(Path::getParentDirectory(exePath)).getBuffer();
    String repoSrcPath = Path::combine(repoRoot, "src").getBuffer();
    const char* searchPaths[] = {exePath.getBuffer(), srcPath.getBuffer(), repoSrcPath.getBuffer()};
    deviceDesc.slang.searchPaths = searchPaths;
    deviceDesc.slang.searchPathCount = 3;

    return rhi::getRHI()->createDevice(deviceDesc);
}

struct Conv2dMmParams
{
    uint64_t dst_data;
    uint64_t knl_data;
    uint64_t src_data;

    uint32_t Cout;
    uint32_t Cin;
    uint32_t N;
    uint32_t W;
    uint32_t H;
    uint32_t OW;
    uint32_t OH;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb03;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb13;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t nb3;
    uint32_t OWmp;
    uint32_t OWL;
    uint32_t OWOHmp;
    uint32_t OWOHL;
};

static float computeOutputNCHW(
    uint32_t outIndex,
    uint32_t W,
    uint32_t H,
    uint32_t C,
    uint32_t K,
    uint32_t N,
    uint32_t OW,
    uint32_t OH,
    uint32_t KW,
    uint32_t KH,
    uint32_t s0,
    uint32_t s1,
    uint32_t p0,
    uint32_t p1,
    uint32_t d0,
    uint32_t d1,
    const std::vector<uint16_t>& input,
    const std::vector<uint16_t>& weights)
{
    uint32_t ow = outIndex % OW;
    uint32_t t = outIndex / OW;
    uint32_t oh = t % OH;
    t /= OH;
    uint32_t k = t % K;
    uint32_t n = t / K;

    float sum = 0.0f;
    for (uint32_t kh = 0; kh < KH; ++kh)
    {
        int ih = (int)(oh * s1 + kh * d1) - (int)p1;
        if ((uint32_t)ih >= H)
            continue;
        for (uint32_t kw = 0; kw < KW; ++kw)
        {
            int iw = (int)(ow * s0 + kw * d0) - (int)p0;
            if ((uint32_t)iw >= W)
                continue;
            uint32_t base = (uint32_t)iw + (uint32_t)ih * W + n * W * H * C;
            uint32_t wBase = (kw + kh * KW) + k * (KW * KH * C);
            for (uint32_t c = 0; c < C; ++c)
            {
                uint32_t inIdx = base + c * W * H;
                uint32_t wIdx = wBase + c * (KW * KH);
                float a = halfToFloat(input[inIdx]);
                float b = halfToFloat(weights[wIdx]);
                sum += a * b;
            }
        }
    }
    return sum;
}

static float computeOutputNHWC(
    uint32_t outIndex,
    uint32_t W,
    uint32_t H,
    uint32_t C,
    uint32_t K,
    uint32_t N,
    uint32_t OW,
    uint32_t OH,
    uint32_t KW,
    uint32_t KH,
    uint32_t s0,
    uint32_t s1,
    uint32_t p0,
    uint32_t p1,
    uint32_t d0,
    uint32_t d1,
    const std::vector<uint16_t>& input,
    const std::vector<uint16_t>& weights)
{
    uint32_t k = outIndex % K;
    uint32_t t = outIndex / K;
    uint32_t ow = t % OW;
    t /= OW;
    uint32_t oh = t % OH;
    uint32_t n = t / OH;

    float sum = 0.0f;
    for (uint32_t kh = 0; kh < KH; ++kh)
    {
        int ih = (int)(oh * s1 + kh * d1) - (int)p1;
        if ((uint32_t)ih >= H)
            continue;
        for (uint32_t kw = 0; kw < KW; ++kw)
        {
            int iw = (int)(ow * s0 + kw * d0) - (int)p0;
            if ((uint32_t)iw >= W)
                continue;
            uint32_t base = ((n * H + (uint32_t)ih) * W + (uint32_t)iw) * C;
            uint32_t wBase = (kw + kh * KW) * C + k * (KW * KH * C);
            for (uint32_t c = 0; c < C; ++c)
            {
                uint32_t inIdx = base + c;
                uint32_t wIdx = wBase + c;
                float a = halfToFloat(input[inIdx]);
                float b = halfToFloat(weights[wIdx]);
                sum += a * b;
            }
        }
    }
    return sum;
}

static ComPtr<rhi::IBuffer> createDeviceBuffer(
    rhi::IDevice* device,
    size_t sizeBytes,
    const void* initData,
    const char* label)
{
    rhi::BufferDesc desc = {};
    desc.size = sizeBytes;
    desc.label = label;
    desc.defaultState = rhi::ResourceState::UnorderedAccess;
    desc.usage = rhi::BufferUsage::CopySource | rhi::BufferUsage::CopyDestination |
                 rhi::BufferUsage::UnorderedAccess;
    desc.memoryType = rhi::MemoryType::DeviceLocal;
    return device->createBuffer(desc, initData);
}

static ComPtr<rhi::IComputePipeline> createPipeline(
    rhi::IDevice* device,
    slang::ISession* slangSession,
    const char* entryPoint,
    const std::vector<String>& specArgs)
{
    ComPtr<ISlangBlob> diagnostics;
    slang::IModule* module = slangSession->loadModule("ggml_conv", diagnostics.writeRef());
    if (diagnostics)
        printf("%s", (const char*)diagnostics->getBufferPointer());
    if (!module)
        return nullptr;

    ComPtr<slang::IEntryPoint> entry;
    module->findAndCheckEntryPoint(
        entryPoint,
        SLANG_STAGE_COMPUTE,
        entry.writeRef(),
        diagnostics.writeRef());
    if (diagnostics)
        printf("%s", (const char*)diagnostics->getBufferPointer());
    if (!entry)
        return nullptr;

    List<slang::SpecializationArg> args;
    for (const auto& arg : specArgs)
        args.add(slang::SpecializationArg::fromExpr(arg.getBuffer()));

    ComPtr<slang::IComponentType> specialized;
    entry->specialize(
        args.getBuffer(),
        (SlangInt)args.getCount(),
        specialized.writeRef(),
        diagnostics.writeRef());
    if (diagnostics)
        printf("%s", (const char*)diagnostics->getBufferPointer());
    if (!specialized)
        return nullptr;

    ComPtr<slang::IComponentType> linked;
    specialized->link(linked.writeRef(), diagnostics.writeRef());
    if (diagnostics)
        printf("%s", (const char*)diagnostics->getBufferPointer());
    if (!linked)
        return nullptr;

    ComPtr<rhi::IShaderProgram> program =
        device->createShaderProgram(linked, diagnostics.writeRef());
    if (diagnostics)
        printf("%s", (const char*)diagnostics->getBufferPointer());
    if (!program)
        return nullptr;

    rhi::ComputePipelineDesc desc = {};
    desc.program = program;
    desc.label = entryPoint;
    return device->createComputePipeline(desc);
}

// unit-test.exe --bench-ggml-conv-slang [--W 64 --H 64 --C 320 --K 320 --N 2 --KW 3 --KH 3]
int runGgmlConvSlangBenchmark(int argc, char* argv[])
{
    uint32_t W = getArgUInt(argc, argv, "--W", 64);
    uint32_t H = getArgUInt(argc, argv, "--H", 64);
    uint32_t C = getArgUInt(argc, argv, "--C", 320);
    uint32_t K = getArgUInt(argc, argv, "--K", 320);
    uint32_t N = getArgUInt(argc, argv, "--N", 2);
    uint32_t KW = getArgUInt(argc, argv, "--KW", 3);
    uint32_t KH = getArgUInt(argc, argv, "--KH", 3);
    uint32_t s0 = getArgUInt(argc, argv, "--s0", 1);
    uint32_t s1 = getArgUInt(argc, argv, "--s1", 1);
    uint32_t p0 = getArgUInt(argc, argv, "--p0", 1);
    uint32_t p1 = getArgUInt(argc, argv, "--p1", 1);
    uint32_t d0 = getArgUInt(argc, argv, "--d0", 1);
    uint32_t d1 = getArgUInt(argc, argv, "--d1", 1);
    uint32_t warmupIters = getArgUInt(argc, argv, "--warmup", 20);
    uint32_t iters = getArgUInt(argc, argv, "--iters", 50);

    uint32_t OW = (W + 2 * p0 - d0 * (KW - 1) - 1) / s0 + 1;
    uint32_t OH = (H + 2 * p1 - d1 * (KH - 1) - 1) / s1 + 1;

    const uint32_t WG_SIZE = getArgUInt(argc, argv, "--wg", 256);
    const uint32_t BS_K = getArgUInt(argc, argv, "--bs_k", 128);
    const uint32_t BS_CRS = getArgUInt(argc, argv, "--bs_c", 16);
    const uint32_t BS_NPQ = getArgUInt(argc, argv, "--bs_npq", 128);
    const uint32_t TS_K = getArgUInt(argc, argv, "--ts_k", 8);
    const uint32_t USE_COLLECTIVES = 0;
    const uint32_t SHMEM_PAD = 8;
    const uint32_t TRANSPOSE = 0;

    auto device = createVulkanDevice();
    if (!device)
    {
        printf("Failed to create Vulkan device.\n");
        return SLANG_FAIL;
    }

    std::vector<String> specArgs = {
        String(WG_SIZE),
        String(BS_K),
        String(BS_CRS),
        String(BS_NPQ),
        String(TS_K),
        String(USE_COLLECTIVES),
        String(SHMEM_PAD),
        String(s0),
        String(s1),
        String(p0),
        String(p1),
        String(d0),
        String(d1),
        String(KW),
        String(KH),
        String(TRANSPOSE)};

    const char* layout = getArgValue(argc, argv, "--layout");
    bool useNHWC = layout && strcmp(layout, "nhwc") == 0;

    const char* entryPoint = useNHWC ? "conv2d_mm_nhwc" : "conv2d_mm_nchw";
    auto pipeline = createPipeline(device.get(), device->getSlangSession(), entryPoint, specArgs);
    if (!pipeline)
    {
        printf("Failed to create %s pipeline.\n", entryPoint);
        return SLANG_FAIL;
    }

    size_t weightsCount = (size_t)KW * KH * C * K;
    size_t inputCount = (size_t)W * H * C * N;
    size_t outputCount = (size_t)OW * OH * K * N;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<uint16_t> weights(weightsCount);
    std::vector<uint16_t> input(inputCount);
    if (useNHWC)
    {
        // Weight layout: [Cout, KH, KW, Cin] (fastest dim last)
        for (uint32_t k = 0; k < K; ++k)
            for (uint32_t kh = 0; kh < KH; ++kh)
                for (uint32_t kw = 0; kw < KW; ++kw)
                    for (uint32_t c = 0; c < C; ++c)
                    {
                        size_t idx = (size_t)c + (size_t)kw * C + (size_t)kh * KW * C +
                                     (size_t)k * KW * KH * C;
                        weights[idx] = floatToHalf(dist(rng));
                    }
        // NHWC layout (fastest dim last): [N, H, W, C]
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t w = 0; w < W; ++w)
                    for (uint32_t c = 0; c < C; ++c)
                    {
                        size_t idx = (((size_t)n * H + h) * W + w) * C + c;
                        input[idx] = floatToHalf(dist(rng));
                    }
    }
    else
    {
        // Weight layout: [Cout, Cin, KH, KW] (fastest dim last)
        for (uint32_t k = 0; k < K; ++k)
            for (uint32_t c = 0; c < C; ++c)
                for (uint32_t kh = 0; kh < KH; ++kh)
                    for (uint32_t kw = 0; kw < KW; ++kw)
                    {
                        size_t idx = (size_t)kw + (size_t)kh * KW + (size_t)c * KW * KH +
                                     (size_t)k * KW * KH * C;
                        weights[idx] = floatToHalf(dist(rng));
                    }
        // NCHW layout (fastest dim last): [N, C, H, W]
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t c = 0; c < C; ++c)
                for (uint32_t h = 0; h < H; ++h)
                    for (uint32_t w = 0; w < W; ++w)
                    {
                        size_t idx =
                            (size_t)w + (size_t)h * W + (size_t)c * W * H + (size_t)n * W * H * C;
                        input[idx] = floatToHalf(dist(rng));
                    }
    }

    auto weightsBuffer = createDeviceBuffer(
        device.get(),
        weightsCount * sizeof(uint16_t),
        weights.data(),
        "knl_data");
    auto inputBuffer =
        createDeviceBuffer(device.get(), inputCount * sizeof(uint16_t), input.data(), "src_data");
    std::vector<uint16_t> output(outputCount, 0);
    auto outputBuffer =
        createDeviceBuffer(device.get(), outputCount * sizeof(uint16_t), output.data(), "dst_data");

    Conv2dMmParams params = {};
    params.Cout = K;
    params.Cin = C;
    params.N = N;
    params.W = W;
    params.H = H;
    params.OW = OW;
    params.OH = OH;
    params.nb01 = KW;
    params.nb02 = KW * KH;
    params.nb03 = KW * KH * C;
    if (useNHWC)
    {
        // Weight strides for [Cout, KH, KW, Cin]
        params.nb01 = C;
        params.nb02 = KW * C;
        params.nb03 = KW * KH * C;
        // NHWC input strides
        params.nb11 = C;
        params.nb12 = W * C;
        params.nb13 = W * H * C;
        params.nb1 = 0;
        params.nb2 = 0;
        params.nb3 = 0;
    }
    else
    {
        // NCHW strides
        params.nb11 = W;
        params.nb12 = W * H;
        params.nb13 = W * H * C;
        params.nb1 = OW;
        params.nb2 = OW * OH;
        params.nb3 = OW * OH * K;
    }
    computeFastDiv(OW, params.OWmp, params.OWL);
    computeFastDiv(OW * OH, params.OWOHmp, params.OWOHL);
    params.dst_data = outputBuffer->getDeviceAddress();
    params.knl_data = weightsBuffer->getDeviceAddress();
    params.src_data = inputBuffer->getDeviceAddress();

    uint32_t numKBlocks = (K + BS_K - 1) / BS_K;
    uint32_t npq = N * OW * OH;
    uint32_t numNPQBlocks = (npq + BS_NPQ - 1) / BS_NPQ;
    uint32_t groupY = std::min(numNPQBlocks, 512u);
    uint32_t groupZ = (numNPQBlocks + 512 - 1) / 512;

    auto queue = device->getQueue(rhi::QueueType::Graphics);
    auto programLayout = pipeline->getProgram()->getDesc().slangGlobalScope->getLayout();
    auto paramType = programLayout->findTypeByName("Conv2dMmParams");
    ComPtr<rhi::IShaderObject> paramObject;
    // Warmup (no timestamps).
    for (uint32_t i = 0; i < warmupIters; ++i)
    {
        auto warmupEncoder = queue->createCommandEncoder();
        auto warmupCompute = warmupEncoder->beginComputePass();
        auto rootShaderObject = warmupCompute->bindPipeline(pipeline);
        rhi::ShaderCursor cursor(rootShaderObject);
        if (!paramObject)
        {
            auto typeLayout = cursor["p"].getTypeLayout()->getElementTypeLayout();
            device->createShaderObjectFromTypeLayout(typeLayout, paramObject.writeRef());
            paramObject->setData(rhi::ShaderOffset(), &params, sizeof(params));
        }
        cursor["p"].setObject(paramObject.get());
        // knl_data/src_data/dst_data are passed via params as device addresses.
        warmupCompute->dispatchCompute(numKBlocks, groupY, groupZ);
        warmupCompute->end();
        if (SLANG_FAILED(queue->submit(warmupEncoder->finish())))
        {
            printf("Failed to submit warmup command buffer.\n");
            return SLANG_FAIL;
        }
        if (SLANG_FAILED(queue->waitOnHost()))
        {
            printf("Failed to wait on queue for warmup.\n");
            return SLANG_FAIL;
        }
    }

    // GPU timestamps.
    rhi::QueryPoolDesc queryDesc = {};
    queryDesc.type = rhi::QueryType::Timestamp;
    queryDesc.count = iters * 2;
    queryDesc.label = "ggml_conv2d_mm_timestamps";
    ComPtr<rhi::IQueryPool> queryPool;
    if (SLANG_FAILED(device->createQueryPool(queryDesc, queryPool.writeRef())))
    {
        printf("Failed to create timestamp query pool.\n");
        return SLANG_FAIL;
    }
    queryPool->reset();

    auto encoder = queue->createCommandEncoder();
    for (uint32_t i = 0; i < iters; ++i)
    {
        uint32_t startIdx = i * 2;
        uint32_t endIdx = startIdx + 1;
        encoder->writeTimestamp(queryPool, startIdx);
        auto computeEncoder = encoder->beginComputePass();
        auto rootShaderObject = computeEncoder->bindPipeline(pipeline);
        rhi::ShaderCursor cursor(rootShaderObject);
        if (!paramObject)
        {
            auto typeLayout = cursor["p"].getTypeLayout()->getElementTypeLayout();
            device->createShaderObjectFromTypeLayout(typeLayout, paramObject.writeRef());
            paramObject->setData(rhi::ShaderOffset(), &params, sizeof(params));
        }
        cursor["p"].setObject(paramObject.get());
        // knl_data/src_data/dst_data are passed via params as device addresses.
        computeEncoder->dispatchCompute(numKBlocks, groupY, groupZ);
        computeEncoder->end();
        encoder->writeTimestamp(queryPool, endIdx);
    }

    if (SLANG_FAILED(queue->submit(encoder->finish())))
    {
        printf("Failed to submit command buffer.\n");
        return SLANG_FAIL;
    }
    if (SLANG_FAILED(queue->waitOnHost()))
    {
        printf("Failed to wait on queue.\n");
        return SLANG_FAIL;
    }

    std::vector<uint64_t> timestamps(iters * 2, 0);
    if (SLANG_FAILED(queryPool->getResult(0, iters * 2, timestamps.data())))
    {
        printf("Failed to read timestamp query results.\n");
        return SLANG_FAIL;
    }
    double freq = (double)device->getInfo().timestampFrequency;
    double totalMs = 0.0;
    if (freq > 0.0)
    {
        for (uint32_t i = 0; i < iters; ++i)
        {
            uint64_t start = timestamps[i * 2];
            uint64_t end = timestamps[i * 2 + 1];
            totalMs += (double)(end - start) / freq * 1000.0;
        }
    }

    printf(
        "Dispatched %s (W=%u H=%u C=%u K=%u N=%u, OW=%u OH=%u).\n",
        entryPoint,
        W,
        H,
        C,
        K,
        N,
        OW,
        OH);
    if (freq > 0.0)
        printf("GPU time: %.3f ms (avg over %u iters)\n", totalMs / (double)iters, iters);
    else
        printf("GPU time: unavailable (timestampFrequency=0)\n");

    std::vector<uint16_t> outData(outputCount, 0);
    if (SLANG_FAILED(
            device->readBuffer(outputBuffer, 0, outData.size() * sizeof(uint16_t), outData.data())))
    {
        printf("Failed to read output buffer.\n");
        return SLANG_FAIL;
    }

    double sum = 0.0;
    size_t count = outData.size();
    for (size_t i = 0; i < count; ++i)
        sum += (double)halfToFloat(outData[i]);

    printf("Output[0..7]:");
    size_t printCount = std::min<size_t>(8, count);
    for (size_t i = 0; i < printCount; ++i)
        printf(" %.6f", (double)halfToFloat(outData[i]));
    printf("\n");
    if (count > 0)
        printf("Output avg: %.6f\n", sum / (double)count);

    // Lightweight correctness check on first few outputs.
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    for (size_t i = 0; i < printCount; ++i)
    {
        float ref = useNHWC ? computeOutputNHWC(
                                  (uint32_t)i,
                                  W,
                                  H,
                                  C,
                                  K,
                                  N,
                                  OW,
                                  OH,
                                  KW,
                                  KH,
                                  s0,
                                  s1,
                                  p0,
                                  p1,
                                  d0,
                                  d1,
                                  input,
                                  weights)
                            : computeOutputNCHW(
                                  (uint32_t)i,
                                  W,
                                  H,
                                  C,
                                  K,
                                  N,
                                  OW,
                                  OH,
                                  KW,
                                  KH,
                                  s0,
                                  s1,
                                  p0,
                                  p1,
                                  d0,
                                  d1,
                                  input,
                                  weights);
        float got = halfToFloat(outData[i]);
        float absDiff = std::fabs(ref - got);
        float relDiff = absDiff / (std::fabs(ref) + 1e-3f);
        if (absDiff > maxAbs)
            maxAbs = absDiff;
        if (relDiff > maxRel)
            maxRel = relDiff;
    }
    printf(
        "Verify %s (first %zu): maxAbs=%.6f maxRel=%.6f\n",
        useNHWC ? "NHWC" : "NCHW",
        printCount,
        maxAbs,
        maxRel);
    if (maxAbs > 0.2f && maxRel > 0.05f)
    {
        printf("Verification failed: output mismatch exceeds tolerance.\n");
        return SLANG_FAIL;
    }
    return SLANG_OK;
}
