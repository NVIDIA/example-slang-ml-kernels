// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "rope.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <cmath>

using namespace mlkl;
static void cpuRope1D(
    const List<float>& input,
    List<float>& output,
    uint32_t seqLen,
    uint32_t headDim,
    float ropeTheta)
{
    output.setCount(input.getCount());
    uint32_t half = headDim >> 1;
    for (Index tid = 0; tid < input.getCount(); tid++)
    {
        uint32_t d = (uint32_t)tid % headDim;
        uint32_t tmp = (uint32_t)tid / headDim;
        uint32_t pos = tmp % seqLen;
        uint32_t pair = d % half;
        uint32_t base = (uint32_t)tid - d;

        float x1 = input[base + pair];
        float x2 = input[base + half + pair];
        float angle = float(pos) * powf(ropeTheta, -2.0f * float(pair) / float(headDim));
        float c = cosf(angle);
        float s = sinf(angle);
        float outVal = (d < half) ? (x1 * c - x2 * s) : (x1 * s + x2 * c);
        output[tid] = outVal;
    }
}

static void cpuRope2D(
    const List<float>& input,
    List<float>& output,
    uint32_t seqLenX,
    uint32_t seqLenY,
    uint32_t headDim,
    float ropeTheta,
    float coordScaleX = 1.0f,
    float coordScaleY = 1.0f)
{
    output.setCount(input.getCount());
    uint32_t seqLenTotal = seqLenX * seqLenY;
    uint32_t headDimAxis = headDim >> 1;
    uint32_t halfAxis = headDimAxis >> 1;
    for (Index tid = 0; tid < input.getCount(); tid++)
    {
        uint32_t d = (uint32_t)tid % headDim;
        uint32_t tmp = (uint32_t)tid / headDim;
        uint32_t pos = tmp % seqLenTotal;
        uint32_t posX = pos % seqLenX;
        uint32_t posY = pos / seqLenX;
        uint32_t base = (uint32_t)tid - d;
        uint32_t axis = d / headDimAxis;
        uint32_t localD = d - axis * headDimAxis;
        uint32_t pair = localD % halfAxis;
        uint32_t axisBase = base + axis * headDimAxis;

        float x1 = input[axisBase + pair];
        float x2 = input[axisBase + halfAxis + pair];
        // GPU convention: first half = axis 1 (posY), second half = axis 2 (posX)
        float posAxis = (axis == 0) ? (float(posY) * coordScaleY) : (float(posX) * coordScaleX);
        float angle = posAxis * powf(ropeTheta, -2.0f * float(pair) / float(headDimAxis));
        float c = cosf(angle);
        float s = sinf(angle);
        float outVal = (localD < halfAxis) ? (x1 * c - x2 * s) : (x1 * s + x2 * c);
        output[tid] = outVal;
    }
}

MLKL_TEST(Rope)
{
    auto* ctx = testCtx->inferencingCtx;

    InferencingContext::ScratchScope scope(ctx);
    RopeKernel rope(ctx, ElementType::Float32, SinkExprImpl());
    float theta = 10000.0f;

    auto runCase = [&](uint32_t seqLenX,
                       uint32_t seqLenY,
                       uint32_t headDim,
                       float coordScaleX = 1.0f,
                       float coordScaleY = 1.0f) -> SlangResult
    {
        uint32_t seqLenTotal = seqLenX * seqLenY;
        int elementCount = (int)(seqLenTotal * headDim);
        List<float> input;
        initRandom(input, elementCount);
        List<float> expected;
        if (seqLenY <= 1)
            cpuRope1D(input, expected, seqLenX, headDim, theta);
        else
            cpuRope2D(input, expected, seqLenX, seqLenY, headDim, theta, coordScaleX, coordScaleY);

        auto inputTensor = ctx->createTensor(
            ElementType::Float32,
            Shape(1, 1, (int)seqLenTotal, (int)headDim),
            input,
            "rope_input");
        auto outputTensor = ctx->allocScratchTensor(
            ElementType::Float32,
            Shape(1, 1, (int)seqLenTotal, (int)headDim),
            "rope_output");

        auto task = ctx->createTask();
        RopeDynParams ropeParams;
        ropeParams.seqLen        = seqLenX;
        ropeParams.headDim       = headDim;
        ropeParams.numHeads      = 1;
        ropeParams.theta         = theta;
        ropeParams.seqLenY       = seqLenY;
        ropeParams.coordScaleX   = coordScaleX;
        ropeParams.coordScaleY   = coordScaleY;
        queueExecuteCom(rope, task, outputTensor, inputTensor->getView(), nullptr, 0, &ropeParams);
        task.execute();

        bool ok = checkOutput(ctx, outputTensor, expected);
        TEST_CHECK("result", ok);
        return SLANG_OK;
    };

    // Basic 1D and 2D cases (no coordinate rescaling)
    SLANG_RETURN_ON_FAIL(runCase(7, 1, 8));
    SLANG_RETURN_ON_FAIL(runCase(4, 3, 8));

    // 2D with coordinate rescaling (simulates non-training resolution mapped to reference)
    // e.g. packed 3x4 grid rescaled to 5x5 reference: scaleX = 5/4 = 1.25, scaleY = 5/3 ≈ 1.667
    SLANG_RETURN_ON_FAIL(runCase(4, 3, 8, 1.25f, 5.0f / 3.0f));
    // Non-uniform scaling: only X rescaled
    SLANG_RETURN_ON_FAIL(runCase(4, 3, 8, 2.0f, 1.0f));

    return SLANG_OK;
}
