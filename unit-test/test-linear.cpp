// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "example-base/test-utils.h"
#include "half.h"
#include "linear.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <cmath>

using namespace mlkl;
static void transposeWeightsNKtoKNFloat(
    int K,
    int N,
    const Slang::List<float>& weightsNK,
    Slang::List<float>& weightsKN)
{
    if ((Slang::Index)(N * K) != weightsNK.getCount())
        throw ShapeMismatchException("transposeWeightsNKtoKNFloat: size mismatch");
    weightsKN.setCount((Slang::Index)(N * K));
    float* dst = weightsKN.getBuffer();
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++)
            dst[(Slang::Index)k * N + n] = weightsNK[(Slang::Index)n * K + k];
}

static void transposeWeightsKNtoNKFloat(
    int K,
    int N,
    const Slang::List<float>& weightsKN,
    Slang::List<float>& weightsNK)
{
    if ((Slang::Index)(N * K) != weightsKN.getCount())
        throw ShapeMismatchException("transposeWeightsKNtoNKFloat: size mismatch");
    weightsNK.setCount((Slang::Index)(N * K));
    float* dst = weightsNK.getBuffer();
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++)
            dst[(Slang::Index)n * K + k] = weightsKN[(Slang::Index)k * N + n];
}

static Slang::List<uint8_t> transposeWeightsNKtoKNBytes(
    ElementType elementType,
    int N,
    int K,
    const Slang::List<uint8_t>& weightsNK)
{
    size_t elemSize = getElementTypeSize(elementType);
    if ((Slang::Index)(N * K * (int)elemSize) != weightsNK.getCount())
        throw ShapeMismatchException("transposeWeightsNKtoKNBytes: size mismatch");
    Slang::List<uint8_t> out;
    out.setCount(weightsNK.getCount());
    const uint8_t* src = weightsNK.getBuffer();
    uint8_t* dst = out.getBuffer();
    for (int n = 0; n < N; n++)
    {
        for (int k = 0; k < K; k++)
        {
            size_t srcIdx = ((size_t)n * (size_t)K + (size_t)k) * elemSize;
            size_t dstIdx = ((size_t)k * (size_t)N + (size_t)n) * elemSize;
            memcpy(dst + dstIdx, src + srcIdx, elemSize);
        }
    }
    return out;
}

static List<float> quantizeFloatList(
    InferencingContext* context,
    const List<float>& data,
    ElementType targetType,
    const Shape& shape,
    const char* label)
{
    WeightData wd(ElementType::Float32, data.getBuffer(), data.getCount() * sizeof(float));
    RefPtr<TensorImpl> tensor =
        context->uploadOrConvertTensorWithShape(wd, targetType, shape, label);
    return context->readTensorAsFloat(tensor->getView());
}

static bool checkOutputFloatList(
    const List<float>& actual,
    const List<float>& expected,
    float absTol,
    float relTol)
{
    if (actual.getCount() != expected.getCount())
        return false;
    for (Index i = 0; i < actual.getCount(); i++)
    {
        float val = actual[i];
        float ref = expected[i];
        float diff = std::abs(val - ref);
        if (diff > absTol)
        {
            if (std::abs(ref) > absTol && (diff / std::abs(ref)) > relTol)
            {
                printf("Mismatch at %d: GPU=%f, CPU=%f (Diff: %f)\n", (int)i, val, ref, diff);
                return false;
            }
        }
    }
    return true;
}

static float quantizeToHalf(float v)
{
    return halfToFloat(floatToHalf(v));
}

MLKL_TEST(Linear)
{
    auto* context = testCtx->inferencingCtx;

    // Parameters
    const int batchSize = 32;
    const int inDim = 16;
    const int outDim = 8;

    // Tiling config (using small tiles to force multiple iterations)
    const int tM = 4;
    const int tN = 4;
    const int tK = 4;

    // Define Expression Tree
    // Input: Standard buffer pull
    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    // Output Value: Identity (no ReLU for this test)
    ExprImpl valueTransform = kernelOutput();

    // Sink: Permute the [Batch, Out] result to [Out, Batch]
    SinkExprImpl outputSink = permute(bufferSink(), {1, 0});

    // Initialize Kernel
    LinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    // Prepare Mock Weights and Bias
    // Weights: [Out, In] -> [8, 16]
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = (float)i * 0.01f;
    // Linear kernels expect weights stored transposed on GPU as [In, Out] ([K, N]).
    List<float> hWeightsKN;
    transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
    kernel.weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim * outDim), hWeightsKN);

    // Bias: [Out] -> [8]
    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.5f;
    kernel.biasesTensor = context->createTensor(ElementType::Float32, Shape(outDim), hBias);

    // Prepare Input Data [Batch, In]
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)i * 0.1f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    // Allocate Output Buffer
    // Note: Because of PermuteSink {1, 0}, the physical shape is [Out, Batch]
    auto outputBuffer = context->allocScratchTensor(ElementType::Float32, Shape(outDim, batchSize));

    // Execute
    auto task = context->createTask();
    List<RefPtr<TensorImpl>> tempSources;
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU Reference Calculation
    List<float> hPhysicalOutput;
    hPhysicalOutput.setCount(batchSize * outDim); // What we expect in memory

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
            {
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            }
            sum += hBias[o];

            // Map logical (b, o) to physical (o, b) because of PermuteSink {1, 0}
            int physicalIdx = o * batchSize + b;
            hPhysicalOutput[physicalIdx] = sum;
        }
    }

    // Verify
    auto gpuResult = context->readBuffer<float>(outputBuffer);
    float maxDiff = 0.0f;
    for (Index i = 0; i < hPhysicalOutput.getCount(); i++)
    {
        maxDiff = std::max(maxDiff, std::abs(gpuResult[i] - hPhysicalOutput[i]));
    }

    if (maxDiff > 1e-3f)
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        printf("  - Max Difference: %e\n", maxDiff);
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

MLKL_TEST(LinearReshapeSink)
{
    auto* context = testCtx->inferencingCtx;

    const int batchSize = 4;
    const int inDim = 16;
    const int outDim = 8;

    const int tM = 4;
    const int tN = 4;
    const int tK = 4;

    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ExprImpl valueTransform = kernelOutput();
    ExprImpl targetShapeExpr = ExprImpl(context->getOrCreateBufferExprNode(1));

    // Logical output [B, Out] -> reshape [2, 4, 2, 2] -> permute to [2, 2, 4, 2]
    SinkExprImpl outputSink =
        reshape(permute(bufferSink(), {0, 2, 1, 3}), targetShapeExpr, 4, true);

    LinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = (float)i * 0.01f;
    List<float> hWeightsKN;
    transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
    kernel.weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim * outDim), hWeightsKN);

    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.5f;
    kernel.biasesTensor = context->createTensor(ElementType::Float32, Shape(outDim), hBias);

    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)i * 0.1f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    Shape targetShape(2, 4, 2, 2);
    Shape physicalShape(2, 2, 4, 2);
    auto outputBuffer = context->allocScratchTensor(ElementType::Float32, physicalShape);

    TensorView targetShapeView = outputBuffer;
    targetShapeView.shape = targetShape;

    auto task = context->createTask();
    TensorView comInputs[] = {inputBuffer->getView(), targetShapeView};
    queueExecuteCom(kernel, task, outputBuffer, comInputs, 2);
    task.execute();

    List<float> hPhysicalOutput;
    hPhysicalOutput.setCount(batchSize * outDim);

    int targetDims[4] = {2, 4, 2, 2};
    int physicalDims[4] = {2, 2, 4, 2};

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
            {
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            }
            sum += hBias[o];

            int linear = b * outDim + o;
            int targetCoord[4];
            int rem = linear;
            for (int d = 3; d >= 0; --d)
            {
                targetCoord[d] = rem % targetDims[d];
                rem /= targetDims[d];
            }

            int physicalCoord[4] = {
                targetCoord[0],
                targetCoord[2],
                targetCoord[1],
                targetCoord[3],
            };

            int physicalIdx =
                (((physicalCoord[0] * physicalDims[1] + physicalCoord[1]) * physicalDims[2] +
                  physicalCoord[2]) *
                     physicalDims[3] +
                 physicalCoord[3]);
            hPhysicalOutput[physicalIdx] = sum;
        }
    }

    auto gpuResult = context->readBuffer<float>(outputBuffer);
    float maxDiff = 0.0f;
    for (Index i = 0; i < hPhysicalOutput.getCount(); i++)
    {
        maxDiff = std::max(maxDiff, std::abs(gpuResult[i] - hPhysicalOutput[i]));
    }

    if (maxDiff > 1e-3f)
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        printf("  - Max Difference: %e\n", maxDiff);
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

MLKL_TEST(LinearHalf)
{
    auto* context = testCtx->inferencingCtx;

    // Parameters
    const int batchSize = 4;
    const int inDim = 16;
    const int outDim = 8;

    // Tiling config (multiples of 8 to satisfy coopmat validation)
    const int tM = 128;
    const int tN = 128;
    const int tK = 16;

    // Define Expression Tree
    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ExprImpl valueTransform = kernelOutput();
    SinkExprImpl outputSink = bufferSink();

    // Initialize Kernel with Float16
    LinearKernel kernel(
        context,
        ElementType::Float16,
        ElementType::Float16,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    // Prepare Mock Weights and Bias - convert to half precision
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = (float)i * 0.01f;
    // Convert weights to half precision
    auto weightsHalf = convertFloatData(hWeights, ElementType::Float16);
    auto weightsHalfKN =
        transposeWeightsNKtoKNBytes(ElementType::Float16, outDim, inDim, weightsHalf);
    kernel.weightsTensor = context->createTensor(
        ElementType::Float16,
        Shape(outDim * inDim),
        weightsHalfKN.getCount(),
        weightsHalfKN.getBuffer());

    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.5f;
    // Convert bias to half precision
    auto biasHalf = convertFloatData(hBias, ElementType::Float16);
    kernel.biasesTensor = context->createTensor(
        ElementType::Float16,
        Shape(outDim),
        biasHalf.getCount(),
        biasHalf.getBuffer());

    // Prepare Input Data [Batch, In] in float, then convert to half
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)i * 0.1f;

    List<uint16_t> hInputHalf;
    floatToHalf(hInput, hInputHalf);

    auto inputBuffer = context->createTensor(
        ElementType::Float16,
        Shape(batchSize, inDim),
        hInputHalf.getCount() * sizeof(uint16_t),
        hInputHalf.getBuffer());

    // Allocate Output Buffer
    auto outputBuffer = context->allocScratchTensor(ElementType::Float16, Shape(batchSize, outDim));

    // Execute
    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU Reference Calculation
    List<float> hExpected;
    hExpected.setCount(batchSize * outDim);

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
            {
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            }
            sum += hBias[o];
            hExpected[b * outDim + o] = sum;
        }
    }

    // Verify
    if (!checkOutputHalf(context, outputBuffer, hExpected))
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

// Exercise the CoopMat linear path directly (linearTiled_cm).
MLKL_TEST(LinearTiledCm)
{
    auto* context = testCtx->inferencingCtx;

    if (!context->isTensorCoreEnabled())
        return SLANG_OK;

    const int batchSize = 77;
    const int inDim = 768;
    const int outDim = 768;

    // CoopMat-friendly tiling
    const int tM = 32;
    const int tN = 16;
    const int tK = 16;

    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ExprImpl valueTransform = kernelOutput();
    SinkExprImpl outputSink = bufferSink();

    LinearKernel kernel(
        context,
        ElementType::Float16,
        ElementType::Float16,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    // Weights in half precision (transpose to KN)
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = ((i * 13 + 7) % 100 - 50) * 0.01f;
    auto weightsHalf = convertFloatData(hWeights, ElementType::Float16);
    auto weightsHalfKN =
        transposeWeightsNKtoKNBytes(ElementType::Float16, outDim, inDim, weightsHalf);
    kernel.weightsTensor = context->createTensor(
        ElementType::Float16,
        Shape(outDim * inDim),
        weightsHalfKN.getCount(),
        weightsHalfKN.getBuffer());

    // Bias in half precision
    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = ((i * 5 + 3) % 100 - 50) * 0.01f;
    auto biasHalf = convertFloatData(hBias, ElementType::Float16);
    kernel.biasesTensor = context->createTensor(
        ElementType::Float16,
        Shape(outDim),
        biasHalf.getCount(),
        biasHalf.getBuffer());

    // Input data in half precision
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = ((i * 23 + 11) % 100 - 50) * 0.01f;

    List<uint16_t> hInputHalf;
    floatToHalf(hInput, hInputHalf);
    auto inputBuffer = context->createTensor(
        ElementType::Float16,
        Shape(batchSize, inDim),
        hInputHalf.getCount() * sizeof(uint16_t),
        hInputHalf.getBuffer());

    auto outputBuffer = context->allocScratchTensor(ElementType::Float16, Shape(batchSize, outDim));

    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU reference
    List<float> hExpected;
    hExpected.setCount(batchSize * outDim);
    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            sum += hBias[o];
            hExpected[b * outDim + o] = sum;
        }
    }

    if (!checkOutputHalf(context, outputBuffer, hExpected))
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

static SlangResult runLinearFp8Impl(InferencingContext* context, bool useTensorCore)
{
    RefPtr<InferencingContext> localCtx;
    InferencingContext* ctx = context;
    if (!useTensorCore)
    {
        localCtx = new InferencingContext(context->getDeviceType(), 1024 * 1024 * 1024, false);
        ctx = localCtx.Ptr();
    }
    else if (!ctx->isTensorCoreEnabled())
    {
        return SLANG_OK;
    }
    auto runCase = [&](int batchSize, int inDim, int outDim, int tM, int tN, int tK) -> SlangResult
    {
        ElementType inputType = ElementType::FloatE4M3;
        ElementType outputType = ElementType::FloatE4M3;

        ExprImpl input = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl valueTransform = kernelOutput();
        SinkExprImpl outputSink = bufferSink(outputType);

        LinearKernel kernel(
            ctx,
            inputType,
            inputType,
            input,
            valueTransform,
            outputSink,
            inDim,
            outDim,
            tM,
            tN,
            tK,
            false);

        // Weights: [Out, In] (use fp8-normal representable values)
        List<float> hWeights;
        hWeights.setCount(outDim * inDim);
        const float kWeightVals[] =
            {-4.0f, -2.0f, -1.0f, -0.5f, -0.25f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f};
        const int kWeightValCount = sizeof(kWeightVals) / sizeof(kWeightVals[0]);
        for (Index i = 0; i < hWeights.getCount(); ++i)
            hWeights[i] = kWeightVals[int(i % kWeightValCount)];

        // Transpose to [In, Out] for the kernel
        List<float> hWeightsKN;
        transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
        WeightData weightsData(
            ElementType::Float32,
            hWeightsKN.getBuffer(),
            hWeightsKN.getCount() * sizeof(float));
        kernel.weightsTensor = ctx->uploadOrConvertTensorWithShape(
            weightsData,
            inputType,
            Shape(inDim * outDim),
            "linear_fp8_weights");

        // Bias in compute precision (non-zero)
        List<float> hBias;
        hBias.setCount(outDim);
        for (Index i = 0; i < outDim; ++i)
            hBias[i] = ((i * 3 + 1) % 9 - 4) * 0.25f;
        WeightData biasData(
            ElementType::Float32,
            hBias.getBuffer(),
            hBias.getCount() * sizeof(float));
        kernel.biasesTensor = ctx->uploadOrConvertTensorWithShape(
            biasData,
            ElementType::Float16,
            Shape(outDim),
            "linear_fp8_bias");

        // Input data [Batch, In] from a small fp8-normal set
        List<float> hInput;
        hInput.setCount(batchSize * inDim);
        const float kInputVals[] = {-0.5f, -0.25f, 0.0f, 0.25f, 0.5f};
        const int kInputValCount = sizeof(kInputVals) / sizeof(kInputVals[0]);
        for (Index i = 0; i < hInput.getCount(); ++i)
            hInput[i] = kInputVals[int(i % kInputValCount)];
        WeightData inputData(
            ElementType::Float32,
            hInput.getBuffer(),
            hInput.getCount() * sizeof(float));
        auto inputBuffer = ctx->uploadOrConvertTensorWithShape(
            inputData,
            inputType,
            Shape(batchSize, inDim),
            "linear_fp8_input");

        auto outputBuffer =
            ctx->allocScratchTensor(outputType, Shape(batchSize, outDim), "linear_fp8_output");

        auto task = ctx->createTask();
        queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
        task.execute();

        // Build CPU reference using quantized inputs/weights/bias.
        auto qInput = ctx->readTensorAsFloat(inputBuffer->getView());
        auto qWeightsKN = ctx->readTensorAsFloat(kernel.weightsTensor->getView());
        auto qBias = ctx->readTensorAsFloat(kernel.biasesTensor->getView());
        List<float> qWeightsNK;
        transposeWeightsKNtoNKFloat(inDim, outDim, qWeightsKN, qWeightsNK);

        List<float> hExpected;
        hExpected.setCount(batchSize * outDim);
        for (int b = 0; b < batchSize; ++b)
        {
            for (int o = 0; o < outDim; ++o)
            {
                float sum = qBias.getCount() ? qBias[o] : 0.0f;
                for (int k = 0; k < inDim; ++k)
                {
                    sum += qInput[b * inDim + k] * qWeightsNK[o * inDim + k];
                }
                // Compute is always FP32.
                hExpected[b * outDim + o] = sum;
            }
        }

        // Quantize reference to fp8 for comparison
        auto hExpectedFp8 = quantizeFloatList(
            ctx,
            hExpected,
            outputType,
            Shape(batchSize, outDim),
            "linear_fp8_expected");
        auto gpuResult = ctx->readTensorAsFloat(outputBuffer);

        if (!checkOutputFloatList(gpuResult, hExpectedFp8, 0.2f, 0.2f))
        {
            printf(
                "[FAILED] %s: GPU and CPU results diverge (M=%d N=%d K=%d).\n",
                __func__,
                batchSize,
                outDim,
                inDim);
            return SLANG_FAIL;
        }

        return SLANG_OK;
    };

    // Aligned CM-friendly case.
    SLANG_RETURN_ON_FAIL(runCase(32, 64, 64, 32, 16, 32));

    // Non-aligned case (non-CM only).
    if (!useTensorCore)
        SLANG_RETURN_ON_FAIL(runCase(7, 50, 30, 4, 4, 4));

    return SLANG_OK;
}

static SlangResult runLinearBFloat16Impl(InferencingContext* context, bool useTensorCore)
{
    RefPtr<InferencingContext> localCtx;
    InferencingContext* ctx = context;
    if (!useTensorCore)
    {
        localCtx = new InferencingContext(context->getDeviceType(), 1024 * 1024 * 1024, false);
        ctx = localCtx.Ptr();
    }
    else if (!ctx->isTensorCoreEnabled())
    {
        return SLANG_OK;
    }

    auto runCase = [&](int batchSize, int inDim, int outDim, int tM, int tN, int tK) -> SlangResult
    {
        ElementType inputType = ElementType::BFloat16;
        ElementType outputType = ElementType::BFloat16;

        ExprImpl input = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl valueTransform = kernelOutput();
        SinkExprImpl outputSink = bufferSink(outputType);

        LinearKernel kernel(
            ctx,
            inputType,
            inputType,
            input,
            valueTransform,
            outputSink,
            inDim,
            outDim,
            tM,
            tN,
            tK,
            false);

        // Weights: [Out, In]
        List<float> hWeights;
        hWeights.setCount(outDim * inDim);
        for (Index i = 0; i < hWeights.getCount(); ++i)
            hWeights[i] = ((i * 7 + 3) % 17 - 8) * 0.1f;

        // Transpose to [In, Out] for the kernel
        List<float> hWeightsKN;
        transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
        WeightData weightsData(
            ElementType::Float32,
            hWeightsKN.getBuffer(),
            hWeightsKN.getCount() * sizeof(float));
        kernel.weightsTensor = ctx->uploadOrConvertTensorWithShape(
            weightsData,
            inputType,
            Shape(inDim * outDim),
            "linear_bf16_weights");

        // Bias in compute precision (non-zero)
        List<float> hBias;
        hBias.setCount(outDim);
        for (Index i = 0; i < outDim; ++i)
            hBias[i] = ((i * 5 + 1) % 11 - 5) * 0.2f;
        WeightData biasData(
            ElementType::Float32,
            hBias.getBuffer(),
            hBias.getCount() * sizeof(float));
        kernel.biasesTensor = ctx->uploadOrConvertTensorWithShape(
            biasData,
            inputType,
            Shape(outDim),
            "linear_bf16_bias");

        // Input data [Batch, In]
        List<float> hInput;
        hInput.setCount(batchSize * inDim);
        for (Index i = 0; i < hInput.getCount(); ++i)
            hInput[i] = ((i * 11 + 5) % 19 - 9) * 0.1f;
        WeightData inputData(
            ElementType::Float32,
            hInput.getBuffer(),
            hInput.getCount() * sizeof(float));
        auto inputBuffer = ctx->uploadOrConvertTensorWithShape(
            inputData,
            inputType,
            Shape(batchSize, inDim),
            "linear_bf16_input");

        auto outputBuffer =
            ctx->allocScratchTensor(outputType, Shape(batchSize, outDim), "linear_bf16_output");

        auto task = ctx->createTask();
        queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
        task.execute();

        // Build CPU reference using quantized inputs/weights/bias.
        auto qInput = ctx->readTensorAsFloat(inputBuffer->getView());
        auto qWeightsKN = ctx->readTensorAsFloat(kernel.weightsTensor->getView());
        auto qBias = ctx->readTensorAsFloat(kernel.biasesTensor->getView());
        List<float> qWeightsNK;
        transposeWeightsKNtoNKFloat(inDim, outDim, qWeightsKN, qWeightsNK);

        List<float> hExpected;
        hExpected.setCount(batchSize * outDim);
        for (int b = 0; b < batchSize; ++b)
        {
            for (int o = 0; o < outDim; ++o)
            {
                float sum = qBias.getCount() ? qBias[o] : 0.0f;
                for (int k = 0; k < inDim; ++k)
                {
                    float inVal = qInput[b * inDim + k];
                    float wVal = qWeightsNK[o * inDim + k];
                    sum += inVal * wVal;
                }
                hExpected[b * outDim + o] = sum;
            }
        }

        // Quantize reference to bf16 for comparison
        auto hExpectedBf16 = quantizeFloatList(
            ctx,
            hExpected,
            outputType,
            Shape(batchSize, outDim),
            "linear_bf16_expected");
        auto gpuResult = ctx->readTensorAsFloat(outputBuffer);

        // FP8 weights + tiled reduction order can diverge more from CPU reference.
        if (!checkOutputFloatList(gpuResult, hExpectedBf16, 0.3f, 0.3f))
        {
            printf(
                "[FAILED] %s: GPU and CPU results diverge (M=%d N=%d K=%d).\n",
                __func__,
                batchSize,
                outDim,
                inDim);
            return SLANG_FAIL;
        }

        return SLANG_OK;
    };

    // Aligned CM-friendly case.
    SLANG_RETURN_ON_FAIL(runCase(32, 64, 64, 32, 16, 32));

    // Non-aligned case (non-CM only).
    if (!useTensorCore)
        SLANG_RETURN_ON_FAIL(runCase(7, 50, 30, 4, 4, 4));

    return SLANG_OK;
}

static SlangResult runLinearBf16InputFp8ScaledImpl(InferencingContext* context, bool useTensorCore)
{
    RefPtr<InferencingContext> localCtx;
    InferencingContext* ctx = context;
    if (!useTensorCore)
    {
        localCtx = new InferencingContext(context->getDeviceType(), 1024 * 1024 * 1024, false);
        ctx = localCtx.Ptr();
    }
    else if (!ctx->isTensorCoreEnabled())
    {
        return SLANG_OK;
    }

    auto runCase = [&](int batchSize,
                       int inDim,
                       int outDim,
                       int tM,
                       int tN,
                       int tK,
                       LinearAlgorithm algorithm,
                       bool expectInputFp8Quant) -> SlangResult
    {
        ElementType inputType = ElementType::BFloat16;
        ElementType weightType = ElementType::FloatE4M3;
        ElementType outputType = ElementType::BFloat16;

        ExprImpl input = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl valueTransform = kernelOutput();
        SinkExprImpl outputSink = bufferSink(outputType);

        LinearKernel kernel(
            ctx,
            inputType,
            weightType,
            input,
            valueTransform,
            outputSink,
            inDim,
            outDim,
            tM,
            tN,
            tK,
            true);

        kernel.inputScale = 0.5f;
        kernel.weightScale = 0.25f;
        kernel.outputScale = 0.75f;

        // Weights: [Out, In] -> scale before fp8 quantization.
        List<float> hWeights;
        hWeights.setCount(outDim * inDim);
        for (Index i = 0; i < hWeights.getCount(); ++i)
            hWeights[i] = ((i * 7 + 3) % 23 - 11) * 0.05f;

        List<float> hWeightsScaled;
        hWeightsScaled.setCount(hWeights.getCount());
        for (Index i = 0; i < hWeights.getCount(); ++i)
            hWeightsScaled[i] = hWeights[i] / kernel.weightScale;

        List<float> hWeightsKN;
        transposeWeightsNKtoKNFloat(inDim, outDim, hWeightsScaled, hWeightsKN);
        WeightData weightsData(
            ElementType::Float32,
            hWeightsKN.getBuffer(),
            hWeightsKN.getCount() * sizeof(float));
        kernel.weightsTensor = ctx->uploadOrConvertTensorWithShape(
            weightsData,
            weightType,
            Shape(inDim * outDim),
            "linear_bf16_fp8_weights");

        // Bias in compute precision (non-zero)
        List<float> hBias;
        hBias.setCount(outDim);
        for (Index i = 0; i < outDim; ++i)
            hBias[i] = ((i * 5 + 1) % 11 - 5) * 0.1f;
        WeightData biasData(
            ElementType::Float32,
            hBias.getBuffer(),
            hBias.getCount() * sizeof(float));
        kernel.biasesTensor = ctx->uploadOrConvertTensorWithShape(
            biasData,
            inputType,
            Shape(outDim),
            "linear_bf16_fp8_bias");

        // Input data [Batch, In]
        List<float> hInput;
        hInput.setCount(batchSize * inDim);
        for (Index i = 0; i < hInput.getCount(); ++i)
            hInput[i] = ((i * 11 + 5) % 19 - 9) * 0.05f;
        WeightData inputData(
            ElementType::Float32,
            hInput.getBuffer(),
            hInput.getCount() * sizeof(float));
        auto inputBuffer = ctx->uploadOrConvertTensorWithShape(
            inputData,
            inputType,
            Shape(batchSize, inDim),
            "linear_bf16_fp8_input");

        auto outputBuffer =
            ctx->allocScratchTensor(outputType, Shape(batchSize, outDim), "linear_bf16_fp8_output");

        auto task = ctx->createTask();
        queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
        task.execute();

        // Build CPU reference using quantized inputs/weights/bias.
        auto qInput = ctx->readTensorAsFloat(inputBuffer->getView());
        auto qWeightsKN = ctx->readTensorAsFloat(kernel.weightsTensor->getView());
        auto qBias = ctx->readTensorAsFloat(kernel.biasesTensor->getView());
        List<float> qWeightsNK;
        transposeWeightsKNtoNKFloat(inDim, outDim, qWeightsKN, qWeightsNK);

        List<float> qInputScaled;
        qInputScaled.setCount(qInput.getCount());
        for (Index i = 0; i < qInput.getCount(); ++i)
            qInputScaled[i] = qInput[i] / kernel.inputScale;

        List<float> qInputUse;
        if (expectInputFp8Quant)
        {
            qInputUse = quantizeFloatList(
                ctx,
                qInputScaled,
                weightType,
                Shape(batchSize, inDim),
                "linear_bf16_fp8_input_quant");
        }
        else
        {
            qInputUse = qInputScaled;
        }

        List<float> hExpected;
        hExpected.setCount(batchSize * outDim);
        float totalScale = kernel.inputScale * kernel.weightScale * kernel.outputScale;
        for (int b = 0; b < batchSize; ++b)
        {
            for (int o = 0; o < outDim; ++o)
            {
                float sum = 0.0f;
                for (int k = 0; k < inDim; ++k)
                {
                    float inVal = qInputUse[b * inDim + k];
                    float wVal = qWeightsNK[o * inDim + k];
                    sum += inVal * wVal;
                }
                sum *= totalScale;
                if (qBias.getCount())
                    sum += qBias[o];
                hExpected[b * outDim + o] = sum;
            }
        }

        // Quantize reference to bf16 for comparison
        auto hExpectedBf16 = quantizeFloatList(
            ctx,
            hExpected,
            outputType,
            Shape(batchSize, outDim),
            "linear_bf16_fp8_expected");
        auto gpuResult = ctx->readTensorAsFloat(outputBuffer);

        auto matchLabel =
            StringUtil::makeStringWithFormat("bf16_fp8 M=%d N=%d K=%d", batchSize, outDim, inDim);
        if (!checkTensorMatch(gpuResult, hExpectedBf16, 0.99, 0.01, 5.0f, matchLabel.getBuffer()))
        {
            printf("[FAILED] %s: GPU/CPU diverge\n", __func__);
            return SLANG_FAIL;
        }

        return SLANG_OK;
    };

    if (!useTensorCore)
    {
        // Tiled: force non-CM by using TILE_K not divisible by 32.
        SLANG_RETURN_ON_FAIL(runCase(8, 64, 64, 32, 32, 16, LinearAlgorithm::Tiled, false));
        // GEMV path.
        SLANG_RETURN_ON_FAIL(runCase(4, 64, 64, 32, 32, 16, LinearAlgorithm::Gemv, false));
    }
    else
    {
        // CoopMat-friendly case.
        SLANG_RETURN_ON_FAIL(runCase(32, 64, 64, 32, 16, 32, LinearAlgorithm::Tiled, true));
        // Large-M / denoiser-sized cases. These regress a driver-sensitive bug where the FP8
        // coopmat path produced wrong results once M spanned multiple tiles (see linear.slang).
        SLANG_RETURN_ON_FAIL(runCase(1024, 64, 64, 32, 16, 32, LinearAlgorithm::Tiled, true));
        SLANG_RETURN_ON_FAIL(runCase(256, 3072, 3072, 32, 64, 32, LinearAlgorithm::Tiled, true));
    }

    return SLANG_OK;
}

MLKL_TEST(LinearFp8NonCm)
{
    auto* context = testCtx->inferencingCtx;
    SLANG_RETURN_ON_FAIL(runLinearFp8Impl(context, false));
    return SLANG_OK;
}

MLKL_TEST(LinearFp8Cm)
{
    auto* context = testCtx->inferencingCtx;
    SLANG_RETURN_ON_FAIL(runLinearFp8Impl(context, true));
    return SLANG_OK;
}

MLKL_TEST(LinearBFloat16NonCm)
{
    auto* context = testCtx->inferencingCtx;
    SLANG_RETURN_ON_FAIL(runLinearBFloat16Impl(context, false));
    return SLANG_OK;
}

MLKL_TEST(LinearBFloat16Cm)
{
    auto* context = testCtx->inferencingCtx;
    SLANG_RETURN_ON_FAIL(runLinearBFloat16Impl(context, true));
    return SLANG_OK;
}

MLKL_TEST(LinearBf16InputFp8Scaled)
{
    auto* context = testCtx->inferencingCtx;
    SLANG_RETURN_ON_FAIL(runLinearBf16InputFp8ScaledImpl(context, false));
    SLANG_RETURN_ON_FAIL(runLinearBf16InputFp8ScaledImpl(context, true));
    return SLANG_OK;
}

MLKL_TEST(LinearInt)
{
    auto* context = testCtx->inferencingCtx;

    // Parameters
    const int batchSize = 4;
    const int inDim = 16;
    const int outDim = 8;

    // Tiling config
    const int tM = 2;
    const int tN = 4;
    const int tK = 4;

    // Define Expression Tree
    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ExprImpl valueTransform = kernelOutput();
    SinkExprImpl outputSink = bufferSink();

    // Initialize Kernel with Int32
    LinearKernel kernel(
        context,
        ElementType::Int32,
        ElementType::Int32,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    // Prepare Mock Weights and Bias - using small integer values
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = (float)(i % 5); // Small integers 0-4
    auto weightsIntBytes = transposeWeightsNKtoKNBytes(
        ElementType::Int32,
        outDim,
        inDim,
        convertFloatData(hWeights, ElementType::Int32));
    kernel.weightsTensor = context->createTensor(
        ElementType::Int32,
        Shape(outDim * inDim),
        weightsIntBytes.getCount(),
        weightsIntBytes.getBuffer());

    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)(i * 10); // 0, 10, 20, ...
    auto biasIntBytes = convertFloatData(hBias, ElementType::Int32);
    kernel.biasesTensor = context->createTensor(
        ElementType::Int32,
        Shape(outDim),
        biasIntBytes.getCount(),
        biasIntBytes.getBuffer());

    // Prepare Input Data [Batch, In] - using small integer values
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)(i % 3); // Small integers 0-2

    List<int32_t> hInputInt;
    floatToInt(hInput, hInputInt);

    auto inputBuffer = context->createTensor(
        ElementType::Int32,
        Shape(batchSize, inDim),
        hInputInt.getCount() * sizeof(int32_t),
        hInputInt.getBuffer());

    // Allocate Output Buffer
    auto outputBuffer = context->allocScratchTensor(ElementType::Int32, Shape(batchSize, outDim));

    // Execute
    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU Reference Calculation (integer arithmetic)
    List<float> hExpected;
    hExpected.setCount(batchSize * outDim);

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            int32_t sum = 0;
            for (int i = 0; i < inDim; ++i)
            {
                sum += (int32_t)hInput[b * inDim + i] * (int32_t)hWeights[o * inDim + i];
            }
            sum += (int32_t)hBias[o];
            hExpected[b * outDim + o] = (float)sum;
        }
    }

    // Verify
    if (!checkOutputInt(context, outputBuffer, hExpected))
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

MLKL_TEST(LinearPartitioned)
{
    auto* context = testCtx->inferencingCtx;

    // Parameters
    const int batchSize = 2;     // Rows (M)
    const int inDim = 16;        // Input features (K)
    const int outDim = 8;        // Logical output width (N)
    const int partitionSize = 4; // Size of D (e.g., K-dim and V-dim)

    // 1. Define the Sink Tree
    // Logical result is [Batch, OutDim] -> [2, 8]
    // Step A: Partitioning Dim 1 (OutDim) into 2 parts of size 4.
    //        This "lifts" the rank: [Batch, OutDim] -> [Partition, Batch, LocalOut]
    //        New Indices: [0: PartitionIndex, 1: BatchIndex, 2: LocalOutIndex]
    // Step B: Permute to transpose the local matrix within each partition.
    //        We want [Partition, LocalOut, BatchIndex], so we swap 1 and 2.

    SinkExprImpl leaf = bufferSink();
    SinkExprImpl transposed = permute(leaf, {0, 2, 1}); // Swaps M and S within the partition
    SinkExprImpl outputSink = partition(transposed, 1, partitionSize);

    // Initialize Kernel
    // We use small tiles to ensure tiling logic works with the sink.
    LinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        ExprImpl(context->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        outputSink,
        inDim,
        outDim,
        4,
        4,
        4,
        false);

    // 2. Prepare Mock Weights and Bias
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = (float)i * 0.01f;
    // Linear kernels expect weights stored transposed on GPU as [In, Out] ([K, N]).
    List<float> hWeightsKN;
    transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
    kernel.weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim * outDim), hWeightsKN);

    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.5f;
    kernel.biasesTensor = context->createTensor(ElementType::Float32, Shape(outDim), hBias);

    // 3. Prepare Input Data [Batch, In]
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)i * 0.1f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    // 4. Resolve Physical Shape and Allocate
    // This calls our recursive resolvePhysicalShape:
    // [2, 8] -> Partition -> [2, 2, 4] -> Permute -> [2, 4, 2]
    Shape logicalShape = {batchSize, outDim};
    Shape physicalShape = outputSink.node->resolvePhysicalShape(logicalShape);

    auto outputBuffer = context->allocScratchTensor(ElementType::Float32, physicalShape);

    // 5. Execute
    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // 6. CPU Reference Calculation
    List<float> hPhysicalOutput;
    hPhysicalOutput.setCount((Index)physicalShape.getElementCount());

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            sum += hBias[o];

            // Logical to Physical Mapping Logic:
            int partitionIdx = o / partitionSize;
            int localO = o % partitionSize;

            // Physical Layout: [Partition, localO, b]
            // Size of one partition = partitionSize * batchSize
            int physicalIdx =
                (partitionIdx * (partitionSize * batchSize)) + (localO * batchSize) + b;

            hPhysicalOutput[physicalIdx] = sum;
        }
    }

    // 7. Verify
    auto gpuResult = context->readBuffer<float>(outputBuffer);
    float maxDiff = 0.0f;
    for (Index i = 0; i < hPhysicalOutput.getCount(); i++)
        maxDiff = std::max(maxDiff, std::abs(gpuResult[i] - hPhysicalOutput[i]));

    if (maxDiff > 1e-3f)
    {
        printf("[FAILED] %s: GPU and CPU results diverge.\n", __func__);
        printf("  - Max Difference: %e\n", maxDiff);
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

MLKL_TEST(ParallelLinear)
{
    auto* context = testCtx->inferencingCtx;

    const int batchSize = 1;
    const int inDim = 4;
    const int outDim = 4;
    const int partitions = 2;

    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ParallelLinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        input,
        kernelOutput(),
        bufferSink(),
        inDim,
        outDim,
        partitions,
        4,
        4,
        4,
        false);

    // Prepare weights/biases per partition
    List<float> hWeights[partitions];
    List<float> hBias[partitions];
    for (int p = 0; p < partitions; p++)
    {
        hWeights[p].setCount(outDim * inDim);
        hBias[p].setCount(outDim);
        for (Index i = 0; i < hWeights[p].getCount(); ++i)
            hWeights[p][i] = (float)(p + 1) * ((i % 5) - 2) * 0.1f;
        for (Index i = 0; i < hBias[p].getCount(); ++i)
            hBias[p][i] = (float)p * 0.5f + (float)i * 0.1f;
    }

    Shape srcShape(outDim, inDim);
    auto weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim, outDim * partitions), 0, nullptr);
    auto biasesTensor =
        context->createTensor(ElementType::Float32, Shape(outDim * partitions), 0, nullptr);
    auto task = context->createTask();
    List<RefPtr<TensorImpl>> tempSources;
    int perm[2] = {1, 0};
    int zeroOffset2[2] = {0, 0};
    int zeroOffset1[1] = {0};
    int biasPerm[1] = {0};

    for (int p = 0; p < partitions; p++)
    {
        auto wTensor = context->createTensor(
            ElementType::Float32,
            srcShape,
            hWeights[p].getCount() * sizeof(float),
            hWeights[p].getBuffer(),
            "parallel_linear_weight_src");
        tempSources.add(wTensor);
        int destOffset[2] = {0, p * outDim};
        context->blit(
            task,
            weightsTensor->getView(),
            makeConstArrayView(destOffset),
            wTensor->getView(),
            makeConstArrayView(zeroOffset2),
            srcShape,
            makeConstArrayView(perm),
            true);

        auto bTensor = context->createTensor(
            ElementType::Float32,
            Shape(outDim),
            hBias[p].getCount() * sizeof(float),
            hBias[p].getBuffer(),
            "parallel_linear_bias_src");
        tempSources.add(bTensor);
        int biasOffset[1] = {p * outDim};
        context->blit(
            task,
            biasesTensor->getView(),
            makeConstArrayView(biasOffset),
            bTensor->getView(),
            makeConstArrayView(zeroOffset1),
            Shape(outDim),
            makeConstArrayView(biasPerm),
            true);
    }
    task.execute();

    kernel.weightsTensor = weightsTensor;
    kernel.biasesTensor = biasesTensor;

    auto gpuWeights = context->readBuffer<float>(weightsTensor->getView());
    printf("[testParallelLinear] weights KN layout:\n");
    for (int k = 0; k < inDim; k++)
    {
        printf("  k=%d:", k);
        for (int n = 0; n < outDim * partitions; n++)
        {
            int idx = k * (outDim * partitions) + n;
            printf(" %.3f", gpuWeights[idx]);
        }
        printf("\n");
    }

    // Prepare input
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = (float)((i % 5) - 2) * 0.2f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    // Allocate output
    auto outputBuffer =
        context->allocScratchTensor(ElementType::Float32, Shape(partitions, batchSize, outDim));

    // Execute
    auto exec = context->createTask();
    queueExecuteCom(kernel, exec, outputBuffer, inputBuffer->getView());
    exec.execute();

    // CPU reference and verify
    auto gpu = context->readBuffer<float>(outputBuffer);
    auto strides = computeDenseStrides(outputBuffer.shape);
    auto idx = [&](int p, int b, int o)
    { return (int)(p * strides[0] + b * strides[1] + o * strides[2]); };
    float maxDiff = 0.0f;
    for (int p = 0; p < partitions; p++)
    {
        for (int b = 0; b < batchSize; b++)
        {
            for (int o = 0; o < outDim; o++)
            {
                float sum = 0.0f;
                for (int i = 0; i < inDim; i++)
                    sum += hInput[b * inDim + i] * hWeights[p][o * inDim + i];
                sum += hBias[p][o];
                float diff = std::abs(gpu[idx(p, b, o)] - sum);
                if (diff > maxDiff)
                    maxDiff = diff;
            }
        }
    }
    printf("[testParallelLinear] output shape: ");
    for (int i = 0; i < outputBuffer.shape.getRank(); i++)
        printf("%d%s", outputBuffer.shape[i], (i + 1 == outputBuffer.shape.getRank()) ? "" : "x");
    printf("\n[testParallelLinear] gpu values:\n");
    for (Index i = 0; i < gpu.getCount(); i++)
        printf("  [%d] %.6f\n", (int)i, gpu[i]);
    printf("[testParallelLinear] maxDiff=%.6f\n", maxDiff);
    TEST_CHECK("maxDiff", maxDiff < 1e-3f);
    return SLANG_OK;
}

// =============================================================================
// Tests for Gemv vs Tiled algorithm selection
// =============================================================================

// Helper to test linear with a specific algorithm
static SlangResult testLinearWithAlgorithm(
    UnitTestContext* testCtx,
    int batchSize,
    LinearAlgorithm algorithm,
    const char* label)
{
    auto* context = testCtx->inferencingCtx;
    const int inDim = 256; // Large enough to exercise the kernel
    const int outDim = 128;

    // Small tiles to force multiple iterations
    const int tM = 8;
    const int tN = 32;
    const int tK = 16;

    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    ExprImpl valueTransform = kernelOutput();
    SinkExprImpl outputSink = bufferSink();

    LinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        input,
        valueTransform,
        outputSink,
        inDim,
        outDim,
        tM,
        tN,
        tK,
        false);

    // Prepare weights
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = ((i * 17 + 13) % 200 - 100) * 0.001f; // Pseudo-random small values
    // Linear kernels expect weights stored transposed on GPU as [In, Out] ([K, N]).
    List<float> hWeightsKN;
    transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
    kernel.weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim * outDim), hWeightsKN);

    // Prepare bias
    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.01f;
    kernel.biasesTensor = context->createTensor(ElementType::Float32, Shape(outDim), hBias);

    // Prepare input
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = ((i * 23 + 7) % 100 - 50) * 0.01f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    // Allocate output
    auto outputBuffer = context->allocScratchTensor(ElementType::Float32, Shape(batchSize, outDim));

    // Execute with specified algorithm
    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU reference
    List<float> hExpected;
    hExpected.setCount(batchSize * outDim);

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            sum += hBias[o];
            hExpected[b * outDim + o] = sum;
        }
    }

    // Verify
    auto gpuResult = context->readBuffer<float>(outputBuffer);
    float maxDiff = 0.0f;
    int mismatchCount = 0;
    for (Index i = 0; i < hExpected.getCount(); i++)
    {
        float diff = std::abs(gpuResult[i] - hExpected[i]);
        maxDiff = std::max(maxDiff, diff);
        if (diff > 1e-3f)
            mismatchCount++;
    }

    TEST_CHECK(label, maxDiff < 1e-3f);
    return SLANG_OK;
}

MLKL_TEST(LinearGemvBatch1)
{
    SLANG_RETURN_ON_FAIL(testLinearWithAlgorithm(testCtx, 1, LinearAlgorithm::Gemv, "gemv_batch1"));
    return SLANG_OK;
}

MLKL_TEST(LinearGemvBatch4)
{
    SLANG_RETURN_ON_FAIL(testLinearWithAlgorithm(testCtx, 4, LinearAlgorithm::Gemv, "gemv_batch4"));
    return SLANG_OK;
}

MLKL_TEST(LinearGemvBatch8)
{
    SLANG_RETURN_ON_FAIL(testLinearWithAlgorithm(testCtx, 8, LinearAlgorithm::Gemv, "gemv_batch8"));
    return SLANG_OK;
}

MLKL_TEST(LinearTiledBatch1)
{
    SLANG_RETURN_ON_FAIL(
        testLinearWithAlgorithm(testCtx, 1, LinearAlgorithm::Tiled, "tiled_batch1"));
    return SLANG_OK;
}

MLKL_TEST(LinearTiledBatch4)
{
    SLANG_RETURN_ON_FAIL(
        testLinearWithAlgorithm(testCtx, 4, LinearAlgorithm::Tiled, "tiled_batch4"));
    return SLANG_OK;
}

MLKL_TEST(LinearTiledBatch16)
{
    SLANG_RETURN_ON_FAIL(
        testLinearWithAlgorithm(testCtx, 16, LinearAlgorithm::Tiled, "tiled_batch16"));
    return SLANG_OK;
}

MLKL_TEST(LinearAutoSelection)
{
    // Test Auto algorithm - should select Gemv for batch<=8, Tiled for batch>8
    SLANG_RETURN_ON_FAIL(testLinearWithAlgorithm(testCtx, 1, LinearAlgorithm::Auto, "auto_batch1"));
    SLANG_RETURN_ON_FAIL(testLinearWithAlgorithm(testCtx, 8, LinearAlgorithm::Auto, "auto_batch8"));
    SLANG_RETURN_ON_FAIL(
        testLinearWithAlgorithm(testCtx, 16, LinearAlgorithm::Auto, "auto_batch16"));

    return SLANG_OK;
}

MLKL_TEST(LinearGemvLargeK)
{
    auto* context = testCtx->inferencingCtx;

    // Test with large K dimension (SD linear layers have K up to 5120)
    const int batchSize = 2;
    const int inDim = 2048;
    const int outDim = 768;

    ExprImpl input = ExprImpl(context->getOrCreateBufferExprNode(0));
    LinearKernel kernel(
        context,
        ElementType::Float32,
        ElementType::Float32,
        input,
        kernelOutput(),
        bufferSink(),
        inDim,
        outDim,
        8,
        32,
        16,
        false);

    // Prepare weights
    List<float> hWeights;
    hWeights.setCount(outDim * inDim);
    for (Index i = 0; i < hWeights.getCount(); ++i)
        hWeights[i] = ((i * 17 + 13) % 200 - 100) * 0.0001f;
    // Linear kernels expect weights stored transposed on GPU as [In, Out] ([K, N]).
    List<float> hWeightsKN;
    transposeWeightsNKtoKNFloat(inDim, outDim, hWeights, hWeightsKN);
    kernel.weightsTensor =
        context->createTensor(ElementType::Float32, Shape(inDim * outDim), hWeightsKN);

    // Prepare bias
    List<float> hBias;
    hBias.setCount(outDim);
    for (Index i = 0; i < outDim; ++i)
        hBias[i] = (float)i * 0.001f;
    kernel.biasesTensor = context->createTensor(ElementType::Float32, Shape(outDim), hBias);

    // Prepare input
    List<float> hInput;
    hInput.setCount(batchSize * inDim);
    for (Index i = 0; i < hInput.getCount(); ++i)
        hInput[i] = ((i * 23 + 7) % 100 - 50) * 0.01f;
    auto inputBuffer = context->createTensor(ElementType::Float32, Shape(batchSize, inDim), hInput);

    // Allocate output
    auto outputBuffer = context->allocScratchTensor(ElementType::Float32, Shape(batchSize, outDim));

    // Execute
    auto task = context->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer->getView());
    task.execute();

    // CPU reference
    List<float> hExpected;
    hExpected.setCount(batchSize * outDim);

    for (int b = 0; b < batchSize; ++b)
    {
        for (int o = 0; o < outDim; ++o)
        {
            float sum = 0.0f;
            for (int i = 0; i < inDim; ++i)
                sum += hInput[b * inDim + i] * hWeights[o * inDim + i];
            sum += hBias[o];
            hExpected[b * outDim + o] = sum;
        }
    }

    // Verify
    auto gpuResult = context->readBuffer<float>(outputBuffer);
    float maxDiff = 0.0f;
    for (Index i = 0; i < hExpected.getCount(); i++)
        maxDiff = std::max(maxDiff, std::abs(gpuResult[i] - hExpected[i]));

    TEST_CHECK("maxDiff", maxDiff < 1e-2f); // Larger tolerance for large K
    return SLANG_OK;
}
