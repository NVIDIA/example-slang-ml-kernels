// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "kernels.h"
#include "linear.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <cmath>

using namespace mlkl;
// Local CPU Reference for 3D Transpose
static void cpuTranspose3D(
    const float* input,
    float* output,
    int d0,
    int d1,
    int d2,
    int swapA,
    int swapB)
{
    // Output dimensions
    int dims[3] = {d0, d1, d2};
    int outDims[3] = {dims[0], dims[1], dims[2]};
    std::swap(outDims[swapA], outDims[swapB]);

    // Input Strides
    int inStrides[3] = {d1 * d2, d2, 1};

    // Output Strides (for loop decomposition)
    int outStrides[3];
    outStrides[2] = 1;
    outStrides[1] = outDims[2];
    outStrides[0] = outDims[1] * outDims[2];

    int total = d0 * d1 * d2;
    for (int i = 0; i < total; i++)
    {
        // 1. Decompose linear index 'i' into Output Coordinates
        int temp = i;
        int c[3];
        c[0] = temp / outStrides[0];
        int rem = temp % outStrides[0];
        c[1] = rem / outStrides[1];
        c[2] = rem % outStrides[1];

        // 2. Map Output Coords -> Input Coords (Swap dimensions back)
        int inC[3] = {c[0], c[1], c[2]};
        std::swap(inC[swapA], inC[swapB]);

        // 3. Compute Input Linear Index
        int inIdx = inC[0] * inStrides[0] + inC[1] * inStrides[1] + inC[2] * inStrides[2];
        output[i] = input[inIdx];
    }
}

MLKL_TEST(Transpose)
{
    auto* ctx = testCtx->inferencingCtx;

    // Case: Transpose [2, 3, 4] -> Swap(0, 2) -> [4, 3, 2]
    int D0 = 2, D1 = 3, D2 = 4;
    int total = D0 * D1 * D2;

    List<float> inputData;
    initRandom(inputData, total);

    // 1. CPU Reference
    List<float> expected;
    expected.setCount(total);
    cpuTranspose3D(inputData.getBuffer(), expected.getBuffer(), D0, D1, D2, 0, 2);

    // 2. GPU Setup
    auto bufIn =
        ctx->createTensor(ElementType::Float32, Shape(D0, D1, D2), inputData, "TransposeIn");

    // 3. Construct Expression: Transpose(Buffer, 0, 2)
    // Input Shape is implicitly provided via EvalContext bufferInputs later
    auto bufExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto expr = transpose(bufExpr, 0, 2);

    // 4. Kernel
    ElementwiseKernel kernel(ctx, ElementType::Float32, expr, 3, SinkExprImpl());
    auto task = ctx->createTask();

    // Output shape is transpose of [2, 3, 4] with swap(0, 2) = [4, 3, 2]
    auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape(D2, D1, D0), "TransposeOut");

    // 5. Execute
    TensorView ewInputs[] = {bufIn->getView()};
    kernel.queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
    task.execute();

    // 6. Verify
    if (!checkOutput(ctx, bufOut, expected))
    {
        printf("testTranspose FAILED\n");
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

MLKL_TEST(Materialize)
{
    auto* ctx = testCtx->inferencingCtx;

    // 1. Setup Input Data
    // Create two 4x4 arrays
    const int width = 4;
    const int count = width * width;
    float dataA[count];
    float dataB[count];
    for (int i = 0; i < count; i++)
    {
        dataA[i] = (float)i; // 0, 1, 2...
        dataB[i] = 100.0f;   // 100, 100...
    }

    auto bufA =
        ctx->createTensor(ElementType::Float32, Shape(width, width), count * sizeof(float), dataA);
    auto bufB =
        ctx->createTensor(ElementType::Float32, Shape(width, width), count * sizeof(float), dataB);

    // 2. Build Expression Tree: (A + B) * 0.5
    auto a = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto b = ExprImpl(ctx->getOrCreateBufferExprNode(1));
    auto p = a + b;
    // Expression: res = (a + b) * 0.5
    // Expected result[i] = (i + 100) * 0.5
    auto expr = (p * 0.3f + p * 0.7f) * 0.5f;

    // 3. Compile Pipeline
    RefPtr<ElementwiseKernel> kernel =
        new ElementwiseKernel(ctx, ElementType::Float32, expr, 2, SinkExprImpl());

    // 4. Prepare Execution
    auto task = ctx->createTask();

    // 5. Eval
    auto outputBuffer = ctx->allocScratchTensor(ElementType::Float32, Shape(width, width));
    TensorView ewInputs[] = {bufA->getView(), bufB->getView()};
    kernel->queueExecute(&task, &outputBuffer, ewInputs, 2, nullptr, 0, nullptr);

    // 6. Execute and Readback
    task.execute();

    auto outputData = ctx->readBuffer<float>(outputBuffer);

    // 7. Verify Results
    for (int i = 0; i < count; i++)
    {
        float expected = (dataA[i] + dataB[i]) * 0.5f;
        TEST_CHECK("materialize", fabs(outputData[i] - expected) < 1e-3f);
    }

    return SLANG_OK;
}

MLKL_TEST(ReluNegSin)
{
    auto* ctx = testCtx->inferencingCtx;

    // Scenario: Compute relu(-sin(x))
    // We pick values of x where sin(x) is positive, negative, and zero.

    // 0. Setup Data
    // x = 0        -> sin(0)=0          -> -0=0           -> relu(0) = 0
    // x = PI/2     -> sin(1.57)=1       -> -1             -> relu(-1) = 0
    // x = PI       -> sin(3.14)=~0      -> -0             -> relu(0) = 0
    // x = 3PI/2    -> sin(4.71)=-1      -> -(-1)=1        -> relu(1) = 1

    float PI = 3.14159265f;
    float inputData[] = {0.0f, PI / 2.0f, PI, 3.0f * PI / 2.0f};
    int count = 4;
    Shape shape = {count}; // [4]

    auto inputBuf = ctx->createTensor(ElementType::Float32, shape, sizeof(inputData), inputData);

    // 1. Build Expression Tree
    // ExprImpl = relu( -sin(x) )
    auto x = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    auto resultExpr = relu(-sin(x)); // Uses operator- overload for neg()

    // 2. Create Kernel
    ElementwiseKernel kernel(ctx, ElementType::Float32, resultExpr, 1, SinkExprImpl());
    auto task = ctx->createTask();

    // 3. Execute (output shape matches input shape)
    auto outputBuffer = ctx->allocScratchTensor(ElementType::Float32, shape, "ReluNegSinOut");
    TensorView ewInputs[] = {inputBuf->getView()};
    kernel.queueExecute(&task, &outputBuffer, ewInputs, 1, nullptr, 0, nullptr);

    // 4. Readback
    task.execute();

    auto output = ctx->readBuffer<float>(outputBuffer);

    // 5. Verify
    // Expected values calculation
    float expected[4];
    for (int i = 0; i < 4; i++)
    {
        float s = sin(inputData[i]);
        float n = -s;
        expected[i] = std::max(0.0f, n);
    }

    // Check (with tolerance for trig approximation)
    for (int i = 0; i < 4; i++)
    {
        if (fabs(output[i] - expected[i]) > 1e-3f)
        {
            printf(
                "ReluNegSin Mismatch at %d (Input %f): Got %f, Expected %f\n",
                i,
                inputData[i],
                output[i],
                expected[i]);
            return SLANG_FAIL;
        }
    }

    return SLANG_OK;
}

MLKL_TEST(LeakyReluComposite)
{
    auto* ctx = testCtx->inferencingCtx;

    // Test LeakyRelu(x, alpha=0.1)
    // x = 10.0  -> max(10, 1.0)  -> 10.0
    // x = -10.0 -> max(-10, -1.0) -> -1.0

    float inputData[] = {10.0f, -10.0f};
    float alpha = 0.1f;
    int count = 2;
    Shape shape = {count};

    auto inputBuf = ctx->createTensor(ElementType::Float32, shape, sizeof(inputData), inputData);

    auto x = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    // Use the C++ helper function
    auto resultExpr = leakyRelu(x, alpha);

    ElementwiseKernel kernel(ctx, ElementType::Float32, resultExpr, 1, SinkExprImpl());
    auto task = ctx->createTask();

    auto outputBuffer = ctx->allocScratchTensor(ElementType::Float32, shape, "LeakyReluOut");
    TensorView ewInputs[] = {inputBuf->getView()};
    kernel.queueExecute(&task, &outputBuffer, ewInputs, 1, nullptr, 0, nullptr);

    // Readback
    task.execute();

    auto output = ctx->readBuffer<float>(outputBuffer);

    // Verify
    float expected[] = {10.0f, -1.0f};
    for (int i = 0; i < 2; i++)
    {
        if (fabs(output[i] - expected[i]) > 1e-3f)
        {
            printf("LeakyRelu Mismatch at %d: Got %f, Expected %f\n", i, output[i], expected[i]);
            return SLANG_FAIL;
        }
    }
    return SLANG_OK;
}

MLKL_TEST(IdentityPermute)
{
    auto* ctx = testCtx->inferencingCtx;

    // Create a 4D buffer [1, 2, 2, 2] = 8 elements
    ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    ExprImpl ePerm = permute(eBuf, {0, 1, 2, 3}); // Identity

    RefPtr<ElementwiseKernel> kernel =
        new ElementwiseKernel(ctx, ElementType::Float32, ePerm, 4, SinkExprImpl());

    List<float> data = {0, 1, 2, 3, 4, 5, 6, 7};
    auto bufIn = ctx->createTensor(ElementType::Float32, Shape{1, 2, 2, 2}, data, "In");
    auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape{1, 2, 2, 2}, "Out");

    auto task = ctx->createTask();
    TensorView ewInputs[] = {bufIn->getView()};
    kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
    task.execute();

    auto result = ctx->readBuffer<float>(bufOut);
    // If result is {0, 1, 2, 3, 4, 5, 6, 7}, indexing is correct.
    for (int i = 0; i < 8; i++)
    {
        if (result[i] != data[i])
        {
            printf("Identity Permute Mismatch at %d: %f != %f\n", i, result[i], data[i]);
            return SLANG_FAIL;
        }
    }
    return SLANG_OK;
}

MLKL_TEST(Upsample)
{
    auto* ctx = testCtx->inferencingCtx;

    // Test 1: 2x upsample on a 2D image (NHWC: [1, 2, 2, 1])
    // Input:  [[1, 2],     Output: [[1, 1, 2, 2],
    //          [3, 4]]              [1, 1, 2, 2],
    //                               [3, 3, 4, 4],
    //                               [3, 3, 4, 4]]
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl eUp = upsample(eBuf, 2); // 2x upsample, default NHWC (heightDim=1, widthDim=2)

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, eUp, 4, SinkExprImpl());

        // Input: [N=1, H=2, W=2, C=1] = 4 elements
        List<float> inputData = {1, 2, 3, 4};
        auto bufIn =
            ctx->createTensor(ElementType::Float32, Shape{1, 2, 2, 1}, inputData, "UpsampleIn");

        // Output: [1, 4, 4, 1] = 16 elements
        auto bufOut =
            ctx->allocScratchTensor(ElementType::Float32, Shape{1, 4, 4, 1}, "UpsampleOut");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        // Expected: nearest-neighbor 2x upscale
        // Row 0: [1, 1, 2, 2]
        // Row 1: [1, 1, 2, 2]
        // Row 2: [3, 3, 4, 4]
        // Row 3: [3, 3, 4, 4]
        List<float> expected = {1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4};
        for (int i = 0; i < 16; i++)
        {
            if (result[i] != expected[i])
            {
                printf(
                    "Upsample 2x Mismatch at %d: got %f, expected %f\n",
                    i,
                    result[i],
                    expected[i]);
                return SLANG_FAIL;
            }
        }
    }

    // Test 2: 3x upsample with multiple channels [1, 2, 2, 2]
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl eUp = upsample(eBuf, 3); // 3x upsample

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, eUp, 4, SinkExprImpl());

        // Input: [N=1, H=2, W=2, C=2] = 8 elements
        // Pixel (0,0): [1, 2], Pixel (0,1): [3, 4]
        // Pixel (1,0): [5, 6], Pixel (1,1): [7, 8]
        List<float> inputData = {1, 2, 3, 4, 5, 6, 7, 8};
        auto bufIn =
            ctx->createTensor(ElementType::Float32, Shape{1, 2, 2, 2}, inputData, "Upsample3xIn");

        // Output: [1, 6, 6, 2] = 72 elements
        auto bufOut =
            ctx->allocScratchTensor(ElementType::Float32, Shape{1, 6, 6, 2}, "Upsample3xOut");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        // Output: [1, 6, 6, 2] = 72 elements
        // Verify a few key positions using nearest-neighbor logic:
        // output[n, h, w, c] = input[n, h/3, w/3, c]
        auto getExpected = [&](int n, int h, int w, int c) -> float
        {
            int srcH = h / 3;
            int srcW = w / 3;
            int srcIdx = n * (2 * 2 * 2) + srcH * (2 * 2) + srcW * 2 + c;
            return inputData[srcIdx];
        };

        bool allMatch = true;
        for (int h = 0; h < 6; h++)
        {
            for (int w = 0; w < 6; w++)
            {
                for (int c = 0; c < 2; c++)
                {
                    int outIdx = h * (6 * 2) + w * 2 + c;
                    float exp = getExpected(0, h, w, c);
                    if (result[outIdx] != exp)
                    {
                        printf(
                            "Upsample 3x Mismatch at [%d,%d,%d]: got %f, expected %f\n",
                            h,
                            w,
                            c,
                            result[outIdx],
                            exp);
                        allMatch = false;
                    }
                }
            }
        }
        if (!allMatch)
            return SLANG_FAIL;
    }

    // Test 3: upsample2x convenience function
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl eUp = upsample2x(eBuf); // Convenience 2x

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, eUp, 4, SinkExprImpl());

        List<float> inputData = {10, 20, 30, 40};
        auto bufIn =
            ctx->createTensor(ElementType::Float32, Shape{1, 2, 2, 1}, inputData, "Upsample2xIn");

        auto bufOut =
            ctx->allocScratchTensor(ElementType::Float32, Shape{1, 4, 4, 1}, "Upsample2xOut");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        List<float> expected = {10, 10, 20, 20, 10, 10, 20, 20, 30, 30, 40, 40, 30, 30, 40, 40};
        for (int i = 0; i < 16; i++)
        {
            if (result[i] != expected[i])
            {
                printf(
                    "upsample2x Mismatch at %d: got %f, expected %f\n",
                    i,
                    result[i],
                    expected[i]);
                return SLANG_FAIL;
            }
        }
    }

    return SLANG_OK;
}

MLKL_TEST(UpsampleHalf)
{
    auto* ctx = testCtx->inferencingCtx;

    // 2x upsample on a 2D image (NHWC: [1, 2, 2, 1])
    ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    ExprImpl eUp = upsample2x(eBuf);

    RefPtr<ElementwiseKernel> kernel =
        new ElementwiseKernel(ctx, ElementType::Float16, eUp, 4, SinkExprImpl());

    List<float> inputData = {1, 2, 3, 4};
    List<uint16_t> inputHalf;
    floatToHalf(inputData, inputHalf);
    auto bufIn = ctx->createTensor(
        ElementType::Float16,
        Shape{1, 2, 2, 1},
        inputHalf.getCount() * sizeof(uint16_t),
        inputHalf.getBuffer(),
        "Upsample2xHalfIn");

    auto bufOut =
        ctx->allocScratchTensor(ElementType::Float16, Shape{1, 4, 4, 1}, "Upsample2xHalfOut");

    auto task = ctx->createTask();
    TensorView ewInputs[] = {bufIn->getView()};
    kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
    task.execute();

    // Expected: nearest-neighbor 2x upscale
    List<float> expected = {1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4};
    if (!checkOutputHalf(ctx, bufOut, expected))
    {
        printf("testUpsampleHalf FAILED\n");
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

MLKL_TEST(ElementwiseHalfSiluClamp)
{
    auto* ctx = testCtx->inferencingCtx;

    // Cover Silu + clamp (used by VAE output path).
    ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    ExprImpl expr = clamp(silu(eBuf), -1.0f, 1.0f);

    ElementwiseKernel kernel(ctx, ElementType::Float16, expr, 1, SinkExprImpl());

    List<float> input = {-6.0f, -2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 6.0f};
    List<uint16_t> inputHalf;
    floatToHalf(input, inputHalf);
    auto bufIn = ctx->createTensor(
        ElementType::Float16,
        Shape((int)input.getCount()),
        inputHalf.getCount() * sizeof(uint16_t),
        inputHalf.getBuffer(),
        "SiluClampHalfIn");

    auto bufOut = ctx->allocScratchTensor(
        ElementType::Float16,
        Shape((int)input.getCount()),
        "SiluClampHalfOut");

    auto task = ctx->createTask();
    TensorView ewInputs[] = {bufIn->getView()};
    kernel.queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
    task.execute();

    List<float> expected;
    expected.setCount(input.getCount());
    for (Index i = 0; i < input.getCount(); ++i)
    {
        float x = input[i];
        float siluVal = x / (1.0f + std::exp(-x));
        if (siluVal > 1.0f)
            siluVal = 1.0f;
        if (siluVal < -1.0f)
            siluVal = -1.0f;
        expected[i] = siluVal;
    }

    if (!checkOutputHalf(ctx, bufOut, expected))
    {
        printf("testElementwiseHalfSiluClamp FAILED\n");
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

MLKL_TEST(ElementwiseHalfSiluClampWideRange)
{
    auto* ctx = testCtx->inferencingCtx;

    // Wider range inputs to stress FP16 silu + clamp.
    ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
    ExprImpl expr = clamp(silu(eBuf), -1.0f, 1.0f);
    ElementwiseKernel kernel(ctx, ElementType::Float16, expr, 1, SinkExprImpl());

    List<float> input =
        {-20.0f, -10.0f, -6.0f, -3.0f, -1.0f, -0.2f, 0.0f, 0.2f, 1.0f, 3.0f, 6.0f, 10.0f, 20.0f};
    List<uint16_t> inputHalf;
    floatToHalf(input, inputHalf);

    auto bufIn = ctx->createTensor(
        ElementType::Float16,
        Shape((int)input.getCount()),
        inputHalf.getCount() * sizeof(uint16_t),
        inputHalf.getBuffer(),
        "SiluClampHalfWideIn");

    auto bufOut = ctx->allocScratchTensor(
        ElementType::Float16,
        Shape((int)input.getCount()),
        "SiluClampHalfWideOut");

    auto task = ctx->createTask();
    TensorView ewInputs[] = {bufIn->getView()};
    kernel.queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
    task.execute();

    List<float> expected;
    expected.setCount(input.getCount());
    for (Index i = 0; i < input.getCount(); ++i)
    {
        float x = input[i];
        float siluVal = x / (1.0f + std::exp(-x));
        if (siluVal > 1.0f)
            siluVal = 1.0f;
        if (siluVal < -1.0f)
            siluVal = -1.0f;
        expected[i] = siluVal;
    }

    if (!checkOutputHalf(ctx, bufOut, expected))
    {
        printf("testElementwiseHalfSiluClampWideRange FAILED\n");
        return SLANG_FAIL;
    }

    return SLANG_OK;
}

MLKL_TEST(NonTrivialPermute)
{
    auto* ctx = testCtx->inferencingCtx;

    // Test 1: 2D Transpose [1, 0]
    // Input shape [2, 3] -> Output shape [3, 2]
    // Input:  [[0, 1, 2],      Output: [[0, 3],
    //          [3, 4, 5]]               [1, 4],
    //                                   [2, 5]]
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl ePerm = permute(eBuf, {1, 0}); // Swap dimensions

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, ePerm, 2, SinkExprImpl());

        // Input data in row-major order: [2, 3]
        List<float> inputData = {0, 1, 2, 3, 4, 5};
        auto bufIn = ctx->createTensor(ElementType::Float32, Shape{2, 3}, inputData, "In2D");
        auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape{3, 2}, "Out2D");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        // Expected output in row-major [3, 2]: [[0, 3], [1, 4], [2, 5]]
        List<float> expected = {0, 3, 1, 4, 2, 5};
        for (int i = 0; i < 6; i++)
        {
            if (result[i] != expected[i])
            {
                return SLANG_FAIL;
            }
        }
    }

    // Test 2: 3D Permute [2, 0, 1]
    // Input shape [2, 3, 4] -> Output shape [4, 2, 3]
    // This is a cyclic permutation: dim0 -> dim1, dim1 -> dim2, dim2 -> dim0
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl ePerm = permute(eBuf, {2, 0, 1}); // Cyclic permutation

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, ePerm, 3, SinkExprImpl());

        // Input data: shape [2, 3, 4] = 24 elements
        List<float> inputData;
        for (int i = 0; i < 24; i++)
            inputData.add((float)i);

        auto bufIn = ctx->createTensor(ElementType::Float32, Shape{2, 3, 4}, inputData, "In3D");
        auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape{4, 2, 3}, "Out3D");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        // Verify: output[d, b, c] = input[b, c, d]
        // where dims = [2, 0, 1] means:
        //   output dim 0 <- input dim 2
        //   output dim 1 <- input dim 0
        //   output dim 2 <- input dim 1
        // So at output coord (d, b, c), we read input at (b, c, d)
        bool allMatch = true;
        for (int d = 0; d < 4; d++)
        {
            for (int b = 0; b < 2; b++)
            {
                for (int c = 0; c < 3; c++)
                {
                    // Output index in row-major [4, 2, 3]
                    int outIdx = d * (2 * 3) + b * 3 + c;
                    // Input index in row-major [2, 3, 4]: input[b, c, d]
                    int inIdx = b * (3 * 4) + c * 4 + d;
                    float expected = inputData[inIdx];
                    if (result[outIdx] != expected)
                    {
                        allMatch = false;
                    }
                }
            }
        }
        if (!allMatch)
            return SLANG_FAIL;
    }

    // Test 3: 4D Permute [0, 2, 1, 3] (swap middle dimensions - like cross-attention)
    // Input shape [2, 3, 4, 5] -> Output shape [2, 4, 3, 5]
    {
        ExprImpl eBuf = ExprImpl(ctx->getOrCreateBufferExprNode(0));
        ExprImpl ePerm = permute(eBuf, {0, 2, 1, 3}); // Swap dims 1 and 2

        RefPtr<ElementwiseKernel> kernel =
            new ElementwiseKernel(ctx, ElementType::Float32, ePerm, 4, SinkExprImpl());

        // Input data: shape [2, 3, 4, 5] = 120 elements
        List<float> inputData;
        for (int i = 0; i < 120; i++)
            inputData.add((float)i);

        auto bufIn = ctx->createTensor(ElementType::Float32, Shape{2, 3, 4, 5}, inputData, "In4D");
        auto bufOut = ctx->allocScratchTensor(ElementType::Float32, Shape{2, 4, 3, 5}, "Out4D");

        auto task = ctx->createTask();
        TensorView ewInputs[] = {bufIn->getView()};
        kernel->queueExecute(&task, &bufOut, ewInputs, 1, nullptr, 0, nullptr);
        task.execute();

        auto result = ctx->readBuffer<float>(bufOut);

        // Verify: output[a, c, b, d] = input[a, b, c, d]
        // dims = [0, 2, 1, 3] means:
        //   output dim 0 <- input dim 0
        //   output dim 1 <- input dim 2
        //   output dim 2 <- input dim 1
        //   output dim 3 <- input dim 3
        bool allMatch = true;
        int errorCount = 0;
        for (int a = 0; a < 2; a++)
        {
            for (int c = 0; c < 4; c++)
            { // output dim 1
                for (int b = 0; b < 3; b++)
                { // output dim 2
                    for (int d = 0; d < 5; d++)
                    {
                        // Output index in row-major [2, 4, 3, 5]
                        int outIdx = a * (4 * 3 * 5) + c * (3 * 5) + b * 5 + d;
                        // Input index in row-major [2, 3, 4, 5]: input[a, b, c, d]
                        int inIdx = a * (3 * 4 * 5) + b * (4 * 5) + c * 5 + d;
                        float expected = inputData[inIdx];
                        if (result[outIdx] != expected)
                        {
                            allMatch = false;
                            errorCount++;
                        }
                    }
                }
            }
        }
        if (!allMatch)
        {
            return SLANG_FAIL;
        }
    }

    return SLANG_OK;
}

// ============================================================================
// OffsetSink Tests
// ============================================================================
// Tests OffsetSink using LinearKernel. Creates a simple linear layer (identity
// weight matrix) with an OffsetSink to write the result into a sub-region of
// a larger output tensor.

// Test: Linear with OffsetSink on dim 0 (batch/row dimension).
// Input:  [3, 4], Weight: 4x4 identity, Output: [6, 4] (offset=2)
// Verifies rows [0..1] are zero, rows [2..4] contain the linear output.
MLKL_TEST(OffsetSink)
{
    auto* ctx = testCtx->inferencingCtx;

    int rows = 3;      // input batch
    int dim = 4;       // input/output dim
    int totalRows = 6; // physical output rows
    int offset = 2;

    // Input data
    List<float> inputData;
    inputData.setCount(rows * dim);
    for (int i = 0; i < rows * dim; i++)
        inputData[i] = (float)(i + 1);

    // Identity weight matrix [dim, dim]
    List<float> weights;
    weights.setCount(dim * dim);
    for (int i = 0; i < dim * dim; i++)
        weights[i] = (i / dim == i % dim) ? 1.0f : 0.0f;

    auto inputTensor =
        ctx->createTensor(ElementType::Float32, Shape(rows, dim), inputData, "OffsetIn");

    // Create LinearKernel with OffsetSink
    auto baseSink = bufferSink(ElementType::Float32);
    auto oSink = offsetSink(baseSink, /*dimIndex=*/0, constant((float)offset), totalRows);

    LinearKernel kernel(
        ctx,
        ElementType::Float32,
        ElementType::Float32,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        oSink,
        dim,
        dim,
        0,
        0,
        0,
        false);

    // Load identity weights
    WeightData weightData(weights);
    Shape wShape(dim, dim);
    auto wTensor = ctx->createTensor(ElementType::Float32, Shape(dim, dim), 0, nullptr, "OffsetW");
    // Transpose weights [N,K] -> [K,N] for GPU layout
    int perm[2] = {1, 0};
    ctx->blit(wTensor->getView(), weightData, wShape, makeConstArrayView(perm));
    kernel.weightsTensor = wTensor;

    // Allocate output and zero-initialize
    auto outputTensor =
        ctx->createTensor(ElementType::Float32, Shape(totalRows, dim), 0, nullptr, "OffsetOut");

    auto task = ctx->createTask();
    ctx->fill(task, outputTensor->getView(), 0.0f);
    queueExecuteCom(kernel, task, outputTensor->getView(), inputTensor->getView());
    task.execute();

    auto result = ctx->readTensorAsFloat(outputTensor->getView());
    if (result.getCount() != totalRows * dim)
    {
        printf(
            "  Size mismatch: got %lld, expected %d\n",
            (long long)result.getCount(),
            totalRows * dim);
        return SLANG_FAIL;
    }

    bool allMatch = true;
    for (int r = 0; r < totalRows; r++)
    {
        for (int c = 0; c < dim; c++)
        {
            int idx = r * dim + c;
            float expected = 0.0f;
            if (r >= offset && r < offset + rows)
            {
                // Identity linear: output == input
                int inIdx = (r - offset) * dim + c;
                expected = inputData[inIdx];
            }
            if (std::abs(result[idx] - expected) > 1e-5f)
            {
                if (allMatch)
                {
                    printf(
                        "  Mismatch at [%d,%d] (flat %d): got %f, expected %f\n",
                        r,
                        c,
                        idx,
                        result[idx],
                        expected);
                }
                allMatch = false;
            }
        }
    }
    if (!allMatch)
        return SLANG_FAIL;

    return SLANG_OK;
}

// Test: Linear with OffsetSink on dim 0 with a scaling weight (2x identity).
// Verifies the linear computation is correct AND the offset placement is right.
MLKL_TEST(OffsetSinkDim1)
{
    auto* ctx = testCtx->inferencingCtx;

    int rows = 4;
    int dim = 3;
    int totalRows = 8;
    int offset = 3;

    List<float> inputData;
    initRandom(inputData, rows * dim);

    // 2x identity weight
    List<float> weights;
    weights.setCount(dim * dim);
    for (int i = 0; i < dim * dim; i++)
        weights[i] = (i / dim == i % dim) ? 2.0f : 0.0f;

    auto inputTensor =
        ctx->createTensor(ElementType::Float32, Shape(rows, dim), inputData, "OffsetIn2");

    auto baseSink = bufferSink(ElementType::Float32);
    auto oSink = offsetSink(baseSink, /*dimIndex=*/0, constant((float)offset), totalRows);

    LinearKernel kernel(
        ctx,
        ElementType::Float32,
        ElementType::Float32,
        ExprImpl(ctx->getOrCreateBufferExprNode(0)),
        kernelOutput(),
        oSink,
        dim,
        dim,
        0,
        0,
        0,
        false);

    WeightData weightData(weights);
    auto wTensor = ctx->createTensor(ElementType::Float32, Shape(dim, dim), 0, nullptr, "OffsetW2");
    int perm[2] = {1, 0};
    ctx->blit(wTensor->getView(), weightData, Shape(dim, dim), makeConstArrayView(perm));
    kernel.weightsTensor = wTensor;

    auto outputTensor =
        ctx->createTensor(ElementType::Float32, Shape(totalRows, dim), 0, nullptr, "OffsetOut2");

    auto task = ctx->createTask();
    ctx->fill(task, outputTensor->getView(), 0.0f);
    queueExecuteCom(kernel, task, outputTensor->getView(), inputTensor->getView());
    task.execute();

    auto result = ctx->readTensorAsFloat(outputTensor->getView());
    bool allMatch = true;
    int errorCount = 0;
    for (int r = 0; r < totalRows; r++)
    {
        for (int c = 0; c < dim; c++)
        {
            int idx = r * dim + c;
            float expected = 0.0f;
            if (r >= offset && r < offset + rows)
            {
                int inIdx = (r - offset) * dim + c;
                expected = inputData[inIdx] * 2.0f;
            }
            if (std::abs(result[idx] - expected) > 1e-4f)
            {
                if (errorCount < 5)
                {
                    printf(
                        "  Mismatch at [%d,%d]: got %f, expected %f\n",
                        r,
                        c,
                        result[idx],
                        expected);
                }
                allMatch = false;
                errorCount++;
            }
        }
    }
    if (!allMatch)
    {
        printf("  Total mismatches: %d\n", errorCount);
        return SLANG_FAIL;
    }

    return SLANG_OK;
}
