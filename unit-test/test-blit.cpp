// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "half.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <cmath>

using namespace mlkl;
// CPU reference for blit with permutation
static void cpuBlit(
    const float* source,
    float* dest,
    const int* sourceShape,
    const int* destShape,
    const int* sourceOffset,
    const int* destOffset,
    const int* permutation,
    int rank)
{
    // Compute source strides
    int sourceStrides[8];
    int destStrides[8];
    sourceStrides[rank - 1] = 1;
    destStrides[rank - 1] = 1;
    for (int d = rank - 2; d >= 0; --d)
    {
        sourceStrides[d] = sourceStrides[d + 1] * sourceShape[d + 1];
        destStrides[d] = destStrides[d + 1] * destShape[d + 1];
    }

    // Compute total dest elements
    int destCount = 1;
    for (int d = 0; d < rank; ++d)
        destCount *= destShape[d];

    // For each destination element
    for (int tid = 0; tid < destCount; ++tid)
    {
        // Decompose tid into dest coords
        int coords[8];
        int remaining = tid;
        for (int d = rank - 1; d >= 0; --d)
        {
            int dim = destShape[d];
            coords[d] = (dim > 0) ? (remaining % dim) : 0;
            remaining = (dim > 0) ? (remaining / dim) : remaining;
        }

        // Check bounds and compute source coords
        bool inBounds = true;
        int srcCoords[8] = {};
        for (int d = 0; d < rank; ++d)
        {
            int logical = coords[d] - destOffset[d];
            int srcDim = permutation[d];
            int srcCoord = logical + sourceOffset[srcDim];
            if (logical < 0 || srcCoord < 0 || srcCoord >= sourceShape[srcDim])
            {
                inBounds = false;
                break;
            }
            srcCoords[srcDim] = srcCoord;
        }

        // Compute dest linear index
        int destIndex = 0;
        for (int d = 0; d < rank; ++d)
            destIndex += coords[d] * destStrides[d];

        float value = 0.0f;
        if (inBounds)
        {
            int srcIndex = 0;
            for (int d = 0; d < rank; ++d)
                srcIndex += srcCoords[d] * sourceStrides[d];
            value = source[srcIndex];
        }

        dest[destIndex] = value;
    }
}

// ============================================================================
// Test TensorView blit - simple copy (no permutation)
// ============================================================================
MLKL_TEST(BlitTensorViewSimple)
{
    auto* ctx = testCtx->inferencingCtx;

    Shape shape(2, 3, 4);
    int rank = shape.getRank();
    size_t count = shape.getElementCount();

    // Create source data
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 97) * 0.01f - 0.5f;

    // Create tensors
    auto srcTensor = ctx->createTensor(ElementType::Float32, shape, srcData, "blit_src");
    auto dstTensor = ctx->createTensor(ElementType::Float32, shape, 0, nullptr, "blit_dst");

    // Execute blit with identity permutation
    int zeros[8] = {};
    int perm[8] = {0, 1, 2, 0, 0, 0, 0, 0};
    int shapeArr[8] = {shape[0], shape[1], shape[2], 0, 0, 0, 0, 0};

    auto task = ctx->createTask();
    ctx->blit(
        task,
        dstTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        srcTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        shape,
        Slang::makeConstArrayView(perm, rank));
    task.execute();

    // Verify output matches input (simple copy)
    auto dstRaw = ctx->readBuffer<float>(dstTensor->getView());
    bool ok = dstRaw.getCount() == srcData.getCount();
    if (ok)
    {
        for (Index i = 0; i < srcData.getCount(); ++i)
        {
            if (fabsf(dstRaw[i] - srcData[i]) > 1e-5f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_tensorview_simple", ok);
    return SLANG_OK;
}

// ============================================================================
// Test TensorView blit - with permutation (transpose-like)
// ============================================================================
MLKL_TEST(BlitTensorViewPermute)
{
    auto* ctx = testCtx->inferencingCtx;

    int D0 = 2, D1 = 3, D2 = 4;
    Shape srcShape(D0, D1, D2);
    Shape dstShape(D2, D1, D0); // Permuted shape
    int rank = srcShape.getRank();
    size_t count = srcShape.getElementCount();

    // Create source data
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 73) * 0.02f - 0.3f;

    // CPU reference - permutation [2, 1, 0] swaps first and last dimension
    List<float> expected;
    expected.setCount((Index)count);
    int srcShapeArr[8] = {D0, D1, D2};
    int dstShapeArr[8] = {D2, D1, D0};
    int zeros[8] = {};
    int perm[8] = {2, 1, 0}; // Swap dims 0 and 2
    cpuBlit(
        srcData.getBuffer(),
        expected.getBuffer(),
        srcShapeArr,
        dstShapeArr,
        zeros,
        zeros,
        perm,
        rank);

    // Create tensors
    auto srcTensor = ctx->createTensor(ElementType::Float32, srcShape, srcData, "blit_src_perm");
    auto dstTensor = ctx->createTensor(ElementType::Float32, dstShape, 0, nullptr, "blit_dst_perm");

    // Execute blit with permutation
    auto task = ctx->createTask();
    ctx->blit(
        task,
        dstTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        srcTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        srcShape,
        Slang::makeConstArrayView(perm, rank));
    task.execute();

    // Verify
    auto dstRaw = ctx->readBuffer<float>(dstTensor->getView());
    bool ok = dstRaw.getCount() == expected.getCount();
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); ++i)
        {
            if (fabsf(dstRaw[i] - expected[i]) > 1e-5f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_tensorview_permute", ok);
    return SLANG_OK;
}

// ============================================================================
// Test TensorView blit - type conversion (float32 to float16)
// ============================================================================
MLKL_TEST(BlitTensorViewTypeConversion)
{
    auto* ctx = testCtx->inferencingCtx;

    Shape shape(4, 8, 16);
    int rank = shape.getRank();
    size_t count = shape.getElementCount();

    // Create source data (float32)
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 127) * 0.005f - 0.3f;

    // Create tensors
    auto srcTensor = ctx->createTensor(ElementType::Float32, shape, srcData, "blit_src_f32");
    auto dstTensor = ctx->createTensor(ElementType::Float16, shape, 0, nullptr, "blit_dst_f16");

    // Execute blit with identity permutation
    int zeros[8] = {};
    int perm[8] = {0, 1, 2};

    auto task = ctx->createTask();
    ctx->blit(
        task,
        dstTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        srcTensor->getView(),
        Slang::makeConstArrayView(zeros, rank),
        shape,
        Slang::makeConstArrayView(perm, rank));
    task.execute();

    // Verify (with tolerance for fp16 precision)
    auto dstRaw = ctx->readBuffer<uint16_t>(dstTensor->getView());
    bool ok = dstRaw.getCount() == srcData.getCount();
    if (ok)
    {
        for (Index i = 0; i < srcData.getCount(); ++i)
        {
            float actual = halfToFloat(dstRaw[i]);
            float expected = srcData[i];
            if (fabsf(actual - expected) > 1e-3f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_tensorview_type_conversion", ok);
    return SLANG_OK;
}

// ============================================================================
// Test WeightData blit - simple copy
// ============================================================================
MLKL_TEST(BlitWeightDataSimple)
{
    auto* ctx = testCtx->inferencingCtx;

    Shape shape(3, 4, 5);
    int rank = shape.getRank();
    size_t count = shape.getElementCount();
    size_t byteSize = count * sizeof(float);

    // Create source data
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 89) * 0.015f - 0.4f;

    // Create WeightData
    WeightData weightData(ElementType::Float32, srcData.getBuffer(), byteSize);

    // Identity permutation
    int perm[8] = {0, 1, 2};

    // Pre-allocate destination tensor
    auto resultTensor =
        ctx->createTensor(ElementType::Float32, shape, 0, nullptr, "blit_weight_simple");

    // Execute blit (same input/output shape with identity permutation)
    ctx->blit(resultTensor->getView(), weightData, shape, Slang::makeConstArrayView(perm, rank));

    // Verify
    auto resultRaw = ctx->readBuffer<float>(resultTensor->getView());
    bool ok = resultRaw.getCount() == srcData.getCount();
    if (ok)
    {
        for (Index i = 0; i < srcData.getCount(); ++i)
        {
            if (fabsf(resultRaw[i] - srcData[i]) > 1e-5f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_weightdata_simple", ok);
    return SLANG_OK;
}

// ============================================================================
// Test WeightData blit - with permutation
// ============================================================================
MLKL_TEST(BlitWeightDataPermute)
{
    auto* ctx = testCtx->inferencingCtx;

    int D0 = 3, D1 = 4, D2 = 5;
    Shape inputShape(D0, D1, D2);
    Shape outputShape(D2, D0, D1); // Permuted shape
    int rank = inputShape.getRank();
    size_t count = inputShape.getElementCount();
    size_t byteSize = count * sizeof(float);

    // Create source data
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 67) * 0.02f - 0.25f;

    // CPU reference - permutation [1, 2, 0] rotates dimensions
    // output[d0, d1, d2] = input[perm[0]=1 -> d1, perm[1]=2 -> d2, perm[2]=0 -> d0]
    List<float> expected;
    expected.setCount((Index)count);
    int srcShapeArr[8] = {D0, D1, D2};
    int dstShapeArr[8] = {D2, D0, D1};
    int zeros[8] = {};
    int perm[8] = {1, 2, 0};
    cpuBlit(
        srcData.getBuffer(),
        expected.getBuffer(),
        srcShapeArr,
        dstShapeArr,
        zeros,
        zeros,
        perm,
        rank);

    // Create WeightData
    WeightData weightData(ElementType::Float32, srcData.getBuffer(), byteSize);

    // Pre-allocate destination tensor
    auto resultTensor =
        ctx->createTensor(ElementType::Float32, outputShape, 0, nullptr, "blit_weight_permute");

    // Execute blit with permutation
    ctx->blit(
        resultTensor->getView(),
        weightData,
        inputShape,
        Slang::makeConstArrayView(perm, rank));

    // Verify
    auto resultRaw = ctx->readBuffer<float>(resultTensor->getView());
    bool ok = resultRaw.getCount() == expected.getCount();
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); ++i)
        {
            if (fabsf(resultRaw[i] - expected[i]) > 1e-5f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_weightdata_permute", ok);
    return SLANG_OK;
}

// ============================================================================
// Test WeightData blit - 4D tensor with permutation (typical for conv weights)
// ============================================================================
MLKL_TEST(BlitWeightData4D)
{
    auto* ctx = testCtx->inferencingCtx;

    // Typical conv weight layout conversion: OIHW -> HWIO
    int O = 8, I = 4, H = 3, W = 3;
    Shape inputShape(O, I, H, W);
    Shape outputShape(H, W, I, O);
    int rank = 4;
    size_t count = inputShape.getElementCount();
    size_t byteSize = count * sizeof(float);

    // Create source data
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 101) * 0.01f - 0.5f;

    // CPU reference - permutation [2, 3, 1, 0] converts OIHW -> HWIO
    List<float> expected;
    expected.setCount((Index)count);
    int srcShapeArr[8] = {O, I, H, W};
    int dstShapeArr[8] = {H, W, I, O};
    int zeros[8] = {};
    int perm[8] = {2, 3, 1, 0};
    cpuBlit(
        srcData.getBuffer(),
        expected.getBuffer(),
        srcShapeArr,
        dstShapeArr,
        zeros,
        zeros,
        perm,
        rank);

    // Create WeightData
    WeightData weightData(ElementType::Float32, srcData.getBuffer(), byteSize);

    // Pre-allocate destination tensor
    auto resultTensor =
        ctx->createTensor(ElementType::Float32, outputShape, 0, nullptr, "blit_weight_4d");

    // Execute blit with permutation
    ctx->blit(
        resultTensor->getView(),
        weightData,
        inputShape,
        Slang::makeConstArrayView(perm, rank));

    // Verify
    auto resultRaw = ctx->readBuffer<float>(resultTensor->getView());
    bool ok = resultRaw.getCount() == expected.getCount();
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); ++i)
        {
            if (fabsf(resultRaw[i] - expected[i]) > 1e-5f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_weightdata_4d", ok);
    return SLANG_OK;
}

// ============================================================================
// Test WeightData blit - with type conversion (F32 source to F16 dest)
// ============================================================================
MLKL_TEST(BlitWeightDataTypeConversion)
{
    auto* ctx = testCtx->inferencingCtx;

    // Test 2D transpose with type conversion (like linear weights)
    int N = 64, K = 128;
    Shape inputShape(N, K);
    Shape outputShape(K, N);
    int rank = 2;
    size_t count = inputShape.getElementCount();
    size_t byteSize = count * sizeof(float);

    // Create source data (float32)
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 113) * 0.005f - 0.25f;

    // CPU reference - transpose permutation [1, 0]
    List<float> expected;
    expected.setCount((Index)count);
    int srcShapeArr[8] = {N, K};
    int dstShapeArr[8] = {K, N};
    int zeros[8] = {};
    int perm[8] = {1, 0};
    cpuBlit(
        srcData.getBuffer(),
        expected.getBuffer(),
        srcShapeArr,
        dstShapeArr,
        zeros,
        zeros,
        perm,
        rank);

    // Create WeightData (float32)
    WeightData weightData(ElementType::Float32, srcData.getBuffer(), byteSize);

    // Pre-allocate destination tensor with float16 (type conversion!)
    auto resultTensor =
        ctx->createTensor(ElementType::Float16, outputShape, 0, nullptr, "blit_weight_typeconv");

    // Execute blit with transpose + type conversion in one GPU dispatch
    ctx->blit(
        resultTensor->getView(),
        weightData,
        inputShape,
        Slang::makeConstArrayView(perm, rank));

    // Verify (with tolerance for fp16 precision)
    auto resultRaw = ctx->readBuffer<uint16_t>(resultTensor->getView());
    bool ok = resultRaw.getCount() == expected.getCount();
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); ++i)
        {
            float actual = halfToFloat(resultRaw[i]);
            if (fabsf(actual - expected[i]) > 1e-3f)
            {
                ok = false;
                break;
            }
        }
    }

    TEST_CHECK("blit_weightdata_type_conversion", ok);
    return SLANG_OK;
}

// ============================================================================
// Test blit sub-region copy with non-zero source offset
// ============================================================================
// Regression test for a bug where the blit bounds check used sourceSize (copy
// size) instead of the actual source tensor shape. When copying from a source
// with a non-zero offset, elements near the end of the copy region were
// incorrectly marked out-of-bounds and written as zero.
//
// Scenario: source [1, 10, 4], copy 7 rows starting at srcOffset row 3
//           into dest [1, 7, 4]. All 7 rows should be copied correctly.
MLKL_TEST(BlitSubRegionWithOffset)
{
    auto* ctx = testCtx->inferencingCtx;

    int B = 1, srcRows = 10, dstRows = 7, cols = 4;
    int srcOffset = 3; // start copying from row 3

    // Source: fill with known pattern
    int srcCount = B * srcRows * cols;
    List<float> srcData;
    srcData.setCount(srcCount);
    for (int i = 0; i < srcCount; i++)
        srcData[i] = (float)(i + 1);

    // Expected: rows [3..9] of source, which is 7 rows
    int dstCount = B * dstRows * cols;
    List<float> expected;
    expected.setCount(dstCount);
    for (int r = 0; r < dstRows; r++)
    {
        for (int c = 0; c < cols; c++)
        {
            int srcIdx = (r + srcOffset) * cols + c;
            int dstIdx = r * cols + c;
            expected[dstIdx] = srcData[srcIdx];
        }
    }

    auto srcTensor = ctx->createTensor(
        ElementType::Float32,
        Shape(B, srcRows, cols),
        srcData,
        "blit_offset_src");
    auto dstTensor = ctx->createTensor(
        ElementType::Float32,
        Shape(B, dstRows, cols),
        0,
        nullptr,
        "blit_offset_dst");

    int srcOff[3] = {0, srcOffset, 0};
    int dstOff[3] = {0, 0, 0};

    auto task = ctx->createTask();
    ctx->blit(
        task,
        dstTensor->getView(),
        Slang::makeConstArrayView(dstOff, 3),
        srcTensor->getView(),
        Slang::makeConstArrayView(srcOff, 3),
        Shape(B, dstRows, cols),       // copy size
        Slang::ConstArrayView<int>()); // no permutation
    task.execute();

    auto result = ctx->readBuffer<float>(dstTensor->getView());
    bool ok = result.getCount() == expected.getCount();
    int errorCount = 0;
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); i++)
        {
            if (fabsf(result[i] - expected[i]) > 1e-5f)
            {
                if (errorCount < 5)
                {
                    printf(
                        "  Mismatch at %lld: got %f, expected %f\n",
                        (long long)i,
                        result[i],
                        expected[i]);
                }
                ok = false;
                errorCount++;
            }
        }
    }

    TEST_CHECK("blit_subregion_with_offset", ok);
    return SLANG_OK;
}

// ============================================================================
// Test blit sub-region: copy from middle of a large tensor (rank 4)
// ============================================================================
// Tests the scenario from the Flux2 denoiser: extracting the img portion from
// a combined [B, H, totalSeq, headDim] tensor at a sequence offset.
// Source: [1, 2, 8, 4], copy 5 elements from dim 2 starting at offset 3
// Dest:   [1, 2, 5, 4]
MLKL_TEST(BlitSubRegionRank4)
{
    auto* ctx = testCtx->inferencingCtx;

    int B = 1, H = 2, totalSeq = 8, headDim = 4;
    int txtSeq = 3, imgSeq = 5;

    int srcCount = B * H * totalSeq * headDim;
    List<float> srcData;
    srcData.setCount(srcCount);
    for (int i = 0; i < srcCount; i++)
        srcData[i] = (float)(i + 1);

    // Expected: for each (b, h), take rows [3..7] of the [8, 4] sub-matrix
    int dstCount = B * H * imgSeq * headDim;
    List<float> expected;
    expected.setCount(dstCount);
    for (int b = 0; b < B; b++)
    {
        for (int h = 0; h < H; h++)
        {
            for (int s = 0; s < imgSeq; s++)
            {
                for (int d = 0; d < headDim; d++)
                {
                    int srcIdx = b * H * totalSeq * headDim + h * totalSeq * headDim +
                                 (s + txtSeq) * headDim + d;
                    int dstIdx = b * H * imgSeq * headDim + h * imgSeq * headDim + s * headDim + d;
                    expected[dstIdx] = srcData[srcIdx];
                }
            }
        }
    }

    auto srcTensor = ctx->createTensor(
        ElementType::Float32,
        Shape(B, H, totalSeq, headDim),
        srcData,
        "blit_r4_src");
    auto dstTensor = ctx->createTensor(
        ElementType::Float32,
        Shape(B, H, imgSeq, headDim),
        0,
        nullptr,
        "blit_r4_dst");

    int srcOff[4] = {0, 0, txtSeq, 0};
    int dstOff[4] = {0, 0, 0, 0};

    auto task = ctx->createTask();
    ctx->blit(
        task,
        dstTensor->getView(),
        Slang::makeConstArrayView(dstOff, 4),
        srcTensor->getView(),
        Slang::makeConstArrayView(srcOff, 4),
        Shape(B, H, imgSeq, headDim),
        Slang::ConstArrayView<int>());
    task.execute();

    auto result = ctx->readBuffer<float>(dstTensor->getView());
    bool ok = result.getCount() == expected.getCount();
    int errorCount = 0;
    if (ok)
    {
        for (Index i = 0; i < expected.getCount(); i++)
        {
            if (fabsf(result[i] - expected[i]) > 1e-5f)
            {
                if (errorCount < 5)
                {
                    printf(
                        "  Mismatch at %lld: got %f, expected %f\n",
                        (long long)i,
                        result[i],
                        expected[i]);
                }
                ok = false;
                errorCount++;
            }
        }
    }

    TEST_CHECK("blit_subregion_rank4", ok);
    return SLANG_OK;
}
