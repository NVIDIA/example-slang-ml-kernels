// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "half.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <cmath>

using namespace mlkl;
MLKL_TEST(CopyTensor)
{
    auto* ctx = testCtx->inferencingCtx;

    Shape shape(2, 3, 4, 5);
    size_t count = shape.getElementCount();
    List<float> srcData;
    srcData.setCount((Index)count);
    for (Index i = 0; i < srcData.getCount(); ++i)
        srcData[i] = (float)(i % 97) * 0.01f - 0.5f;

    auto srcTensor = ctx->createTensor(ElementType::Float32, shape, srcData, "copy_src_f32");
    auto dstTensor = ctx->createTensor(ElementType::Float16, shape, 0, nullptr, "copy_dst_f16");

    auto task = ctx->createTask();
    ctx->copyTensor(task, dstTensor->getView(), srcTensor->getView());
    task.execute();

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

    TEST_CHECK("copy_tensor_f32_to_f16", ok);
    return SLANG_OK;
}
