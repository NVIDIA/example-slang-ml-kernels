// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "image-utils.h"

using Slang::Index;
using Slang::List;

static inline float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int mini(int a, int b)
{
    return a < b ? a : b;
}

static inline void sampleBilinearRGBA(
    const uint8_t* src,
    int srcW,
    int srcH,
    float sx,
    float sy,
    uint8_t* out)
{
    sx = clampf(sx, 0.0f, (float)(srcW - 1) - 0.001f);
    sy = clampf(sy, 0.0f, (float)(srcH - 1) - 0.001f);

    int x0 = (int)sx;
    int y0 = (int)sy;
    int x1 = mini(x0 + 1, srcW - 1);
    int y1 = mini(y0 + 1, srcH - 1);
    float fx = sx - x0;
    float fy = sy - y0;

    for (int c = 0; c < 4; c++)
    {
        float v00 = src[((size_t)y0 * srcW + x0) * 4 + c];
        float v10 = src[((size_t)y0 * srcW + x1) * 4 + c];
        float v01 = src[((size_t)y1 * srcW + x0) * 4 + c];
        float v11 = src[((size_t)y1 * srcW + x1) * 4 + c];
        float v = v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) +
                  v01 * (1 - fx) * fy + v11 * fx * fy;
        out[c] = (uint8_t)(v + 0.5f);
    }
}

void resizeImageBilinear(
    const uint8_t* srcRGBA,
    int srcW,
    int srcH,
    List<uint8_t>& dstRGBA,
    int dstW,
    int dstH)
{
    dstRGBA.setCount((Index)dstW * dstH * 4);
    float scaleX = (float)srcW / (float)dstW;
    float scaleY = (float)srcH / (float)dstH;

    for (int y = 0; y < dstH; y++)
    {
        float sy = ((float)y + 0.5f) * scaleY - 0.5f;
        for (int x = 0; x < dstW; x++)
        {
            float sx = ((float)x + 0.5f) * scaleX - 0.5f;
            sampleBilinearRGBA(
                srcRGBA, srcW, srcH, sx, sy, &dstRGBA[((Index)y * dstW + x) * 4]);
        }
    }
}

void resizeImageBilinearToFloat(
    const uint8_t* srcRGB,
    int srcW,
    int srcH,
    List<float>& dstRGB,
    int dstW,
    int dstH)
{
    dstRGB.setCount((Index)dstW * dstH * 3);
    float scaleX = (float)srcW / (float)dstW;
    float scaleY = (float)srcH / (float)dstH;

    for (int y = 0; y < dstH; y++)
    {
        float sy = ((float)y + 0.5f) * scaleY - 0.5f;
        sy = clampf(sy, 0.0f, (float)(srcH - 1) - 0.001f);
        int y0 = (int)sy;
        int y1 = mini(y0 + 1, srcH - 1);
        float fy = sy - y0;

        for (int x = 0; x < dstW; x++)
        {
            float sx = ((float)x + 0.5f) * scaleX - 0.5f;
            sx = clampf(sx, 0.0f, (float)(srcW - 1) - 0.001f);
            int x0 = (int)sx;
            int x1 = mini(x0 + 1, srcW - 1);
            float fx = sx - x0;

            for (int c = 0; c < 3; c++)
            {
                float v00 = srcRGB[((size_t)y0 * srcW + x0) * 3 + c];
                float v10 = srcRGB[((size_t)y0 * srcW + x1) * 3 + c];
                float v01 = srcRGB[((size_t)y1 * srcW + x0) * 3 + c];
                float v11 = srcRGB[((size_t)y1 * srcW + x1) * 3 + c];
                float v = v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) +
                          v01 * (1 - fx) * fy + v11 * fx * fy;
                dstRGB[((Index)y * dstW + x) * 3 + c] = v / 255.0f;
            }
        }
    }
}
