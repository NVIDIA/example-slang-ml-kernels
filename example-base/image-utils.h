// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-list.h"

#include <cstdint>

// Resize an RGBA8 image using bilinear interpolation.
// srcRGBA: source pixels (srcW * srcH * 4 bytes)
// dstRGBA: output pixels (dstW * dstH * 4 bytes, resized to fit)
void resizeImageBilinear(
    const uint8_t* srcRGBA,
    int srcW,
    int srcH,
    Slang::List<uint8_t>& dstRGBA,
    int dstW,
    int dstH);

// Resize an RGB float image using bilinear interpolation.
// srcRGB: source pixels as uint8 RGB (srcW * srcH * 3 bytes)
// dstRGB: output pixels as float RGB [0,1] (dstW * dstH * 3 floats)
void resizeImageBilinearToFloat(
    const uint8_t* srcRGB,
    int srcW,
    int srcH,
    Slang::List<float>& dstRGB,
    int dstW,
    int dstH);
