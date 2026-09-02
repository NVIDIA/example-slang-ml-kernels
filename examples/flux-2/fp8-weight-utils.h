// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

using namespace mlkl;

// ============================================================================
// Weight precision selection
// ============================================================================

enum class WeightPrecision
{
    Auto, // Try FP8 first, fall back to BF16
    FP8,  // FP8 weights only
    BF16, // BF16 weights only
};

// ============================================================================
// FP8 weight utility helpers (public API)
// ============================================================================

inline bool isFp8ElementType(ElementType type)
{
    return type == ElementType::FloatE4M3 || type == ElementType::FloatE5M2;
}

/// Determine the element type of a named weight tensor in a weight file.
/// Returns @p fallback if the tensor is not found.
inline ElementType getWeightElementType(
    const WeightFile& file,
    const char* weightName,
    ElementType fallback)
{
    WeightInfo info;
    if (file.getWeightInfo(weightName, &info))
        return info.elementType;
    return fallback;
}
