// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-basic.h"
#include "core/slang-io.h"
#include "core/slang-string-util.h"

#include <mlkl/mlkl-com.h>

using namespace Slang;

// ============================================================================
// Test Utilities
// ============================================================================
// Common utilities for testing across all examples.

// Search for a test file in common locations (current dir, parent dirs, etc.)
// Returns empty string if not found.
String getTestFilePath(String subpath);

// Load binary tensor data (float32) from file
SlangResult loadBinaryTensor(const String& path, List<float>& outData);

// Check if two float arrays are approximately equal (element-wise).
// rtol: relative tolerance
// atol: absolute tolerance
// Returns true if all elements satisfy: |actual - expected| <= atol + rtol * |expected|
bool checkApproxEqual(
    const List<float>& actual,
    const List<float>& expected,
    float rtol = 1e-3f,
    float atol = 1e-5f);

// Combined similarity check using cosine similarity, normalized MSE, and max absolute difference.
// More resilient than per-element tolerance for deep network outputs where a small fraction
// of elements may exceed tight thresholds (e.g. saturation boundaries in VAE decoders).
//
// Metrics:
//   cosineSim  = dot(a,b) / (|a| * |b|)          — directional agreement (1.0 = perfect)
//   nmse       = mean((a-b)^2) / mean(b^2)        — normalized mean squared error (0.0 = perfect)
//   maxAbsDiff = max(|a-b|)                        — worst-case single-element error
//
// label: optional name for the tensor/layer being checked (printed in diagnostics).
// Returns true if all three metrics are within the given thresholds.
// Always prints the metrics; marks failures with FAIL.
bool checkTensorMatch(
    const List<float>& actual,
    const List<float>& expected,
    double cosineThreshold = 0.9999,
    double nmseThreshold = 1e-4,
    float maxAbsDiffThreshold = 0.5f,
    const char* label = nullptr);

struct ImageChannelStats
{
    double mean = 0.0;
    double min = 0.0;
    double max = 0.0;
    double stddev = 0.0;
};

struct ImageStats
{
    ImageChannelStats channels[3];

    bool checkForMatch(
        const ImageStats& expected,
        double tolMean,
        double tolMinMax,
        double tolStd) const;
};

void computeImageStatsFromFloat(
    const List<float>& imageData,
    int width,
    int height,
    int channels,
    ImageStats& outStats);

// Convert float data to the specified element type (FP16, Int32, etc.).
// Returns raw bytes in target format.
namespace mlkl
{
List<uint8_t> convertFloatData(
    const float* data, size_t count, ElementType targetType);

inline List<uint8_t> convertFloatData(
    const List<float>& data, ElementType targetType)
{
    return convertFloatData(data.getBuffer(), data.getCount(), targetType);
}
} // namespace mlkl
