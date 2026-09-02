// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "test-utils.h"
#include "half.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

// Search prefixes to try when looking for test files
static const char* kSearchPrefixes[] = {
    "",
    "../",
    "../../",
    "../../../",
};

String getTestFilePath(String subpath)
{
    for (const char* prefix : kSearchPrefixes)
    {
        String fullPath = String(prefix) + subpath;
        if (File::exists(fullPath))
        {
            return fullPath;
        }
    }

    // Not found - return empty string
    return String();
}

SlangResult loadBinaryTensor(const String& path, List<float>& outData)
{
    List<uint8_t> bytes;
    SLANG_RETURN_ON_FAIL(File::readAllBytes(path, bytes));

    size_t numFloats = bytes.getCount() / sizeof(float);
    outData.setCount(numFloats);
    memcpy(outData.getBuffer(), bytes.getBuffer(), bytes.getCount());

    return SLANG_OK;
}

bool checkApproxEqual(
    const List<float>& actual,
    const List<float>& expected,
    float rtol,
    float atol)
{
    if (actual.getCount() != expected.getCount())
    {
        printf(
            "Size mismatch: got %lld, expected %lld\n",
            (long long)actual.getCount(),
            (long long)expected.getCount());
        return false;
    }

    int errorCount = 0;
    for (Index i = 0; i < actual.getCount(); i++)
    {
        float a = actual[i];
        float e = expected[i];
        if (!std::isfinite(a) || !std::isfinite(e))
        {
            if (errorCount < 10)
            {
                printf(
                    "Non-finite at %lld: got %f, expected %f\n",
                    (long long)i,
                    a,
                    e);
            }
            errorCount++;
            continue;
        }

        float diff = std::abs(a - e);
        float threshold = atol + rtol * std::abs(e);
        if (diff > threshold)
        {
            if (errorCount < 10)
            {
                printf(
                    "Mismatch at %lld: got %f, expected %f (diff=%f, threshold=%f)\n",
                    (long long)i,
                    actual[i],
                    expected[i],
                    diff,
                    threshold);
            }
            errorCount++;
        }
    }

    if (errorCount > 0)
    {
        printf("Total errors: %d / %lld\n", errorCount, (long long)actual.getCount());
        return false;
    }
    return true;
}

bool checkTensorMatch(
    const List<float>& actual,
    const List<float>& expected,
    double cosineThreshold,
    double nmseThreshold,
    float maxAbsDiffThreshold,
    const char* label)
{
    const char* prefix = label ? label : "tensor";

    if (actual.getCount() != expected.getCount())
    {
        printf(
            "  %s: size mismatch: got %lld, expected %lld\n",
            prefix,
            (long long)actual.getCount(),
            (long long)expected.getCount());
        return false;
    }

    Index n = actual.getCount();
    if (n == 0)
        return true;

    // Check for non-finite values first
    int nonFiniteCount = 0;
    for (Index i = 0; i < n; i++)
    {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
        {
            if (nonFiniteCount < 10)
            {
                printf(
                    "  %s: non-finite at %lld: got %f, expected %f\n",
                    prefix,
                    (long long)i,
                    actual[i],
                    expected[i]);
            }
            nonFiniteCount++;
        }
    }
    if (nonFiniteCount > 0)
    {
        printf("  %s: FAIL - %d / %lld non-finite values\n", prefix, nonFiniteCount, (long long)n);
        return false;
    }

    // Compute metrics
    double dotAB = 0.0, normA2 = 0.0, normB2 = 0.0;
    double sumSqDiff = 0.0;
    float maxAbsDiff = 0.0f;

    for (Index i = 0; i < n; i++)
    {
        double a = (double)actual[i];
        double b = (double)expected[i];
        double d = a - b;

        dotAB += a * b;
        normA2 += a * a;
        normB2 += b * b;
        sumSqDiff += d * d;

        float absDiff = std::abs(actual[i] - expected[i]);
        if (absDiff > maxAbsDiff)
            maxAbsDiff = absDiff;
    }

    double normA = std::sqrt(normA2);
    double normB = std::sqrt(normB2);
    double cosineSim = (normA > 0.0 && normB > 0.0) ? (dotAB / (normA * normB)) : 0.0;
    double nmse = (normB2 > 0.0) ? (sumSqDiff / normB2) : 0.0;

    bool cosineOk = cosineSim >= cosineThreshold;
    bool nmseOk = nmse <= nmseThreshold;
    bool maxDiffOk = maxAbsDiff <= maxAbsDiffThreshold;
    bool pass = cosineOk && nmseOk && maxDiffOk;

    printf(
        "  %s: cosine=%.6f %s  nmse=%.2e %s  maxdiff=%.4f %s\n",
        prefix,
        cosineSim,
        cosineOk ? "ok" : "FAIL",
        nmse,
        nmseOk ? "ok" : "FAIL",
        maxAbsDiff,
        maxDiffOk ? "ok" : "FAIL");

    return pass;
}

bool ImageStats::checkForMatch(
    const ImageStats& expected,
    double tolMean,
    double tolMinMax,
    double tolStd) const
{
    for (int c = 0; c < 3; ++c)
    {
        double diffMean = std::abs(channels[c].mean - expected.channels[c].mean);
        double diffMin = std::abs(channels[c].min - expected.channels[c].min);
        double diffMax = std::abs(channels[c].max - expected.channels[c].max);
        double diffStd = std::abs(channels[c].stddev - expected.channels[c].stddev);
        if (diffMean > tolMean || diffMin > tolMinMax || diffMax > tolMinMax || diffStd > tolStd)
            return false;
    }
    return true;
}

void computeImageStatsFromFloat(
    const List<float>& imageData,
    int width,
    int height,
    int channels,
    ImageStats& outStats)
{
    const int pixelCount = width * height;
    for (int c = 0; c < 3; ++c)
    {
        outStats.channels[c].min = 1.0;
        outStats.channels[c].max = 0.0;
        double sum = 0.0;
        double sumSq = 0.0;
        for (int i = c; i < imageData.getCount(); i += channels)
        {
            float v = imageData[i];
            if (v < -1.0f) v = -1.0f;
            if (v > 1.0f) v = 1.0f;
            v = (v + 1.0f) * 0.5f;
            uint8_t q = static_cast<uint8_t>(v * 255.0f);
            double qf = double(q) / 255.0;
            sum += qf;
            sumSq += qf * qf;
            outStats.channels[c].min = std::min(outStats.channels[c].min, qf);
            outStats.channels[c].max = std::max(outStats.channels[c].max, qf);
        }
        outStats.channels[c].mean = sum / pixelCount;
        double variance = sumSq / pixelCount - outStats.channels[c].mean * outStats.channels[c].mean;
        outStats.channels[c].stddev = std::sqrt(std::max(0.0, variance));
    }
}

// ============================================================================
// Float data conversion
// ============================================================================

namespace mlkl
{
List<uint8_t> convertFloatData(const float* data, size_t count, ElementType targetType)
{
    List<uint8_t> result;
    size_t elementSize = getElementTypeSize(targetType);
    result.setCount(count * elementSize);

    switch (targetType)
    {
    case ElementType::Float32:
        memcpy(result.getBuffer(), data, count * sizeof(float));
        break;
    case ElementType::Float16:
    {
        uint16_t* dst = (uint16_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = floatToHalf(data[i]);
        break;
    }
    case ElementType::BFloat16:
    {
        uint16_t* dst = (uint16_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = floatToBFloat16(data[i]);
        break;
    }
    case ElementType::Int8:
    {
        int8_t* dst = (int8_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (int8_t)data[i];
        break;
    }
    case ElementType::Int16:
    {
        int16_t* dst = (int16_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (int16_t)data[i];
        break;
    }
    case ElementType::Int32:
    {
        int32_t* dst = (int32_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (int32_t)data[i];
        break;
    }
    case ElementType::UInt8:
    {
        uint8_t* dst = (uint8_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (uint8_t)data[i];
        break;
    }
    case ElementType::UInt16:
    {
        uint16_t* dst = (uint16_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (uint16_t)data[i];
        break;
    }
    case ElementType::UInt32:
    {
        uint32_t* dst = (uint32_t*)result.getBuffer();
        for (size_t i = 0; i < count; i++)
            dst[i] = (uint32_t)data[i];
        break;
    }
    default:
        throw std::runtime_error("convertFloatData: Unsupported target element type");
    }
    return result;
}
} // namespace mlkl
