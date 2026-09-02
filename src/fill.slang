// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// ============================================================================
// Fill kernel: writes a constant value to every element of a buffer
// ============================================================================

struct FillParams<T : ITensorElement>
{
    T* output;
    uint elementCount;
    float fillValue;
}

[numthreads(256, 1, 1)]
void fillKernel<T : ITensorElement>(
    ConstantBuffer<FillParams<T>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    if (tid >= params.elementCount)
        return;
    params.output[tid] = T.pack(T.UnpackedType.fromFloat(params.fillValue));
}

// ============================================================================
// Fill random kernel: generates Gaussian noise on GPU
// Uses PCG hash for uniform random, Box-Muller for Gaussian transform.
// ============================================================================

struct FillRandomParams<T : ITensorElement>
{
    T* output;
    uint elementCount;
    uint seed;
    float mean;
    float stddev;
}

// PCG hash: high quality 32-bit hash from a 32-bit input
uint pcgHash(uint input)
{
    uint state = input * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Convert a 32-bit hash to a float in (0, 1)
float hashToFloat(uint h)
{
    return float(h >> 1) / float(0x7FFFFFFFu) + 0.5f / float(0x7FFFFFFFu);
}

[numthreads(256, 1, 1)]
void fillRandomKernel<T : ITensorElement>(
    ConstantBuffer<FillRandomParams<T>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    // Each thread generates one Gaussian sample using Box-Muller.
    // We use two independent hash streams seeded by (tid, seed).
    if (tid >= params.elementCount)
        return;

    uint h1 = pcgHash(tid ^ (params.seed * 1664525u + 1013904223u));
    uint h2 = pcgHash(h1 ^ (params.seed + 0x9E3779B9u));

    float u1 = hashToFloat(h1);
    float u2 = hashToFloat(h2);

    // Box-Muller transform
    float r = sqrt(-2.0f * log(u1));
    float theta = 2.0f * 3.14159265358979f * u2;
    float z = r * cos(theta);

    float value = params.mean + params.stddev * z;
    params.output[tid] = T.pack(T.UnpackedType.fromFloat(value));
}
