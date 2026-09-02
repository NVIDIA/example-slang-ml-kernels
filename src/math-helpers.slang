// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

[ForceInline]
vector<T.UnpackedType, 4> unpackToVec4<T : ITensorElement>(vector<T, 4> packed)
{
    return vector<T.UnpackedType, 4>(packed[0].unpack(), packed[1].unpack(), packed[2].unpack(), packed[3].unpack());
}

// Float specialization: avoid lane-extract + unpack overhead.
[ForceInline]
float4 unpackToVec4(float4 packed) { return packed; }

[ForceInline]
vector<T.UnpackedType, 4> dot4_to_vec4<T : ITensorElement>(
    vector<T.UnpackedType, 4> inV,
    vector<T.UnpackedType, 4> w0,
    vector<T.UnpackedType, 4> w1,
    vector<T.UnpackedType, 4> w2,
    vector<T.UnpackedType, 4> w3)
{
    // For each output lane o in ocVec, we compute:
    //   dot(inV, w[o]) where both are 4-lane vectors over the input-channel lanes.
    return vector<T.UnpackedType, 4>(
        T.UnpackedType.dot(inV, w0),
        T.UnpackedType.dot(inV, w1),
        T.UnpackedType.dot(inV, w2),
        T.UnpackedType.dot(inV, w3));
}

// Fast division helper.
uint fastdiv(uint n, uint mp, uint L)
{
    uint64_t prod = (uint64_t)n * (uint64_t)mp;
    uint msbs = (uint)(prod >> 32);
    return (msbs + n) >> L;
}
