// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// One-time device probe for subgroup/wave size.
//
// We dispatch 256 threads; lane 0 writes WaveGetLaneCount().
// This provides a runtime query that works across backends without native-handle plumbing.

struct ProbeWaveSizeParams
{
    uint* out; // out[0] = waveSize (lane count)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[numthreads(256, 1, 1)]
void probeWaveSize(
    ConstantBuffer<ProbeWaveSizeParams, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID)
{
    if (groupThreadID.x == 0)
    {
        params.out[0] = (uint)WaveGetLaneCount();
    }
}

