// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// =============================================================================
// Reduction Layout Interface
// Abstracts coordinate computation for different reduction patterns.
// Each layout is specialized at compile time - zero runtime overhead.
// =============================================================================

interface IReductionLayout
{
    // Get the coordinate that depends only on groupIdx
    uint4 getGroupCoord(uint groupIdx);

    // Get the full coordinate for a given elementIdx
    uint4 getElementCoord(uint4 groupCoord, uint elementIdx);
    
    // Get the number of elements to reduce per group
    uint getElementsPerGroup();
}

// =============================================================================
// Layout: Reduce last dimension of a 2D tensor
// Input shape: [numRows, numCols]
// Groups: numRows, Elements per group: numCols
// =============================================================================
struct LastDimLayout : IReductionLayout
{
    uint numRows;
    uint numCols;
    
    uint4 getGroupCoord(uint groupIdx)
    {
        return uint4(groupIdx, 0, 0, 0);
    }

    uint4 getElementCoord(uint4 groupCoord, uint elementIdx)
    {
        return uint4(groupCoord.x, elementIdx, 0, 0);
    }
    
    uint getElementsPerGroup()
    {
        return numCols;
    }
}

// =============================================================================
// Layout: GroupNorm with NHWC tensor
// Reduces over (H, W, channelsPerGroup) for each (batch, group)
// =============================================================================
struct GroupNormLayout : IReductionLayout
{
    uint batchSize;
    uint height;
    uint width;
    uint numGroups;
    uint channelsPerGroup;
    uint numGroupsMp;
    uint numGroupsL;
    uint channelsPerGroupMp;
    uint channelsPerGroupL;
    uint widthMp;
    uint widthL;
    
    uint4 getGroupCoord(uint groupIdx)
    {
        uint batchIdx = fastdiv(groupIdx, numGroupsMp, numGroupsL);
        uint groupNum = groupIdx - batchIdx * numGroups;
        uint groupChannelStart = groupNum * channelsPerGroup;

        return uint4(batchIdx, 0, 0, groupChannelStart);
    }

    uint4 getElementCoord(uint4 groupCoord, uint elementIdx)
    {
        uint spatialIdx = fastdiv(elementIdx, channelsPerGroupMp, channelsPerGroupL);
        uint localChannel = elementIdx - spatialIdx * channelsPerGroup;
        uint globalChannel = groupCoord.w + localChannel;

        uint h = fastdiv(spatialIdx, widthMp, widthL);
        uint w = spatialIdx - h * width;

        return uint4(groupCoord.x, h, w, globalChannel);
    }
    
    uint getElementsPerGroup()
    {
        return height * width * channelsPerGroup;
    }
}

// =============================================================================
// Layout: General axis reduction for up to 4D tensor
// Reduces over a single specified axis
// =============================================================================
struct AxisLayout : IReductionLayout
{
    uint shape[4];
    uint shapeMp[4];
    uint shapeL[4];
    uint rank;  // Number of dimensions (1-4)
    uint axis;
    uint elementsPerGroup;
    
    uint4 getGroupCoord(uint groupIdx)
    {
        uint coord[4] = {0, 0, 0, 0};
        
        // Decode groupIdx to non-reduced dimensions
        uint remaining = groupIdx;
        for (int d = int(rank) - 1; d >= 0; d--)
        {
            if (uint(d) != axis)
            {
                uint dim = shape[d];
                uint q = fastdiv(remaining, shapeMp[d], shapeL[d]);
                coord[d] = remaining - q * dim;
                remaining = q;
            }
        }
        
        return uint4(coord[0], coord[1], coord[2], coord[3]);
    }

    uint4 getElementCoord(uint4 groupCoord, uint elementIdx)
    {
        uint4 coord = groupCoord;
        coord[axis] = elementIdx;
        return coord;
    }
    
    uint getElementsPerGroup()
    {
        return elementsPerGroup;
    }
}

// =============================================================================
// Generic Reduction Kernel
// Works with any layout that implements IReductionLayout
// =============================================================================
struct ReductionParams<T : ITensorElement, TInput : IExpr<T>, TLayout : IReductionLayout>
{
    TInput input;
    TLayout layout;
    uint numGroups;
    float* stats;  // Output: [numGroups * 2] = [sum0, sumSq0, sum1, sumSq1, ...]
}

// Dispatch: numGroups thread groups
[numthreads(256, 1, 1)]
void reduce<T : ITensorElement, TInput : IExpr<T>, TLayout : IReductionLayout>(
    ConstantBuffer<ReductionParams<T, TInput, TLayout>, CDataLayout> params,
    uint3 groupId : SV_GroupID,
    uint3 threadId : SV_GroupThreadID)
{
    static groupshared float sharedSum[8];
    static groupshared float sharedSumSq[8];
    
    uint groupIdx = groupId.x;
    if (groupIdx >= params.numGroups) return;
    
    uint tid = threadId.x;
    uint numThreads = 256;
    uint elementsPerGroup = params.layout.getElementsPerGroup();
    uint4 groupCoord = params.layout.getGroupCoord(groupIdx);
    
    T.UnpackedType emptyInput = T.UnpackedType(0);
    
    // Each thread accumulates over its strided portion
    float localSum = 0.0f;
    float localSumSq = 0.0f;
    
    for (uint i = tid; i < elementsPerGroup; i += numThreads)
    {
        uint4 coord4 = params.layout.getElementCoord(groupCoord, i);
        Coord coord = Coord(coord4.x, coord4.y, coord4.z, coord4.w);
        T.UnpackedType val = params.input.eval(coord, emptyInput);
        float f = val.toFloat();
        
        localSum = localSum + f;
        localSumSq = localSumSq + f * f;
    }
    
    // Wave-level reduction
    float waveSum = WaveActiveSum(localSum);
    float waveSumSq = WaveActiveSum(localSumSq);
    
    // Cross-wave reduction
    uint waveIndex = tid / WaveGetLaneCount();
    uint numWaves = (numThreads + WaveGetLaneCount() - 1) / WaveGetLaneCount();
    
    if (WaveIsFirstLane())
    {
        sharedSum[waveIndex] = waveSum;
        sharedSumSq[waveIndex] = waveSumSq;
    }
    GroupMemoryBarrierWithGroupSync();
    
    if (tid == 0)
    {
        float totalSum = 0.0f;
        float totalSumSq = 0.0f;
        for (uint w = 0; w < numWaves; w++)
        {
            totalSum = totalSum + sharedSum[w];
            totalSumSq = totalSumSq + sharedSumSq[w];
        }
        
        uint statsIdx = groupIdx * 2;
        params.stats[statsIdx] = totalSum;
        params.stats[statsIdx + 1] = totalSumSq;
    }
}
