// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct BlitParams<TSource : ITensorElement, TDest : ITensorElement>
{
    TSource* source;
    TDest* dest;
    int sourceStrides[8];
    int sourceSize[8];
    int sourceOffset[8];
    int destStrides[8];
    int destShape[8];
    int destOffset[8];
    int permutation[8];
    int rank;
    uint destElementCount;
    int preserveOutOfBounds;
    int sourceShape[8];
}

[numthreads(256, 1, 1)]
void blitKernel<TSource : ITensorElement, TDest : ITensorElement>(
    ConstantBuffer<BlitParams<TSource, TDest>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    if (tid >= params.destElementCount)
        return;

    int coords[8];
    uint remaining = tid;
    for (int d = params.rank - 1; d >= 0; --d)
    {
        int dim = params.destShape[d];
        int coord = (dim > 0) ? int(remaining % uint(dim)) : 0;
        coords[d] = coord;
        remaining = (dim > 0) ? (remaining / uint(dim)) : remaining;
    }

    bool inBounds = true;
    int srcCoords[8];
    for (int d = 0; d < params.rank; ++d)
    {
        int logical = coords[d] - params.destOffset[d];
        int srcDim = params.permutation[d];
        int srcCoord = logical + params.sourceOffset[srcDim];
        if (logical < 0 || logical >= params.sourceSize[srcDim] ||
            srcCoord < 0 || srcCoord >= params.sourceShape[srcDim])
        {
            inBounds = false;
            break;
        }
        srcCoords[srcDim] = srcCoord;
    }

    int destIndex = 0;
    for (int d = 0; d < params.rank; ++d)
        destIndex += coords[d] * params.destStrides[d];

    TDest value = TDest.pack(TDest.UnpackedType.fromInt(0));
    if (inBounds)
    {
        int srcIndex = 0;
        for (int d = 0; d < params.rank; ++d)
            srcIndex += srcCoords[d] * params.sourceStrides[d];
        value = TDest.pack(params.source[srcIndex].unpack().as<TDest.UnpackedType>());
    }

    if (!inBounds && params.preserveOutOfBounds != 0)
        return;
    params.dest[destIndex] = value;
}
