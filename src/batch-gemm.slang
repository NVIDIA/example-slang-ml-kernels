// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct BatchGemmParams<T : ITensorElement, TA : IExpr<T>, TB : IExpr<T>, TC : IExpr<T>, TSink : ISink<T>, TOut : IExpr<T>>
{
    TA A;
    TB B;
    TC C;
    TSink Sink;
    TOut FOut;
    
    uint M; 
    uint N; 
    uint K; 
    
    float alpha;  // Keep as float for simplicity
    float beta;   // Keep as float for simplicity
};

// Dispatch: groupX = ceil(N/16), groupY = ceil(M/16), groupZ = BatchSize
//
// Tiled batched GEMM:
// - One threadgroup computes a 16x16 tile of C for a single batch.
// - We stage A and B tiles of size 16x16 into shared memory and accumulate over K in 16-wide chunks.
[numthreads(16, 16, 1)]
void batchGemm<T : ITensorElement, TA : IExpr<T>, TB : IExpr<T>, TC : IExpr<T>, TSink : ISink<T>, TOut : IExpr<T>>(
    ConstantBuffer<BatchGemmParams<T, TA, TB, TC, TSink, TOut>, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID)
{
    static const uint TILE_M = 16;
    static const uint TILE_N = 16;
    static const uint TILE_K = 16;

    uint localCol = groupThreadID.x; // [0..15]
    uint localRow = groupThreadID.y; // [0..15]

    uint col = groupID.x * TILE_N + localCol; // n
    uint row = groupID.y * TILE_M + localRow; // m
    uint batchIdx = groupID.z;

    if (row >= params.M || col >= params.N) return;

    // Shared tiles. We keep them in T.UnpackedType so the same shader works for float/half.
    // Layout:
    // - sA[localRow][k] corresponds to A[batch, row, k0 + k]
    // - sB[k][localCol] corresponds to B[batch, k0 + k, col]
    static groupshared T.UnpackedType sA[TILE_M][TILE_K];
    static groupshared T.UnpackedType sB[TILE_K][TILE_N];

    T.UnpackedType sum = T.UnpackedType(0);
    T.UnpackedType emptyInput = T.UnpackedType(0);

    // Loop over K tiles.
    for (uint k0 = 0; k0 < params.K; k0 += TILE_K)
    {
        // Scalar load path (all threads participate).
        T.UnpackedType aVal = T.UnpackedType(0);
        uint kA = k0 + localCol;
        if (kA < params.K && row < params.M)
            aVal = params.A.eval(Coord(batchIdx, row, kA), emptyInput);
        sA[localRow][localCol] = aVal;

        T.UnpackedType bVal = T.UnpackedType(0);
        uint kB = k0 + localRow;
        if (kB < params.K && col < params.N)
            bVal = params.B.eval(Coord(batchIdx, kB, col), emptyInput);
        sB[localRow][localCol] = bVal;

        GroupMemoryBarrierWithGroupSync();

        // Compute this tile: dot(sA[row,:], sB[:,col])
        [unroll]
        for (uint kk = 0; kk < TILE_K; kk++)
        {
            sum = sum + sA[localRow][kk] * sB[kk][localCol];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // C[batch, row, col]
    Coord outCoord = Coord(batchIdx, row, col);
    T.UnpackedType valC = params.C.eval(outCoord, emptyInput);

    // alpha/beta are float, convert to T.UnpackedType for arithmetic
    T.UnpackedType res = T.UnpackedType(params.alpha) * sum + T.UnpackedType(params.beta) * valC;

    // Apply Output Epilogue (Activation, etc.)
    T.UnpackedType finalVal = params.FOut.eval(outCoord, res);
    params.Sink.store(outCoord, finalVal);
}
