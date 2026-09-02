// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// ============================================================================
// Winograd nonfused prototype kernels (F(4x4,3x3), FP32, NHWC)
// ============================================================================
//
// This file is intentionally kept as a *prototype/reference* version of the
// highly optimized nonfused Winograd kernels (float4/128-bit vectorized IO).
//
// The productized version lives in `convolution.slang` and works with
// `IExpr<T>` / `ISink<T>` and generic element type `T`.
//
// To avoid symbol conflicts, the entrypoints in this file carry a `_proto`
// suffix:
// - winogradInputTransformBlock16_proto
// - winogradDomainGemmF43_v2_proto
// - winogradOutputTransformBlock16_proto
//
// Layouts (float4 packed):
// - icVec = Cin/4, ocVec = Cout/4
// - V layout: VIndex = (pos * icVecCount + icVec) * numTiles + tileIdx
// - M layout: MIndex = (pos * ocVecCount + ocVec) * numTiles + tileIdx
// - weightsU (v2 packing): wIdx = (((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4 + o)

[ForceInline]
static void winogradTransform6(
    float4 d0, float4 d1, float4 d2, float4 d3, float4 d4, float4 d5,
    out float4 t0, out float4 t1, out float4 t2, out float4 t3, out float4 t4, out float4 t5)
{
    const float4 c2 = float4(2.0);
    const float4 c4 = float4(4.0);
    const float4 c5 = float4(5.0);

    t0 = d0 * c4 - d2 * c5 + d4;
    t1 = -d1 * c4 - d2 * c4 + d3 + d4;
    t2 = d1 * c4 - d2 * c4 - d3 + d4;
    t3 = -d1 * c2 - d2 + d3 * c2 + d4;
    t4 = d1 * c2 - d2 - d3 * c2 + d4;
    t5 = d1 * c4 - d3 * c5 + d5;
}

[ForceInline]
static float4 dot4_to_float4(float4 v, float4 w0, float4 w1, float4 w2, float4 w3)
{
    float d0 = dot(v, w0);
    float d1 = dot(v, w1);
    float d2 = dot(v, w2);
    float d3 = dot(v, w3);
    return float4(d0, d1, d2, d3);
}

struct WinogradNonFusedProtoParams
{
    float* input;          // NHWC float
    float* output;         // NHWC float
    float* bias;           // float (outChannels)
    float4* weightsU;      // v2 packed (see header comment)
    float4* V;             // [numTiles][36][icVecCount]
    float4* M;             // [numTiles][36][ocVecCount]

    int H;
    int W;
    int padding;
    int batchSize;
    int inChannels;
    int outChannels;

    int numTilesH;         // ceil(H/4)
    int numTilesW;         // ceil(W/4)
    int numTiles;          // batchSize * numTilesH * numTilesW
};

// ---------------------------------------------------------------------------
// Kernel 1: Input transform (produce V)
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void winogradInputTransformBlock16_proto(
    ConstantBuffer<WinogradNonFusedProtoParams, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_O = 4;
    static const int TILE_I = 6;
    static const int TILES_PER_CTA = 4;
    static const int BLOCK_O = TILE_O * TILES_PER_CTA; // 16
    static const int BLOCK_I = BLOCK_O + 2;            // 18 (pad=1)

    int icVecCount = params.inChannels / 4;
    int tid = int(groupThreadId.x); // 0..255

    int blockX = int(groupId.x);
    int blockY = int(groupId.y);

    int z = int(groupId.z);
    int batch = z / icVecCount;
    int icVec = z - batch * icVecCount;
    if ((uint)batch >= (uint)params.batchSize) return;

    // Tile block origin in tile-space
    int tileBlockX = blockX * TILES_PER_CTA;
    int tileBlockY = blockY * TILES_PER_CTA;

    // Output block origin in pixel-space
    int baseY = tileBlockY * TILE_O;
    int baseX = tileBlockX * TILE_O;

    // Per-thread tile mapping (within this CTA)
    int tileGroup = tid >> 4;  // 0..15
    int lane = tid & 15;       // 0..15
    int tileInBlockY = tileGroup >> 2; // 0..3
    int tileInBlockX = tileGroup & 3;  // 0..3

    int tileY = tileBlockY + tileInBlockY;
    int tileX = tileBlockX + tileInBlockX;

    bool validTile = (uint)tileY < (uint)params.numTilesH && (uint)tileX < (uint)params.numTilesW;
    int tileIdx = (batch * params.numTilesH + tileY) * params.numTilesW + tileX;

    static groupshared float4 s_in[BLOCK_I][BLOCK_I];
    static groupshared float4 s_V[16][TILE_I][TILE_I];

    int inY0 = baseY - params.padding;
    int inX0 = baseX - params.padding;

    // Cooperative load 18x18 patch for this icVec.
    for (uint i = uint(tid); i < uint(BLOCK_I * BLOCK_I); i += 256)
    {
        int pos = int(i);
        int sy = pos / BLOCK_I;
        int sx = pos % BLOCK_I;
        int iy = inY0 + sy;
        int ix = inX0 + sx;

        float4 v = float4(0.0);
        if ((uint)iy < (uint)params.H && (uint)ix < (uint)params.W)
        {
            int baseScalar = ((batch * (params.H * params.W) + iy * params.W + ix) * params.inChannels);
            float4* in4 = (float4*)params.input;
            v = loadAligned<16>(in4 + (baseScalar / 4) + icVec);
        }
        s_in[sy][sx] = v;
    }

    GroupMemoryBarrierWithGroupSync();

    int tileInY = tileInBlockY * TILE_O;
    int tileInX = tileInBlockX * TILE_O;

    if (lane < TILE_I)
    {
        int row = lane;
        float4 d0 = s_in[tileInY + row][tileInX + 0];
        float4 d1 = s_in[tileInY + row][tileInX + 1];
        float4 d2 = s_in[tileInY + row][tileInX + 2];
        float4 d3 = s_in[tileInY + row][tileInX + 3];
        float4 d4 = s_in[tileInY + row][tileInX + 4];
        float4 d5 = s_in[tileInY + row][tileInX + 5];

        float4 t0, t1, t2, t3, t4, t5;
        winogradTransform6(d0, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5);
        s_V[tileGroup][row][0] = t0;
        s_V[tileGroup][row][1] = t1;
        s_V[tileGroup][row][2] = t2;
        s_V[tileGroup][row][3] = t3;
        s_V[tileGroup][row][4] = t4;
        s_V[tileGroup][row][5] = t5;
    }

    GroupMemoryBarrierWithGroupSync();

    if (lane < TILE_I)
    {
        int col = lane;
        float4 r0 = s_V[tileGroup][0][col];
        float4 r1 = s_V[tileGroup][1][col];
        float4 r2 = s_V[tileGroup][2][col];
        float4 r3 = s_V[tileGroup][3][col];
        float4 r4 = s_V[tileGroup][4][col];
        float4 r5 = s_V[tileGroup][5][col];

        float4 v0, v1, v2, v3, v4, v5;
        winogradTransform6(r0, r1, r2, r3, r4, r5, v0, v1, v2, v3, v4, v5);
        s_V[tileGroup][0][col] = v0;
        s_V[tileGroup][1][col] = v1;
        s_V[tileGroup][2][col] = v2;
        s_V[tileGroup][3][col] = v3;
        s_V[tileGroup][4][col] = v4;
        s_V[tileGroup][5][col] = v5;
    }

    GroupMemoryBarrierWithGroupSync();

    if (!validTile) return;

    int p0 = lane * 2;
    int p1 = p0 + 1;
    int p2 = (lane < 4) ? (32 + lane) : -1;
    int posList[3] = {p0, p1, p2};

    [unroll]
    for (int pi = 0; pi < 3; ++pi)
    {
        int pos = posList[pi];
        if (pos < 0 || pos >= 36) continue;
        int py = pos / 6;
        int px = pos % 6;
        int outIndex = (pos * icVecCount + icVec) * params.numTiles + tileIdx;
        storeAligned<16>(params.V + outIndex, s_V[tileGroup][py][px]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (v2): Domain GEMM (produce M)
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void winogradDomainGemmF43_v2_proto(
    ConstantBuffer<WinogradNonFusedProtoParams, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_TILES = 32;
    static const int TILE_OCV = 16;
    static const int IC_STEP = 16;

    int ocVecCount = params.outChannels / 4;
    int icVecCount = params.inChannels / 4;

    int tid = int(groupThreadId.x); // 0..255
    int laneTile = tid & 31;
    int laneOCV = tid >> 5;

    int tileBlockBase = int(groupId.x) * TILE_TILES;
    int ocBlockBase = int(groupId.y) * TILE_OCV;

    int tileIdx0 = tileBlockBase + laneTile;
    int ocVec0 = ocBlockBase + laneOCV;
    int ocVec1 = ocVec0 + 8;
    int pos = int(groupId.z);

    if (pos >= 36) return;
    // IMPORTANT: Do NOT early-return threads based on ocVec bounds.
    // This kernel uses `GroupMemoryBarrierWithGroupSync()`; returning only some
    // lanes is non-uniform control flow and leads to undefined behavior.

    bool fullTileBlock = (tileBlockBase + TILE_TILES) <= params.numTiles;
    bool fullOcBlock = (ocBlockBase + TILE_OCV) <= ocVecCount;

    static groupshared float4 s_Vblk0[IC_STEP][32 + 4];
    static groupshared float4 s_Wblk[IC_STEP][TILE_OCV][4];

    float4 acc00 = float4(0.0);
    float4 acc01 = float4(0.0);

    for (int icBase = 0; icBase < icVecCount; icBase += IC_STEP)
    {
        bool fullIcStep = (icBase + IC_STEP) <= icVecCount;

        // Load V (only laneOCV==0)
        if (laneOCV == 0)
        {
            if (fullTileBlock && fullIcStep)
            {
                [unroll]
                for (int s = 0; s < IC_STEP; ++s)
                {
                    int vIndex0 = (pos * icVecCount + (icBase + s)) * params.numTiles + tileIdx0;
                    s_Vblk0[s][laneTile] = loadAligned<16>(params.V + vIndex0);
                }
            }
            else
            {
                for (int s = 0; s < IC_STEP; ++s)
                {
                    int icVec = icBase + s;
                    float4 v0 = float4(0.0);
                    if ((uint)icVec < (uint)icVecCount && (uint)tileIdx0 < (uint)params.numTiles)
                    {
                        int vIndex0 = (pos * icVecCount + icVec) * params.numTiles + tileIdx0;
                        v0 = loadAligned<16>(params.V + vIndex0);
                    }
                    s_Vblk0[s][laneTile] = v0;
                }
            }
        }

        // Cooperative weights load: 1024 float4 per CTA
        if (fullOcBlock && fullIcStep)
        {
            for (int idx = tid; idx < IC_STEP * TILE_OCV * 4; idx += 256)
            {
                int o = idx & 3;
                int t = idx >> 2;
                int ocvLocal = t & (TILE_OCV - 1);
                int s = t >> 4;

                int icVec = icBase + s;
                int ocVec = ocBlockBase + ocvLocal;
                int wBase = ((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4;
                s_Wblk[s][ocvLocal][o] = loadAligned<16>(params.weightsU + (wBase + o));
            }
        }
        else
        {
            for (int idx = tid; idx < IC_STEP * TILE_OCV * 4; idx += 256)
            {
                int o = idx & 3;
                int t = idx >> 2;
                int ocvLocal = t & (TILE_OCV - 1);
                int s = t >> 4;

                int icVec = icBase + s;
                int ocVec = ocBlockBase + ocvLocal;
                float4 w = float4(0.0);
                if ((uint)icVec < (uint)icVecCount && (uint)ocVec < (uint)ocVecCount)
                {
                    int wBase = ((pos * icVecCount + icVec) * ocVecCount + ocVec) * 4;
                    w = loadAligned<16>(params.weightsU + (wBase + o));
                }
                s_Wblk[s][ocvLocal][o] = w;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (fullIcStep)
        {
            [unroll]
            for (int s = 0; s < IC_STEP; ++s)
            {
                float4 v0 = s_Vblk0[s][laneTile];
                acc00 += dot4_to_float4(v0, s_Wblk[s][laneOCV][0], s_Wblk[s][laneOCV][1], s_Wblk[s][laneOCV][2], s_Wblk[s][laneOCV][3]);
                acc01 += dot4_to_float4(v0, s_Wblk[s][laneOCV + 8][0], s_Wblk[s][laneOCV + 8][1], s_Wblk[s][laneOCV + 8][2], s_Wblk[s][laneOCV + 8][3]);
            }
        }
        else
        {
            for (int s = 0; s < IC_STEP; ++s)
            {
                int icVec = icBase + s;
                if ((uint)icVec >= (uint)icVecCount) continue;
                float4 v0 = s_Vblk0[s][laneTile];
                acc00 += dot4_to_float4(v0, s_Wblk[s][laneOCV][0], s_Wblk[s][laneOCV][1], s_Wblk[s][laneOCV][2], s_Wblk[s][laneOCV][3]);
                acc01 += dot4_to_float4(v0, s_Wblk[s][laneOCV + 8][0], s_Wblk[s][laneOCV + 8][1], s_Wblk[s][laneOCV + 8][2], s_Wblk[s][laneOCV + 8][3]);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if ((uint)tileIdx0 < (uint)params.numTiles)
    {
        if ((uint)ocVec0 < (uint)ocVecCount)
        {
            int outIndex00 = (pos * ocVecCount + ocVec0) * params.numTiles + tileIdx0;
            storeAligned<16>(params.M + outIndex00, acc00);
            if ((uint)ocVec1 < (uint)ocVecCount)
            {
                int outIndex01 = (pos * ocVecCount + ocVec1) * params.numTiles + tileIdx0;
                storeAligned<16>(params.M + outIndex01, acc01);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Output transform (consume M, write output)
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void winogradOutputTransformBlock16_proto(
    ConstantBuffer<WinogradNonFusedProtoParams, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_O = 4;
    static const int TILE_I = 6;
    static const int TILES_PER_CTA = 4;
    static const int BLOCK_O = TILE_O * TILES_PER_CTA; // 16

    int ocVecCount = params.outChannels / 4;

    int blockX = int(groupId.x);
    int blockY = int(groupId.y);
    int z = int(groupId.z);
    int batch = z / ocVecCount;
    int ocVec = z - batch * ocVecCount;
    if ((uint)batch >= (uint)params.batchSize) return;

    int baseY = blockY * BLOCK_O;
    int baseX = blockX * BLOCK_O;

    int localY = int(groupThreadId.y);
    int localX = int(groupThreadId.x);
    int outY = baseY + localY;
    int outX = baseX + localX;
    bool validOut = (uint)outY < (uint)params.H && (uint)outX < (uint)params.W;

    int tileY = localY >> 2;
    int tileX = localX >> 2;
    int tileGroup = tileY * TILES_PER_CTA + tileX;
    int inTileY = localY & 3;
    int inTileX = localX & 3;

    int tileGlobalY = blockY * TILES_PER_CTA + tileY;
    int tileGlobalX = blockX * TILES_PER_CTA + tileX;
    bool validTile = (uint)tileGlobalY < (uint)params.numTilesH && (uint)tileGlobalX < (uint)params.numTilesW;
    int tileIdx = (batch * params.numTilesH + tileGlobalY) * params.numTilesW + tileGlobalX;

    static groupshared float4 s_M[16][36];

    int laneInTile = inTileY * 4 + inTileX;
    int p0 = laneInTile * 2;
    int p1 = p0 + 1;
    int p2 = (laneInTile < 4) ? (32 + laneInTile) : -1;
    int posList[3] = {p0, p1, p2};

    if (validTile)
    {
        [unroll]
        for (int pi = 0; pi < 3; ++pi)
        {
            int pos = posList[pi];
            if (pos < 0 || pos >= 36) continue;
            int mIndex = (pos * ocVecCount + ocVec) * params.numTiles + tileIdx;
            s_M[tileGroup][pos] = loadAligned<16>(params.M + mIndex);
        }
    }
    else
    {
        [unroll]
        for (int pi = 0; pi < 3; ++pi)
        {
            int pos = posList[pi];
            if (pos < 0 || pos >= 36) continue;
            s_M[tileGroup][pos] = float4(0.0);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const float4 c2 = float4(2.0);
    const float4 c4 = float4(4.0);
    const float4 c8 = float4(8.0);

    float4 tcol[6];
    [unroll]
    for (int col = 0; col < 6; ++col)
    {
        float4 m0 = s_M[tileGroup][0 * 6 + col];
        float4 m1 = s_M[tileGroup][1 * 6 + col];
        float4 m2 = s_M[tileGroup][2 * 6 + col];
        float4 m3 = s_M[tileGroup][3 * 6 + col];
        float4 m4 = s_M[tileGroup][4 * 6 + col];
        float4 m5 = s_M[tileGroup][5 * 6 + col];

        if (inTileY == 0)      tcol[col] = m0 + m1 + m2 + m3 + m4;
        else if (inTileY == 1) tcol[col] = m1 - m2 + m3 * c2 - m4 * c2;
        else if (inTileY == 2) tcol[col] = m1 + m2 + m3 * c4 + m4 * c4;
        else                   tcol[col] = m1 - m2 + m3 * c8 - m4 * c8 + m5;
    }

    float4 y;
    float4 tt0 = tcol[0];
    float4 tt1 = tcol[1];
    float4 tt2 = tcol[2];
    float4 tt3 = tcol[3];
    float4 tt4 = tcol[4];
    float4 tt5 = tcol[5];

    if (inTileX == 0)      y = tt0 + tt1 + tt2 + tt3 + tt4;
    else if (inTileX == 1) y = tt1 - tt2 + tt3 * c2 - tt4 * c2;
    else if (inTileX == 2) y = tt1 + tt2 + tt3 * c4 + tt4 * c4;
    else                   y = tt1 - tt2 + tt3 * c8 - tt4 * c8 + tt5;

    float4* bias4 = (float4*)params.bias;
    y += loadAligned<16>(bias4 + ocVec);

    if (validOut)
    {
        float4* out4 = (float4*)params.output;
        int outIndex = ((batch * (params.H * params.W) + outY * params.W + outX) * ocVecCount) + ocVec;
        storeAligned<16>(out4 + outIndex, y);
    }
}

