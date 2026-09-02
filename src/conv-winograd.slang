// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// ============================================================================
// Winograd F(4x4, 3x3) Convolution
// ============================================================================
// Reduces 3x3 convolution from 9 multiplications to ~2.25 per output.
// 
// For each 4x4 output tile:
//   1. Load 6x6 input tile (4 output + 2 overlap for 3x3 kernel)
//   2. Apply input transform: V = BT * d * B (where d is input tile)
//   3. Element-wise multiply with pre-transformed weights: M = V ⊙ U
//   4. Apply output transform: Y = AT * M * A
//
// Generic parameters:
//   TILE_OC: Output channels per thread block
//   TILE_IC: Input channels per K-iteration
//
// Dispatch: 
//   x = (outputW + 3) / 4   (4x4 output tiles)
//   y = (outputH + 3) / 4
//   z = batchSize * ((outChannels + TILE_OC - 1) / TILE_OC)

// ============================================================================
// Winograd nonfused (F(4,3)) - productized for IExpr / ISink
// ============================================================================
//
// Winograd convolution algorithm is performed in three consecutive kernels launches:
//   (1) winogradInputTransformBlock16[_cm] : input[NHWC] -> V[pos][icVec][tile][lane]
//   (2) winogradDomainGemmF43[_cm]        : V[pos][icVec][tile][lane], weightsU[pos][icVec][ocVec][o][lane] -> M[pos][ocVec][tile][o]
//   (3) winogradOutputTransformBlock16    : M -> output sink (NHWC) (with outputTransform)
// The "_cm" suffix indicates that the kernel is using CooperativeMatrix to speedup matrix multiplication.

// Winograd theory (F(4,3)):
// - Each 4x4 output tile is produced from a 6x6 input patch.
// - We transform input tiles and weights into Winograd domain, do a batched GEMM
//   per Winograd position (36 total), then apply the inverse transform to get output.
//
// Requirements (enforced by C++):
// - kernelSize == 3, stride == 1, padding == 1 (or generally stride==1/pad==1 for "same" shapes)
// - inChannels % 4 == 0 and outChannels % 4 == 0 (vec4 packing)
//
// Stage I/O and layouts ([a][b][c][d], [d] fastest):
// - Kernel 1 (input transform): reads input image (NHWC), writes V
//   V[pos][icVec][tile][lane] (icVec = ic / vecLen, lane = ic % vecLen, vecLen=4 for float, 8 for half)
//   Layout choice: tile-contiguous and vec4-packed for efficient vectorized loads.
// - Kernel 2 (Winograd GEMM): reads V and weightsU, writes M
//   weightsU[pos][icVec][ocVec][o][lane] (icVec = ic / vecLen, lane = ic % vecLen, o = oc % 4)
//   M[pos][ocVec][tile][o] (vector<half,4> per ocVec)
//   Layout choice: icVec-major weights for contiguous vec4 loads per output lane.
// - Kernel 3 (output transform): reads M, writes output image.
//   Tile/batch mapping for intermediate buffers:
//     tileIdx = (batch * numTilesH + tileY) * numTilesW + tileX
//     batch = tileIdx / (numTilesH * numTilesW)
//     tileY = (tileIdx % (numTilesH * numTilesW)) / numTilesW
//     tileX = (tileIdx % (numTilesH * numTilesW)) % numTilesW
//   Output mapping:
//     For each tileIdx/oc, kernel 3 reads all pos=0..35 from M[pos][ocVec][tileIdx][o],
//     applies the inverse Winograd transform, and writes a 4x4 block (x,y in [0,3]) into
//     outputImage[batch][tileY*4 + y][tileX*4 + x][oc] (NHWC).
//
// Alignment:
// - All vec4 accesses use `loadAligned<alignment>()`.

struct WinogradNonFusedParams<T : ITensorElement, TInput : IExpr<T>, FOutput : IExpr<T>, TSink : ISink<T>>
{
    TInput inputImage;        // NHWC
    FOutput outputTransform;  // applied in kernel 3 (lane-wise)
    TSink outputImage;        // NHWC sink

    // Winograd weights (v2-packed) and bias (both in element type T).
    T* weightsU;
    T* bias;

    // Intermediate buffers (both in element type T, but treated as packed vec4).
    // Layouts are defined above (pos-major, tile-contiguous).
    T* V;
    T* M;

    int inputImageWidth;
    int inputImageHeight;
    int outputImageWidth;
    int outputImageHeight;
    int padding;
    int batchSize;

    int numTilesH;
    int numTilesW;
    int numTiles; // batchSize * numTilesH * numTilesW
};

// Parameters for Winograd-domain GEMM CoopMat kernel (half-only).
struct WinogradDomainGemmF43CmParams
{
    half* V;
    half* weightsU;
    half* M;
    int numTiles;
    int inChannels;
    int outChannels;
};


// NOTE: Winograd kernels use generic vector ops (`+ - * /` on `vector<T.UnpackedType,N>`)
// and pack/unpack helpers (`packVec4`/`unpackVec4`) from `tensor-element.slang`.

// 6-point Winograd transform used for F(4,3).
// Applied on vec4 so it transforms 4 channels at once (in unpacked precision).
[ForceInline]
static void winogradTransform6<T : ITensorElement>(
    vector<T.UnpackedType, 4> d0,
    vector<T.UnpackedType, 4> d1,
    vector<T.UnpackedType, 4> d2,
    vector<T.UnpackedType, 4> d3,
    vector<T.UnpackedType, 4> d4,
    vector<T.UnpackedType, 4> d5,
    out vector<T.UnpackedType, 4> t0,
    out vector<T.UnpackedType, 4> t1,
    out vector<T.UnpackedType, 4> t2,
    out vector<T.UnpackedType, 4> t3,
    out vector<T.UnpackedType, 4> t4,
    out vector<T.UnpackedType, 4> t5)
{
    T.UnpackedType c2 = T.UnpackedType(2);
    T.UnpackedType c4 = T.UnpackedType(4);
    T.UnpackedType c5 = T.UnpackedType(5);

    // row0:  4*d0 - 5*d2 + d4
    // row1: -4*d1 - 4*d2 + d3 + d4
    // row2:  4*d1 - 4*d2 - d3 + d4
    // row3: -2*d1 - d2 + 2*d3 + d4
    // row4:  2*d1 - d2 - 2*d3 + d4
    // row5:  4*d1 - 5*d3 + d5
    t0 = (d0 * c4 - d2 * c5) + d4;
    t1 = (-(d1 * c4) - (d2 * c4)) + d3 + d4;
    t2 = ((d1 * c4) - (d2 * c4) - d3) + d4;
    t3 = (-(d1 * c2) - d2) + (d3 * c2) + d4;
    t4 = ((d1 * c2) - d2 - (d3 * c2)) + d4;
    t5 = ((d1 * c4) - (d3 * c5)) + d5;
}

// ---------------------------------------------------------------------------
// Kernel 1: Input transform (produce V)
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void winogradInputTransformBlock16<
    int inChannels,
    int outChannels,
    T : ITensorElement,
    TInput : IExpr<T>,
    FOutput : IExpr<T>,
    TSink : ISink<T>
>(
    ConstantBuffer<WinogradNonFusedParams<T, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_O = 4;
    static const int TILE_I = 6;
    static const int TILES_PER_CTA = 4;
    static const int BLOCK_O = TILE_O * TILES_PER_CTA; // 16
    static const int BLOCK_I = BLOCK_O + 2;            // 18 (pad=1)

    static const int ICVEC = inChannels / 4;

    int tid = int(groupThreadId.x); // 0..255
    int blockX = int(groupId.x);
    int blockY = int(groupId.y);

    int z = int(groupId.z);
    int batch = z / ICVEC;
    int icVec = z - batch * ICVEC;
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

    // Shared staging for input patch (18x18) for this icVec.
    static groupshared vector<T.UnpackedType, 4> s_in[BLOCK_I][BLOCK_I];
    // Shared transformed output for this CTA: 16 tiles * 6x6
    static groupshared vector<T.UnpackedType, 4> s_V[16][TILE_I][TILE_I];

    int inY0 = baseY - params.padding;
    int inX0 = baseX - params.padding;

    T.UnpackedType emptyInput = T.UnpackedType(0);

    // Cooperative load of 18x18 patch for this icVec.
    for (uint i = uint(tid); i < uint(BLOCK_I * BLOCK_I); i += 256)
    {
        int pos = int(i);
        int sy = pos / BLOCK_I;
        int sx = pos % BLOCK_I;
        int iy = inY0 + sy;
        int ix = inX0 + sx;

        vector<T.UnpackedType, 4> v;
        if ((uint)iy < (uint)params.inputImageHeight && (uint)ix < (uint)params.inputImageWidth)
        {
            // Caller guarantees `evalVec4` is only called when fully in bounds.
            vector<T.UnpackedType, 4> ko = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
            v = params.inputImage.evalVec4(batch, iy, ix, icVec, ko);
        }
        else
        {
            v = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
        }
        s_in[sy][sx] = v;
    }

    GroupMemoryBarrierWithGroupSync();

    // Compute tile-local input transform:
    // Row transform into s_V (temporary), then column transform overwriting s_V.
    int tileInY = tileInBlockY * TILE_O;
    int tileInX = tileInBlockX * TILE_O;

    // Row transform: use lanes 0..5 as "row"
    if (lane < TILE_I)
    {
        int row = lane;
        vector<T.UnpackedType, 4> d0 = s_in[tileInY + row][tileInX + 0];
        vector<T.UnpackedType, 4> d1 = s_in[tileInY + row][tileInX + 1];
        vector<T.UnpackedType, 4> d2 = s_in[tileInY + row][tileInX + 2];
        vector<T.UnpackedType, 4> d3 = s_in[tileInY + row][tileInX + 3];
        vector<T.UnpackedType, 4> d4 = s_in[tileInY + row][tileInX + 4];
        vector<T.UnpackedType, 4> d5 = s_in[tileInY + row][tileInX + 5];

        vector<T.UnpackedType, 4> t0, t1, t2, t3, t4, t5;
        winogradTransform6<T>(d0, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5);
        s_V[tileGroup][row][0] = t0;
        s_V[tileGroup][row][1] = t1;
        s_V[tileGroup][row][2] = t2;
        s_V[tileGroup][row][3] = t3;
        s_V[tileGroup][row][4] = t4;
        s_V[tileGroup][row][5] = t5;
    }

    GroupMemoryBarrierWithGroupSync();

    // Column transform: use lanes 0..5 as "col"
    if (lane < TILE_I)
    {
        int col = lane;
        vector<T.UnpackedType, 4> r0 = s_V[tileGroup][0][col];
        vector<T.UnpackedType, 4> r1 = s_V[tileGroup][1][col];
        vector<T.UnpackedType, 4> r2 = s_V[tileGroup][2][col];
        vector<T.UnpackedType, 4> r3 = s_V[tileGroup][3][col];
        vector<T.UnpackedType, 4> r4 = s_V[tileGroup][4][col];
        vector<T.UnpackedType, 4> r5 = s_V[tileGroup][5][col];

        vector<T.UnpackedType, 4> v0, v1, v2, v3, v4, v5;
        winogradTransform6<T>(r0, r1, r2, r3, r4, r5, v0, v1, v2, v3, v4, v5);
        s_V[tileGroup][0][col] = v0;
        s_V[tileGroup][1][col] = v1;
        s_V[tileGroup][2][col] = v2;
        s_V[tileGroup][3][col] = v3;
        s_V[tileGroup][4][col] = v4;
        s_V[tileGroup][5][col] = v5;
    }

    GroupMemoryBarrierWithGroupSync();

    // Store 2-3 positions per lane to global V.
    if (!validTile) return;

    int p0 = lane * 2;
    int p1 = p0 + 1;
    int p2 = (lane < 4) ? (32 + lane) : -1;
    int posList[3] = {p0, p1, p2};

    vector<T, 4>* V4 = (vector<T, 4>*)params.V;

    [unroll]
    for (int pi = 0; pi < 3; ++pi)
    {
        int pos = posList[pi];
        if (pos < 0 || pos >= 36) continue;
        int py = pos / 6;
        int px = pos % 6;

        int outIndex = (pos * ICVEC + icVec) * params.numTiles + tileIdx;
        storeAligned<T.Vec4Alignment>(V4 + outIndex, packVec4<T>(s_V[tileGroup][py][px]));
    }
}

// ---------------------------------------------------------------------------
// Kernel 1 (CM): Input transform (produce V, K packed by 8 lanes)
// Expected V layout (half*), written as V[a][b][c][d] with [d] fastest:
//   V[pos][icVecPair][tile][lane]
//   - pos: Winograd domain position (0..35)
//   - icVecPair: input channels grouped by 8 (k = icVecPair * 8 + lane)
//   - tile: tile index within the image (flattened)
//   - lane: 0..7 within the icVecPair
// Linear index: V[((pos * icVecPairCount + icVecPair) * numTiles + tile) * 8 + lane]
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void winogradInputTransformBlock16_cm<
    int inChannels,
    int outChannels,
    T : ITensorElement,
    TInput : IExpr<T>,
    FOutput : IExpr<T>,
    TSink : ISink<T>
>(
    ConstantBuffer<WinogradNonFusedParams<T, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_O = 4;
    static const int TILE_I = 6;
    static const int TILES_PER_CTA = 4;
    static const int BLOCK_O = TILE_O * TILES_PER_CTA; // 16
    static const int BLOCK_I = BLOCK_O + 2;            // 18 (pad=1)

    static const int ICVEC = inChannels / 4;
    static const int ICVEC8 = (inChannels + 7) / 8;

    int tid = int(groupThreadId.x); // 0..255
    int blockX = int(groupId.x);
    int blockY = int(groupId.y);

    int z = int(groupId.z);
    int batch = z / ICVEC8;
    int icVecPair = z - batch * ICVEC8;
    int icVec0 = icVecPair * 2;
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

    // Shared staging for input patch (18x18) for this icVec.
    static groupshared vector<T.UnpackedType, 4> s_in[BLOCK_I][BLOCK_I];
    // Shared transformed output for this CTA: 16 tiles * 6x6
    static groupshared vector<T.UnpackedType, 4> s_V[16][TILE_I][TILE_I];

    int inY0 = baseY - params.padding;
    int inX0 = baseX - params.padding;

    T.UnpackedType emptyInput = T.UnpackedType(0);

    for (int sub = 0; sub < 2; ++sub)
    {
        int icVec = icVec0 + sub;
        bool validIcVec = (icVec < ICVEC);

        // Cooperative load of 18x18 patch for this icVec.
        for (uint i = uint(tid); i < uint(BLOCK_I * BLOCK_I); i += 256)
        {
            int pos = int(i);
            int sy = pos / BLOCK_I;
            int sx = pos % BLOCK_I;
            int iy = inY0 + sy;
            int ix = inX0 + sx;

            vector<T.UnpackedType, 4> v;
            if (validIcVec && (uint)iy < (uint)params.inputImageHeight && (uint)ix < (uint)params.inputImageWidth)
            {
                // Caller guarantees `evalVec4` is only called when fully in bounds.
                vector<T.UnpackedType, 4> ko =
                    vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
                v = params.inputImage.evalVec4(batch, iy, ix, icVec, ko);
            }
            else
            {
                v = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
            }
            s_in[sy][sx] = v;
        }

        GroupMemoryBarrierWithGroupSync();

        // Compute tile-local input transform:
        // Row transform into s_V (temporary), then column transform overwriting s_V.
        int tileInY = tileInBlockY * TILE_O;
        int tileInX = tileInBlockX * TILE_O;

        // Row transform: use lanes 0..5 as "row"
        if (lane < TILE_I)
        {
            int row = lane;
            vector<T.UnpackedType, 4> d0 = s_in[tileInY + row][tileInX + 0];
            vector<T.UnpackedType, 4> d1 = s_in[tileInY + row][tileInX + 1];
            vector<T.UnpackedType, 4> d2 = s_in[tileInY + row][tileInX + 2];
            vector<T.UnpackedType, 4> d3 = s_in[tileInY + row][tileInX + 3];
            vector<T.UnpackedType, 4> d4 = s_in[tileInY + row][tileInX + 4];
            vector<T.UnpackedType, 4> d5 = s_in[tileInY + row][tileInX + 5];

            vector<T.UnpackedType, 4> t0, t1, t2, t3, t4, t5;
            winogradTransform6<T>(d0, d1, d2, d3, d4, d5, t0, t1, t2, t3, t4, t5);
            s_V[tileGroup][row][0] = t0;
            s_V[tileGroup][row][1] = t1;
            s_V[tileGroup][row][2] = t2;
            s_V[tileGroup][row][3] = t3;
            s_V[tileGroup][row][4] = t4;
            s_V[tileGroup][row][5] = t5;
        }

        GroupMemoryBarrierWithGroupSync();

        // Column transform: use lanes 0..5 as "col"
        if (lane < TILE_I)
        {
            int col = lane;
            vector<T.UnpackedType, 4> r0 = s_V[tileGroup][0][col];
            vector<T.UnpackedType, 4> r1 = s_V[tileGroup][1][col];
            vector<T.UnpackedType, 4> r2 = s_V[tileGroup][2][col];
            vector<T.UnpackedType, 4> r3 = s_V[tileGroup][3][col];
            vector<T.UnpackedType, 4> r4 = s_V[tileGroup][4][col];
            vector<T.UnpackedType, 4> r5 = s_V[tileGroup][5][col];

            vector<T.UnpackedType, 4> v0, v1, v2, v3, v4, v5;
            winogradTransform6<T>(r0, r1, r2, r3, r4, r5, v0, v1, v2, v3, v4, v5);
            s_V[tileGroup][0][col] = v0;
            s_V[tileGroup][1][col] = v1;
            s_V[tileGroup][2][col] = v2;
            s_V[tileGroup][3][col] = v3;
            s_V[tileGroup][4][col] = v4;
            s_V[tileGroup][5][col] = v5;
        }

        GroupMemoryBarrierWithGroupSync();

        int p0 = lane * 2;
        int p1 = p0 + 1;
        int p2 = (lane < 4) ? (32 + lane) : -1;
        int posList[3] = {p0, p1, p2};

        vector<T, 4>* V4 = (vector<T, 4>*)params.V;

        [unroll]
        for (int pi = 0; pi < 3; ++pi)
        {
            int pos = posList[pi];
            if (pos < 0 || pos >= 36) continue;
            int py = pos / 6;
            int px = pos % 6;

            if (validTile)
            {
                int outIndex = (pos * ICVEC8 + icVecPair) * params.numTiles + tileIdx;
                vector<T, 4> packed = packVec4<T>(s_V[tileGroup][py][px]);
                if (validIcVec)
                    storeAligned<T.Vec4Alignment>(V4 + outIndex * 2 + sub, packed);
                else
                    storeAligned<T.Vec4Alignment>(
                        V4 + outIndex * 2 + sub,
                        packVec4<T>(vecSplat<T.UnpackedType, 4>(T.UnpackedType(0))));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Winograd-domain GEMM (produce M = U (*) V)
// Expected packed layouts (T*), written as [a][b][c][d] with [d] fastest:
//   V[pos][icVec][tile][lane]           (ic is the input-channel index)
//                                       icVec = ic / vecLen, lane = ic % vecLen, vecLen=4 for float
//   weightsU[pos][icVec][ocVec][o][lane]
//   M[pos][ocVec][tile][o]              (vector<T,4> per ocVec)
//
// Logical GEMM per pos:
//   A: [numTiles x inChannels], B: [inChannels x outChannels], M: [numTiles x outChannels]
//   numTiles = numTilesH * numTilesW (number of 4x4 output tile positions per batch).
//   A(tile, ic) = V[pos][ic / vecLen][tile][ic % vecLen]
//   B(ic, oc)   = weightsU[pos][ic / vecLen][oc / 4][oc % 4][ic % vecLen]
//   M(tile, oc) accumulates across ic (inChannels).
//
// Linear indices (vec4 arrays):
//   V       = V4[(pos * ICVEC + icVec) * numTiles + tile]      (vector<T,4> per icVec)
//   weightsU= W4[((pos * ICVEC + icVec) * OCVEC + ocVec) * 4 + o]
//   M       = M4[(pos * OCVEC + ocVec) * numTiles + tile]      (vector<T,4> per ocVec)
// ---------------------------------------------------------------------------
[numthreads(256, 1, 1)]
void winogradDomainGemmF43<
    int inChannels,
    int outChannels,
    T : ITensorElement,
    TInput : IExpr<T>,
    FOutput : IExpr<T>,
    TSink : ISink<T>
>(
    ConstantBuffer<WinogradNonFusedParams<T, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_TILES = 32;
    static const int TILE_OCV = 16;
    static const int IC_STEP = 16;

    static const int ICVEC = inChannels / 4;
    static const int OCVEC = outChannels / 4;

    int tid = int(groupThreadId.x); // 0..255
    int laneTile = tid & 31;        // 0..31
    int laneOCV = tid >> 5;         // 0..7 (two ocVec per thread)

    int tileBlockBase = int(groupId.x) * TILE_TILES;
    int ocBlockBase = int(groupId.y) * TILE_OCV;
    int tileIdx0 = tileBlockBase + laneTile;
    int ocVec0 = ocBlockBase + laneOCV;
    int ocVec1 = ocVec0 + 8;
    int pos = int(groupId.z);

    if (pos >= 36) return;
    // IMPORTANT: Do NOT early-return threads based on ocVec bounds.
    // This kernel uses `GroupMemoryBarrierWithGroupSync()`; returning only some
    // lanes is non-uniform control flow and leads to undefined behavior
    // (and was breaking small-channel tests like outChannels=16).

    bool fullTileBlock = (tileBlockBase + TILE_TILES) <= params.numTiles;
    bool fullOcBlock = (ocBlockBase + TILE_OCV) <= OCVEC;

    static groupshared vector<T.UnpackedType, 4> s_Vblk0[IC_STEP][32 + 4];
    static groupshared vector<T.UnpackedType, 4> s_Wblk[IC_STEP][TILE_OCV][4];

    vector<T.UnpackedType, 4> acc00 = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
    vector<T.UnpackedType, 4> acc01 = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));

    vector<T, 4>* V4 = (vector<T, 4>*)params.V;
    vector<T, 4>* M4 = (vector<T, 4>*)params.M;
    vector<T, 4>* W4 = (vector<T, 4>*)params.weightsU;

    for (int icBase = 0; icBase < ICVEC; icBase += IC_STEP)
    {
        bool fullIcStep = (icBase + IC_STEP) <= ICVEC;

        // Load V for this tile-block (only laneOCV==0)
        if (laneOCV == 0)
        {
            if (fullTileBlock && fullIcStep)
            {
                [unroll]
                for (int s = 0; s < IC_STEP; ++s)
                {
                    int vIndex0 = (pos * ICVEC + (icBase + s)) * params.numTiles + tileIdx0;
                    s_Vblk0[s][laneTile] = unpackToVec4<T>(loadAligned<T.Vec4Alignment>(V4 + vIndex0));
                }
            }
            else
            {
                for (int s = 0; s < IC_STEP; ++s)
                {
                    int icVec = icBase + s;
                    vector<T.UnpackedType, 4> v0 = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
                    if ((uint)icVec < (uint)ICVEC && (uint)tileIdx0 < (uint)params.numTiles)
                    {
                        int vIndex0 = (pos * ICVEC + icVec) * params.numTiles + tileIdx0;
                        v0 = unpackToVec4<T>(loadAligned<T.Vec4Alignment>(V4 + vIndex0));
                    }
                    s_Vblk0[s][laneTile] = v0;
                }
            }
        }

        // Load weights for this oc-block:
        // IMPORTANT: This must be a *cooperative* staging load (like the original prototype),
        // otherwise we overfetch weights by ~32x and the kernel becomes dramatically slower.
        // Total entries in s_Wblk: IC_STEP * TILE_OCV * 4 = 1024 vec4 loads per CTA.
        if (fullOcBlock && fullIcStep)
        {
            for (int idx = tid; idx < IC_STEP * TILE_OCV * 4; idx += 256)
            {
                int o = idx & 3;      // 0..3
                int t = idx >> 2;     // 0..255
                int ocvLocal = t & 15; // 0..15
                int s = t >> 4;       // 0..15

                int icVec = icBase + s;
                int ocVec = ocBlockBase + ocvLocal;
                int wBase = ((pos * ICVEC + icVec) * OCVEC + ocVec) * 4;
                s_Wblk[s][ocvLocal][o] = unpackToVec4<T>(loadAligned<T.Vec4Alignment>(W4 + (wBase + o)));
            }
        }
        else
        {
            for (int idx = tid; idx < IC_STEP * TILE_OCV * 4; idx += 256)
            {
                int o = idx & 3;
                int t = idx >> 2;
                int ocvLocal = t & 15;
                int s = t >> 4;

                int icVec = icBase + s;
                int ocVec = ocBlockBase + ocvLocal;
                vector<T.UnpackedType, 4> w = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
                if ((uint)icVec < (uint)ICVEC && (uint)ocVec < (uint)OCVEC)
                {
                    int wBase = ((pos * ICVEC + icVec) * OCVEC + ocVec) * 4;
                    w = unpackToVec4<T>(loadAligned<T.Vec4Alignment>(W4 + (wBase + o)));
                }
                s_Wblk[s][ocvLocal][o] = w;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // Compute for IC_STEP values.
        if (fullIcStep)
        {
            [unroll]
            for (int s = 0; s < IC_STEP; ++s)
            {
                vector<T.UnpackedType, 4> v0 = s_Vblk0[s][laneTile];
                acc00 = acc00 + dot4_to_vec4<T>(v0, s_Wblk[s][laneOCV][0], s_Wblk[s][laneOCV][1], s_Wblk[s][laneOCV][2], s_Wblk[s][laneOCV][3]);
                acc01 = acc01 + dot4_to_vec4<T>(v0, s_Wblk[s][laneOCV + 8][0], s_Wblk[s][laneOCV + 8][1], s_Wblk[s][laneOCV + 8][2], s_Wblk[s][laneOCV + 8][3]);
            }
        }
        else
        {
            for (int s = 0; s < IC_STEP; ++s)
            {
                int icVec = icBase + s;
                if ((uint)icVec >= (uint)ICVEC) continue;
                vector<T.UnpackedType, 4> v0 = s_Vblk0[s][laneTile];
                acc00 = acc00 + dot4_to_vec4<T>(v0, s_Wblk[s][laneOCV][0], s_Wblk[s][laneOCV][1], s_Wblk[s][laneOCV][2], s_Wblk[s][laneOCV][3]);
                acc01 = acc01 + dot4_to_vec4<T>(v0, s_Wblk[s][laneOCV + 8][0], s_Wblk[s][laneOCV + 8][1], s_Wblk[s][laneOCV + 8][2], s_Wblk[s][laneOCV + 8][3]);
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // M layout: [(pos * ocVecCount + ocVec) * numTiles + tileIdx]
    if ((uint)tileIdx0 < (uint)params.numTiles)
    {
        if ((uint)ocVec0 < (uint)OCVEC)
        {
            int outIndex00 = (pos * OCVEC + ocVec0) * params.numTiles + tileIdx0;
            storeAligned<T.Vec4Alignment>(M4 + outIndex00, packVec4<T>(acc00));
            if ((uint)ocVec1 < (uint)OCVEC)
            {
                int outIndex01 = (pos * OCVEC + ocVec1) * params.numTiles + tileIdx0;
                storeAligned<T.Vec4Alignment>(M4 + outIndex01, packVec4<T>(acc01));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (CM): Winograd-domain GEMM (half* IO, CoopMat)
// Expected packed layouts (half*), written as [a][b][c][d] with [d] fastest:
//   V[pos][icVecPair][tile][lane]
//   weightsU[pos][icVecPair][ocVec][o][lane]
//   M[pos][ocVec][tile][o]  (vector<half,4> per ocVec)
// This is effectively computing a batch gemm where pos is the batch index.
// Logical GEMM per pos:
//   A: [numTiles x inChannels], B: [inChannels x outChannels], M: [numTiles x outChannels]
//   A(tile, k) = V[pos][k / vecLen][tile][k % vecLen]          (vecLen=8 for half)
//   B(k, oc)   = weightsU[pos][k / vecLen][oc / 4][oc % 4][k % vecLen]
//   M(tile, oc) accumulates across k (inChannels).
//
// Linear indices:
//   V       = V[((pos * icVecPairCount + icVecPair) * numTiles + tile) * 8 + lane]
//   weightsU= weightsU[(((pos * icVecPairCount + icVecPair) * ocVecCount + ocVec) * 4 + o) * 8 + lane]
//   M       = M[((pos * ocVecCount + ocVec) * numTiles + tile) * 4 + o]
// ---------------------------------------------------------------------------

[numthreads(WG_SIZE, 1, 1)]
void winogradDomainGemmF43_cm<
    let WG_SIZE : int,
    let TILE_M : int,
    let TILE_N : int,
    let TILE_K : int
>(
    ConstantBuffer<WinogradDomainGemmF43CmParams, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    WinogradDomainGemmF43CmParams p = params;

    int tileBlockBase = int(groupId.x) * TILE_M;
    int ocBlockBase = int(groupId.y) * TILE_N;
    int pos = int(groupId.z);

    int tileBase = tileBlockBase;
    int outBase = ocBlockBase;

    uint numTiles = (uint)p.numTiles;
    uint inChannels = (uint)p.inChannels;
    uint outChannels = (uint)p.outChannels;
    uint icVecPairCount = (inChannels + 7) >> 3;
    uint ocVecCount = outChannels >> 2;

    var acc = linalg.CoopMat<float, MemoryScope.Workgroup, TILE_M, TILE_N, linalg.CoopMatMatrixUse.MatrixAccumulator>(0.0f);

    // Stage V/W (v2 packed layout) into shared memory tiles for CoopMat loads.
    static const uint Ash_stride = TILE_K + 8;
    static const uint Bsh_stride = TILE_N + 8;
    static groupshared half sA[TILE_M * Ash_stride];
    static groupshared half sB[TILE_K * Bsh_stride];

    bool fullTileBlock = (uint(tileBase) + uint(TILE_M)) <= numTiles;
    bool fullOutBlock = (uint(outBase) + uint(TILE_N)) <= outChannels;
    uint kTiles = (inChannels + uint(TILE_K) - 1) / uint(TILE_K);
    for (uint kTile = 0; kTile < kTiles; ++kTile)
    {
        if (kTile > 0)
            GroupMemoryBarrierWithGroupSync();

        uint kBase = kTile * uint(TILE_K);
        bool fullKBlock = (kBase + uint(TILE_K)) <= inChannels;

        uint kVecCountTile = (uint(TILE_K) + 7) >> 3;

        if (fullTileBlock && fullKBlock)
        {
            for (uint r = groupThreadId.x; r < uint(TILE_M); r += uint(WG_SIZE))
            {
                uint row = uint(tileBase) + r;
                uint icVecPairBase = (kBase >> 3);
                for (uint kVec = 0; kVec < kVecCountTile; ++kVec)
                {
                    uint icVecPair = icVecPairBase + kVec;
                    uint vIndex = (uint(pos) * icVecPairCount + icVecPair) * numTiles + row;
                    Half8 v8 = loadAlignedHalf8(p.V + vIndex * 8);

                    uint cBase = kVec << 3;
                    [unroll]
                    for (uint lane = 0; lane < 4; ++lane)
                    {
                        uint c = cBase + lane;
                        sA[r * Ash_stride + c] = v8.lo[lane];
                    }
                    [unroll]
                    for (uint lane = 0; lane < 4; ++lane)
                    {
                        uint c = cBase + lane + 4;
                        sA[r * Ash_stride + c] = v8.hi[lane];
                    }
                }
            }
        }
        else
        {
            for (uint r = groupThreadId.x; r < uint(TILE_M); r += uint(WG_SIZE))
            {
                uint row = uint(tileBase) + r;
                uint icVecPairBase = (kBase >> 3);
                for (uint kVec = 0; kVec < kVecCountTile; ++kVec)
                {
                    uint icVecPair = icVecPairBase + kVec;

                    Half8 v8 = Half8(half(0));
                    if (row < numTiles && icVecPair < icVecPairCount)
                    {
                        uint vIndex = (uint(pos) * icVecPairCount + icVecPair) * numTiles + row;
                        v8 = loadAlignedHalf8(p.V + vIndex * 8);
                    }

                    uint cBase = kVec << 3;
                    [unroll]
                    for (uint lane = 0; lane < 8; ++lane)
                    {
                        uint c = cBase + lane;
                        uint k = kBase + c;
                        half v = (k < inChannels) ? v8[lane] : half(0);
                        if (c < uint(TILE_K))
                            sA[r * Ash_stride + c] = v;
                    }
                }
            }
        }

        if (fullOutBlock && fullKBlock)
        {
            for (uint idx = groupThreadId.x; idx < kVecCountTile * uint(TILE_N); idx += uint(WG_SIZE))
            {
                uint kVec = idx / uint(TILE_N);
                uint c = idx - kVec * uint(TILE_N);
                uint col = uint(outBase) + c;
                uint icVecPair = (kBase >> 3) + kVec;

                uint ocVec = col >> 2;
                uint o = col & 3;
                uint wIndex = ((uint(pos) * icVecPairCount + icVecPair) * ocVecCount + ocVec) * 4 + o;
                Half8 w8 = loadAlignedHalf8(p.weightsU + wIndex * 8);

                uint rBase = kVec << 3;
                [unroll]
                for (uint lane = 0; lane < 4; ++lane)
                {
                    uint r = rBase + lane;
                    sB[r * Bsh_stride + c] = w8.lo[lane];
                }
                [unroll]
                for (uint lane = 0; lane < 4; ++lane)
                {
                    uint r = rBase + lane + 4;
                    sB[r * Bsh_stride + c] = w8.hi[lane];
                }
            }
        }
        else
        {
            for (uint idx = groupThreadId.x; idx < kVecCountTile * uint(TILE_N); idx += uint(WG_SIZE))
            {
                uint kVec = idx / uint(TILE_N);
                uint c = idx - kVec * uint(TILE_N);
                uint col = uint(outBase) + c;
                uint icVecPair = (kBase >> 3) + kVec;

                Half8 w8 = Half8(half(0));
                if (icVecPair < icVecPairCount && col < outChannels)
                {
                    uint ocVec = col >> 2;
                    uint o = col & 3;
                    uint wIndex = ((uint(pos) * icVecPairCount + icVecPair) * ocVecCount + ocVec) * 4 + o;
                    w8 = loadAlignedHalf8(p.weightsU + wIndex * 8);
                }

                uint rBase = kVec << 3;
                [unroll]
                for (uint lane = 0; lane < 8; ++lane)
                {
                    uint r = rBase + lane;
                    uint k = kBase + r;
                    half w = (k < inChannels) ? w8[lane] : half(0);
                    if (r < uint(TILE_K))
                        sB[r * Bsh_stride + c] = w;
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        let matA =
            linalg.CoopMat<half, MemoryScope.Workgroup, TILE_M, TILE_K, linalg.CoopMatMatrixUse.MatrixA>
                .Load<linalg.CoopMatMatrixLayout.RowMajor, TILE_M * Ash_stride>(sA, 0, Ash_stride);

        let matB =
            linalg.CoopMat<half, MemoryScope.Workgroup, TILE_K, TILE_N, linalg.CoopMatMatrixUse.MatrixB>
                .Load<linalg.CoopMatMatrixLayout.RowMajor, TILE_K * Bsh_stride>(sB, 0, Bsh_stride);

        acc = linalg.coopMatMulAdd<float, false>(matA, matB, acc);
    }

    let outMat =
        linalg.CoopMat<half, MemoryScope.Workgroup, TILE_M, TILE_N, linalg.CoopMatMatrixUse.MatrixAccumulator>(acc);

    half* M = p.M;
    outMat.MapElement((uint r, uint c, half val) =>
    {
        uint row = tileBase + r;
        uint col = outBase + c;
        if (row < numTiles && col < outChannels)
        {
            uint ocVec = col >> 2;
            uint lane = col & 3;
            uint index = ((uint(pos) * ocVecCount + ocVec) * numTiles + row) * 4 + lane;
            M[index] = val;
        }
        return val;
    });
}

// ---------------------------------------------------------------------------
// Kernel 3: Output transform (consume M, write output via ISink)
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void winogradOutputTransformBlock16<
    int inChannels,
    int outChannels,
    T : ITensorElement,
    TInput : IExpr<T>,
    FOutput : IExpr<T>,
    TSink : ISink<T>
>(
    ConstantBuffer<WinogradNonFusedParams<T, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int TILE_O = 4;
    static const int TILE_I = 6;
    static const int TILES_PER_CTA = 4;
    static const int BLOCK_O = TILE_O * TILES_PER_CTA; // 16

    static const int OCVEC = outChannels / 4;

    int blockX = int(groupId.x);
    int blockY = int(groupId.y);
    int z = int(groupId.z);
    int batch = z / OCVEC;
    int ocVec = z - batch * OCVEC;
    if ((uint)batch >= (uint)params.batchSize) return;

    int baseY = blockY * BLOCK_O;
    int baseX = blockX * BLOCK_O;

    int localY = int(groupThreadId.y); // 0..15
    int localX = int(groupThreadId.x); // 0..15
    int outY = baseY + localY;
    int outX = baseX + localX;
    bool validOut = (uint)outY < (uint)params.outputImageHeight && (uint)outX < (uint)params.outputImageWidth;

    int tileY = localY >> 2;  // 0..3
    int tileX = localX >> 2;  // 0..3
    int tileGroup = tileY * TILES_PER_CTA + tileX; // 0..15
    int inTileY = localY & 3;
    int inTileX = localX & 3;

    // Global tile coords within the tile grid
    int tileGlobalY = blockY * TILES_PER_CTA + tileY;
    int tileGlobalX = blockX * TILES_PER_CTA + tileX;
    bool validTile = (uint)tileGlobalY < (uint)params.numTilesH && (uint)tileGlobalX < (uint)params.numTilesW;
    int tileIdx = (batch * params.numTilesH + tileGlobalY) * params.numTilesW + tileGlobalX;

    // Shared M for this ocVec (float4 over 4 output channels, in unpacked precision)
    static groupshared vector<T.UnpackedType, 4> s_M[16][36];

    vector<T, 4>* M4 = (vector<T, 4>*)params.M;

    // Each lane loads 2-3 Winograd positions
    int laneInTile = inTileY * 4 + inTileX; // 0..15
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
            int mIndex = (pos * OCVEC + ocVec) * params.numTiles + tileIdx;
            s_M[tileGroup][pos] = unpackToVec4<T>(loadAligned<T.Vec4Alignment>(M4 + mIndex));
        }
    }
    else
    {
        vector<T.UnpackedType, 4> z4 = vecSplat<T.UnpackedType, 4>(T.UnpackedType(0));
        [unroll]
        for (int pi = 0; pi < 3; ++pi)
        {
            int pos = posList[pi];
            if (pos < 0 || pos >= 36) continue;
            s_M[tileGroup][pos] = z4;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Output transform (AT*M*A) for this output pixel, vectorized over 4 output channels.
    // Stage 1: col transform -> temp[4][6], but we only need one row (inTileY).
    T.UnpackedType c2 = T.UnpackedType(2);
    T.UnpackedType c4 = T.UnpackedType(4);
    T.UnpackedType c8 = T.UnpackedType(8);

    vector<T.UnpackedType, 4> tcol[6];
    [unroll]
    for (int col = 0; col < 6; ++col)
    {
        vector<T.UnpackedType, 4> m0 = s_M[tileGroup][0 * 6 + col];
        vector<T.UnpackedType, 4> m1 = s_M[tileGroup][1 * 6 + col];
        vector<T.UnpackedType, 4> m2 = s_M[tileGroup][2 * 6 + col];
        vector<T.UnpackedType, 4> m3 = s_M[tileGroup][3 * 6 + col];
        vector<T.UnpackedType, 4> m4 = s_M[tileGroup][4 * 6 + col];
        vector<T.UnpackedType, 4> m5 = s_M[tileGroup][5 * 6 + col];

        if (inTileY == 0)      tcol[col] = m0 + m1 + m2 + m3 + m4;
        else if (inTileY == 1) tcol[col] = (m1 - m2) + ((m3 * c2) - (m4 * c2));
        else if (inTileY == 2) tcol[col] = m1 + m2 + (m3 * c4) + (m4 * c4);
        else                   tcol[col] = (m1 - m2) + ((m3 * c8) - (m4 * c8)) + m5;
    }

    vector<T.UnpackedType, 4> y;
    vector<T.UnpackedType, 4> tt0 = tcol[0];
    vector<T.UnpackedType, 4> tt1 = tcol[1];
    vector<T.UnpackedType, 4> tt2 = tcol[2];
    vector<T.UnpackedType, 4> tt3 = tcol[3];
    vector<T.UnpackedType, 4> tt4 = tcol[4];
    vector<T.UnpackedType, 4> tt5 = tcol[5];

    if (inTileX == 0)      y = tt0 + tt1 + tt2 + tt3 + tt4;
    else if (inTileX == 1) y = (tt1 - tt2) + ((tt3 * c2) - (tt4 * c2));
    else if (inTileX == 2) y = tt1 + tt2 + (tt3 * c4) + (tt4 * c4);
    else                   y = (tt1 - tt2) + ((tt3 * c8) - (tt4 * c8)) + tt5;

    // Add bias (bias is padded to ceilDiv(outChannels,4)*4 in C++).
    vector<T, 4>* bias4 = (vector<T, 4>*)params.bias;
    y = y + unpackToVec4<T>(loadAligned<T.Vec4Alignment>(bias4 + ocVec));

    if (validOut)
    {
        // Apply outputTransform as a single vec4 operation and store via sink as vec4.
        vector<T.UnpackedType, 4> y2 =
            params.outputTransform.evalVec4(batch, outY, outX, ocVec, y);
        params.outputImage.storeVec4(batch, outY, outX, ocVec, y2);
    }
}
