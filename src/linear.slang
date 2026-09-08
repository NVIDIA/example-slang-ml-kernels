// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// TElement is the input/output storage element type (e.g. half for FP16, float for FP32).
// The matmul accumulator always uses FP32 internally; TElement controls how buffers in
// the input expression, output expression, and sink are read/written.
struct LinearParams<
    TElement : ITensorElement,
    TWeightElement : ITensorElement,
    TBiasElement : ITensorElement,
    TIn : IExpr<TElement>,
    TSink : ISink<TElement>,
    FOut : IExpr<TElement>>
{
    TIn input;
    FOut outFunc;      // Value Transformer (Pull-based)
    TSink outputSink;  // Address/Storage Transformer (Push-based)
    TWeightElement* weights;  // Weights in element type TWeightElement
    TBiasElement* bias;       // Bias in element type TBiasElement
    float inputScale;
    float outputScale;
    uint M; // Batch * Seq
    uint K; // DimIn
    uint N; // DimOut
    uint has_bias;
};

// ============================================================================
// Optimized Tiled GEMM with Register Blocking
// ============================================================================
// Each thread computes THREAD_M x THREAD_N output elements (register blocking)
// This increases arithmetic intensity and reduces shared memory traffic per output
//
// Block dimensions: (TILE_N/THREAD_N, TILE_M/THREAD_M, 1)
// Default: TILE_M=64, TILE_N=64 with THREAD_M=4, THREAD_N=4 → 16x16 = 256 threads
//
// Key optimizations:
// 1. Register blocking: each thread computes 4x4=16 outputs instead of 1
// 2. Transposed B tile for coalesced shared memory access during compute
// 3. Outer product formulation for efficient register reuse

static const int THREAD_M = 4;  // Each thread computes 2 rows
static const int THREAD_N = 4;  // Each thread computes 2 cols

struct Max<int a, int b>
{
    static const int value = a>b?a:b;
}

[numthreads(Max<TILE_N / THREAD_N, 1>.value, Max<TILE_M / THREAD_M, 1>.value, 1)]
void linearTiled<
    let TILE_M : int,
    let TILE_N : int,
    let TILE_K : int,
    let USE_SCALES : bool,
    TElement : ITensorElement,
    TWeightElement : ITensorElement,
    TBiasElement : ITensorElement,
    TIn : IExpr<TElement>,
    TSink : ISink<TElement>,
    FOut : IExpr<TElement>>(
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID,
    ConstantBuffer<LinearParams<TElement, TWeightElement, TBiasElement, TIn, TSink, FOut>, CDataLayout> params)
{
    // Thread and block dimensions
    static const int THREADS_X = TILE_N / THREAD_N;
    static const int THREADS_Y = TILE_M / THREAD_M;
    static const int THREADS_PER_BLOCK = THREADS_X * THREADS_Y;
    static const int TILE_KV = TILE_K / 4;
    static const int TILE_NV = TILE_N / 4;

    // Shared memory tiles - use input/weight unpacked types to conserve shared memory.
    // Conversion to float happens when loading into registers for accumulation.
    static groupshared TElement.UnpackedType s_A[TILE_M][TILE_K + 1]; // +1 to avoid bank conflicts
    static groupshared TWeightElement.UnpackedType s_B[TILE_K][TILE_N + 1]; // Transposed layout

    uint threadIdX = groupThreadID.x;
    uint threadIdY = groupThreadID.y;
    uint localThreadId = threadIdY * THREADS_X + threadIdX;

    // Base output position for this thread
    uint baseRow = groupID.y * TILE_M + threadIdY * THREAD_M;
    uint baseCol = groupID.x * TILE_N + threadIdX * THREAD_N;

    // Register file for accumulating results
    float acc[THREAD_M][THREAD_N];
    [unroll]
    for (int m = 0; m < THREAD_M; m++)
    {
        [unroll]
        for (int n = 0; n < THREAD_N; n++)
            acc[m][n] = 0.0f;
    }

    TElement.UnpackedType emptyInput = TElement.UnpackedType(0);
    let emptyVec4 = vector<TElement.UnpackedType, 4>(
            TElement.UnpackedType(0));

    // Optional vec4 views for aligned loads (only used when N is multiple of 4).
    vector<TWeightElement, 4>* weightsP4 = (vector<TWeightElement, 4>*)params.weights;
    vector<TBiasElement, 4>* biasP4 = (vector<TBiasElement, 4>*)params.bias;

    float invScale = USE_SCALES ? params.inputScale : 1.0f;

    // Loop over K dimension in tiles
    uint numTiles = (params.K + TILE_K - 1) / TILE_K;
    for (uint t = 0; t < numTiles; t++)
    {
        uint kTileStart = t * TILE_K;

        // --- Collaborative Load Input A into s_A[TILE_M][TILE_K] ---
        // Fast-path: vec4 loads when K%4==0 and TILE_K%4==0.
        if (((params.K & 3) == 0) && ((TILE_K & 3) == 0))
        {
            for (uint i = localThreadId; i < TILE_M * TILE_KV; i += THREADS_PER_BLOCK)
            {
                uint localRow = i / TILE_KV;
                uint localKV = i % TILE_KV;
                uint globalRow = groupID.y * TILE_M + localRow;
                uint kVec = (kTileStart >> 2) + localKV;
                uint globalK = kVec << 2;

                if (globalRow < params.M && (globalK + 3) < params.K)
                {
                    vector<TElement.UnpackedType, 4> a4 =
                        params.input.evalVec4(int(globalRow), int(kVec), emptyVec4);
                    uint kBase = localKV << 2;
                    if (USE_SCALES)
                    {
                        s_A[localRow][kBase + 0] =
                            TElement.UnpackedType(a4[0].as<float>() * invScale);
                        s_A[localRow][kBase + 1] =
                            TElement.UnpackedType(a4[1].as<float>() * invScale);
                        s_A[localRow][kBase + 2] =
                            TElement.UnpackedType(a4[2].as<float>() * invScale);
                        s_A[localRow][kBase + 3] =
                            TElement.UnpackedType(a4[3].as<float>() * invScale);
                    }
                    else
                    {
                        s_A[localRow][kBase + 0] = a4[0];
                        s_A[localRow][kBase + 1] = a4[1];
                        s_A[localRow][kBase + 2] = a4[2];
                        s_A[localRow][kBase + 3] = a4[3];
                    }
                }
                else
                {
                    uint kBase = localKV << 2;
                    s_A[localRow][kBase + 0] = TElement.UnpackedType(0);
                    s_A[localRow][kBase + 1] = TElement.UnpackedType(0);
                    s_A[localRow][kBase + 2] = TElement.UnpackedType(0);
                    s_A[localRow][kBase + 3] = TElement.UnpackedType(0);
                }
            }
        }
        else
        {
            for (uint i = localThreadId; i < TILE_M * TILE_K; i += THREADS_PER_BLOCK)
            {
                uint localRow = i / TILE_K;
                uint localK = i % TILE_K;
                uint globalRow = groupID.y * TILE_M + localRow;
                uint globalK = kTileStart + localK;

                if (globalRow < params.M && globalK < params.K)
                {
                    TElement.UnpackedType aVal =
                        params.input.eval(Coord(globalRow, globalK), emptyInput);
                    if (USE_SCALES)
                    {
                        s_A[localRow][localK] =
                            TElement.UnpackedType(aVal.as<float>() * invScale);
                    }
                    else
                        s_A[localRow][localK] = aVal;
                }
                else
                {
                    s_A[localRow][localK] = TElement.UnpackedType(0);
                }
            }
        }

        // --- Collaborative Load Weights B into s_B[TILE_K][TILE_N] (transposed) ---
        // NOTE: Weights are stored transposed on GPU as weightsT[K, N] (k-major).
        // Load B (transposed layout: weightsT[globalK * N + globalCol]).
        //
        // Fast-path when N%4==0: aligned vec4 loads over N then scatter into scalar s_B.
        if (((params.N & 3) == 0))
        {
            uint nVecCount = params.N >> 2;
            for (uint i = localThreadId; i < TILE_K * TILE_NV; i += THREADS_PER_BLOCK)
            {
                uint localK = i / TILE_NV;
                uint localNVec = i % TILE_NV;
                uint globalK = kTileStart + localK;
                uint nVec = groupID.x * TILE_NV + localNVec;

                uint colBase = localNVec << 2;
                if (globalK < params.K && nVec < nVecCount)
                {
                    uint idx4 = globalK * nVecCount + nVec;
                    vector<TWeightElement, 4> packed =
                        loadAligned<TWeightElement.Vec4Alignment>(weightsP4 + idx4);
                    vector<TWeightElement.UnpackedType, 4> w4In = unpackToVec4<TWeightElement>(packed);
                    s_B[localK][colBase + 0] = w4In[0];
                    s_B[localK][colBase + 1] = w4In[1];
                    s_B[localK][colBase + 2] = w4In[2];
                    s_B[localK][colBase + 3] = w4In[3];
                }
                else
                {
                    s_B[localK][colBase + 0] = TWeightElement.UnpackedType(0);
                    s_B[localK][colBase + 1] = TWeightElement.UnpackedType(0);
                    s_B[localK][colBase + 2] = TWeightElement.UnpackedType(0);
                    s_B[localK][colBase + 3] = TWeightElement.UnpackedType(0);
                }
            }
        }
        else
        {
            for (uint i = localThreadId; i < TILE_N * TILE_K; i += THREADS_PER_BLOCK)
            {
                uint localK = i / TILE_N;
                uint localCol = i % TILE_N;
                uint globalCol = groupID.x * TILE_N + localCol;
                uint globalK = kTileStart + localK;

                if (globalCol < params.N && globalK < params.K)
                {
                    s_B[localK][localCol] =
                        params.weights[globalK * params.N + globalCol].unpack();
                }
                else
                {
                    s_B[localK][localCol] = TWeightElement.UnpackedType(0);
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // --- Compute: each thread computes THREAD_M x THREAD_N outputs ---
        // Load from shared memory (input/weight types) into float registers for FP32 accumulation.
        [unroll]
        for (uint k = 0; k < TILE_K; k++)
        {
            // Load A values into float registers (THREAD_M values)
            float regA[THREAD_M];
            [unroll]
            for (int m = 0; m < THREAD_M; m++)
                regA[m] = s_A[threadIdY * THREAD_M + m][k].as<float>();

            // Load B values into float registers (THREAD_N values)
            float regB[THREAD_N];
            [unroll]
            for (int n = 0; n < THREAD_N; n++)
                regB[n] = s_B[k][threadIdX * THREAD_N + n].as<float>();

            // Outer product accumulation in FP32
            [unroll]
            for (int m = 0; m < THREAD_M; m++)
            {
                [unroll]
                for (int n = 0; n < THREAD_N; n++)
                    acc[m][n] = acc[m][n] + regA[m] * regB[n];
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // --- Writeback: each thread writes THREAD_M x THREAD_N outputs ---
    [unroll]
    for (int m = 0; m < THREAD_M; m++)
    {
        uint row = baseRow + m;
        if (row >= params.M) continue;

        // Bias vec4 fast-path; handle baseCol not 4-aligned when THREAD_N != 4.
        bool canBiasVec4 =
            (params.has_bias != 0) && ((params.N & 3) == 0) && ((baseCol + 3) < params.N);
        uint biasVecOffset = baseCol & 3;
        float4 bias4 = 0.0f;
        if (canBiasVec4)
        {
            uint nVec = baseCol >> 2;
            vector<TBiasElement, 4> b =
                loadAligned<TBiasElement.Vec4Alignment>(biasP4 + nVec);
            vector<TBiasElement.UnpackedType, 4> bUnpacked = unpackToVec4<TBiasElement>(b);
            bias4 = float4(
                bUnpacked[0].as<float>(),
                bUnpacked[1].as<float>(),
                bUnpacked[2].as<float>(),
                bUnpacked[3].as<float>());
        }

        [unroll]
        for (int n = 0; n < THREAD_N; n++)
        {
            uint col = baseCol + n;
            if (col >= params.N) continue;

            float result = acc[m][n];
            if (USE_SCALES)
            {
                float scale =
                    float(params.outputScale);
                result = result * scale;
            }

            if (params.has_bias != 0)
                result = result +
                         (canBiasVec4 ? bias4[biasVecOffset + n]
                                      : params.bias[col].unpack().as<float>());

            Coord outCoord = Coord(row, col);
            TElement.UnpackedType outVal = params.outFunc.eval(outCoord, TElement.UnpackedType(result));
            params.outputSink.store(outCoord, outVal);
        }
    }
}


Half8 loadAlignedHalf8(half* ptr)
{
    uint4 u = loadAligned<16>((uint4*)ptr);
    return bit_cast<Half8>(u);
}

// ============================================================================
// CoopMat Linear Kernel (tensor core path)
// ============================================================================
// Uses CoopMat MMA on TElement. Intended for TILE_M/TILE_N/TILE_K shapes
// that are supported by the backend (e.g., m8n32k16).
// INBOUNDS: true if dimension of input and output are divisible by tile dimensions
[numthreads(WG_SIZE, 1, 1)]
void linearTiled_cm<
    let WG_SIZE : uint,
    let TILE_M : int,
    let TILE_N : int,
    let TILE_K : int,
    let INBOUNDS : bool,
    let USE_SCALES : bool,
    TElement : ITensorElement & ICoopElement,
    TWeightElement : ITensorElement & ICoopElement,
    TBiasElement : ITensorElement & ICoopElement,
    TIn : IExpr<TElement>,
    TSink : ISink<TElement>,
    FOut : IExpr<TElement>
>(
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID,
    ConstantBuffer<LinearParams<TElement, TWeightElement, TBiasElement, TIn, TSink, FOut>, CDataLayout> params)
{
    typealias MatATInput =
        linalg.CoopMat<TElement, MemoryScope.Workgroup, TILE_M, TILE_K, linalg.CoopMatMatrixUse.MatrixA>;
    typealias MatATWeight =
        linalg.CoopMat<TWeightElement, MemoryScope.Workgroup, TILE_M, TILE_K, linalg.CoopMatMatrixUse.MatrixA>;
    typealias MatBTWeight =
        linalg.CoopMat<TWeightElement, MemoryScope.Workgroup, TILE_K, TILE_N, linalg.CoopMatMatrixUse.MatrixB>;
    // Always use float (FP32) for the MMA accumulator. Hardware doesn't support BF16
    // accumulators, and FP32 gives maximum precision.
    typealias MatCTCompute =
        linalg.CoopMat<float, MemoryScope.Workgroup, TILE_M, TILE_N, linalg.CoopMatMatrixUse.MatrixAccumulator>;

    uint tid = groupThreadID.x;
    uint baseRow = groupID.y * TILE_M;
    uint baseCol = groupID.x * TILE_N;

    static const bool inputIsContiguous = INBOUNDS && TIn.isContiguousBuffer && !USE_SCALES;
    static const bool useDirectB = INBOUNDS;
    static const bool usesShared = (!inputIsContiguous) || (!useDirectB);
    
    static const uint Ash_stride = TILE_K + 8;
    static const uint Bsh_stride = TILE_N + 8;
    // A is always staged in the input-typed tile (Ash_i). For USE_SCALES (FP8), the values are
    // scaled/clamped on the way in and quantized to the weight type via the CoopMat conversion
    // (MatATWeight(matA)). Loading a CoopMat directly from an FP8 groupshared tile is miscompiled
    // by some drivers once M spans multiple tiles, so we avoid it.
    static groupshared TElement Ash_i[TILE_M * Ash_stride];
    static groupshared TWeightElement Bsh[TILE_K * Bsh_stride]; // K x N
    static const uint TILE_NV = TILE_N / 4;
    static const uint TILE_KV = TILE_K / 4;

    var zeroInput = TElement.pack(TElement.UnpackedType(0));
    var zeroWeight = TWeightElement.pack(TWeightElement.UnpackedType(0));
    var emptyVec4 = vector<TElement.UnpackedType, 4>(TElement.UnpackedType(0));
    float invScaleF = USE_SCALES ? params.inputScale : 1.0f;

    MatCTCompute matC;
    matC.fill(0.0f);

    uint numKTiles = INBOUNDS ? (params.K / TILE_K) : ((params.K + TILE_K - 1) / TILE_K);
    for (uint kt = 0; kt < numKTiles; kt++)
    {
        if (kt > 0)
            GroupMemoryBarrierWithGroupSync();

        uint kStart = kt * TILE_K;

        // Load A tile [TILE_M, TILE_K] (vec4 path; assumes alignment)
        if (!inputIsContiguous)
        {
            for (uint i = tid; i < uint(TILE_M * TILE_KV); i += WG_SIZE)
            {
                uint m = i / TILE_KV;
                uint kVec = i % TILE_KV;
                uint globalRow = baseRow + m;
                uint globalKVec = (kStart >> 2) + kVec;
                uint globalK = globalKVec << 2;
                uint idx = m * Ash_stride + (kVec << 2);
                if (INBOUNDS || (globalRow < params.M && (globalK + 3) < params.K))
                {
                    vector<TElement.UnpackedType, 4> a4 =
                        params.input.evalVec4(int(globalRow), int(globalKVec), emptyVec4);
                    if (USE_SCALES)
                    {
                        // Scale + clamp to the weight (FP8) range, but store the result in the
                        // input-typed shared tile (Ash_i). The FP8 quantization then happens via
                        // the CoopMat type conversion below (MatATWeight(matA)), exactly like the
                        // non-scaled path. This deliberately avoids loading a cooperative matrix
                        // directly from an FP8 groupshared tile, which some drivers miscompile:
                        // results are correct for a single M tile but diverge once M spans
                        // multiple tiles.
                        float minV = TWeightElement.minVal().as<float>();
                        float maxV = TWeightElement.maxVal().as<float>();
                        float s0 = clamp(a4[0].as<float>() * invScaleF, minV, maxV);
                        float s1 = clamp(a4[1].as<float>() * invScaleF, minV, maxV);
                        float s2 = clamp(a4[2].as<float>() * invScaleF, minV, maxV);
                        float s3 = clamp(a4[3].as<float>() * invScaleF, minV, maxV);
                        Ash_i[idx + 0] = TElement.pack(TElement.UnpackedType(s0));
                        Ash_i[idx + 1] = TElement.pack(TElement.UnpackedType(s1));
                        Ash_i[idx + 2] = TElement.pack(TElement.UnpackedType(s2));
                        Ash_i[idx + 3] = TElement.pack(TElement.UnpackedType(s3));
                    }
                    else
                    {
                        Ash_i[idx + 0] = TElement.pack(a4[0]);
                        Ash_i[idx + 1] = TElement.pack(a4[1]);
                        Ash_i[idx + 2] = TElement.pack(a4[2]);
                        Ash_i[idx + 3] = TElement.pack(a4[3]);
                    }
                }
                else
                {
                    // Both scaled (FP8) and non-scaled paths now stage A in the input-typed tile.
                    Ash_i[idx + 0] = zeroInput;
                    Ash_i[idx + 1] = zeroInput;
                    Ash_i[idx + 2] = zeroInput;
                    Ash_i[idx + 3] = zeroInput;
                }
            }
        }

        if (!useDirectB)
        {
            // Load B tile [TILE_K, TILE_N] (weights are [K, N], vec4 path; assumes alignment)
            uint nVecCount = params.N >> 2;
            vector<TWeightElement, 4>* weightsP4 = (vector<TWeightElement, 4>*)params.weights;
            for (uint i = tid; i < uint(TILE_K * TILE_NV); i += WG_SIZE)
            {
                uint k = i / TILE_NV;
                uint nVec = i % TILE_NV;
                uint globalK = kStart + k;
                uint globalNVec = (baseCol >> 2) + nVec;
                uint idx = k * Bsh_stride + (nVec << 2);
                if (globalK < params.K && globalNVec < nVecCount)
                {
                    uint idx4 = globalK * nVecCount + globalNVec;
                    vector<TWeightElement, 4> packed =
                        loadAligned<TWeightElement.Vec4Alignment>(weightsP4 + idx4);
                    Bsh[idx + 0] = packed[0];
                    Bsh[idx + 1] = packed[1];
                    Bsh[idx + 2] = packed[2];
                    Bsh[idx + 3] = packed[3];
                }
                else
                {
                    Bsh[idx + 0] = zeroWeight;
                    Bsh[idx + 1] = zeroWeight;
                    Bsh[idx + 2] = zeroWeight;
                    Bsh[idx + 3] = zeroWeight;
                }
            }
        }

        if (usesShared)
            GroupMemoryBarrierWithGroupSync();

        MatATWeight matACvt;
        if (USE_SCALES && inputIsContiguous)
        {
            // FP16 input: load directly as CoopMat<half>, scale, clamp, convert to FP8.
            // No shared memory needed for A.
            let inputView = params.input.getContiguousBuffer<2>();
            let aLayout =
                linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                    .Dimension(params.M&(~15u), params.K&(~15u))
                    .Stride(inputView.strides[0]&(~15u), 1)
                    .Slice(baseRow&(~15u), TILE_M, kStart&(~15u), TILE_K);
            MatATInput zeroA = {zeroInput};
            MatATInput matA = MatATInput.Load(inputView.data, zeroA, aLayout);
            // Scale in FP16: matA *= invScale, then clamp to weight type range.
            TElement.UnpackedType scaleVal = TElement.UnpackedType(invScaleF);
            TElement.UnpackedType minV = TWeightElement.minVal().as<TElement.UnpackedType>();
            TElement.UnpackedType maxV = TWeightElement.maxVal().as<TElement.UnpackedType>();
            matA = matA.MapElement((uint r, uint c, TElement elem) =>
            {
                TElement.UnpackedType v = elem.unpack() * scaleVal;
                v = TElement.UnpackedType.min(TElement.UnpackedType.max(v, minV), maxV);
                return TElement.pack(v);
            });
            matACvt = MatATWeight(matA);
        }
        else
        {
            // BF16 and FP8 (scaled) both land here: A is staged in Ash_i (input type) and the
            // FP8 quantization happens through the CoopMat conversion MatATWeight(matA).
            MatATInput matA;
            if (inputIsContiguous)
            {
                let inputView = params.input.getContiguousBuffer<2>();
                let aLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                        .Dimension(params.M&(~15u), params.K&(~15u))
                        .Stride(inputView.strides[0]&(~15u), 1)
                        .Slice(baseRow&(~15u), TILE_M, kStart&(~15u), TILE_K);
                MatATInput zeroA = {zeroInput};
                matA = MatATInput.Load(inputView.data, zeroA, aLayout);
            }
            else
            {
                matA = MatATInput.Load<linalg.CoopMatMatrixLayout.RowMajor, TILE_M * Ash_stride>(
                    Ash_i,
                    0,
                    Ash_stride);
            }
            matACvt = MatATWeight(matA);
        }
        MatBTWeight matB;
        if (useDirectB)
        {
            let bLayout =
                linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                    .Dimension(params.K&(~15u), params.N&(~15u))
                    .Stride(params.N&(~15u), 1)
                    .Slice(kStart&(~15u), TILE_K, baseCol&(~15u), TILE_N);
            MatBTWeight zeroB = {zeroWeight};
            matB = MatBTWeight.Load(params.weights, zeroB, bLayout);
        }
        else
        {
            matB = MatBTWeight.Load<linalg.CoopMatMatrixLayout.RowMajor, TILE_K * Bsh_stride>(
                Bsh,
                0,
                Bsh_stride);
        }

        matC = linalg.coopMatMulAdd<float, false>(matACvt, matB, matC);
    }

    // Apply output scale via CoopMat scalar multiply.
    if (USE_SCALES)
    {
        matC = matC * params.outputScale;
    }

    // Write back results via MapElement. Only outFunc and outputSink are accessed through
    // p1 (early fields in the struct that Slang captures correctly).
    LinearParams<TElement, TWeightElement, TBiasElement, TIn, TSink, FOut> p1 = params;
    uint baseRowLocal = baseRow;
    uint baseColLocal = baseCol;
    uint MLocal = params.M;
    uint NLocal = params.N;
    matC = matC.MapElement((uint r, uint c, float elem) =>
    {
        uint globalRow = baseRowLocal + r;
        uint globalCol = baseColLocal + c;
        if (!INBOUNDS && (globalRow >= MLocal || globalCol >= NLocal))
            return elem;
        if (p1.has_bias != 0)
        {
            elem = elem + p1.bias[globalCol].unpack().as<float>();
        }
        Coord outCoord = Coord(globalRow, globalCol);
        TElement.UnpackedType outVal = p1.outFunc.eval(outCoord, TElement.UnpackedType(elem));
        p1.outputSink.store(outCoord, outVal);
        return elem;
    });
}

// ============================================================================
// Warp-Cooperative GEMV Kernel - Optimized for small batch sizes (1-8)
// ============================================================================
// Key optimizations:
// 1. Input vector cached in shared memory - loaded once, reused for all N
// 2. Warp-cooperative reduction: 32 threads split K, use WaveActiveSum
// 3. Each warp handles multiple output columns to maximize parallelism
//
// Thread organization:
// - Block has GEMV_WARPS_PER_BLOCK warps (e.g., 8 warps = 256 threads)
// - Each warp handles GEMV_COLS_PER_WARP output columns
// - Within each column, 32 threads split the K reduction
//
// Dispatch: x = ceil(N / (GEMV_WARPS_PER_BLOCK * GEMV_COLS_PER_WARP)), y = batchSize, z = 1

static const int GEMV_WARP_SIZE = 32;
static const int GEMV_WARPS_PER_BLOCK = 8;     // 8 warps = 256 threads
static const int GEMV_COLS_PER_WARP = 4;       // Each warp handles 4 output columns
static const int GEMV_BLOCK_SIZE = GEMV_WARP_SIZE * GEMV_WARPS_PER_BLOCK;  // 256
static const int GEMV_COLS_PER_BLOCK = GEMV_WARPS_PER_BLOCK * GEMV_COLS_PER_WARP;  // 32
static const int GEMV_K_TILE = 1024;           // How much K to cache in shared memory at once

// 2D GEMV tiling:
// - Split the block warps into (rowWarps, colWarps) so each row gets multiple warps worth of columns.
// - Total warps per block stays at 8.
// Tuned defaults (higher per-block work):
// - 4 warps per row
// - each warp computes 8 columns (2 vec4s) => 32 columns per row per block
// - 2 rows per block (4*2 = 8 warps total)
static const int GEMV2D_WARPS_PER_ROW = 4;
static const int GEMV2D_NVEC_PER_WARP = 2; // 2 vec4s => 8 columns
static const int GEMV2D_ROWS_PER_BLOCK = GEMV_WARPS_PER_BLOCK / GEMV2D_WARPS_PER_ROW; // 2 rows
static const int GEMV2D_COLS_PER_WARP = GEMV2D_NVEC_PER_WARP * 4; // 8 cols
static const int GEMV2D_COLS_PER_BLOCK = GEMV2D_WARPS_PER_ROW * GEMV2D_COLS_PER_WARP; // 32 cols

[numthreads(GEMV_BLOCK_SIZE, 1, 1)]
void linearGemv<
    let TILE_M : int,
    let TILE_N : int,
    let TILE_K : int,
    let USE_SCALES : bool,
    TElement : ITensorElement,
    TWeightElement : ITensorElement,
    TBiasElement : ITensorElement,
    TIn : IExpr<TElement>,
    TSink : ISink<TElement>,
    FOut : IExpr<TElement>>(
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID,
    ConstantBuffer<LinearParams<TElement, TWeightElement, TBiasElement, TIn, TSink, FOut>, CDataLayout> params)
{
    // Shared memory for input vector tile (use input element type to conserve shared memory)
    static groupshared TElement.UnpackedType s_input[GEMV_K_TILE];
    
    uint localThreadId = groupThreadID.x;
    uint batchIdx = groupID.y;  // Which batch item this block handles
    
    // Warp and lane indices
    uint warpId = localThreadId / GEMV_WARP_SIZE;
    uint laneId = localThreadId % GEMV_WARP_SIZE;
    
    // Which output columns this warp handles
    uint baseCol = groupID.x * GEMV_COLS_PER_BLOCK + warpId * GEMV_COLS_PER_WARP;
    
    TElement.UnpackedType emptyInput = TElement.UnpackedType(0);
    
    // Accumulators:
    // - Fast path: one vec4 (4 columns) per warp when baseCol is vec4-aligned and N%4==0.
    // - Fallback: scalar per-column accumulators.
    float4 acc4 = 0.0f;
    float acc[GEMV_COLS_PER_WARP];
    for (int c = 0; c < GEMV_COLS_PER_WARP; c++)
        acc[c] = 0.0f;

    bool canVec4 = ((params.N & 3) == 0) && ((baseCol & 3) == 0) && ((baseCol + 3) < params.N);
    uint nVecCount = params.N >> 2;
    uint baseNVec = baseCol >> 2;
    if (baseNVec >= nVecCount) canVec4 = false;

    vector<TWeightElement, 4>* weightsP4_base = (vector<TWeightElement, 4>*)params.weights;
    vector<TBiasElement, 4>* biasP4 = (vector<TBiasElement, 4>*)params.bias;
    
    // Process K in tiles to cache input in shared memory
    uint numKTiles = (params.K + GEMV_K_TILE - 1) / GEMV_K_TILE;
    
    float invScale = USE_SCALES ? params.inputScale : 1.0f;

    for (uint kTile = 0; kTile < numKTiles; kTile++)
    {
        uint kTileStart = kTile * GEMV_K_TILE;
        uint kTileEnd = min(kTileStart + GEMV_K_TILE, params.K);
        uint kTileSize = kTileEnd - kTileStart;
        
        // Collaboratively load input vector tile into shared memory
        for (uint i = localThreadId; i < kTileSize; i += GEMV_BLOCK_SIZE)
        {
            uint globalK = kTileStart + i;
            TElement.UnpackedType inVal =
                params.input.eval(Coord(batchIdx, globalK), emptyInput);
            if (USE_SCALES)
            {
                s_input[i] =
                    TElement.UnpackedType(inVal.as<float>() * invScale);
            }
            else
                s_input[i] = inVal;
        }
        
        GroupMemoryBarrierWithGroupSync();
        
        // Each lane processes K elements strided by warp size
        // Lane 0: k=0,32,64,... Lane 1: k=1,33,65,...
        if (canVec4)
        {
            // Vectorized weights path: load 4 contiguous columns as one vec4 per K.
            float4 partial4 = 0.0f;
            for (uint k = laneId; k < kTileSize; k += GEMV_WARP_SIZE)
            {
                uint globalK = kTileStart + k;
                float inVal = s_input[k].as<float>();

                // weights stored transposed as [K, N] => row-major for fixed globalK.
                vector<TWeightElement, 4>* wRowP4 =
                    weightsP4_base + ((globalK * nVecCount) + baseNVec);
                vector<TWeightElement, 4> packed =
                    loadAligned<TWeightElement.Vec4Alignment>(wRowP4);
                vector<TWeightElement.UnpackedType, 4> w4In =
                    unpackToVec4<TWeightElement>(packed);
                float4 w4 = float4(
                        w4In[0].as<float>(),
                        w4In[1].as<float>(),
                        w4In[2].as<float>(),
                        w4In[3].as<float>());
                partial4 = partial4 + w4 * inVal;
            }

            // Reduce all 4 components across the warp.
            float4 sum4 = float.waveActiveSum<4>(partial4);
            if (laneId == 0)
                acc4 = acc4 + sum4;
        }
        else
        {
            // Scalar fallback (handles tails / misalignment).
            for (int c = 0; c < GEMV_COLS_PER_WARP; c++)
            {
                uint col = baseCol + c;
                if (col < params.N)
                {
                    float partialSum = 0.0f;
                    for (uint k = laneId; k < kTileSize; k += GEMV_WARP_SIZE)
                    {
                        uint globalK = kTileStart + k;
                        float inVal = s_input[k].as<float>();
                        // weights stored transposed as [K, N]
                        TWeightElement.UnpackedType wIn =
                            params.weights[globalK * params.N + col].unpack();
                        float w =
                            wIn.as<float>();
                        partialSum = partialSum + inVal * w;
                    }
                    acc[c] = acc[c] + partialSum.waveActiveSum();
                }
            }
        }
        
        GroupMemoryBarrierWithGroupSync();
    }
    
    // Only lane 0 of each warp writes the final results
    if (laneId == 0)
    {
        if (canVec4)
        {
            float4 result4 = acc4;
            if (USE_SCALES)
            {
                float scale =
                    float(params.outputScale);
                result4 = result4 * scale;
            }
            if (params.has_bias != 0)
            {
                vector<TBiasElement, 4> b4p =
                    loadAligned<TBiasElement.Vec4Alignment>(biasP4 + baseNVec);
                vector<TBiasElement.UnpackedType, 4> bUnpacked = unpackToVec4<TBiasElement>(b4p);
                result4 = result4 + float4(
                    bUnpacked[0].as<float>(),
                    bUnpacked[1].as<float>(),
                    bUnpacked[2].as<float>(),
                    bUnpacked[3].as<float>());
            }
            vector<TElement.UnpackedType, 4> result4Cvt;
            result4Cvt[0] = TElement.UnpackedType(result4[0]);
            result4Cvt[1] = TElement.UnpackedType(result4[1]);
            result4Cvt[2] = TElement.UnpackedType(result4[2]);
            result4Cvt[3] = TElement.UnpackedType(result4[3]);
            vector<TElement.UnpackedType, 4> outV = params.outFunc.evalVec4(int(batchIdx), int(baseNVec), result4Cvt);
            params.outputSink.storeVec4(int(batchIdx), int(baseNVec), outV);
        }
        else
        {
            for (int c = 0; c < GEMV_COLS_PER_WARP; c++)
            {
                uint col = baseCol + c;
                if (col < params.N)
                {
                    float result = acc[c];
                    if (USE_SCALES)
                    {
                        float scale =
                            float(params.outputScale);
                        result = result * scale;
                    }
                    if (params.has_bias != 0)
                        result = result + params.bias[col].unpack().as<float>();
                    Coord outCoord = Coord(batchIdx, col);
                    TElement.UnpackedType outVal = params.outFunc.eval(outCoord, TElement.UnpackedType(result));
                    params.outputSink.store(outCoord, outVal);
                }
            }
        }
    }
}
