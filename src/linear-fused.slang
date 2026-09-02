// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// =============================================================================
// Fused 2-Layer Linear Kernel
// =============================================================================
// Computes: output = Layer2(Activation(Layer1(input)))
// where each layer is: y = x @ W^T + bias
//
// This eliminates the intermediate buffer between layers by keeping the hidden
// activation in shared memory (scalar path) or registers (tensor core path).
//
// Memory traffic comparison (M = batch, K = input, H = hidden, N = output):
//   Unfused: Read M*K, Write M*H, Read M*H, Write M*N = 2*M*K + 2*M*H + 2*M*N
//   Fused:   Read M*K, Write M*N                     = M*K + M*N
//
// Savings: 2*M*H memory traffic eliminated!

// =============================================================================
// Shared buffer with specializable dimensions (allows host to set size)
// =============================================================================
struct SharedBuffer<T : ITensorElement, let Id : int, let Rows : int, let Cols : int>
{
    static groupshared T.UnpackedType data[Rows][Cols + 1];  // +1 for bank conflict avoidance
}

// =============================================================================
// LinearLayer - encapsulates a single layer's parameters
// =============================================================================
struct LinearLayer<T : ITensorElement, FPost : IExpr<T>>
{
    T* weights;       // Transposed: [inDim, outDim]
    T* bias;          // [outDim] or null
    FPost postExpr;   // Applied after matmul+bias (activation, residual add, etc.)
    uint inDim;       // K dimension
    uint outDim;      // N dimension
    uint has_bias;    // Whether bias is present
}

// =============================================================================
// FusedLinear2Params - top-level kernel parameters
// =============================================================================
struct FusedLinear2Params<
    T : ITensorElement,
    TIn : IExpr<T>,
    F1 : IExpr<T>,
    F2 : IExpr<T>,
    TSink : ISink<T>
>
{
    TIn inputExpr;                    // Global input expression
    LinearLayer<T, F1> layer1;        // First layer with its post-expr
    LinearLayer<T, F2> layer2;        // Second layer with its post-expr
    TSink outputSink;                 // Global output sink
    uint M;                           // Batch size (rows)
}

// =============================================================================
// Helper: Apply activation using post-expression
// =============================================================================
[ForceInline]
T.UnpackedType applyLayerPost<T : ITensorElement, FPost : IExpr<T>>(
    FPost postExpr,
    uint row, uint col,
    T.UnpackedType val)
{
    // The post-expression receives the matmul+bias result as kernelOutput
    return postExpr.eval(Coord(row, col), val);
}

// =============================================================================
// Fused 2-Layer Linear Kernel - Scalar Path with Register Blocking
// =============================================================================
// Uses chunked streaming over hidden dimension to fit in shared memory.
// Each thread computes THREAD_M x THREAD_N output elements.

[numthreads(TILE_N / THREAD_N, TILE_M / THREAD_M, 1)]
void fusedLinear2Tiled<
    let TILE_M : int,      // Rows per block (e.g., 32)
    let TILE_N : int,      // Output cols per block (e.g., 64)
    let TILE_K : int,      // K-tile for GEMM (e.g., 32)
    let TILE_H : int,      // Hidden chunk size (e.g., 64)
    let THREAD_M : int,    // Rows per thread (e.g., 4)
    let THREAD_N : int,    // Cols per thread (e.g., 4)
    let USE_COOPMAT : int, // Use CoopMat tensor core path
    T : ITensorElement,
    TIn : IExpr<T>,
    F1 : IExpr<T>,
    F2 : IExpr<T>,
    TSink : ISink<T>
>(
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID,
    ConstantBuffer<FusedLinear2Params<T, TIn, F1, F2, TSink>, CDataLayout> params)
{
    static const int THREADS_X = TILE_N / THREAD_N;
    static const int THREADS_Y = TILE_M / THREAD_M;
    static const int THREADS_PER_BLOCK = THREADS_X * THREADS_Y;
    
    // Shared memory buffers (tiled only; never scale with full K/H/N)
    typealias S_Input  = SharedBuffer<T, 0, TILE_M, TILE_K>; // Input tile
    typealias S_W1     = SharedBuffer<T, 1, TILE_K, TILE_H>; // W1 tile
    typealias S_W2     = SharedBuffer<T, 2, TILE_H, TILE_N>; // W2 tile
    typealias S_Hidden = SharedBuffer<T, 3, TILE_M, TILE_H>; // Hidden activations

    // CoopMat shared tiles (half-precision)
    static const int TC_A_STRIDE = TILE_K + 1;
    static const int TC_W1_STRIDE = TILE_H + 1;
    static const int TC_W2_STRIDE = TILE_N + 1;
    static groupshared half TC_A[TILE_M * TC_A_STRIDE];
    static groupshared half TC_W1[TILE_K * TC_W1_STRIDE];
    static groupshared half TC_W2[TILE_H * TC_W2_STRIDE];
    
    uint threadIdX = groupThreadID.x;
    uint threadIdY = groupThreadID.y;
    uint localThreadId = threadIdY * THREADS_X + threadIdX;
    
    uint baseRow = groupID.y * TILE_M;
    uint baseCol = groupID.x * TILE_N;
    
    // Thread's base position within tile
    uint localBaseRow = threadIdY * THREAD_M;
    uint localBaseCol = threadIdX * THREAD_N;
    
    T.UnpackedType emptyVal = T.UnpackedType(0);
    vector<T.UnpackedType, 4> emptyVec4 =
        vector<T.UnpackedType, 4>(emptyVal, emptyVal, emptyVal, emptyVal);
    vector<T, 4>* bias2P4 = (vector<T, 4>*)params.layer2.bias;
    
    // Output accumulators (stay in registers across all H chunks)
    T.UnpackedType outputAcc[THREAD_M][THREAD_N];
    [unroll] for (int m = 0; m < THREAD_M; m++)
        [unroll] for (int n = 0; n < THREAD_N; n++)
            outputAcc[m][n] = T.UnpackedType(0);
    
    uint K = params.layer1.inDim;   // Input dimension
    uint H = params.layer1.outDim;  // Hidden dimension
    uint N = params.layer2.outDim;  // Output dimension

    if (USE_COOPMAT != 0)
    {
        linalg::CoopMat<half, MemoryScope.Workgroup, TILE_M, TILE_N, linalg::CoopMatMatrixUse.MatrixAccumulator>
            matOut;
        matOut.fill(half(0.0f));

        uint numHChunks = (H + TILE_H - 1) / TILE_H;
        for (uint hc = 0; hc < numHChunks; hc++)
        {
            uint hStart = hc * TILE_H;
            uint hEnd = min(hStart + TILE_H, H);
            uint hCount = hEnd - hStart;
            if (hCount == 0) continue;

            linalg::CoopMat<half, MemoryScope.Workgroup, TILE_M, TILE_H, linalg::CoopMatMatrixUse.MatrixAccumulator>
                matHidden;
            matHidden.fill(half(0.0f));

            uint numKTiles = (K + TILE_K - 1) / TILE_K;
            for (uint kt = 0; kt < numKTiles; kt++)
            {
                uint kStart = kt * TILE_K;

                // Load input tile [TILE_M, TILE_K] into TC_A
                for (uint i = localThreadId; i < TILE_M * TILE_K; i += THREADS_PER_BLOCK)
                {
                    uint m = i / TILE_K;
                    uint lk = i % TILE_K;
                    uint globalRow = baseRow + m;
                    uint globalK = kStart + lk;
                    uint idx = m * TC_A_STRIDE + lk;

                    if (globalRow < params.M && globalK < K)
                    {
                        T.UnpackedType v = params.inputExpr.eval(Coord(globalRow, globalK), emptyVal);
                        TC_A[idx] = half(v.toFloat());
                    }
                    else
                    {
                        TC_A[idx] = half(0.0f);
                    }
                }

                // Load W1 tile [TILE_K, hCount] into TC_W1
                for (uint i = localThreadId; i < TILE_K * TILE_H; i += THREADS_PER_BLOCK)
                {
                    uint lk = i / TILE_H;
                    uint lh = i % TILE_H;
                    uint gk = kStart + lk;
                    uint gh = hStart + lh;
                    uint idx = lk * TC_W1_STRIDE + lh;

                    if (gk < K && gh < H)
                        TC_W1[idx] = half(params.layer1.weights[gk * H + gh].unpack().toFloat());
                    else
                        TC_W1[idx] = half(0.0f);
                }

                GroupMemoryBarrierWithGroupSync();

                let matA =
                    linalg::CoopMat<half, MemoryScope.Workgroup, TILE_M, TILE_K,
                        linalg::CoopMatMatrixUse.MatrixA>
                        ::Load<linalg::CoopMatMatrixLayout.RowMajor, TILE_M * TC_A_STRIDE>(
                            TC_A, 0, TC_A_STRIDE);
                let matB =
                    linalg::CoopMat<half, MemoryScope.Workgroup, TILE_K, TILE_H,
                        linalg::CoopMatMatrixUse.MatrixB>
                        ::Load<linalg::CoopMatMatrixLayout.RowMajor, TILE_K * TC_W1_STRIDE>(
                            TC_W1, 0, TC_W1_STRIDE);

                matHidden =
                    linalg::coopMatMulAdd<half, false, half, half, half, MemoryScope.Workgroup,
                        TILE_M, TILE_K, TILE_H>(matA, matB, matHidden);

                // Ensure all threads are done with shared tiles before the next iteration overwrites them.
                GroupMemoryBarrierWithGroupSync();
            }

            // Apply Layer 1 bias + activation inside the accumulator.
            FusedLinear2Params<T, TIn, F1, F2, TSink> p1 = params;
            uint baseRowLocal = baseRow;
            uint hStartLocal = hStart;
            uint MLocal = params.M;
            uint HLocal = H;
            matHidden = matHidden.MapElement((uint r, uint c, half elem) =>
            {
                uint globalRow = baseRowLocal + r;
                uint globalH = hStartLocal + c;
                if (globalRow < MLocal && globalH < HLocal)
                {
                    T.UnpackedType val = (T.UnpackedType)elem;
                    if (p1.layer1.has_bias != 0)
                        val = val + p1.layer1.bias[globalH].unpack();
                    val = p1.layer1.postExpr.eval(Coord(globalRow, globalH), val);
                    return half(val.toFloat());
                }
                return half(0.0f);
            });

            // Convert accumulator to MatrixA for layer 2.
            let matHiddenA = matHidden.convertUse<linalg::CoopMatMatrixUse.MatrixA>();

            // Load W2 tile [hCount, TILE_N] into TC_W2
            for (uint i = localThreadId; i < TILE_H * TILE_N; i += THREADS_PER_BLOCK)
            {
                uint lh = i / TILE_N;
                uint ln = i % TILE_N;
                uint gh = hStart + lh;
                uint gn = baseCol + ln;
                uint idx = lh * TC_W2_STRIDE + ln;

                if (gh < H && gn < N)
                    TC_W2[idx] = half(params.layer2.weights[gh * N + gn].unpack().toFloat());
                else
                    TC_W2[idx] = half(0.0f);
            }

            GroupMemoryBarrierWithGroupSync();

            let matB2 =
                linalg::CoopMat<half, MemoryScope.Workgroup, TILE_H, TILE_N,
                    linalg::CoopMatMatrixUse.MatrixB>
                    ::Load<linalg::CoopMatMatrixLayout.RowMajor, TILE_H * TC_W2_STRIDE>(
                        TC_W2, 0, TC_W2_STRIDE);

            matOut =
                linalg::coopMatMulAdd<half, false, half, half, half, MemoryScope.Workgroup,
                    TILE_M, TILE_H, TILE_N>(matHiddenA, matB2, matOut);

            GroupMemoryBarrierWithGroupSync();
        }

        // Finalize: apply layer 2 bias + post, write to output.
        FusedLinear2Params<T, TIn, F1, F2, TSink> p2 = params;
        uint baseRowLocal = baseRow;
        uint baseColLocal = baseCol;
        uint MLocal = params.M;
        uint NLocal = N;
        matOut = matOut.MapElement((uint r, uint c, half elem) =>
        {
            uint globalRow = baseRowLocal + r;
            uint globalCol = baseColLocal + c;
            if (globalRow < MLocal && globalCol < NLocal)
            {
                T.UnpackedType val = (T.UnpackedType)elem;
                if (p2.layer2.has_bias != 0)
                    val = val + p2.layer2.bias[globalCol].unpack();
                Coord outCoord = Coord(globalRow, globalCol);
                val = p2.layer2.postExpr.eval(outCoord, val);
                p2.outputSink.store(outCoord, val);
            }
            return elem;
        });
        return;
    }
    
    // =========================================================================
    // Stream over hidden dimension in chunks
    // =========================================================================
    uint numHChunks = (H + TILE_H - 1) / TILE_H;
    
    for (uint hc = 0; hc < numHChunks; hc++)
    {
        uint hStart = hc * TILE_H;
        uint hEnd = min(hStart + TILE_H, H);
        uint hCount = hEnd - hStart;
        
        // =================================================================
        // Layer 1: S_Input → S_Hidden (hidden chunk)
        // =================================================================
        
        // Initialize hidden accumulators (in shared memory for this chunk)
        for (uint i = localThreadId; i < TILE_M * TILE_H; i += THREADS_PER_BLOCK)
        {
            uint m = i / TILE_H;
            uint h = i % TILE_H;
            S_Hidden.data[m][h] = T.UnpackedType(0);
        }
        GroupMemoryBarrierWithGroupSync();
        
        // Accumulate over K dimension
        uint numKTiles = (K + TILE_K - 1) / TILE_K;
        for (uint kt = 0; kt < numKTiles; kt++)
        {
            uint kStart = kt * TILE_K;
            
            // Load input tile [TILE_M, TILE_K] for this K-tile
            if (((K & 3) == 0) && ((TILE_K & 3) == 0))
            {
                static const int TILE_KV = TILE_K / 4;
                for (uint i = localThreadId; i < TILE_M * TILE_KV; i += THREADS_PER_BLOCK)
                {
                    uint m = i / TILE_KV;
                    uint lkVec = i % TILE_KV;
                    uint globalRow = baseRow + m;
                    uint kVec = (kStart >> 2) + lkVec;
                    uint globalK = kVec << 2;
                    
                    if (globalRow < params.M && (globalK + 3) < K)
                    {
                        vector<T.UnpackedType, 4> a4 =
                            params.inputExpr.evalVec4(int(globalRow), int(kVec), emptyVec4);
                        uint kBase = lkVec << 2;
                        S_Input.data[m][kBase + 0] = a4[0];
                        S_Input.data[m][kBase + 1] = a4[1];
                        S_Input.data[m][kBase + 2] = a4[2];
                        S_Input.data[m][kBase + 3] = a4[3];
                    }
                    else
                    {
                        uint kBase = lkVec << 2;
                        S_Input.data[m][kBase + 0] = T.UnpackedType(0);
                        S_Input.data[m][kBase + 1] = T.UnpackedType(0);
                        S_Input.data[m][kBase + 2] = T.UnpackedType(0);
                        S_Input.data[m][kBase + 3] = T.UnpackedType(0);
                    }
                }
            }
            else
            {
                for (uint i = localThreadId; i < TILE_M * TILE_K; i += THREADS_PER_BLOCK)
                {
                    uint m = i / TILE_K;
                    uint lk = i % TILE_K;
                    uint globalRow = baseRow + m;
                    uint globalK = kStart + lk;
                    
                    if (globalRow < params.M && globalK < K)
                        S_Input.data[m][lk] = params.inputExpr.eval(Coord(globalRow, globalK), emptyVal);
                    else
                        S_Input.data[m][lk] = T.UnpackedType(0);
                }
            }
            
            // Load W1 tile [TILE_K, hCount] for this K-tile and H-chunk
            if (((H & 3) == 0) && ((TILE_H & 3) == 0))
            {
                static const int TILE_HV = TILE_H / 4;
                uint hVecCount = H >> 2;
                vector<T, 4>* w1P4 = (vector<T, 4>*)params.layer1.weights;
                for (uint i = localThreadId; i < TILE_K * TILE_HV; i += THREADS_PER_BLOCK)
                {
                    uint lk = i / TILE_HV;
                    uint lhVec = i % TILE_HV;
                    uint gk = kStart + lk;
                    uint ghVec = (hStart >> 2) + lhVec;
                    
                    uint hBase = lhVec << 2;
                    if (gk < K && ghVec < hVecCount)
                    {
                        uint idx4 = gk * hVecCount + ghVec;
                        vector<T, 4> packed =
                            loadAligned<T.Vec4Alignment>(w1P4 + idx4);
                        vector<T.UnpackedType, 4> w4 = vector<T.UnpackedType, 4>(
                            packed[0].unpack(), packed[1].unpack(), packed[2].unpack(), packed[3].unpack());
                        S_W1.data[lk][hBase + 0] = w4[0];
                        S_W1.data[lk][hBase + 1] = w4[1];
                        S_W1.data[lk][hBase + 2] = w4[2];
                        S_W1.data[lk][hBase + 3] = w4[3];
                    }
                    else
                    {
                        S_W1.data[lk][hBase + 0] = T.UnpackedType(0);
                        S_W1.data[lk][hBase + 1] = T.UnpackedType(0);
                        S_W1.data[lk][hBase + 2] = T.UnpackedType(0);
                        S_W1.data[lk][hBase + 3] = T.UnpackedType(0);
                    }
                }
            }
            else
            {
                for (uint i = localThreadId; i < TILE_K * TILE_H; i += THREADS_PER_BLOCK)
                {
                    uint lk = i / TILE_H;
                    uint lh = i % TILE_H;
                    uint gk = kStart + lk;
                    uint gh = hStart + lh;
                    
                    if (gk < K && gh < H)
                        S_W1.data[lk][lh] = params.layer1.weights[gk * H + gh].unpack();
                    else
                        S_W1.data[lk][lh] = T.UnpackedType(0);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            
            // Each thread accumulates its portion of hidden outputs
            // Using outer product style for register efficiency
            [unroll]
            for (uint k = 0; k < TILE_K; k++)
            {
                if (kStart + k >= K) break;
                
                // Load input values for this thread's rows
                T.UnpackedType regIn[THREAD_M];
                [unroll]
                for (int m = 0; m < THREAD_M; m++)
                    regIn[m] = S_Input.data[localBaseRow + m][k];
                
                // Accumulate into hidden (register blocking over THREAD_N hidden cols)
                for (uint hBase = 0; hBase < hCount; hBase += TILE_N)
                {
                    [unroll]
                    for (int n = 0; n < THREAD_N; n++)
                    {
                        uint h = hBase + localBaseCol + n;
                        if (h >= hCount) continue;
                        
                        T.UnpackedType wVal = S_W1.data[k][h];
                        [unroll]
                        for (int m = 0; m < THREAD_M; m++)
                        {
                            S_Hidden.data[localBaseRow + m][h] =
                                S_Hidden.data[localBaseRow + m][h] + regIn[m] * wVal;
                        }
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        
        // Apply Layer 1 bias and activation to S_Hidden
        for (uint i = localThreadId; i < TILE_M * hCount; i += THREADS_PER_BLOCK)
        {
            uint m = i / hCount;
            uint h = i % hCount;
            uint globalRow = baseRow + m;
            uint globalH = hStart + h;
            
            if (globalRow < params.M && globalH < H)
            {
                T.UnpackedType val = S_Hidden.data[m][h];
                
                // Add bias
                if (params.layer1.has_bias != 0)
                    val = val + params.layer1.bias[globalH].unpack();
                
                // Apply post-expression (activation)
                val = params.layer1.postExpr.eval(Coord(globalRow, globalH), val);
                
                S_Hidden.data[m][h] = val;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        
        // =================================================================
        // Layer 2: S_Hidden → outputAcc (accumulate)
        // =================================================================
        
        // Load W2 tile [hCount, TILE_N] for this H-chunk
        if (((N & 3) == 0) && ((TILE_N & 3) == 0))
        {
            static const int TILE_NV = TILE_N / 4;
            uint nVecCount = N >> 2;
            vector<T, 4>* w2P4 = (vector<T, 4>*)params.layer2.weights;
            for (uint i = localThreadId; i < TILE_H * TILE_NV; i += THREADS_PER_BLOCK)
            {
                uint lh = i / TILE_NV;
                uint lnVec = i % TILE_NV;
                uint gh = hStart + lh;
                uint gnVec = (baseCol >> 2) + lnVec;
                
                uint nBase = lnVec << 2;
                if (gh < H && gnVec < nVecCount)
                {
                    uint idx4 = gh * nVecCount + gnVec;
                    vector<T, 4> packed =
                        loadAligned<T.Vec4Alignment>(w2P4 + idx4);
                    vector<T.UnpackedType, 4> w4 = vector<T.UnpackedType, 4>(
                        packed[0].unpack(), packed[1].unpack(), packed[2].unpack(), packed[3].unpack());
                    S_W2.data[lh][nBase + 0] = w4[0];
                    S_W2.data[lh][nBase + 1] = w4[1];
                    S_W2.data[lh][nBase + 2] = w4[2];
                    S_W2.data[lh][nBase + 3] = w4[3];
                }
                else
                {
                    S_W2.data[lh][nBase + 0] = T.UnpackedType(0);
                    S_W2.data[lh][nBase + 1] = T.UnpackedType(0);
                    S_W2.data[lh][nBase + 2] = T.UnpackedType(0);
                    S_W2.data[lh][nBase + 3] = T.UnpackedType(0);
                }
            }
        }
        else
        {
            for (uint i = localThreadId; i < TILE_H * TILE_N; i += THREADS_PER_BLOCK)
            {
                uint lh = i / TILE_N;
                uint ln = i % TILE_N;
                uint gh = hStart + lh;
                uint gn = baseCol + ln;
                
                if (gh < H && gn < N)
                    S_W2.data[lh][ln] = params.layer2.weights[gh * N + gn].unpack();
                else
                    S_W2.data[lh][ln] = T.UnpackedType(0);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        
        // Each thread accumulates its THREAD_M x THREAD_N outputs
        [unroll]
        for (uint h = 0; h < hCount; h++)
        {
            T.UnpackedType regH[THREAD_M];
            [unroll]
            for (int m = 0; m < THREAD_M; m++)
                regH[m] = S_Hidden.data[localBaseRow + m][h];
            
            T.UnpackedType regW[THREAD_N];
            [unroll]
            for (int n = 0; n < THREAD_N; n++)
                regW[n] = S_W2.data[h][localBaseCol + n];
            
            [unroll]
            for (int m = 0; m < THREAD_M; m++)
            {
                [unroll]
                for (int n = 0; n < THREAD_N; n++)
                    outputAcc[m][n] = outputAcc[m][n] + regH[m] * regW[n];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    
    // =========================================================================
    // Finalize: Apply Layer 2 bias + post-expr, write to output
    // =========================================================================
        bool canVec4Store =
            ((N & 3) == 0) && ((TILE_N & 3) == 0) && ((THREAD_N & 3) == 0);
        
        [unroll]
        for (int m = 0; m < THREAD_M; m++)
        {
            uint globalRow = baseRow + localBaseRow + m;
            if (globalRow >= params.M) continue;
            
            if (canVec4Store)
            {
                for (int n = 0; n < THREAD_N; n += 4)
                {
                    uint globalColBase = baseCol + localBaseCol + n;
                    if ((globalColBase + 3) >= N) continue;
                    
                    vector<T.UnpackedType, 4> result =
                        vector<T.UnpackedType, 4>(
                            outputAcc[m][n + 0],
                            outputAcc[m][n + 1],
                            outputAcc[m][n + 2],
                            outputAcc[m][n + 3]);
                    
                    // Add bias
                    if (params.layer2.has_bias != 0)
                    {
                        uint vecId = globalColBase >> 2;
                        vector<T, 4> bias4p = loadAligned<T.Vec4Alignment>(bias2P4 + vecId);
                        vector<T.UnpackedType, 4> bias4 = vector<T.UnpackedType, 4>(
                            bias4p[0].unpack(), bias4p[1].unpack(), bias4p[2].unpack(), bias4p[3].unpack());
                        result[0] = result[0] + bias4[0];
                        result[1] = result[1] + bias4[1];
                        result[2] = result[2] + bias4[2];
                        result[3] = result[3] + bias4[3];
                    }
                    
                    uint vecId = globalColBase >> 2;
                    vector<T.UnpackedType, 4> outV =
                        params.layer2.postExpr.evalVec4(int(globalRow), int(vecId), result);
                    params.outputSink.storeVec4(int(globalRow), int(vecId), outV);
                }
            }
            else
            {
                [unroll]
                for (int n = 0; n < THREAD_N; n++)
                {
                    uint globalCol = baseCol + localBaseCol + n;
                    if (globalCol >= N) continue;
                    
                    T.UnpackedType val = outputAcc[m][n];
                    
                    // Add bias
                    if (params.layer2.has_bias != 0)
                        val = val + params.layer2.bias[globalCol].unpack();
                    
                    // Apply post-expression
                    Coord outCoord = Coord(globalRow, globalCol);
                    val = params.layer2.postExpr.eval(outCoord, val);
                    
                    // Write to output sink
                    params.outputSink.store(outCoord, val);
                }
            }
        }
}
