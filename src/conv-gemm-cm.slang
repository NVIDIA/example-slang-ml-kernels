// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// Implicit GEMM Conv2D kernels using CoopMat for tensor core acceleration.

// Parameters for coopmat conv kernels (IExpr/ISink + ggml-style params).
struct Conv2dCmParams<TElement : ITensorElement & ICoopElement, TInput : IExpr<TElement>, FOutput : IExpr<TElement>, TSink : ISink<TElement>>
{
    // Expression-based IO (productized path)
    TInput inputImage;
    FOutput outputTransform;
    TSink outputImage;

    // ggml-style params (kept for parity with conv2d_mm)
    TElement* dst_data;
    TElement* knl_data;
    TElement* src_data;

    uint Cout;
    uint Cin;
    uint N;

    uint W;
    uint H;
    uint OW;
    uint OH;

    uint nb01;
    uint nb02;
    uint nb03;

    uint nb11;
    uint nb12;
    uint nb13;

    uint nb1;
    uint nb2;
    uint nb3;

    uint OWmp;   uint OWL;
    uint OWOHmp; uint OWOHL;

    TElement* bias;
};
// ============================================================================
// NHWC CoopMat Conv2D – generic on TElement (half, BFloat16, etc.)
// Always uses float accumulator (FP32 gives maximum precision and BF16
// accumulators are not supported by hardware).
// ============================================================================
[numthreads(WG_SIZE, 1, 1)]
void conv2d_cm_nhwc<
    let WG_SIZE       : uint,
    let BS_K          : uint,
    let BS_CRS        : uint,
    let BS_NPQ        : uint,
    let TS_K          : uint,
    let USE_COLLECTIVES : uint,
    let SHMEM_PAD     : uint,
    let s0            : uint,
    let s1            : uint,
    let p0            : uint,
    let p1            : uint,
    let d0            : uint,
    let d1            : uint,
    let KW            : uint,
    let KH            : uint,
    let TRANSPOSE     : uint,
    TElement : ITensorElement & ICoopElement,
    TInput : IExpr<TElement>,
    FOutput : IExpr<TElement>,
    TSink : ISink<TElement>
>(
    ConstantBuffer<Conv2dCmParams<TElement, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    Conv2dCmParams<TElement, TInput, FOutput, TSink> p = params;

    uint tid = groupThreadId.x;

    uint K   = p.Cout;
    uint CRS = p.Cin * KH * KW;
    uint NPQ = p.N * p.OH * p.OW;

    // Number of blocktiles per input
    uint NB_CRS = (BS_CRS + CRS - 1) / BS_CRS;

    static const uint Ash_stride = BS_CRS + SHMEM_PAD;
    static const uint Bsh_stride = BS_NPQ + SHMEM_PAD;

    static const uint Ash_len = BS_K * Ash_stride;
    static const uint Bsh_len = BS_CRS * Bsh_stride;

    static groupshared TElement Ash[Ash_len];  // K x CRS
    static groupshared TElement Bsh[Bsh_len];  // CRS x NPQ

    // Threadtile sizes
    static const uint TS_NPQ = BS_K * BS_NPQ / WG_SIZE / TS_K;

    // Number of threadtiles per blocktile
    static const uint NT_K   = BS_K / TS_K;
    static const uint NT_NPQ = BS_NPQ / TS_NPQ;

    uint B_idx_K   = groupId.x;
    uint B_idx_NPQ = groupId.y + groupId.z * 512;

    uint T_y = tid / NT_NPQ;
    uint T_x = tid % NT_NPQ;

    uint Ar = tid / BS_CRS;
    uint Ac = tid % BS_CRS;
    static const uint ArpWg = WG_SIZE / BS_CRS;

    uint Br = tid / BS_CRS;
    uint Bc = tid % BS_CRS;
    static const uint BrpWg = WG_SIZE / BS_CRS;

    // Number of Cin tiles per (KH,KW) plane
    uint NB_CIN = (BS_CRS + p.Cin - 1) / BS_CRS;
    if (B_idx_NPQ * BS_NPQ >= NPQ)
        return;

    var zeroElem = TElement.pack(TElement.UnpackedType(0));

    // Always use float accumulator (FP32) for maximum precision.
    linalg::CoopMat<float, MemoryScope.Workgroup, BS_K, BS_NPQ, linalg::CoopMatMatrixUse.MatrixAccumulator> matC;
    matC.fill(float(0.0f));

    /* Advance block in CRS dim (NHWC-friendly: Cin is fastest in CRS)
       NOTE: vectorized loads did not improve perf for NHWC on this workload. */
    [loop] for (uint KH_idx_a = 0; KH_idx_a < KH; ++KH_idx_a)
    {
        [loop] for (uint KW_idx_a = 0; KW_idx_a < KW; ++KW_idx_a)
        {
            [loop] for (uint B_idx_CIN = 0; B_idx_CIN < NB_CIN; ++B_idx_CIN)
            {
                uint cinBase = B_idx_CIN * BS_CRS;
                uint Cin_idx_a = cinBase + Ac;

                /* Load kernel to A_block: (BS_K x BS_CRS)
                   Weight layout: [Cout, KH, KW, Cin] (fastest dim last) */
                [unroll] for (uint r_offset = 0; r_offset < BS_K; r_offset += ArpWg)
                {
                    uint B_ly    = r_offset + Ar;
                    uint B_lx    = Ac;
                    uint K_idx   = B_idx_K * BS_K + B_ly; /* Global K_idx (row index of A)*/
                    uint knl_idx = Cin_idx_a + KW_idx_a * p.nb01 + KH_idx_a * p.nb02 + K_idx * p.nb03;
                    uint max_idx = K * CRS - 1;
                    if (knl_idx > max_idx) knl_idx = max_idx;

                    TElement val = p.knl_data[knl_idx];
                    if (K_idx >= K || Cin_idx_a >= p.Cin)
                        val = zeroElem;
                    Ash[B_ly * Ash_stride + B_lx] = val;
                }

                /* Load input to B_block: (BS_CRS x BS_NPQ)
                   Bsh is row-major [C, NPQ] so row = channel, col = spatial. */
                [unroll] for (uint r_offset = 0; r_offset < BS_NPQ; r_offset += BrpWg)
                {
                    uint B_ly          = r_offset + Br;             /* NPQ row */
                    uint B_lx          = Bc;                         /* C col */
                    uint NPQ_idx       = B_idx_NPQ * BS_NPQ + B_ly;  /* Global NPQ index (column of B) */
                    uint N_idx         = fastdiv(NPQ_idx, p.OWOHmp, p.OWOHL); // divide by p.OH * p.OW;
                    uint NPQ_remainder = NPQ_idx - N_idx * p.OH * p.OW;
                    uint OH_idx        = fastdiv(NPQ_remainder, p.OWmp, p.OWL); // divide by p.OW;
                    uint OW_idx        = NPQ_remainder - OH_idx * p.OW;

                    uint Cin_idx_b = cinBase + B_lx;

                    uint H_idx_x_s1 = 0;
                    uint W_idx_x_s0 = 0;
                    uint H_idx = 0;
                    uint W_idx = 0;
                    if (TRANSPOSE != 0)
                    {
                        H_idx_x_s1 = OH_idx - KH_idx_a * d1 + p1;
                        W_idx_x_s0 = OW_idx - KW_idx_a * d0 + p0;
                        H_idx = H_idx_x_s1 / s1;
                        W_idx = W_idx_x_s0 / s0;
                    }
                    else
                    {
                        H_idx = OH_idx * s1 + KH_idx_a * d1 - p1;
                        W_idx = OW_idx * s0 + KW_idx_a * d0 - p0;
                    }

                    int src_idx = int(Cin_idx_b) +
                        int(W_idx) * int(p.nb11) +
                        int(H_idx) * int(p.nb12) +
                        int(N_idx) * int(p.nb13);
                    int max_src = int(p.N * p.H * p.W * p.Cin - 1);
                    if (src_idx < 0) src_idx = 0;
                    if (src_idx > max_src) src_idx = max_src;

                    TElement val = zeroElem;
                    if (Cin_idx_b < p.Cin && NPQ_idx < NPQ &&
                        H_idx < p.H && W_idx < p.W &&
                        (TRANSPOSE == 0 || ((H_idx_x_s1 - H_idx * s1) == 0 && (W_idx_x_s0 - W_idx * s0) == 0)))
                    {
                        val = TElement.pack(p.inputImage.eval(Coord(int(N_idx), int(H_idx), int(W_idx), int(Cin_idx_b)), TElement.UnpackedType(0)));
                    }
                    Bsh[B_lx * Bsh_stride + B_ly] = val;
                }

                GroupMemoryBarrierWithGroupSync();

                let matA =
                    linalg::CoopMat<TElement, MemoryScope.Workgroup, BS_K, BS_CRS, linalg::CoopMatMatrixUse.MatrixA>
                        ::Load<linalg::CoopMatMatrixLayout.RowMajor, BS_K * Ash_stride>(Ash, 0, Ash_stride);
                let matB =
                    linalg::CoopMat<TElement, MemoryScope.Workgroup, BS_CRS, BS_NPQ, linalg::CoopMatMatrixUse.MatrixB>
                        ::Load<linalg::CoopMatMatrixLayout.RowMajor, BS_CRS * Bsh_stride>(Bsh, 0, Bsh_stride);

                matC = linalg::coopMatMulAdd<float, false>(matA, matB, matC);

                // Ensure all threads are done with shared tiles before next iteration overwrites them.
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
    // Save C* (lambda only uses local state)
    Conv2dCmParams<TElement, TInput, FOutput, TSink> p1 = p;
    matC = matC.MapElement((uint r, uint c, float elem) => {
        uint K_idx   = B_idx_K * BS_K + r;
        uint NPQ_idx = B_idx_NPQ * BS_NPQ + c;
        uint N_idx   = fastdiv(NPQ_idx, p1.OWOHmp, p1.OWOHL); // divide by p1.OH * p1.OW
        uint OH_idx  = fastdiv(NPQ_idx - N_idx * p1.OH * p1.OW, p1.OWmp, p1.OWL); // divide by p1.OW
        uint OW_idx  = NPQ_idx - N_idx * p1.OH * p1.OW - OH_idx * p1.OW;
        uint NPQ = p1.N * p1.OH * p1.OW;
        if (K_idx < p1.Cout && NPQ_idx < NPQ)
        {
            float sum = elem + p1.bias[K_idx].unpack().as<float>();
            Coord outCoord = Coord(int(N_idx), int(OH_idx), int(OW_idx), int(K_idx));
            TElement.UnpackedType outVal = p1.outputTransform.eval(outCoord, TElement.UnpackedType(sum));
            p1.outputImage.store(outCoord, outVal);
        }
        return elem;
    });
}

// ============================================================================
// NCHW CoopMat Conv2D (copy of conv2d_mm_nchw, IExpr/ISink replaced)
// ============================================================================
[numthreads(WG_SIZE, 1, 1)]
void conv2d_cm_nchw<
    let WG_SIZE       : uint,
    let BS_K          : uint,
    let BS_CRS        : uint,
    let BS_NPQ        : uint,
    let TS_K          : uint,
    let USE_COLLECTIVES : uint,
    let SHMEM_PAD     : uint,
    let s0            : uint,
    let s1            : uint,
    let p0            : uint,
    let p1            : uint,
    let d0            : uint,
    let d1            : uint,
    let KW            : uint,
    let KH            : uint,
    let TRANSPOSE     : uint,
    TInput : IExpr<half>,
    FOutput : IExpr<half>,
    TSink : ISink<half>
>(
    ConstantBuffer<Conv2dCmParams<half, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    Conv2dCmParams<half, TInput, FOutput, TSink> p = params;

    uint tid = groupThreadId.x;

    uint K   = p.Cout;
    uint CRS = p.Cin * KH * KW;
    uint NPQ = p.N * p.OH * p.OW;

    // Number of blocktiles per input
    uint NB_CRS = (BS_CRS + CRS - 1) / BS_CRS;

    static const uint Ash_stride = BS_CRS + SHMEM_PAD;
    static const uint Bsh_stride = BS_NPQ + SHMEM_PAD;

    static const uint Ash_len = BS_K * Ash_stride;
    static const uint Bsh_len = BS_CRS * Bsh_stride;

    static groupshared half Ash[Ash_len];  // K x CRS
    static groupshared half Bsh[Bsh_len];  // CRS x NPQ

    // Threadtile sizes
    static const uint TS_NPQ = BS_K * BS_NPQ / WG_SIZE / TS_K;

    // Number of threadtiles per blocktile
    static const uint NT_K   = BS_K / TS_K;
    static const uint NT_NPQ = BS_NPQ / TS_NPQ;

    uint B_idx_K   = groupId.x;
    uint B_idx_NPQ = groupId.y + groupId.z * 512;

    uint T_y = tid / NT_NPQ;
    uint T_x = tid % NT_NPQ;

    uint Ar = tid / BS_CRS;
    uint Ac = tid % BS_CRS;
    static const uint ArpWg = WG_SIZE / BS_CRS;

    // Map threads over NPQ columns for B (rows = CRS, cols = NPQ).
    uint Br = tid / BS_NPQ;
    uint Bc = tid % BS_NPQ;
    static const uint BrpWg = WG_SIZE / BS_NPQ;

    if (B_idx_NPQ * BS_NPQ >= NPQ)
        return;

    linalg::CoopMat<half, MemoryScope.Workgroup, BS_K, BS_NPQ, linalg::CoopMatMatrixUse.MatrixAccumulator> matC;
    matC.fill(half(0.0f));

    /* Advance block in CRS dim */
    [loop] for (uint B_idx_CRS = 0; B_idx_CRS < NB_CRS; B_idx_CRS++)
    {
        uint CRS_idx_a;
        uint Cin_idx_a;
        uint KH_idx_a;
        uint KW_idx_a;

        uint cached_CRS_idx;
        uint cached_Cin_idx;
        uint cached_KH_idx;
        uint cached_KW_idx;
        if (USE_COLLECTIVES == 1)
        {
            cached_CRS_idx                = B_idx_CRS * BS_CRS + WaveGetLaneIndex();
            cached_Cin_idx                = cached_CRS_idx / (KW * KH);
            uint cached_CRS_remainder     = cached_CRS_idx % (KW * KH);
            cached_KH_idx                 = cached_CRS_remainder / KW;
            cached_KW_idx                 = cached_CRS_remainder % KW;

            CRS_idx_a = WaveReadLaneAt(cached_CRS_idx, int(Ac));
            Cin_idx_a = WaveReadLaneAt(cached_Cin_idx, int(Ac));
            KH_idx_a  = WaveReadLaneAt(cached_KH_idx, int(Ac));
            KW_idx_a  = WaveReadLaneAt(cached_KW_idx, int(Ac));
        }
        else
        {
            CRS_idx_a              = B_idx_CRS * BS_CRS + Ac;  // Global CRS_idx_a (column index of A)
            Cin_idx_a              = CRS_idx_a / (KW * KH);
            uint CRS_remainder     = CRS_idx_a % (KW * KH);
            KH_idx_a               = CRS_remainder / KW;
            KW_idx_a               = CRS_remainder % KW;
        }

        /* Load kernel to A_block: (BS_K x BS_CRS)*/
        [unroll] for (uint r_offset = 0; r_offset < BS_K; r_offset += ArpWg)
        {
            uint B_ly    = r_offset + Ar;
            uint B_lx    = Ac;
            uint K_idx   = B_idx_K * BS_K + B_ly; /* Global K_idx (row index of A)*/
            uint knl_idx;
            if (TRANSPOSE != 0)
                knl_idx = KW_idx_a + KH_idx_a * p.nb01 + K_idx * p.nb02 + Cin_idx_a * p.nb03;
            else
                knl_idx = KW_idx_a + KH_idx_a * p.nb01 + Cin_idx_a * p.nb02 + K_idx * p.nb03;
            uint max_idx = K * CRS - 1;
            if (knl_idx > max_idx) knl_idx = max_idx;

            half val = p.knl_data[knl_idx];
            if (K_idx >= K || CRS_idx_a >= CRS)
            {
                val = half(0.0f);
            }
            Ash[B_ly * Ash_stride + B_lx] = val;
        }

        /* Load input to B_block: (BS_CRS x BS_NPQ) */
        [unroll] for (uint r_offset = 0; r_offset < BS_CRS; r_offset += BrpWg)
        {
            uint B_ly          = r_offset + Br;             /* Row index of B block */
            uint B_lx          = Bc;
            uint NPQ_idx       = B_idx_NPQ * BS_NPQ + B_lx; /* Global NPQ index (column index of B) */
            uint N_idx         = fastdiv(NPQ_idx, p.OWOHmp, p.OWOHL); // divide by p.OH * p.OW;
            uint NPQ_remainder = NPQ_idx - N_idx * p.OH * p.OW;
            uint OH_idx        = fastdiv(NPQ_remainder, p.OWmp, p.OWL); // divide by p.OW;
            uint OW_idx        = NPQ_remainder - OH_idx * p.OW;

            uint CRS_idx_b;
            uint Cin_idx_b;
            uint KH_idx_b;
            uint KW_idx_b;
            if (USE_COLLECTIVES == 1)
            {
                CRS_idx_b = WaveReadLaneAt(cached_CRS_idx, int(r_offset + Br));
                Cin_idx_b = WaveReadLaneAt(cached_Cin_idx, int(r_offset + Br));
                KH_idx_b  = WaveReadLaneAt(cached_KH_idx, int(r_offset + Br));
                KW_idx_b  = WaveReadLaneAt(cached_KW_idx, int(r_offset + Br));
            }
            else
            {
                CRS_idx_b              = B_idx_CRS * BS_CRS + B_ly; /* Global CRS index (row index of B) */
                Cin_idx_b              = CRS_idx_b / (KW * KH);
                uint CRS_remainder     = CRS_idx_b % (KW * KH);
                KH_idx_b               = CRS_remainder / KW;
                KW_idx_b               = CRS_remainder % KW;
            }

            uint H_idx_x_s1 = 0;
            uint W_idx_x_s0 = 0;
            uint H_idx = 0;
            uint W_idx = 0;
            if (TRANSPOSE != 0)
            {
                H_idx_x_s1 = OH_idx - KH_idx_b * d1 + p1;
                W_idx_x_s0 = OW_idx - KW_idx_b * d0 + p0;
                H_idx = H_idx_x_s1 / s1;
                W_idx = W_idx_x_s0 / s0;
            }
            else
            {
                H_idx = OH_idx * s1 + KH_idx_b * d1 - p1;
                W_idx = OW_idx * s0 + KW_idx_b * d0 - p0;
            }

            int src_idx =
                int(W_idx) + int(H_idx) * int(p.nb11) + int(Cin_idx_b) * int(p.nb12) + int(N_idx) * int(p.nb13);
            int max_src = int(p.Cin * p.N * p.W * p.H - 1);
            if (src_idx < 0) src_idx = 0;
            if (src_idx > max_src) src_idx = max_src;

            half val = half(0.0f);
            if (Cin_idx_b < p.Cin && NPQ_idx < NPQ &&
                H_idx < p.H && W_idx < p.W &&
                (TRANSPOSE == 0 || ((H_idx_x_s1 - H_idx * s1) == 0 && (W_idx_x_s0 - W_idx * s0) == 0)))
            {
                val = p.inputImage.eval(Coord(int(N_idx), int(Cin_idx_b), int(H_idx), int(W_idx)), half(0.0f));
            }
            Bsh[B_ly * Bsh_stride + B_lx] = val;
        }

        GroupMemoryBarrierWithGroupSync();

        let matA =
            linalg::CoopMat<half, MemoryScope.Workgroup, BS_K, BS_CRS, linalg::CoopMatMatrixUse.MatrixA>
                ::Load<linalg::CoopMatMatrixLayout.RowMajor, BS_K * Ash_stride>(Ash, 0, Ash_stride);
        let matB =
            linalg::CoopMat<half, MemoryScope.Workgroup, BS_CRS, BS_NPQ, linalg::CoopMatMatrixUse.MatrixB>
                ::Load<linalg::CoopMatMatrixLayout.RowMajor, BS_CRS * Bsh_stride>(Bsh, 0, Bsh_stride);

        matC = linalg::coopMatMulAdd<half, false, half, half, half, MemoryScope.Workgroup, BS_K, BS_CRS, BS_NPQ>(
            matA, matB, matC);

        // Ensure all threads are done with shared tiles before next iteration overwrites them.
        GroupMemoryBarrierWithGroupSync();
    }
    // Save C* (lambda only uses local state)
    Conv2dCmParams<half, TInput, FOutput, TSink> p1 = p;
    matC = matC.MapElement((uint r, uint c, half elem) => {
        uint K_idx   = B_idx_K * BS_K + r;
        uint NPQ_idx = B_idx_NPQ * BS_NPQ + c;
        uint N_idx   = fastdiv(NPQ_idx, p1.OWOHmp, p1.OWOHL); // divide by p1.OH * p1.OW
        uint OH_idx  = fastdiv(NPQ_idx - N_idx * p1.OH * p1.OW, p1.OWmp, p1.OWL); // divide by p1.OW
        uint OW_idx  = NPQ_idx - N_idx * p1.OH * p1.OW - OH_idx * p1.OW;
        uint dst_idx = OW_idx + OH_idx * p1.nb1 + K_idx * p1.nb2 + N_idx * p1.nb3;
        uint NPQ = p1.N * p1.OH * p1.OW;
        if (K_idx < p1.Cout && NPQ_idx < NPQ)
        {
            half sum = elem + p1.bias[K_idx];
            Coord outCoord = Coord(int(N_idx), int(K_idx), int(OH_idx), int(OW_idx));
            half outVal = p1.outputTransform.eval(outCoord, sum);
            p1.outputImage.store(outCoord, outVal);
        }
        return elem;
    });
}

