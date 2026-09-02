// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing ggml_conv;

[require(spirv, cooperative_matrix, spvGroupNonUniformShuffle, spvGroupNonUniformBallot, spvCooperativeMatrixPerElementOperationsNV)]
[numthreads(WG_SIZE, 1, 1)]
void conv2d_mm_nhwc<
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
    let TRANSPOSE     : uint
>(
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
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

    uint Br = tid / BS_CRS;
    uint Bc = tid % BS_CRS;
    static const uint BrpWg = WG_SIZE / BS_CRS;

    // Number of Cin tiles per (KH,KW) plane
    uint NB_CIN = (BS_CRS + p.Cin - 1) / BS_CRS;
    if (B_idx_NPQ * BS_NPQ >= NPQ)
        return;

    linalg::CoopMat<half, MemoryScope.Workgroup, BS_K, BS_NPQ, linalg::CoopMatMatrixUse.MatrixAccumulator> matC;
    matC.fill(half(0.0f));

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
                uint CRS_idx_a = (KH_idx_a * KW + KW_idx_a) * p.Cin + Cin_idx_a;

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

                    half val = p.knl_data[knl_idx];
                    if (K_idx >= K || Cin_idx_a >= p.Cin)
                    {
                        val = half(0.0f);
                    }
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

                    half val = p.src_data[uint(src_idx)];
                    if (Cin_idx_b >= p.Cin || NPQ_idx >= NPQ ||
                        H_idx >= p.H || W_idx >= p.W ||
                        (TRANSPOSE != 0 && ((H_idx_x_s1 - H_idx * s1) != 0 || (W_idx_x_s0 - W_idx * s0) != 0)))
                    {
                        val = half(0.0f);
                    }
                    Bsh[B_lx * Bsh_stride + B_ly] = val;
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
        }
    }
    // Save C* (lambda only uses local state)
    Conv2dMmParams p1 = p;
    matC = matC.MapElement((uint r, uint c, half elem) => {
        uint K_idx   = B_idx_K * BS_K + r;
        uint NPQ_idx = B_idx_NPQ * BS_NPQ + c;
        uint N_idx   = fastdiv(NPQ_idx, p1.OWOHmp, p1.OWOHL); // divide by p1.OH * p1.OW
        uint OH_idx  = fastdiv(NPQ_idx - N_idx * p1.OH * p1.OW, p1.OWmp, p1.OWL); // divide by p1.OW
        uint OW_idx  = NPQ_idx - N_idx * p1.OH * p1.OW - OH_idx * p1.OW;
        uint dst_idx = (((N_idx * p1.OH) + OH_idx) * p1.OW + OW_idx) * p1.Cout + K_idx;
        uint NPQ = p1.N * p1.OH * p1.OW;
        if (K_idx < p1.Cout && NPQ_idx < NPQ)
        {
            p1.dst_data[dst_idx] = elem;
        }
        return elem;
    });
}
