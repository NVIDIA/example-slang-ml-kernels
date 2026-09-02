// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// =============================================================================
// Flash Attention (Q*K^T softmax * V)
// Inputs:
//   Q, K, V: [B, H, S, D] (batch, head, sequence, headDim)
// Output:
//   O: [B, H, S, D]
// What it computes (per batch b, head h):
//   Q[b,h] and K[b,h] are [S, D] matrices; V[b,h] is [S, D].
//   Scores S_ij = dot(Q[b,h,i,:], K[b,h,j,:]) for i,j in [0..S-1].
//   P = softmax(scale * S) over j (key dimension) for each query i.
//   O[b,h,i,:] = sum_j P_ij * V[b,h,j,:].
// Notes:
//   - Causal masking enforces autoregressive order: for each query i, keys j > i are masked out.
// Kernels in this file:
//   - flashAttention2: generic tiled kernel (shared-memory K/V, online softmax).
//   - flashAttention_cm: cooperative-matrix (tensor-core) path for half inputs.
//   - flashAttention2_small: small/medium sequence kernel optimized for low latency.
// CoopMat / tensor-core mapping (flashAttention_cm):
//   - For each (b,h) block, compute S = Q * K^T with Q:[BR,BK], K:[BC,BK].
//   - Uses CoopMat loads + MMA over BK tiles: S_tile[BR,BC] accumulates dot products.
//   - After softmax, compute O = P * V with P:[BR,BC], V:[BC,headDimension].
//   - This is a standard GEMM mapping onto tensor cores, tiled by BR/BC/BK.
// CoopMat loop structure (flashAttention_cm):
//   - Outer loop over KV blocks (BC columns): each iter computes one S_tile[BR,BC].
//   - Inner loop over K tiles (BK): accumulates S_tile += Q_tile[BR,BK] * K_tile^T[BC,BK].
//   - After S_tile is formed, we apply scale/mask, update row-wise softmax scalars,
//     then compute O_tile = P_tile[BR,BC] * V_tile[BC,headDimension].
//   - O is accumulated across KV blocks: oAcc = oAcc * exp_prev + O_tile * exp_tile.
//   - BR coverage is expressed in the launch grid (one workgroup per BR row block).
// =============================================================================

// Generalized Parameter Structure for Cross-Attention
struct FlashAttentionParams<
    T : ITensorElement,
    TCompute : ITensorElement,
    TQ : IExpr<T>,
    TK : IExpr<T>,
    TV : IExpr<T>,
    TSink : ISink<T>,
    FOut : IExpr<T>>
{
    TQ Q;
    TK K;
    TV V;
    FOut outFunc;
    TSink sink;
    uint seq_len_q;
    uint seq_len_kv;
    uint num_heads_q;
    uint num_heads_kv;
    float scale;  // Keep as float for scalar parameter
    uint is_causal;
}

struct FlashAttentionCmParams<TElement : ITensorElement, TSink : ISink<TElement>, FOut : IExpr<TElement>>
{
    TElement* Q;
    TElement* K;
    TElement* V;
    FOut outFunc;
    TSink sink;
    uint seq_len_q;
    uint seq_len_kv;
    uint num_heads_q;
    uint num_heads_kv;
    uint head_dim;
    float scale;
    uint is_causal;
}

// flashAttention2: generic tiled kernel (shared-memory K/V, online softmax).
[numthreads(blockSizeR, 1, 1)]
void flashAttention2<let blockSizeR : int, let blockSizeC : int, let headDimension : int,
                     T : ITensorElement,
                     TCompute : ITensorElement,
                     TQ : IExpr<T>,
                     TK : IExpr<T>,
                     TV : IExpr<T>,
                     TSink : ISink<T>,
                     FOut : IExpr<T>>(
    ConstantBuffer<FlashAttentionParams<T, TCompute, TQ, TK, TV, TSink, FOut>, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID)
{
    uint tid = groupThreadID.x;
    uint row_idx = groupID.x * blockSizeR + tid;
    uint head_idx = groupID.y;
    uint batch_idx = groupID.z;
    uint kv_repeat = (params.num_heads_kv == 0) ? 1 : (params.num_heads_q / params.num_heads_kv);
    uint kv_head_idx = (kv_repeat <= 1) ? head_idx : (head_idx / kv_repeat);

    // Use TCompute.UnpackedType for shared memory and accumulation
    static groupshared TCompute.UnpackedType s_K[blockSizeC][headDimension];
    static groupshared TCompute.UnpackedType s_V[blockSizeC][headDimension];

    // 1. Online Softmax Accumulators (keep in TCompute.UnpackedType to avoid toFloat/fromFloat churn)
    TCompute.UnpackedType m_prev = TCompute.UnpackedType.minValue;
    TCompute.UnpackedType l_prev = TCompute.UnpackedType(0);
    
    // Accumulator in TCompute.UnpackedType
    TCompute.UnpackedType acc[headDimension];
    for (uint i = 0; i < headDimension; i++) acc[i] = TCompute.UnpackedType(0);

    // 2. Load Q (Static for the duration of this row block)
    TCompute.UnpackedType q_local[headDimension];
    T.UnpackedType emptyInput = T.UnpackedType(0);
    vector<T.UnpackedType, 4> emptyVec4 = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
    
    if (row_idx < params.seq_len_q) {
        // Fast path: vectorize Q loads over headDim when divisible by 4.
        if (((headDimension & 3) == 0))
        {
            uint headDimVec = headDimension >> 2;
            for (uint dv = 0; dv < headDimVec; dv++)
            {
                // Treat [B, H, S, D] as NHWC: (n=batch, h=head, w=seq, c=headDim).
                vector<T.UnpackedType, 4> q4 = params.Q.evalVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), emptyVec4);
                uint dBase = dv << 2;
                q_local[dBase + 0] = q4.x.as<TCompute.UnpackedType>();
                q_local[dBase + 1] = q4.y.as<TCompute.UnpackedType>();
                q_local[dBase + 2] = q4.z.as<TCompute.UnpackedType>();
                q_local[dBase + 3] = q4.w.as<TCompute.UnpackedType>();
            }
        }
        else
        {
            for (uint d = 0; d < headDimension; d++) {
                // Q shape: [Batch, NumHeads, SeqQ, HeadDim]
                q_local[d] = params.Q.eval(Coord(batch_idx, head_idx, row_idx, d), emptyInput)
                                 .as<TCompute.UnpackedType>();
            }
        }
    }

    // 3. Loop over blocks of KV tokens
    uint num_kv_blocks = (params.seq_len_kv + blockSizeC - 1) / blockSizeC;
    for (uint j = 0; j < num_kv_blocks; j++) {
        
        // Collaborative load of K and V into Shared Memory
        // Fast path (headDim % 4 == 0): coalesced vec4 loads over (kvRow, dVec).
        if (((headDimension & 3) == 0))
        {
            uint headDimVec = headDimension >> 2;
            for (uint i = tid; i < uint(blockSizeC) * headDimVec; i += uint(blockSizeR))
            {
                uint kv_row_in_tile = i / headDimVec;
                uint dv = i - kv_row_in_tile * headDimVec;
                uint kv_row_global = j * uint(blockSizeC) + kv_row_in_tile;
                uint dBase = dv << 2;

                vector<T.UnpackedType, 4> k4 = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
                vector<T.UnpackedType, 4> v4 = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
                if (kv_row_global < params.seq_len_kv)
                {
                    // Treat [B, H, S, D] as NHWC.
                    k4 = params.K.evalVec4(int(batch_idx), int(kv_head_idx), int(kv_row_global), int(dv), emptyVec4);
                    v4 = params.V.evalVec4(int(batch_idx), int(kv_head_idx), int(kv_row_global), int(dv), emptyVec4);
                }

                s_K[kv_row_in_tile][dBase + 0] = k4.x.as<TCompute.UnpackedType>();
                s_K[kv_row_in_tile][dBase + 1] = k4.y.as<TCompute.UnpackedType>();
                s_K[kv_row_in_tile][dBase + 2] = k4.z.as<TCompute.UnpackedType>();
                s_K[kv_row_in_tile][dBase + 3] = k4.w.as<TCompute.UnpackedType>();

                s_V[kv_row_in_tile][dBase + 0] = v4.x.as<TCompute.UnpackedType>();
                s_V[kv_row_in_tile][dBase + 1] = v4.y.as<TCompute.UnpackedType>();
                s_V[kv_row_in_tile][dBase + 2] = v4.z.as<TCompute.UnpackedType>();
                s_V[kv_row_in_tile][dBase + 3] = v4.w.as<TCompute.UnpackedType>();
            }
        }
        else
        {
            // Fallback: scalar collaborative load (supports any headDimension).
            uint kv_row_in_tile = tid;
            uint kv_row_global = j * blockSizeC + kv_row_in_tile;
            
            if (kv_row_global < params.seq_len_kv) {
                for (uint d = 0; d < headDimension; d++) {
                    // K, V shape: [Batch, NumHeads, SeqKV, HeadDim]
                    Coord kvCoord = Coord(batch_idx, kv_head_idx, kv_row_global, d);
                    s_K[kv_row_in_tile][d] = params.K.eval(kvCoord, emptyInput).as<TCompute.UnpackedType>();
                    s_V[kv_row_in_tile][d] = params.V.eval(kvCoord, emptyInput).as<TCompute.UnpackedType>();
                }
            } else {
                // Out of bounds padding for incomplete tiles
                for (uint d = 0; d < headDimension; d++) {
                    s_K[kv_row_in_tile][d] = TCompute.UnpackedType(0);
                    s_V[kv_row_in_tile][d] = TCompute.UnpackedType(0);
                }
            }
        }
        
        GroupMemoryBarrierWithGroupSync();

        // 4. Compute Attention scores for this KV tile
        if (row_idx < params.seq_len_q) {
            TCompute.UnpackedType m_curr = TCompute.UnpackedType.minValue;
            // Scores in TCompute.UnpackedType
            TCompute.UnpackedType scores[blockSizeC];

            for (uint c = 0; c < blockSizeC; c++) {
                uint col_idx = j * blockSizeC + c;
                // Check bounds and causal mask (causal usually only applied in self-attention)
                if (col_idx >= params.seq_len_kv || (params.is_causal != 0 && row_idx < col_idx)) {
                    scores[c] = TCompute.UnpackedType.minValue;
                } else {
                    TCompute.UnpackedType sum = TCompute.UnpackedType(0);
                    for (uint d = 0; d < headDimension; d++) {
                        sum = sum + q_local[d] * s_K[c][d];
                    }
                    scores[c] = sum * TCompute.UnpackedType.fromFloat(params.scale);
                }
                m_curr = TCompute.UnpackedType.max(m_curr, scores[c]);
            }

            // 5. Online Softmax Rescale and update accumulators
            TCompute.UnpackedType m_new = TCompute.UnpackedType.max(m_prev, m_curr);
            TCompute.UnpackedType exp_prev = (m_prev - m_new).exp();
            TCompute.UnpackedType exp_curr = (m_curr - m_new).exp();
            
            // Rescale the existing accumulator to the new maximum ONCE per block
            for (uint d = 0; d < headDimension; d++) acc[d] = acc[d] * exp_prev;

            TCompute.UnpackedType p_sum = TCompute.UnpackedType(0);
            for (uint c = 0; c < blockSizeC; c++) {
                TCompute.UnpackedType p_ij = (scores[c] - m_curr).exp();
                p_sum = p_sum + p_ij;
                
                // P_ij is already relative to m_curr, so we scale it by exp_curr
                // to make it relative to the new global m_new.
                TCompute.UnpackedType p_scaled = p_ij * exp_curr; 
                
                for (uint d = 0; d < headDimension; d++) {
                    acc[d] = acc[d] + p_scaled * s_V[c][d];
                }
            }
            // Update the denominator
            l_prev = (l_prev * exp_prev) + (p_sum * exp_curr);
            m_prev = m_new;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // 6. Final Normalization and Output Fusion
    if (row_idx < params.seq_len_q)
    {
        TCompute.UnpackedType inv_l = TCompute.UnpackedType(1.0f) / l_prev;
        if (false && ((headDimension & 3) == 0))
        {
            uint headDimVec = headDimension >> 2;
            [unroll]
            for (uint dv = 0; dv < headDimVec; dv++)
            {
                uint dBase = dv << 2;
                vector<T.UnpackedType, 4> out4 = vector<T.UnpackedType, 4>(
                    params.outFunc.eval(
                        Coord(batch_idx, head_idx, row_idx, dBase + 0),
                        T.UnpackedType.fromFloat((acc[dBase + 0] * inv_l).toFloat())),
                    params.outFunc.eval(
                        Coord(batch_idx, head_idx, row_idx, dBase + 1),
                        T.UnpackedType.fromFloat((acc[dBase + 1] * inv_l).toFloat())),
                    params.outFunc.eval(
                        Coord(batch_idx, head_idx, row_idx, dBase + 2),
                        T.UnpackedType.fromFloat((acc[dBase + 2] * inv_l).toFloat())),
                    params.outFunc.eval(
                        Coord(batch_idx, head_idx, row_idx, dBase + 3),
                        T.UnpackedType.fromFloat((acc[dBase + 3] * inv_l).toFloat())));
                params.sink.storeVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), out4);
            }
        }
        else
        {
            [unroll]
            for (uint d = 0; d < headDimension; d++) {
                T.UnpackedType attentionVal =
                    T.UnpackedType.fromFloat((acc[d] * inv_l).toFloat());
                params.sink.store(batch_idx, head_idx, row_idx, d,
                    params.outFunc.eval(Coord(batch_idx, head_idx, row_idx, d), attentionVal));
            }
        }
    }
}

// ============================================================================
// flashAttention_cm: CoopMat / tensor-core path.
// ============================================================================
// CoopMat-based flash attention kernel with IExpr/ISink support.
// Uses cooperative matrix MMA for the Q*K^T and P*V steps, while keeping
// the online softmax in scalar control flow.

[numthreads(WG_SIZE, 1, 1)]
void flashAttention_cm<
    let WG_SIZE : int,
    let BR : int,
    let BC : int,
    let BK : int,
    let headDimension : int,
    let isCausal : bool,
    let seqAligned : bool,
    TElement : ITensorElement & ICoopElement,
    TSink : ISink<TElement>,
    FOut : IExpr<TElement>
>(
    ConstantBuffer<FlashAttentionCmParams<TElement, TSink, FOut>, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID)
{
    uint baseRow = groupID.x * BR;
    uint head_idx = groupID.y;
    uint batch_idx = groupID.z;

    const float NEG_INF = -3.402823466e+38f;

    FlashAttentionCmParams<TElement, TSink, FOut> pLocal = params;

    // Initialize accumulators and online softmax scalars.
    linalg.CoopMat<float, MemoryScope.Workgroup, BR, BC, linalg.CoopMatMatrixUse.MatrixAccumulator> mPrevMat = {NEG_INF};
    linalg.CoopMat<float, MemoryScope.Workgroup, BR, BC, linalg.CoopMatMatrixUse.MatrixAccumulator> lPrevMat = {0.0f};
    linalg.CoopMat<float, MemoryScope.Workgroup, BR, headDimension, linalg.CoopMatMatrixUse.MatrixAccumulator> oAcc = {0.0f};

    uint num_kv_blocks = (params.seq_len_kv + uint(BC) - 1) / uint(BC);
    uint num_k_tiles = (uint(headDimension) + uint(BK) - 1) / uint(BK);

    uint actualHeadDim = params.head_dim;

    uint qStride = actualHeadDim;
    uint kvStride = actualHeadDim;
    bool strideAligned = ((actualHeadDim & 7u) == 0);
    uint kvStrideAligned = kvStride & (~7u);
    uint qStrideAligned = qStride & (~7u);
    uint qBatchHeadStride = params.seq_len_q * qStride;
    uint kvBatchHeadStride = params.seq_len_kv * kvStride;
    uint kv_repeat = (params.num_heads_kv == 0) ? 1 : (params.num_heads_q / params.num_heads_kv);
    uint kv_head_idx = (kv_repeat <= 1) ? head_idx : (head_idx / kv_repeat);
    uint qBatchHeadBase = (batch_idx * params.num_heads_q + head_idx) * qBatchHeadStride;
    uint kvBatchHeadBase = (batch_idx * params.num_heads_kv + kv_head_idx) * kvBatchHeadStride;
    
    var zeroElem = TElement.pack(TElement.UnpackedType(0));
    linalg.CoopMat<TElement, MemoryScope.Workgroup, BR, BK, linalg.CoopMatMatrixUse.MatrixA> zeroA = {zeroElem};
    linalg.CoopMat<TElement, MemoryScope.Workgroup, BK, BC, linalg.CoopMatMatrixUse.MatrixB> zeroB = {zeroElem};
    linalg.CoopMat<TElement, MemoryScope.Workgroup, BC, headDimension, linalg.CoopMatMatrixUse.MatrixB> zeroV = {zeroElem};

    if (!seqAligned && baseRow >= params.seq_len_q)
        return;

    for (uint j = 0; j < num_kv_blocks; j++)
    {
        uint baseCol = j * uint(BC);

        if (!seqAligned && baseCol >= params.seq_len_kv)
            continue;
        if (isCausal)
        {
            uint maxRow = baseRow + uint(BR) - 1;
            if (maxRow < baseCol)
                continue;
        }

        linalg.CoopMat<float, MemoryScope.Workgroup, BR, BC, linalg.CoopMatMatrixUse.MatrixAccumulator> matS = {0.0f};

        // Accumulate S = Q * K^T over K tiles.
        for (uint kt = 0; kt < num_k_tiles; kt++)
        {
            uint kStart = kt * uint(BK);

            bool inBoundsQ = seqAligned || (baseRow + uint(BR) <= params.seq_len_q);
            bool inBoundsK = seqAligned || (baseCol + uint(BC) <= params.seq_len_kv);
            bool inBoundsD = (kStart + uint(BK) <= actualHeadDim);

            // Fast path: safe to use ClampMode.Undefined when
            // 1) the per-row stride is 8-element aligned,
            // 2) the Q tile is fully in-bounds,
            // 3) the KV tile is fully in-bounds, and
            // 4) the K dimension tile is fully in-bounds.
            // This lets the compiler assume no out-of-bounds loads and drop clamping.
            if (strideAligned && inBoundsQ && inBoundsK && inBoundsD)
            {
                let qLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                        .Dimension(params.seq_len_q, actualHeadDim)
                        .Stride(qStrideAligned, 1)
                        .Slice(baseRow, BR, kStart, BK);
                uint qBase = qBatchHeadBase;
                let matA =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BR, BK, linalg.CoopMatMatrixUse.MatrixA>.Load(
                        params.Q + qBase, zeroA, qLayout);

                let kLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                        .Dimension(params.seq_len_kv, actualHeadDim)
                        .Stride(kvStrideAligned, 1)
                        .Slice(baseCol, BC, kStart, BK);
                uint kBase = kvBatchHeadBase;
                linalg.TensorView<2, false, 1, 0> view;
                let matB =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BK, BC, linalg.CoopMatMatrixUse.MatrixB>.Load(
                        params.K + kBase, zeroB, kLayout, view);

                matS = linalg.coopMatMulAdd<float, false>(matA, matB, matS);
            }
            else
            {
                let qLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Constant>()
                        .Dimension(params.seq_len_q, actualHeadDim)
                        .Stride(qStride, 1)
                        .Slice(baseRow, BR, kStart, BK);
                uint qBase = qBatchHeadBase;
                let matA =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BR, BK, linalg.CoopMatMatrixUse.MatrixA>.Load(
                        params.Q + qBase, zeroA, qLayout);

                let kLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Constant>()
                        .Dimension(params.seq_len_kv, actualHeadDim)
                        .Stride(kvStride, 1)
                        .Slice(baseCol, BC, kStart, BK);
                uint kBase = kvBatchHeadBase;
                linalg.TensorView<2, false, 1, 0> view;
                let matB =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BK, BC, linalg.CoopMatMatrixUse.MatrixB>.Load(
                        params.K + kBase, zeroB, kLayout, view);

                matS = linalg.coopMatMulAdd<float, false>(matA, matB, matS);
            }
        }

        // Apply scale and mask (padding/causal).
        uint baseRowLocal = baseRow;
        uint baseColLocal = baseCol;
        matS = matS.MapElement((uint r, uint c, float elem) =>
        {
            uint row = baseRowLocal + r;
            uint col = baseColLocal + c;
            bool valid = true;
            if (!seqAligned)
                valid = (row < pLocal.seq_len_q) && (col < pLocal.seq_len_kv);
            valid = valid && (!isCausal || row >= col);
            return select(valid, elem * pLocal.scale, NEG_INF);
        });
        // Row-wise max for this tile (BC columns) for softmax scalars.
        let rowMaxBC = matS.ReduceRow<BC>((float a, float b) => max(a, b));
        let rowPrevBC = mPrevMat;
        let rowNewBC = makeTuple(rowMaxBC, rowPrevBC).MapElement((uint r, uint c, float a, float b) => max(a, b));
        let rowExpPrevBC =
            makeTuple(rowPrevBC, rowNewBC).MapElement((uint r, uint c, float a, float b) => exp(a - b));
        let rowExpTileBC =
            makeTuple(rowMaxBC, rowNewBC).MapElement((uint r, uint c, float a, float b) => exp(a - b));
        mPrevMat = rowNewBC;

        // P = exp(S - m_tile)
        matS = makeTuple(matS, rowMaxBC).MapElement(
            (uint r, uint c, float elem, float rowMax) =>
                select(rowMax > (NEG_INF * 0.5f), exp(elem - rowMax), 0.0f));

        // Row-wise sum for this tile.
        let rowSum = matS.ReduceRow<BC>((float a, float b) => a + b);
        lPrevMat = lPrevMat*rowExpPrevBC + rowSum*rowExpTileBC;

        // Expand BC-based exp scales to headDimension for O update.
        let rowExpPrevD = rowExpPrevBC.ReduceRow<headDimension>((float a, float b) => a);
        let rowExpTileD = rowExpTileBC.ReduceRow<headDimension>((float a, float b) => a);

        // Convert use first (float Accumulator -> float MatrixA), then element type (float -> TElement).
        // This avoids creating CoopMat<TElement, ..., MatrixAccumulator> which is invalid in SPIR-V
        // when TElement is BFloat16 (only float is allowed for MatrixAccumulator).
        //
        // As of Slang 2026.4.1 the use and element conversions must be done separately: the
        // single-step CoopMat<TElement, ..., MatrixA>(matS) constructor no longer resolves, since
        // the conversion constructor only changes element type and use changes go through
        // convertUse().
        let matP = linalg.CoopMat<TElement, MemoryScope.Workgroup, BR, BC, linalg.CoopMatMatrixUse.MatrixA>(
            matS.convertUse<linalg.CoopMatMatrixUse.MatrixA>());
        {
            bool inBoundsK = seqAligned || (baseCol + uint(BC) <= params.seq_len_kv);
            bool inBoundsV = (uint(headDimension) <= actualHeadDim);
            if (strideAligned && inBoundsK && inBoundsV)
            {
                let vLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined>()
                        .Dimension(params.seq_len_kv, actualHeadDim)
                        .Stride(kvStrideAligned, 1)
                        .Slice(baseCol, BC, 0, headDimension);
                uint vBase = kvBatchHeadBase;
                let matV =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BC, headDimension, linalg.CoopMatMatrixUse.MatrixB>.Load(
                        params.V + vBase, zeroV, vLayout);

                linalg.CoopMat<float, MemoryScope.Workgroup, BR, headDimension, linalg.CoopMatMatrixUse.MatrixAccumulator> matO = {0.0f};
                matO = linalg.coopMatMulAdd<float, false>(matP, matV, matO);
                oAcc = oAcc * rowExpPrevD + matO * rowExpTileD;
            }
            else
            {
                let vLayout =
                    linalg.TensorLayout<2, linalg.CoopMatClampMode.Constant>()
                        .Dimension(params.seq_len_kv, actualHeadDim)
                        .Stride(kvStride, 1)
                        .Slice(baseCol, BC, 0, headDimension);
                uint vBase = kvBatchHeadBase;
                let matV =
                    linalg.CoopMat<TElement, MemoryScope.Workgroup, BC, headDimension, linalg.CoopMatMatrixUse.MatrixB>.Load(
                        params.V + vBase, zeroV, vLayout);

                // Duplicate computation inside the branch to avoid creating phi nodes for matV.
                linalg.CoopMat<float, MemoryScope.Workgroup, BR, headDimension, linalg.CoopMatMatrixUse.MatrixAccumulator> matO = {0.0f};
                matO = linalg.coopMatMulAdd<float, false>(matP, matV, matO);
                oAcc = oAcc * rowExpPrevD + matO * rowExpTileD;
            }
        }
    }

    // Final normalization and output writeback.
    let rowL = lPrevMat.ReduceRow<headDimension>((float a, float b) => a);

    makeTuple(oAcc, rowL)
        .MapElement((uint r, uint c, float elem, float l) =>
        {
            uint row = baseRow + r;
            uint dIdx = c;
            if (row < pLocal.seq_len_q && dIdx < actualHeadDim)
            {
                float inv = (l == 0.0f) ? 0.0f : (1.0f / l);
                float val = elem * inv;
                TElement.UnpackedType outVal = TElement.UnpackedType.fromFloat(val);
                Coord outCoord = Coord(batch_idx, head_idx, row, dIdx);
                outVal = pLocal.outFunc.eval(outCoord, outVal);
                pLocal.sink.store(batch_idx, head_idx, row, dIdx, outVal);
            }
            return elem;
        });
}

// ============================================================================
// flashAttention2_small: low-latency kernel for smaller sequences.
// ============================================================================
// Kernel variant intended for Sq <= ~1024 where we are still far behind PyTorch.
//
// Key idea: warp-cooperative dot(Q,K) over headDim in vec4 fragments.
// - Each warp owns one query row.
// - Each lane owns ~ceil((headDim/4)/32) vec4 fragments of the head dimension.
// - Dot reduction uses WaveActiveSum (32-lane wave assumed, consistent with other kernels).
// - Accumulator is kept as those vec4 fragments (no per-thread acc[headDim]).
//
// This kernel assumes headDimension%4==0 (true for SD/CLIP heads: 40/64/80/160).

[numthreads(wavesPerBlock * waveSize, 1, 1)]
void flashAttention2_small<let wavesPerBlock : int, let waveSize : int, let blockSizeC : int, let headDimension : int,
                           T : ITensorElement,
                           TCompute : ITensorElement,
                           TQ : IExpr<T>,
                           TK : IExpr<T>,
                           TV : IExpr<T>,
                           TSink : ISink<T>,
                           FOut : IExpr<T>>(
    ConstantBuffer<FlashAttentionParams<T, TCompute, TQ, TK, TV, TSink, FOut>, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID)
{
    static const uint waveSize_U = uint(waveSize);
    static const uint BLOCK_SIZE = wavesPerBlock * waveSize_U;
    static const uint HEAD_DIM_VEC = headDimension / 4;
    static const uint FRAGS_PER_LANE = (HEAD_DIM_VEC + waveSize_U - 1) / waveSize_U;

    // If headDimension is not divisible by 4, we don't support this specialization.
    // (Stable Diffusion / CLIP head dims are all divisible by 4.)
    if ((headDimension & 3) != 0)
        return;

    uint tid = groupThreadID.x;
    uint warpId = tid / waveSize_U;
    uint laneId = tid % waveSize_U;

    uint row_idx = groupID.x * wavesPerBlock + warpId;
    uint head_idx = groupID.y;
    uint batch_idx = groupID.z;
    uint kv_repeat = (params.num_heads_kv == 0) ? 1 : (params.num_heads_q / params.num_heads_kv);
    uint kv_head_idx = (kv_repeat <= 1) ? head_idx : (head_idx / kv_repeat);

    // Shared K/V tiles in vec4-of-unpacked.
    // Layout is [col][dVec] because this kernel processes columns serially (c loop),
    // and each lane owns a strided subset of dVec indices.
    static groupshared vector<TCompute.UnpackedType, 4> s_K4[blockSizeC][HEAD_DIM_VEC];
    static groupshared vector<TCompute.UnpackedType, 4> s_V4[blockSizeC][HEAD_DIM_VEC];

    T.UnpackedType emptyInput = T.UnpackedType(0);
    vector<T.UnpackedType, 4> emptyVec4 = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
    vector<TCompute.UnpackedType, 4> zero4Acc = vector<TCompute.UnpackedType, 4>(
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0));

    // Warp-local Q fragments and output accumulator fragments.
    vector<TCompute.UnpackedType, 4> qFrag[FRAGS_PER_LANE];
    vector<TCompute.UnpackedType, 4> accFrag[FRAGS_PER_LANE];
    [unroll]
    for (uint i = 0; i < FRAGS_PER_LANE; i++)
    {
        qFrag[i] = zero4Acc;
        accFrag[i] = zero4Acc;
    }

    // Online softmax state (keep in TCompute.UnpackedType to avoid toFloat/fromFloat churn).
    TCompute.UnpackedType m_prev = TCompute.UnpackedType.minValue;
    TCompute.UnpackedType l_prev = TCompute.UnpackedType(0);

    // Preload Q vec4 fragments (each lane loads its strided dv indices).
    if (row_idx < params.seq_len_q)
    {
        [unroll]
        for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
        {
            uint dv = laneId + fi * waveSize_U;
            if (dv < HEAD_DIM_VEC)
            {
                vector<T.UnpackedType, 4> q4 =
                    params.Q.evalVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), emptyVec4);
                qFrag[fi] = vector<TCompute.UnpackedType, 4>(
                    q4.x.as<TCompute.UnpackedType>(),
                    q4.y.as<TCompute.UnpackedType>(),
                    q4.z.as<TCompute.UnpackedType>(),
                    q4.w.as<TCompute.UnpackedType>());
            }
        }
    }

    // Loop over KV blocks
    uint num_kv_blocks = (params.seq_len_kv + blockSizeC - 1) / blockSizeC;
    for (uint j = 0; j < num_kv_blocks; j++)
    {
        // Cooperative load K/V tile into shared: coalesced over (kvRow, dVec).
        for (uint i = tid; i < uint(blockSizeC) * HEAD_DIM_VEC; i += BLOCK_SIZE)
        {
            uint kv_row_in_tile = i / HEAD_DIM_VEC;
            uint dv = i - kv_row_in_tile * HEAD_DIM_VEC;
            uint kv_row_global = j * uint(blockSizeC) + kv_row_in_tile;

            vector<T.UnpackedType, 4> k4 = emptyVec4;
            vector<T.UnpackedType, 4> v4 = emptyVec4;
            if (kv_row_global < params.seq_len_kv)
            {
                k4 = params.K.evalVec4(int(batch_idx), int(kv_head_idx), int(kv_row_global), int(dv), emptyVec4);
                v4 = params.V.evalVec4(int(batch_idx), int(kv_head_idx), int(kv_row_global), int(dv), emptyVec4);
            }
            s_K4[kv_row_in_tile][dv] = vector<TCompute.UnpackedType, 4>(
                k4.x.as<TCompute.UnpackedType>(),
                k4.y.as<TCompute.UnpackedType>(),
                k4.z.as<TCompute.UnpackedType>(),
                k4.w.as<TCompute.UnpackedType>());
            s_V4[kv_row_in_tile][dv] = vector<TCompute.UnpackedType, 4>(
                v4.x.as<TCompute.UnpackedType>(),
                v4.y.as<TCompute.UnpackedType>(),
                v4.z.as<TCompute.UnpackedType>(),
                v4.w.as<TCompute.UnpackedType>());
        }

        GroupMemoryBarrierWithGroupSync();

        if (row_idx < params.seq_len_q)
        {
            // Process this KV tile in an online-softmax way, one column at a time.
            for (uint c = 0; c < uint(blockSizeC); c++)
            {
                uint col_idx = j * uint(blockSizeC) + c;

                TCompute.UnpackedType score = TCompute.UnpackedType.minValue;
                bool valid = (col_idx < params.seq_len_kv) && (params.is_causal == 0 || row_idx >= col_idx);
                if (valid)
                {
                    TCompute.UnpackedType partial = TCompute.UnpackedType(0);
                    [unroll]
                    for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
                    {
                        uint dv = laneId + fi * waveSize_U;
                        if (dv < HEAD_DIM_VEC)
                        {
                            // dot(qFrag, K4[c][dv]) over the 4 lanes of the vec4.
                            partial = partial + TCompute.UnpackedType.dot(qFrag[fi], s_K4[c][dv]);
                        }
                    }

                    // Warp reduce across lanes to get full dot(Q,K).
                    TCompute.UnpackedType full = partial.waveActiveSum();
                    score = full * TCompute.UnpackedType.fromFloat(params.scale);
                }

                TCompute.UnpackedType m_new = TCompute.UnpackedType.max(m_prev, score);
                TCompute.UnpackedType alpha = (m_prev - m_new).exp();
                TCompute.UnpackedType beta = (score - m_new).exp();

                l_prev = l_prev * alpha + beta;
                m_prev = m_new;

                // Update accumulator fragments: acc = acc*alpha + beta*V
                [unroll]
                for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
                {
                    uint dv = laneId + fi * waveSize_U;
                    if (dv < HEAD_DIM_VEC)
                    {
                        accFrag[fi] = accFrag[fi] * alpha + s_V4[c][dv] * beta;
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // Final normalization and vec4 writeback
    if (row_idx < params.seq_len_q)
    {
        TCompute.UnpackedType inv_l = TCompute.UnpackedType(1.0f) / l_prev;

        [unroll]
        for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
        {
            uint dv = laneId + fi * waveSize_U;
            if (dv < HEAD_DIM_VEC)
            {
                vector<TCompute.UnpackedType, 4> attn4 = accFrag[fi] * inv_l;
                vector<T.UnpackedType, 4> outKernel = vector<T.UnpackedType, 4>(
                    T.UnpackedType.fromFloat(attn4.x.toFloat()),
                    T.UnpackedType.fromFloat(attn4.y.toFloat()),
                    T.UnpackedType.fromFloat(attn4.z.toFloat()),
                    T.UnpackedType.fromFloat(attn4.w.toFloat()));
                vector<T.UnpackedType, 4> out4 =
                    params.outFunc.evalVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), outKernel);
                params.sink.storeVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), out4);
            }
        }
    }
}

// ============================================================================
// flashAttention2_tiled
// ============================================================================
// "Tiled" kernel intended for Sq<=1024-ish regime:
// - One warp = one query row
// - Lanes = blockSizeC columns within the current KV tile
// - Each KV tile step processes blockSizeC scores in parallel, using wave reductions:
//   - waveActiveMax for row-wise max over the columns
//   - waveActiveSum for row-wise sum(exp) and for sum(exp*V) to update output
//
// Online softmax update per tile:
//   m_new = max(m_prev, m_tile)
//   l_new = l_prev*exp(m_prev-m_new) + l_tile*exp(m_tile-m_new)
//   O_new = O_prev*exp(m_prev-m_new) + O_tile*exp(m_tile-m_new)
//
// Assumptions:
// - headDimension % 4 == 0 (true for SD/CLIP heads)
// - blockSizeC equals the wave size used for reductions (typically 16/32/64 depending on device)

[numthreads(wavesPerBlock * blockSizeC, 1, 1)]
void flashAttention2_tiled<let wavesPerBlock : int, let blockSizeC : int, let headDimension : int,
                           T : ITensorElement,
                           TCompute : ITensorElement,
                           TQ : IExpr<T>,
                           TK : IExpr<T>,
                           TV : IExpr<T>,
                           TSink : ISink<T>,
                           FOut : IExpr<T>>(
    ConstantBuffer<FlashAttentionParams<T, TCompute, TQ, TK, TV, TSink, FOut>, CDataLayout> params,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID)
{
    static const uint waveSize = blockSizeC; // waveSize must equal to blockSizeC.
    static const uint BLOCK_SIZE = wavesPerBlock * waveSize;

    if ((headDimension & 3) != 0) return;

    static const uint HEAD_DIM_VEC = headDimension / 4;

    uint tid = groupThreadID.x;
    uint warpId = tid / waveSize;
    // Keep the kernel's logical mapping (one query row per 32 consecutive threads) based on
    // SV_GroupThreadID.x, since row_idx/warpId and cooperative K/V loads are all defined that way.
    // We still use wave lane index for masked wave ops / shuffles, but do NOT redefine laneId here.
    uint laneId = tid % waveSize;

    uint row_idx = groupID.x * wavesPerBlock + warpId;
    uint head_idx = groupID.y;
    uint batch_idx = groupID.z;
    uint kv_repeat = (params.num_heads_kv == 0) ? 1 : (params.num_heads_q / params.num_heads_kv);
    uint kv_head_idx = (kv_repeat <= 1) ? head_idx : (head_idx / kv_repeat);

    T.UnpackedType emptyInput = T.UnpackedType(0);
    vector<T.UnpackedType, 4> zero4 = vector<T.UnpackedType, 4>(T.UnpackedType(0), T.UnpackedType(0), T.UnpackedType(0), T.UnpackedType(0));
    vector<TCompute.UnpackedType, 4> zero4Acc = vector<TCompute.UnpackedType, 4>(
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0),
        TCompute.UnpackedType(0));

    // Shared K/V tiles for the current KV block (blockSizeC columns).
    // Layout is [dVec][col] so that for a fixed dVec, lanes (columns) access contiguous shared memory.
    static groupshared vector<TCompute.UnpackedType, 4> s_K4[HEAD_DIM_VEC][blockSizeC];
    static groupshared vector<TCompute.UnpackedType, 4> s_V4[HEAD_DIM_VEC][blockSizeC];

    // Q is per-row (per-warp) state. Use groupshared storage for correctness/portability.
    static const uint FRAGS_PER_LANE = (HEAD_DIM_VEC + waveSize - 1) / waveSize;
    static groupshared vector<TCompute.UnpackedType, 4> s_Q4[wavesPerBlock][HEAD_DIM_VEC];
    // Store per-column expScore for each warp so we can accumulate over columns without
    // relying on subgroup lane shuffles (which can be permuted on some backends).
    static groupshared TCompute.UnpackedType s_expScore[wavesPerBlock][blockSizeC];

    // Online softmax scalars (kept consistent across lanes in a warp).
    TCompute.UnpackedType m_prev = TCompute.UnpackedType.minValue;
    TCompute.UnpackedType l_prev = TCompute.UnpackedType(0);

    // Running unnormalized output O, sharded across lanes:
    // lane L owns dv = L, L+waveSize, ...
    vector<TCompute.UnpackedType, 4> o_frag[FRAGS_PER_LANE];

    [unroll]
    for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
        o_frag[fi] = zero4Acc;

    uint num_kv_blocks = (params.seq_len_kv + uint(blockSizeC) - 1) / uint(blockSizeC);
    for (uint j = 0; j < num_kv_blocks; j++)
    {
        // Ensure all threads are done consuming the previous iteration's shared K/V tile
        // before anyone starts overwriting it with the next one.
        // This replaces the end-of-loop barrier and saves one full barrier per kernel launch.
        if (j != 0u)
            GroupMemoryBarrierWithGroupSync();

        if (j == 0u)
        {
            for (uint dv = laneId; dv < HEAD_DIM_VEC; dv += waveSize)
            {
                vector<T.UnpackedType, 4> q4 = zero4;
                if (row_idx < params.seq_len_q)
                {
                    q4 = params.Q.evalVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), zero4);
                }
                s_Q4[warpId][dv] = vector<TCompute.UnpackedType, 4>(
                    q4.x.as<TCompute.UnpackedType>(),
                    q4.y.as<TCompute.UnpackedType>(),
                    q4.z.as<TCompute.UnpackedType>(),
                    q4.w.as<TCompute.UnpackedType>());
            }
        }

        // Cooperative load K/V (coalesced over (col, dVec))
        for (uint i = tid; i < uint(blockSizeC) * HEAD_DIM_VEC; i += BLOCK_SIZE)
        {
            uint c = i / HEAD_DIM_VEC;
            uint dv = i - c * HEAD_DIM_VEC;
            uint col_idx = j * uint(blockSizeC) + c;

            vector<T.UnpackedType, 4> k4 = zero4;
            vector<T.UnpackedType, 4> v4 = zero4;
            if (col_idx < params.seq_len_kv)
            {
                k4 = params.K.evalVec4(int(batch_idx), int(kv_head_idx), int(col_idx), int(dv), zero4);
                v4 = params.V.evalVec4(int(batch_idx), int(kv_head_idx), int(col_idx), int(dv), zero4);
            }
            s_K4[dv][c] = vector<TCompute.UnpackedType, 4>(
                k4.x.as<TCompute.UnpackedType>(),
                k4.y.as<TCompute.UnpackedType>(),
                k4.z.as<TCompute.UnpackedType>(),
                k4.w.as<TCompute.UnpackedType>());
            s_V4[dv][c] = vector<TCompute.UnpackedType, 4>(
                v4.x.as<TCompute.UnpackedType>(),
                v4.y.as<TCompute.UnpackedType>(),
                v4.z.as<TCompute.UnpackedType>(),
                v4.w.as<TCompute.UnpackedType>());
        }

        GroupMemoryBarrierWithGroupSync();

        if (row_idx < params.seq_len_q)
        {
            // Original tiled-parallel-columns path (fast for larger head dims).
                uint col_idx = j * uint(blockSizeC) + laneId;
                bool valid = (col_idx < params.seq_len_kv) && (params.is_causal == 0 || row_idx >= col_idx);

                // Score for this (row, col) in the tile.
                TCompute.UnpackedType score = TCompute.UnpackedType.minValue;
                if (valid)
                {
                    TCompute.UnpackedType sum = TCompute.UnpackedType(0);
                    for (uint dv = 0; dv < HEAD_DIM_VEC; dv++)
                    {
                        sum = sum + TCompute.UnpackedType.dot(s_Q4[warpId][dv], s_K4[dv][laneId]);
                    }
                    score = sum * TCompute.UnpackedType.fromFloat(params.scale);
                }

                // Row-wise max over the columns.
                TCompute.UnpackedType m_tile = score.waveActiveMax();

                // exp(score - m_tile) and sum over columns.
                TCompute.UnpackedType expScore = (score - m_tile).exp();
                // Mask invalid lanes by forcing expScore=0.
                if (!valid) expScore = TCompute.UnpackedType(0);
                TCompute.UnpackedType l_tile = expScore.waveActiveSum();

                TCompute.UnpackedType m_new = TCompute.UnpackedType.max(m_prev, m_tile);
                TCompute.UnpackedType exp_prev = (m_prev - m_new).exp();
                TCompute.UnpackedType exp_tile = (m_tile - m_new).exp();

                // Materialize expScore into groupshared memory for stable column broadcasts.
                s_expScore[warpId][laneId] = expScore;
                GroupMemoryBarrierWithWaveSync();

                [unroll]
                for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
                {
                    uint dv = laneId + fi * waveSize;
                    if (dv < HEAD_DIM_VEC)
                    {
                        vector<TCompute.UnpackedType, 4> o_tile = zero4Acc;
                        // Don't force-unroll: this loop is often the register-pressure bottleneck for
                        // D=80 and BR>=8. Let the compiler choose an unroll strategy.
                        [loop]
                        for (uint cc = 0; cc < uint(blockSizeC); cc++)
                        {
                            TCompute.UnpackedType p = s_expScore[warpId][cc];
                            o_tile = o_tile + s_V4[dv][cc] * p;
                        }
                        o_frag[fi] = o_frag[fi] * exp_prev + o_tile * exp_tile;
                    }
                }

                // Update online scalars (identical across lanes in the warp).
                l_prev = l_prev * exp_prev + l_tile * exp_tile;
                m_prev = m_new;
        }
    }

    // Final normalization and vec4 writeback (each lane writes dv indices it owns).
    if (row_idx < params.seq_len_q)
    {
        TCompute.UnpackedType inv_l = TCompute.UnpackedType(1.0f) / l_prev;
        [unroll]
        for (uint fi = 0; fi < FRAGS_PER_LANE; fi++)
        {
            uint dv = laneId + fi * waveSize;
            if (dv < HEAD_DIM_VEC)
            {
                vector<TCompute.UnpackedType, 4> attn4 = o_frag[fi] * inv_l;
                vector<T.UnpackedType, 4> outKernel = vector<T.UnpackedType, 4>(
                    T.UnpackedType.fromFloat(attn4.x.toFloat()),
                    T.UnpackedType.fromFloat(attn4.y.toFloat()),
                    T.UnpackedType.fromFloat(attn4.z.toFloat()),
                    T.UnpackedType.fromFloat(attn4.w.toFloat()));
                vector<T.UnpackedType, 4> out4 =
                    params.outFunc.evalVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), outKernel);
                params.sink.storeVec4(int(batch_idx), int(head_idx), int(row_idx), int(dv), out4);
            }
        }
    }
}

