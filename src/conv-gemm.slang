// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// ============================================================================
// GEMM-Style Convolution (channel-packed vec4 path, productized)
// ============================================================================
// This kernel is the  optimized path for implicit-GEMM convolution that:
// - Uses vec4 loads from the input expression (`IExpr.evalVec4NHWC*`)
// - Uses vec4 stores through the sink chain (`ISink.storeVec4NHWC*`)
// - Assumes `inChannels % 4 == 0` and `outChannels % 4 == 0` (enforced by C++)
//
// It keeps the same tiling concept as `gemmConvolution` but changes the inner math:
// - Pack channels by 4 (icVec = ic/4, ocVec = oc/4)
// - Stage input tile as float4 (4 input channels at once)
// - Stage weights as float4 vectors and compute 4 output channels at once using dot4_to_float4
// - Accumulate in float4 per ocVec
//
// Weight packing expected (v2, chosen for coalescing):
// - The shader reads packed weights through `ConvolutionParams.weights` (NOTE: different meaning than v1 kernels).
// - Layout (conceptual): weightsP[(kh,kw,icVec,ocVec,o)] where each entry is a vec4 across input-channel lanes.
//   `o` selects which scalar output lane inside ocVec (0..3).
//
// Flattened index (in units of vec4 entries):
//   wIdx = (((((kh * kernelSize + kw) * icVecCount + icVec) * ocVecCount + ocVec) * 4) + o)
//

// --- Shader Parameters ---
struct ConvolutionParams<T : ITensorElement, TInput : IExpr<T>, FOutput : IExpr<T>, TSink : ISink<T>>
{
    TInput inputImage; // Layout: [batch, height, width, channels]
    FOutput outputTransform; // Layout: [batch, height, width, channels]
    TSink outputImage;
    // Layout: [inChannels, kernelSize, kernelSize, outChannels]
    T* weights;         // Weights in element type T
    T* bias;            // Bias in element type T
    int inputImageWidth;
    int inputImageHeight;
    int outputImageWidth;
    int outputImageHeight;
    int padding;
    int batchSize;
};

[numthreads(TILE_OW / THREAD_OW, TILE_OH / THREAD_OH, 1)]
void gemmConvolution_v2<
    let TILE_OH : int,
    let TILE_OW : int,
    let TILE_OC : int,
    let TILE_IC : int,
    let THREAD_OH : int,
    let THREAD_OW : int,
    let CHANNEL_COUNT_ALIGNED : bool,
    int kernelSize,
    int stride,
    int inChannels,
    int outChannels,
    T : ITensorElement,
    TInput : IExpr<T>,
    FOutput : IExpr<T>,
    TSink : ISink<T>
>(
    ConstantBuffer<ConvolutionParams<T, TInput, FOutput, TSink>, CDataLayout> params,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    static const int BLOCK_X = TILE_OW / THREAD_OW;
    static const int BLOCK_Y = TILE_OH / THREAD_OH;
    static const int NUM_THREADS = BLOCK_X * BLOCK_Y;

    static const int TILE_OCV = TILE_OC / 4;
    static const int TILE_ICV = TILE_IC / 4;

    int ocVecCount = CHANNEL_COUNT_ALIGNED ? (outChannels >> 2) : ((outChannels + 3) >> 2);
    int icVecCount = CHANNEL_COUNT_ALIGNED ? (inChannels >> 2) : ((inChannels + 3) >> 2);

    // Decode batch and output-channel tile (ocVec tiles)
    uint numOcVecTiles = (uint(ocVecCount) + TILE_OCV - 1) / TILE_OCV;
    uint batchIdx = groupId.z / numOcVecTiles;
    uint ocVecTileIdx = groupId.z - batchIdx * numOcVecTiles;
    if (batchIdx >= uint(params.batchSize)) return;

    uint ohBase = groupId.y * TILE_OH;
    uint owBase = groupId.x * TILE_OW;
    uint ocVecBase = ocVecTileIdx * TILE_OCV;

    uint ohThreadBase = ohBase + groupThreadId.y * THREAD_OH;
    uint owThreadBase = owBase + groupThreadId.x * THREAD_OW;

    static const int INPUT_TILE_H = (TILE_OH - 1) * stride + kernelSize;
    static const int INPUT_TILE_W = (TILE_OW - 1) * stride + kernelSize;
    static const int INPUT_TILE_SIZE = INPUT_TILE_H * INPUT_TILE_W;

    // Stage input as vec4 per icVec (+4 padding to reduce bank conflicts)
    static groupshared vector<T.UnpackedType, 4> s_input[TILE_ICV][INPUT_TILE_SIZE + 4];

    // Stage weights as float4[4] per ocVec lane (o=0..3), per icVec, per (kh,kw)
    static const int WEIGHT_KV = kernelSize * kernelSize * TILE_ICV;
    static groupshared vector<T.UnpackedType, 4> s_weight[TILE_OCV][WEIGHT_KV + 4][4];

    int ihBase = int(ohBase * stride) - params.padding;
    int iwBase = int(owBase * stride) - params.padding;

    int threadLinear = int(groupThreadId.y) * BLOCK_X + int(groupThreadId.x);

    // Fast-path conditions (uniform across CTA)
    bool fullOutputTile =
        (ohBase + TILE_OH) <= uint(params.outputImageHeight) &&
        (owBase + TILE_OW) <= uint(params.outputImageWidth);
    bool fullInputTile = (ihBase >= 0) && (iwBase >= 0) &&
                         ((ihBase + INPUT_TILE_H) <= params.inputImageHeight) &&
                         ((iwBase + INPUT_TILE_W) <= params.inputImageWidth);
    bool fullOcTile = (ocVecBase + TILE_OCV) <= uint(ocVecCount);

    // Accumulators: THREAD_OH x THREAD_OW x TILE_OCV (each is vec4 -> 4 output channels)
    vector<T.UnpackedType, 4> accum[THREAD_OH][THREAD_OW][TILE_OCV];

    // Initialize with bias.
    // Bias is always padded to `ceilDiv(outChannels, 4) * 4` on the C++ side,
    // so we can always load it as a packed vec4 without per-lane bounds checks.
    vector<T, 4>* bias4 = (vector<T, 4>*)params.bias;
    [unroll]
    for (int th = 0; th < THREAD_OH; ++th)
    {
        [unroll]
        for (int tw = 0; tw < THREAD_OW; ++tw)
        {
            [unroll]
            for (int ocv = 0; ocv < TILE_OCV; ++ocv)
            {
                int ocVec = int(ocVecBase) + ocv;
                if (ocVec < ocVecCount)
                {
                    vector<T, 4> packed = loadAligned<T.Vec4Alignment>(bias4 + ocVec);
                    accum[th][tw][ocv] = unpackToVec4<T>(packed);
                }
                else
                {
                    T.UnpackedType z = T.UnpackedType(0);
                    accum[th][tw][ocv] = vector<T.UnpackedType, 4>(z, z, z, z);
                }
            }
        }
    }

    // Main loop over icVec tiles
    T.UnpackedType emptyInput = T.UnpackedType(0);

    vector<T, 4>* weightsP4 = (vector<T, 4>*)params.weights;

    for (int icBase = 0; icBase < icVecCount; icBase += TILE_ICV)
    {
        bool fullIcTile = (icBase + TILE_ICV) <= icVecCount;

        // ------------------------------------------------------------
        // Cooperative load: input tile (float4)
        // ------------------------------------------------------------
        for (int i = threadLinear; i < INPUT_TILE_SIZE; i += NUM_THREADS)
        {
            int sY = i / INPUT_TILE_W;
            int sX = i - sY * INPUT_TILE_W;
            int ih = ihBase + sY;
            int iw = iwBase + sX;

            [unroll]
            for (int icvLocal = 0; icvLocal < TILE_ICV; ++icvLocal)
            {
                int icVec = icBase + icvLocal;
                T.UnpackedType z = T.UnpackedType(0);
                vector<T.UnpackedType, 4> v = vector<T.UnpackedType, 4>(z, z, z, z);
                bool inBoundsXY = fullInputTile || (((uint)ih < (uint)params.inputImageHeight) && ((uint)iw < (uint)params.inputImageWidth));
                if (inBoundsXY && (uint)icVec < (uint)icVecCount)
                {
                    // Fast path: full icVec (or all channels aligned) => safe to load vec4.
                    int icBaseScalar = icVec << 2;
                    bool fullIcVec = CHANNEL_COUNT_ALIGNED || ((icBaseScalar + 3) < inChannels);
                    if (fullIcVec)
                    {
                        vector<T.UnpackedType, 4> ko = vector<T.UnpackedType, 4>(emptyInput, emptyInput, emptyInput, emptyInput);
                        v = params.inputImage.evalVec4(int(batchIdx), ih, iw, icVec, ko);
                    }
                    else
                    {
                        // Tail icVec: load lanes with bounds checks and zero-fill.
                        T.UnpackedType x0 = (icBaseScalar + 0 < inChannels) ? params.inputImage.eval(Coord(int(batchIdx), uint(ih), uint(iw), uint(icBaseScalar + 0)), emptyInput) : T.UnpackedType(0);
                        T.UnpackedType x1 = (icBaseScalar + 1 < inChannels) ? params.inputImage.eval(Coord(int(batchIdx), uint(ih), uint(iw), uint(icBaseScalar + 1)), emptyInput) : T.UnpackedType(0);
                        T.UnpackedType x2 = (icBaseScalar + 2 < inChannels) ? params.inputImage.eval(Coord(int(batchIdx), uint(ih), uint(iw), uint(icBaseScalar + 2)), emptyInput) : T.UnpackedType(0);
                        T.UnpackedType x3 = (icBaseScalar + 3 < inChannels) ? params.inputImage.eval(Coord(int(batchIdx), uint(ih), uint(iw), uint(icBaseScalar + 3)), emptyInput) : T.UnpackedType(0);
                        v = vector<T.UnpackedType, 4>(x0, x1, x2, x3);
                    }
                }
                s_input[icvLocal][i] = v;
            }
        }

        // ------------------------------------------------------------
        // Cooperative load: weights (float4 x4 lanes)
        // Each thread loads contiguous entries in the packed layout.
        // ------------------------------------------------------------
        static const int NUM_W = TILE_OCV * WEIGHT_KV * 4;
        for (int i = threadLinear; i < NUM_W; i += NUM_THREADS)
        {
            int t = i;
            int o = t & 3;
            t >>= 2;
            int kv = t % WEIGHT_KV;
            int ocv = t / WEIGHT_KV;

            int icvLocal = kv % TILE_ICV;
            int spatial = kv / TILE_ICV;
            int kh = spatial / kernelSize;
            int kw = spatial - kh * kernelSize;

            int icVec = icBase + icvLocal;
            int ocVec = int(ocVecBase) + ocv;

            T.UnpackedType z = T.UnpackedType(0);
            vector<T.UnpackedType, 4> w = vector<T.UnpackedType, 4>(z, z, z, z);
            if (fullIcTile && fullOcTile)
            {
                int wIdx = (((((kh * kernelSize + kw) * icVecCount + icVec) * ocVecCount + ocVec) * 4) + o);
                vector<T, 4> packed = loadAligned<T.Vec4Alignment>(weightsP4 + wIdx);
                    w = unpackToVec4<T>(packed);
            }
            else
            {
                if ((uint)icVec < (uint)icVecCount && (uint)ocVec < (uint)ocVecCount)
                {
                    int wIdx = (((((kh * kernelSize + kw) * icVecCount + icVec) * ocVecCount + ocVec) * 4) + o);
                    vector<T, 4> packed = loadAligned<T.Vec4Alignment>(weightsP4 + wIdx);
                    w = unpackToVec4<T>(packed);
                }
            }
            s_weight[ocv][kv][o] = w;
        }

        GroupMemoryBarrierWithGroupSync();

        // ------------------------------------------------------------
        // Compute
        // ------------------------------------------------------------
        [loop]
        for (int kh = 0; kh < kernelSize; ++kh)
        {
            [loop]
            for (int kw = 0; kw < kernelSize; ++kw)
            {
                [unroll]
                for (int icvLocal = 0; icvLocal < TILE_ICV; ++icvLocal)
                {
                    int kvBase = (kh * kernelSize + kw) * TILE_ICV + icvLocal;

                    // Load input float4 for each spatial output this thread computes
                    vector<T.UnpackedType, 4> regIn[THREAD_OH][THREAD_OW];
                    [unroll]
                    for (int th = 0; th < THREAD_OH; ++th)
                    {
                        [unroll]
                        for (int tw = 0; tw < THREAD_OW; ++tw)
                        {
                            int sY = int(groupThreadId.y * THREAD_OH + th) * stride + kh;
                            int sX = int(groupThreadId.x * THREAD_OW + tw) * stride + kw;
                            int sharedIdx = sY * INPUT_TILE_W + sX;
                            regIn[th][tw] = s_input[icvLocal][sharedIdx];
                        }
                    }

                    [unroll]
                    for (int ocv = 0; ocv < TILE_OCV; ++ocv)
                    {
                        vector<T.UnpackedType, 4> w0 = s_weight[ocv][kvBase][0];
                        vector<T.UnpackedType, 4> w1 = s_weight[ocv][kvBase][1];
                        vector<T.UnpackedType, 4> w2 = s_weight[ocv][kvBase][2];
                        vector<T.UnpackedType, 4> w3 = s_weight[ocv][kvBase][3];

                        [unroll]
                        for (int th = 0; th < THREAD_OH; ++th)
                        {
                            [unroll]
                            for (int tw = 0; tw < THREAD_OW; ++tw)
                            {
                                accum[th][tw][ocv] = accum[th][tw][ocv] + dot4_to_vec4<T>(regIn[th][tw], w0, w1, w2, w3);
                            }
                        }
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // Store output via sink vector stores (NHWC semantics)
    [unroll]
    for (int th = 0; th < THREAD_OH; ++th)
    {
        uint oh = ohThreadBase + th;
        if (!fullOutputTile && oh >= uint(params.outputImageHeight)) continue;

        [unroll]
        for (int tw = 0; tw < THREAD_OW; ++tw)
        {
            uint ow = owThreadBase + tw;
            if (!fullOutputTile && ow >= uint(params.outputImageWidth)) continue;

            [unroll]
            for (int ocv = 0; ocv < TILE_OCV; ++ocv)
            {
                int ocVec = int(ocVecBase) + ocv;
                if (ocVec >= ocVecCount) continue;

                // Apply outputTransform as a single vec4 operation when possible.
                // (We added an IExpr vec4 overload that takes the "kernel output" as a vec4.)
                vector<T.UnpackedType, 4> v = accum[th][tw][ocv];
                int ocBase = ocVec << 2;

                if (CHANNEL_COUNT_ALIGNED || (ocBase + 3 < outChannels))
                {
                    vector<T.UnpackedType, 4> outVec =
                        params.outputTransform.evalVec4(int(batchIdx), int(oh), int(ow), ocVec, v);
                    params.outputImage.storeVec4(int(batchIdx), int(oh), int(ow), ocVec, outVec);
                }
                else
                {
                    // Tail ocVec: evaluate/store only the valid lanes.
                    vector<T.UnpackedType, 4> outVec = vector<T.UnpackedType, 4>(T.UnpackedType(0), T.UnpackedType(0), T.UnpackedType(0), T.UnpackedType(0));
                    if (ocBase + 0 < outChannels) { Coord c0 = Coord(batchIdx, oh, ow, uint(ocBase + 0)); outVec[0] = params.outputTransform.eval(c0, v[0]); }
                    if (ocBase + 1 < outChannels) { Coord c1 = Coord(batchIdx, oh, ow, uint(ocBase + 1)); outVec[1] = params.outputTransform.eval(c1, v[1]); }
                    if (ocBase + 2 < outChannels) { Coord c2 = Coord(batchIdx, oh, ow, uint(ocBase + 2)); outVec[2] = params.outputTransform.eval(c2, v[2]); }
                    if (ocBase + 3 < outChannels) { Coord c3 = Coord(batchIdx, oh, ow, uint(ocBase + 3)); outVec[3] = params.outputTransform.eval(c3, v[3]); }

                    if (ocBase + 0 < outChannels) params.outputImage.store(Coord(batchIdx, oh, ow, uint(ocBase + 0)), outVec[0]);
                    if (ocBase + 1 < outChannels) params.outputImage.store(Coord(batchIdx, oh, ow, uint(ocBase + 1)), outVec[1]);
                    if (ocBase + 2 < outChannels) params.outputImage.store(Coord(batchIdx, oh, ow, uint(ocBase + 2)), outVec[2]);
                    if (ocBase + 3 < outChannels) params.outputImage.store(Coord(batchIdx, oh, ow, uint(ocBase + 3)), outVec[3]);
                }
            }
        }
    }
}
