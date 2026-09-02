// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// --- TRANSPOSED CONVOLUTION ---
// Simple scalar implementation of transposed convolution. Not yet optimized.

struct TransposedConvolutionParams<T : ITensorElement, TInput : IExpr<T>, FOutput : IExpr<T>, TSink : ISink<T>>
{
    TInput inputImage; // Layout: [batch, height, width, channels]
    FOutput outputTransform;
    TSink outputImage; // Layout: [batch, kernelSize, kernelSize, outChannels]
    T* weights;         // Weights in element type T
    T* bias;            // Bias in element type T
    int inputImageWidth;
    int inputImageHeight;
    int outputImageWidth;
    int outputImageHeight;
    int stride;
    int padding;
    int batchSize;
};

// Shared tuning constants used by transposed-conv kernels below.
static const int inputChannelBatchSize = 8;
static const int outputChannelBatchSize = 32;

[numthreads(tileSize, tileSize, 1)]
void tiledTransposedConvolution<int tileSize, int kernelSize, int stride, int inChannels, int outChannels, T : ITensorElement, TInput : IExpr<T>, FOutput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<TransposedConvolutionParams<T, TInput, FOutput, TSink>> params,
    int3 groupThreadId : SV_GroupThreadID,
    int3 groupId : SV_GroupID)
{
    // --- 1. Batch & Channel Decoding ---
    uint numChannelGroups = (outChannels + outputChannelBatchSize - 1) / outputChannelBatchSize;
    uint batchIdx = groupId.z / numChannelGroups;
    uint channelGroupIdx = groupId.z % numChannelGroups;

    if (batchIdx >= params.batchSize) return;

    const int2 outPos = groupId.xy * int2(tileSize) + groupThreadId.xy;
    const bool validOutput = outPos.x < params.outputImageWidth && outPos.y < params.outputImageHeight;
    const int outChannelStart = channelGroupIdx * outputChannelBatchSize;

    // --- Input Tile Logic ---
    const int2 groupOriginOut = groupId.xy * int2(tileSize);
    const int2 tileOriginIn = (groupOriginOut + params.padding - (kernelSize - 1)) / params.stride;
    static const int inputTileDim = (tileSize + stride - 1) / stride + kernelSize;
    static groupshared T.UnpackedType s_inputTile[inputChannelBatchSize][inputTileDim * inputTileDim];

    T.UnpackedType emptyInput = T.UnpackedType(0);

    // --- Accumulators (in T.UnpackedType precision) ---
    T.UnpackedType outputAccumulators[outputChannelBatchSize];
    for (int o = 0; o < outputChannelBatchSize; ++o)
    {
        int globalOutC = outChannelStart + o;
        if (globalOutC < outChannels)
            outputAccumulators[o] = params.bias[globalOutC].unpack();
        else
            outputAccumulators[o] = T.UnpackedType(0);
    }

    // --- Main Loop ---
    for (int inCBase = 0; inCBase < inChannels; inCBase += inputChannelBatchSize)
    {
        // Load Input
        const int numSharedPixels = inputTileDim * inputTileDim;
        const int numThreads = tileSize * tileSize;
        const int linearThreadIndex = groupThreadId.y * tileSize + groupThreadId.x;

        for (int i = linearThreadIndex; i < numSharedPixels; i += numThreads)
        {
            int sY = i / inputTileDim;
            int sX = i % inputTileDim;
            int globalInY = tileOriginIn.y + sY;
            int globalInX = tileOriginIn.x + sX;
            bool inBounds = globalInY >= 0 && globalInY < params.inputImageHeight &&
                            globalInX >= 0 && globalInX < params.inputImageWidth;

            for (int k = 0; k < inputChannelBatchSize; ++k)
            {
                int currentInC = inCBase + k;
                if (inBounds && currentInC < inChannels)
                {
                    Coord inCoord = Coord(batchIdx, globalInY, globalInX, currentInC);
                    s_inputTile[k][i] = params.inputImage.eval(inCoord, emptyInput);
                }
                else
                {
                    s_inputTile[k][i] = T.UnpackedType(0);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Math
        if (validOutput)
        {
            int startKy = (outPos.y + params.padding) % stride;
            int startKx = (outPos.x + params.padding) % stride;

            for (int ky = startKy; ky < kernelSize; ky += stride)
            {
                int numY = outPos.y + params.padding - ky;
                int globalInY = numY < 0 ? (numY - stride + 1) / stride : numY / stride;
                int sY = globalInY - tileOriginIn.y;
                if (sY < 0 || sY >= inputTileDim) continue;

                for (int kx = startKx; kx < kernelSize; kx += stride)
                {
                    int globalInX = (outPos.x + params.padding - kx) / stride;
                    int sX = globalInX - tileOriginIn.x;
                    if (sX < 0 || sX >= inputTileDim) continue;

                    int sharedIdx = sY * inputTileDim + sX;

                    for (int inOffset = 0; inOffset < inputChannelBatchSize; ++inOffset)
                    {
                        int globalInC = inCBase + inOffset;
                        if (globalInC >= inChannels) break;

                        T.UnpackedType pixelVal = s_inputTile[inOffset][sharedIdx];

                        [unroll]
                        for (int outOffset = 0; outOffset < outputChannelBatchSize; ++outOffset)
                        {
                            int globalOutC = outChannelStart + outOffset;
                            if (globalOutC >= outChannels) continue;

                            int64_t wIdx = (int64_t)globalInC  * (kernelSize * kernelSize * outChannels) +
                                           (int64_t)ky * (kernelSize * outChannels) + 
                                           (int64_t)kx * (outChannels) + 
                                           (int64_t)globalOutC;
                            outputAccumulators[outOffset] = outputAccumulators[outOffset] + pixelVal * params.weights[wIdx].unpack();
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // --- Write Output ---
    if (validOutput)
    {
        for (int o = 0; o < outputChannelBatchSize; ++o)
        {
            int globalOutC = outChannelStart + o;
            if (globalOutC < outChannels)
            {
                Coord outCoord = Coord(batchIdx, outPos.y, outPos.x, globalOutC);
                params.outputImage.store(outCoord, params.outputTransform.eval(outCoord, outputAccumulators[o]));
            }
        }
    }
}

// --- FLAT TRANSPOSED ---
[numthreads(256, 1, 1)]
void flatTransposedConvolution<int kernelSize, int stride, int inChannels, int outChannels, T : ITensorElement, TInput : IExpr<T>, FOutput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<TransposedConvolutionParams<T, TInput, FOutput, TSink>> params,
    uint3 id : SV_DispatchThreadID)
{
    uint globalIdx = id.x;
    uint valuesPerImage = params.outputImageWidth * params.outputImageHeight * outChannels;
    uint totalOutputs = valuesPerImage * params.batchSize;

    if (globalIdx >= totalOutputs) return;

    // Decode Batch
    uint batchIdx = globalIdx / valuesPerImage;
    uint localIdx = globalIdx % valuesPerImage;

    uint outCh = localIdx % outChannels;
    uint spatialIdx = localIdx / outChannels;
    uint outX = spatialIdx % params.outputImageWidth;
    uint outY = spatialIdx / params.outputImageWidth;

    T.UnpackedType emptyInput = T.UnpackedType(0);

    T.UnpackedType sum = T.UnpackedType(0);
    if (outCh < outChannels) sum = params.bias[outCh].unpack();

    int startKy = (outY + params.padding) % stride;
    int startKx = (outX + params.padding) % stride;

    for (int ky = startKy; ky < kernelSize; ky += stride)
    {
        int numY = outY + params.padding - ky;
        int inY = numY < 0 ? (numY - stride + 1) / stride : numY / stride;

        if (inY >= 0 && inY < params.inputImageHeight)
        {
            for (int kx = startKx; kx < kernelSize; kx += stride)
            {
                int numX = outX + params.padding - kx;
                int inX = numX < 0 ? (numX - stride + 1) / stride : numX / stride;
                if (inX >= 0 && inX < params.inputImageWidth)
                {
                    int wBase = (ky * kernelSize * outChannels + kx * outChannels + outCh);
                    int wStride = kernelSize * kernelSize * outChannels;

                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        Coord inCoord = Coord(batchIdx, inY, inX, ic);
                        T.UnpackedType val = params.inputImage.eval(inCoord, emptyInput);
                        T.UnpackedType w = params.weights[ic * wStride + wBase].unpack();
                        sum = sum + val * w;
                    }
                }
            }
        }
    }
    Coord outCoord = Coord(batchIdx, outY, outX, outCh);
    params.outputImage.store(outCoord, params.outputTransform.eval(outCoord, sum));
}