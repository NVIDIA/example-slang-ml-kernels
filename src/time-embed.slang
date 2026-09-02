// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct TimeEmbeddingParams
{
    float* output; // Layout: [Batch OutputDim]
    float* weights; // Layout: [OutputDim EmbeddingDim] (Row-Major: Out x In)
    float* biases; // [OutputDim]
    uint timeStep;
    uint embeddingDim; // The size of the sin/cos vector (InChannels)
    float maxPeriod;   // Default 10000.0
    int batchSize;
};

// Helper to generate frequency coefficient (shared by sin and cos)
float getFrequency(int freqIdx, int halfDim, float maxPeriod)
{
    float divTerm = float(max(1, halfDim - 1));
    float exponent = -log(maxPeriod) * float(freqIdx) / divTerm;
    return exp(exponent);
}

// Dispatch: (OutputDim, BatchSize, 1)
// X = Feature Dimension
// Y = Batch Dimension
[numthreads(outputDim, 1, 1)] 
void computeTimeEmbedding<int outputDim>(
    ConstantBuffer<TimeEmbeddingParams, CDataLayout> params,
    uint3 id : SV_DispatchThreadID)
{
    uint outChannel = id.x;
    uint batchIdx = id.y;

    if (outChannel >= params.embeddingDim || batchIdx >= params.batchSize) return;

    // 1. Initialize
    float sum = params.biases[outChannel];
    float t = float(params.timeStep);
    uint halfDim = params.embeddingDim / 2;
    uint outputDim = params.embeddingDim; // Assuming OutDim == EmbDim for this kernel structure

    // 2. Dot Product
    for (int i = 0; i < halfDim; i++)
    {
        float freq = getFrequency(i, halfDim, params.maxPeriod);
        float angle = t * freq;
        float valSin = sin(angle);
        float valCos = cos(angle);

        // Weights are shared across the batch
        uint weightIdxSin = outChannel* params.embeddingDim + i;
        uint weightIdxCos = outChannel * params.embeddingDim +(i + halfDim);

        sum += valSin * params.weights[weightIdxSin];
        sum += valCos * params.weights[weightIdxCos];
    }

    // 3. Activation (ReLU)
    float result = max(0.0, sum);

    // 4. Write Output (Broadcast to specific batch row)
    // Layout: [Batch, OutputDim]
    uint outputIdx = batchIdx * outputDim + outChannel;
    params.output[outputIdx] = result;
}

// ============================================================================
// Sinusoidal positional embedding (raw, no linear layer)
// ============================================================================
// Computes: output[i] = cos(timestep * freq_i) for i < halfDim
//           output[i] = sin(timestep * freq_{i-halfDim}) for i >= halfDim
// Where freq_i = exp(-log(maxPeriod) * i / halfDim)
//
// Output: [batchSize, embeddingDim] in element type T

struct SinusoidalEmbedParams<T : ITensorElement>
{
    T* output;
    float timestep;
    uint embeddingDim;
    float maxPeriod;
    uint batchSize;
    uint flipSinToCos; // 1 = [cos, sin], 0 = [sin, cos]
}

[numthreads(256, 1, 1)]
void computeSinusoidalEmbedding<T : ITensorElement>(
    ConstantBuffer<SinusoidalEmbedParams<T>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    uint totalElements = params.batchSize * params.embeddingDim;
    if (tid >= totalElements)
        return;

    uint d = tid % params.embeddingDim;
    uint halfDim = params.embeddingDim / 2;
    uint freqIdx = (d < halfDim) ? d : (d - halfDim);

    float exponent = -log(params.maxPeriod) * float(freqIdx) / float(halfDim);
    float freq = exp(exponent);
    float angle = params.timestep * freq;

    float s = sin(angle);
    float c = cos(angle);

    float value;
    if (params.flipSinToCos != 0)
        value = (d < halfDim) ? c : s;
    else
        value = (d < halfDim) ? s : c;

    params.output[tid] = T.pack(T.UnpackedType.fromFloat(value));
}