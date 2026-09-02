// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// =============================================================================
// GroupNorm Normalization Pass
// Uses precomputed stats from the reduction kernel (reduction.slang)
// =============================================================================

struct GroupNormNormalizeParams<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>
{
    TInput input;
    TSink output;
    
    uint batchSize;
    uint height;
    uint width;
    uint channels;
    uint numGroups;
    uint channelsPerGroup;
    uint channelsMp;
    uint channelsL;
    uint widthMp;
    uint widthL;
    uint heightMp;
    uint heightL;
    uint channelsPerGroupMp;
    uint channelsPerGroupL;
    float epsilon;
    
    float* stats;   // Precomputed [sum, sumSq] per (batch, group) from reduction kernel
    float* gamma;   // Scale parameters [channels]
    float* beta;    // Bias parameters [channels]
};

// Dispatch: ceil(totalElements / 256) thread groups
// Fully parallel - each thread handles one element
[numthreads(256, 1, 1)]
void groupNormNormalize<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<GroupNormNormalizeParams<T, TInput, TSink>, CDataLayout> params,
    uint3 dispatchId : SV_DispatchThreadID)
{
    uint elementIdx = dispatchId.x;
    
    uint totalElements = params.batchSize * params.height * params.width * params.channels;
    if (elementIdx >= totalElements) return;
    
    // Decode element index to (batch, h, w, channel) in NHWC layout
    uint temp = fastdiv(elementIdx, params.channelsMp, params.channelsL);
    uint c = elementIdx - temp * params.channels;
    uint temp2 = fastdiv(temp, params.widthMp, params.widthL);
    uint w = temp - temp2 * params.width;
    temp = temp2;
    temp2 = fastdiv(temp, params.heightMp, params.heightL);
    uint h = temp - temp2 * params.height;
    uint b = temp2;
    
    // Determine which group this channel belongs to
    uint groupIdx = fastdiv(c, params.channelsPerGroupMp, params.channelsPerGroupL);
    uint batchGroupIdx = b * params.numGroups + groupIdx;
    
    // Read precomputed stats
    uint statsIdx = batchGroupIdx * 2;
    float sum = params.stats[statsIdx];
    float sumSq = params.stats[statsIdx + 1];
    
    // Compute mean and variance
    uint spatialSize = params.height * params.width;
    uint groupSize = spatialSize * params.channelsPerGroup;
    float invGroupSize = 1.0f / float(groupSize);
    float mean = sum * invGroupSize;
    float variance = sumSq * invGroupSize - mean * mean;
    float invStd = rsqrt(variance + params.epsilon);
    
    // Read input value
    T.UnpackedType emptyInput = T.UnpackedType(0);
    Coord coord = Coord(b, h, w, c);
    float val = params.input.eval(coord, emptyInput).toFloat();
    
    // Normalize and apply affine transform: gamma * (x - mean) / std + beta
    float gamma = params.gamma[c];
    float beta = params.beta[c];
    float normalized = (val - mean) * invStd;
    float result = gamma * normalized + beta;
    
    // Store output
    params.output.store(coord, T.UnpackedType.fromFloat(result));
}

// =============================================================================
// LayerNorm Normalization Pass  
// Normalizes across the last dimension (channels/features)
// =============================================================================

struct LayerNormNormalizeParams<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>
{
    TInput input;
    TSink output;
    
    uint numRows;       // Product of all dims except the last (B * H * W for NHWC, or B * S for sequences)
    uint numFeatures;   // Size of the last dimension to normalize over
    uint numFeaturesMp;
    uint numFeaturesL;
    float epsilon;
    
    float* stats;   // Precomputed [sum, sumSq] per row from reduction kernel
    float* gamma;   // Scale parameters [numFeatures]
    float* beta;    // Bias parameters [numFeatures]
};

// Dispatch: ceil(totalElements / 256) thread groups
[numthreads(256, 1, 1)]
void layerNormNormalize<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<LayerNormNormalizeParams<T, TInput, TSink>, CDataLayout> params,
    uint3 dispatchId : SV_DispatchThreadID)
{
    uint elementIdx = dispatchId.x;
    
    uint totalElements = params.numRows * params.numFeatures;
    if (elementIdx >= totalElements) return;
    
    uint row = fastdiv(elementIdx, params.numFeaturesMp, params.numFeaturesL);
    uint col = elementIdx - row * params.numFeatures;
    
    // Read precomputed stats for this row
    uint statsIdx = row * 2;
    float sum = params.stats[statsIdx];
    float sumSq = params.stats[statsIdx + 1];
    
    // Compute mean and variance
    float invN = 1.0f / float(params.numFeatures);
    float mean = sum * invN;
    float variance = sumSq * invN - mean * mean;
    float invStd = rsqrt(variance + params.epsilon);
    
    // Read input value
    T.UnpackedType emptyInput = T.UnpackedType(0);
    Coord coord = Coord(row, col);
    float val = params.input.eval(coord, emptyInput).toFloat();
    
    // Normalize and apply affine transform
    float gamma = params.gamma[col];
    float beta = params.beta[col];
    float normalized = (val - mean) * invStd;
    float result = gamma * normalized + beta;
    
    params.output.store(coord, T.UnpackedType.fromFloat(result));
}

// =============================================================================
// RMSNorm Normalization Pass
// Root Mean Square normalization (no mean subtraction, only variance scaling)
// =============================================================================

struct RMSNormNormalizeParams<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>
{
    TInput input;
    TSink output;
    
    uint numRows;
    uint numFeatures;
    uint numFeaturesMp;
    uint numFeaturesL;
    float epsilon;
    
    float* stats;   // Precomputed [sum, sumSq] per row - we only use sumSq
    float* gamma;   // Scale parameters [numFeatures]
};

// Dispatch: ceil(totalElements / 256) thread groups
[numthreads(256, 1, 1)]
void rmsNormNormalize<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<RMSNormNormalizeParams<T, TInput, TSink>, CDataLayout> params,
    uint3 dispatchId : SV_DispatchThreadID)
{
    uint elementIdx = dispatchId.x;
    
    uint totalElements = params.numRows * params.numFeatures;
    if (elementIdx >= totalElements) return;
    
    uint row = fastdiv(elementIdx, params.numFeaturesMp, params.numFeaturesL);
    uint col = elementIdx - row * params.numFeatures;
    
    // Read precomputed sumSq (we don't need sum for RMSNorm)
    uint statsIdx = row * 2 + 1;  // +1 to get sumSq
    float sumSq = params.stats[statsIdx];
    
    // Compute RMS: sqrt(mean(x^2) + eps)
    float meanSq = sumSq / float(params.numFeatures);
    float invRms = rsqrt(meanSq + params.epsilon);
    
    // Read input value
    T.UnpackedType emptyInput = T.UnpackedType(0);
    Coord coord = Coord(row, col);
    float val = params.input.eval(coord, emptyInput).toFloat();
    
    // Normalize: gamma * x / rms
    float gamma = params.gamma[col];
    float result = gamma * val * invRms;
    
    params.output.store(coord, T.UnpackedType.fromFloat(result));
}
