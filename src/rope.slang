// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct RopeParams<T : ITensorElement, TSink : ISink<T>>
{
    T* input;
    TSink outputSink;
    uint elementCount;
    uint seqLen;
    uint seqLenY;
    uint headDim;
    uint numHeads;
    float ropeTheta;
    uint axisDim0;
    uint axisDim1;
    uint axisDim2;
    uint axisDim3;
    uint useInterleaved;
    uint srcSeqOffset;  // Offset in sequence dim for input reads (0 = no offset)
    uint srcSeqStride;  // Total sequence length in input tensor (0 = same as seqLen)
    float coordScaleX;  // Scale factor for X coordinates (default 1.0 = no rescaling)
    float coordScaleY;  // Scale factor for Y coordinates (default 1.0 = no rescaling)
    float tCoord;       // T-coordinate for axis 0 (default 0.0, used for image reference conditioning)
}

[numthreads(256, 1, 1)]
void applyRoPE<T : ITensorElement, TSink : ISink<T>>(
    ConstantBuffer<RopeParams<T, TSink>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    if (tid >= params.elementCount)
        return;

    uint headDim = params.headDim;
    uint seqLenX = params.seqLen;
    uint seqLenY = params.seqLenY;
    uint seqLenTotal = (seqLenY > 1) ? (seqLenX * seqLenY) : seqLenX;

    uint d = tid % headDim;
    uint tmp = tid / headDim;
    uint pos = tmp % seqLenTotal;
    uint base = tid - d;
    uint bhIdx = tmp / seqLenTotal;
    uint h = bhIdx % params.numHeads;
    uint b = bhIdx / params.numHeads;

    bool interleaved = params.useInterleaved != 0;

    // Determine which axis segment this element belongs to.
    uint axis0 = params.axisDim0;
    uint axis1 = params.axisDim1;
    uint axis2 = params.axisDim2;
    uint axis3 = params.axisDim3;

    uint axisOffset0 = 0;
    uint axisOffset1 = axis0;
    uint axisOffset2 = axis0 + axis1;
    uint axisOffset3 = axis0 + axis1 + axis2;

    uint axis = 3;
    uint axisOffset = axisOffset3;
    uint axisDim = axis3;
    if (d < axisOffset1)
    {
        axis = 0;
        axisOffset = axisOffset0;
        axisDim = axis0;
    }
    else if (d < axisOffset2)
    {
        axis = 1;
        axisOffset = axisOffset1;
        axisDim = axis1;
    }
    else if (d < axisOffset3)
    {
        axis = 2;
        axisOffset = axisOffset2;
        axisDim = axis2;
    }

    uint localD = d - axisOffset;

    // Compute input index with source sequence offset.
    // Input may be a sub-region of a larger combined tensor.
    uint inSeqStride = (params.srcSeqStride > 0) ? params.srcSeqStride : seqLenTotal;
    uint inIdx = bhIdx * inSeqStride * headDim + (pos + params.srcSeqOffset) * headDim;
    uint axisBase = inIdx + axisOffset;

    // Determine position value for this axis, with optional coordinate rescaling.
    // For 2D RoPE (image tokens), coordinates are scaled by coordScaleX/Y to map
    // non-training resolutions into the model's trained coordinate space.
    // Axis 0 (T) uses the tCoord parameter for reference image conditioning.
    uint posX = pos % seqLenX;
    uint posY = pos / seqLenX;
    float posAxis = 0.0f;
    if (axis == 0)
    {
        posAxis = params.tCoord;
    }
    else if (seqLenY > 1)
    {
        if (axis == 1)
            posAxis = float(posY) * params.coordScaleY;
        else if (axis == 2)
            posAxis = float(posX) * params.coordScaleX;
    }
    else
    {
        if (axis == 3)
            posAxis = float(pos);
    }

    // Apply rotary embedding.
    float outVal;
    if (interleaved)
    {
        uint pair = localD >> 1;
        uint evenIdx = axisBase + (pair << 1);
        uint oddIdx = evenIdx + 1;
        bool isOdd = (localD & 1) != 0;

        float xEven = params.input[evenIdx].unpack().toFloat();
        float xOdd = params.input[oddIdx].unpack().toFloat();

        float angle = posAxis * pow(params.ropeTheta, -2.0f * float(pair) / float(axisDim));
        float c = cos(angle);
        float s = sin(angle);
        outVal = isOdd ? (xEven * s + xOdd * c) : (xEven * c - xOdd * s);
    }
    else
    {
        uint halfAxis = axisDim >> 1;
        uint pair = localD % halfAxis;
        float x1 = params.input[axisBase + pair].unpack().toFloat();
        float x2 = params.input[axisBase + halfAxis + pair].unpack().toFloat();

        float angle = posAxis * pow(params.ropeTheta, -2.0f * float(pair) / float(axisDim));
        float c = cos(angle);
        float s = sin(angle);
        outVal = (localD < halfAxis) ? (x1 * c - x2 * s) : (x1 * s + x2 * c);
    }

    // Write output via sink (supports OffsetSink, PermuteSink, etc.)
    params.outputSink.store(int(b), int(h), int(pos), int(d), T.UnpackedType.fromFloat(outVal));
}
