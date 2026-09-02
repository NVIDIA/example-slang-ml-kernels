// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct SoftmaxParams<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>
{
    TInput input;
    TSink output;
    uint stride;   // The size of the dimension we are normalizing (N)
    uint rowCount; // Total number of rows to process
};

// Dispatch: x=RowIndex (from 0 to Batch*Heads*SeqQ - 1)
[numthreads(256, 1, 1)]
void softmax<T : ITensorElement, TInput : IExpr<T>, TSink : ISink<T>>(
    ConstantBuffer<SoftmaxParams<T, TInput, TSink>, CDataLayout> params,
    uint3 id : SV_DispatchThreadID)
{
    uint rowIdx = id.x;
    
    // Bounds Check: Prevent extra threads from accessing memory
    if (rowIdx >= params.rowCount) return;

    T.UnpackedType emptyInput = T.UnpackedType(0);

    // 1. Find Max (stay in T.UnpackedType to avoid toFloat/fromFloat churn)
    T.UnpackedType maxVal = T.UnpackedType.minValue;
    for (uint i = 0; i < params.stride; i++)
    {
        Coord coord = Coord(rowIdx, i);
        T.UnpackedType val = params.input.eval(coord, emptyInput);
        maxVal = T.UnpackedType.max(maxVal, val);
    }

    // 2. Compute Exp and Sum
    T.UnpackedType sum = T.UnpackedType(0);
    for (uint i = 0; i < params.stride; i++)
    {
        Coord coord = Coord(rowIdx, i);
        T.UnpackedType val = params.input.eval(coord, emptyInput);
        T.UnpackedType expVal = (val - maxVal).exp();
        sum = sum + expVal;
    }

    // 3. Normalize and output
    T.UnpackedType invSum = T.UnpackedType(1.0f) / sum;
    for (uint i = 0; i < params.stride; i++)
    {
        Coord coord = Coord(rowIdx, i);
        T.UnpackedType val = params.input.eval(coord, emptyInput);
        T.UnpackedType expVal = (val - maxVal).exp();
        params.output.store(coord, expVal * invSum);
    }
}
