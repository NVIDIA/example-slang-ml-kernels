// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct ConvertElementTypeParams<TSource : ITensorElement, TTarget : ITensorElement>
{
    TSource* source;
    TTarget* target;
    uint elementCount;
}

[numthreads(256, 1, 1)]
void convertElementType<TSource : ITensorElement, TTarget : ITensorElement>(
    ConstantBuffer<ConvertElementTypeParams<TSource, TTarget>, CDataLayout> params,
    uint tid : SV_DispatchThreadID)
{
    if (tid >= params.elementCount)
    {
        return;
    }
    params.target[tid] = TTarget.pack(params.source[tid].unpack().as<TTarget.UnpackedType>());
}