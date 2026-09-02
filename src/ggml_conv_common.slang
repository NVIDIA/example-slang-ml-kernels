// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing ggml_conv;

struct Conv2dMmParams
{
    // Output buffer address (half*), NCHW (fastest dim last)
    half* dst_data;
    // Input buffer address (half*), NCHW (fastest dim last)
    // Weight buffer address (half*), [Cout, Cin, KH, KW] (fastest dim last)
    half* knl_data;
    half* src_data;

    // I/O channels, batch size
    uint Cout;
    uint Cin;
    uint N;

    // Tensor spatial sizes: input, output
    uint W;
    uint H;
    uint OW;
    uint OH;

    // Weight/input/output strides in elements.
    uint nb01;
    uint nb02;
    uint nb03;

    uint nb11;
    uint nb12;
    uint nb13;

    uint nb1;
    uint nb2;
    uint nb3;

    // fastdiv helper values
    uint OWmp;   uint OWL;
    uint OWOHmp; uint OWOHL;

};

// Push-constant equivalent.
ConstantBuffer<Conv2dMmParams, CDataLayout> p;

// see init_fastdiv_values in ggml-vulkan.cpp
uint fastdiv(uint n, uint mp, uint L)
{
    uint64_t prod = (uint64_t)n * (uint64_t)mp;
    uint msbs = (uint)(prod >> 32);
    return (msbs + n) >> L;
}
