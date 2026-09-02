// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "tensor.h"

#include "exceptions.h"
#include "half.h"

namespace mlkl
{

using namespace Slang;

Array<uint32_t, 8> computeDenseStrides(const Shape& shape)
{
    Array<uint32_t, 8> strides;
    for (int i = 0; i < shape.getRank(); i++)
        strides.add(0);

    int s = 1;
    for (int i = shape.getRank() - 1; i >= 0; i--)
    {
        strides[i] = s;
        s *= shape[i];
    }
    return strides;
}



} // namespace mlkl
