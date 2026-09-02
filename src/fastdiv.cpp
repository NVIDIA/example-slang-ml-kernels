// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "fastdiv.h"

namespace mlkl
{

void computeFastDiv(uint32_t d, uint32_t& mp, uint32_t& L)
{
    if (d == 0)
    {
        mp = 0;
        L = 0;
        return;
    }
    L = 0;
    while (L < 32 && (uint32_t{1} << L) < d)
    {
        ++L;
    }
    uint64_t one = 1;
    uint64_t m = (one << 32) * ((one << L) - d) / d + 1;
    mp = (uint32_t)m;
}

} // namespace mlkl
