// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace mlkl
{

void computeFastDiv(uint32_t d, uint32_t& mp, uint32_t& L);

} // namespace mlkl
