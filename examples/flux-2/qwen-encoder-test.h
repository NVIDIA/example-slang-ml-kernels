// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include "fp8-weight-utils.h"

using namespace mlkl;
SlangResult testQwen3Encoder(
    Context& ctx,
    ElementType elementType,
    WeightPrecision precision = WeightPrecision::BF16);
