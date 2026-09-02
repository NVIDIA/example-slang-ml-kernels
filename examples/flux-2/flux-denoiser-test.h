// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>
#include "fp8-weight-utils.h"

using namespace mlkl;
SlangResult testFlux2Denoiser(
    Context& ctx,
    ElementType elementType,
    WeightPrecision precision = WeightPrecision::Auto);
SlangResult testFlux2VaeDecoder(Context& ctx, ElementType elementType);
SlangResult testFlux2VaeEncoder(Context& ctx, ElementType elementType);
SlangResult testFlux2EncodeReferenceImage(Context& ctx, ElementType elementType);
SlangResult testQwen3Encoder(
    Context& ctx,
    ElementType elementType,
    WeightPrecision precision = WeightPrecision::BF16);
SlangResult testQwenTokenizer();
