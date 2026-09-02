// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// ============================================================================
// VAE Decoder Test Functions
// ============================================================================

// Test individual ResNet block
SlangResult testVAEResNetBlock(Context& ctx, ElementType elementType);

// Test attention block
SlangResult testVAEAttentionBlock(Context& ctx, ElementType elementType);

// Test single up block
SlangResult testVAEUpBlock(Context& ctx, ElementType elementType);

// Test full VAE decoder (small resolution)
SlangResult testVAEDecoderSmall(Context& ctx, ElementType elementType);

// Test full VAE decoder with real SD 1.5 weights
SlangResult testVAEDecoderSD15(Context& ctx, ElementType elementType);

// Compare FP16 vs FP32 outputs layer-by-layer for SD 1.5 VAE
SlangResult testVAEDecoderSD15_half_vs_float(Context& ctx);
