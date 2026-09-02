// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// Test full SD 1.5 UNet with real weights
SlangResult testSDUNet(Context& ctx, ElementType elementType);

// Test individual components
SlangResult testSDResNetBlock(Context& ctx, ElementType elementType);
SlangResult testSDSelfAttention(Context& ctx, ElementType elementType);
SlangResult testSDCrossAttention(Context& ctx, ElementType elementType);
SlangResult testSDSpatialTransformer(Context& ctx, ElementType elementType);
