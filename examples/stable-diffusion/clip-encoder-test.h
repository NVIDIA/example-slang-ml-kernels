// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include "core/slang-basic.h"

using namespace Slang;
using namespace mlkl;

// Test functions for CLIP encoder
SlangResult testCLIPEncoderSD15(Context& ctx, ElementType elementType);
