// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

// Test the first up block (up0) against PyTorch reference.
// Requires running dump_unet_reference.py first to generate ref_*.bin files.
SlangResult testUpBlock0(mlkl::Context& ctx);

// Test the first down block (down0) against PyTorch reference.
SlangResult testDownBlock0(mlkl::Context& ctx);

// Test just the initial conv (conv0) against PyTorch reference.
SlangResult testInitialConv(mlkl::Context& ctx);

// Test just the time embedding against PyTorch reference.
SlangResult testTimeEmbedding(mlkl::Context& ctx);

// Test UNet model by comparing C++ output against PyTorch reference.
SlangResult testUNetModelAgainstPyTorch(mlkl::Context& ctx);
