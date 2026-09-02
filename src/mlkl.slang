// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

public module mlkl;

__include math_helpers;
__include tensor_element;
__include time_embed;
__include linear;
__include conv_gemm;
__include conv_gemm_cm;
__include conv_winograd;
__include transposed_conv2d;
__include elementwise;
__include winograd;
__include gemm_proto;
__include batch_gemm;
__include softmax;
__include flash_attention;
__include reduction;
__include group_norm;
__include wave_info;
__include type_conversion;
__include rope;
__include blit;
__include fill;
__include linear_fused;

// Prototypes and debugging code

// __include coopmat_debug;  // TODO - Cleanup: never checked in
__include convolution_proto;

