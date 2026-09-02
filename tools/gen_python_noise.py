# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Generate noise matching Python pipeline's format, save for C++ to load."""
import torch
import numpy as np

seed = 42
packed_h, packed_w = 64, 64  # 1024x1024
seq_len = packed_h * packed_w

# Generate noise exactly as the Flux2 pipeline does
gen = torch.Generator("cpu").manual_seed(seed)
shape = (1, 128, packed_h, packed_w)  # NCHW packed format
noise_nchw = torch.randn(shape, generator=gen, dtype=torch.bfloat16)

# Pack to sequence format [1, seqLen, 128]
noise_packed = noise_nchw.reshape(1, 128, seq_len).permute(0, 2, 1)

print(f"Noise shape: {noise_packed.shape}")
print(f"Range: [{noise_packed.min():.4f}, {noise_packed.max():.4f}]")
print(f"Mean: {noise_packed.float().mean():.6f}, Std: {noise_packed.float().std():.6f}")

# Save as BFloat16 raw bytes (matching C++ latentA format)
noise_bf16 = noise_packed.contiguous().cpu()
# Convert to bytes via memoryview since numpy doesn't support bfloat16
raw_bytes = bytes(noise_bf16.untyped_storage())
with open("d:/git_repo/mlkl/build/python_noise.bin", "wb") as f:
    f.write(raw_bytes)
print(f"Saved python_noise.bin ({len(raw_bytes)} bytes = {len(raw_bytes)//2} bf16 values)")
