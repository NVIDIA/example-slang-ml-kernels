# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Generate 512x512 noise and also run Python pipeline to compare."""
import torch
import numpy as np

seed = 42
packed_h, packed_w = 32, 32  # 512x512

# Generate exactly as HF pipeline does
gen = torch.Generator("cpu").manual_seed(seed)
shape = (1, 128, packed_h, packed_w)
noise_nchw = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
noise_packed = noise_nchw.reshape(1, 128, -1).permute(0, 2, 1).contiguous()

print(f"Shape: {noise_packed.shape}")
print(f"Range: [{noise_packed.float().min():.4f}, {noise_packed.float().max():.4f}]")
print(f"Mean: {noise_packed.float().mean():.6f} Std: {noise_packed.float().std():.6f}")

# Save as raw BFloat16 bytes
raw = bytes(noise_packed.untyped_storage())
with open("d:/git_repo/mlkl/build/python_noise.bin", "wb") as f:
    f.write(raw)
print(f"Saved python_noise.bin ({len(raw)} bytes, {len(raw)//2} bf16)")

# Also save as Float32 for analysis
noise_f32 = noise_packed.float().numpy().flatten()
noise_f32.tofile("d:/git_repo/mlkl/build/python_noise_f32.bin")
print(f"Saved python_noise_f32.bin ({noise_f32.size} floats)")
print(f"F32 mean={noise_f32.mean():.6f} std={noise_f32.std():.6f}")
