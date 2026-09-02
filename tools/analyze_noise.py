# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Compare C++ noise distribution with Python's."""
import numpy as np
import torch

build_dir = "d:/git_repo/mlkl/build"

# Load C++ noise
cpp = np.fromfile(f"{build_dir}/initial_noise_cpp.bin", dtype=np.float32)
print(f"C++ noise: {cpp.size} floats")
print(f"  min={cpp.min():.4f} max={cpp.max():.4f}")
print(f"  mean={cpp.mean():.6f} std={cpp.std():.6f}")
print(f"  zeros={np.sum(cpp == 0)}")

# Check for BFloat16 quantization artifacts
unique = len(np.unique(cpp))
print(f"  unique values: {unique} / {cpp.size} ({100*unique/cpp.size:.1f}%)")

# Histogram of values
hist, edges = np.histogram(cpp, bins=50, range=(-4, 4))
print(f"\n  Histogram (range [-4, 4]):")
for i in range(len(hist)):
    bar = '#' * (hist[i] * 60 // hist.max())
    print(f"  [{edges[i]:+.1f},{edges[i+1]:+.1f}] {hist[i]:6d} {bar}")

# Generate Python noise for comparison
gen = torch.Generator("cpu").manual_seed(42)
py_noise = torch.randn(cpp.size, generator=gen, dtype=torch.float32).numpy()
print(f"\nPython noise: {py_noise.size} floats")
print(f"  min={py_noise.min():.4f} max={py_noise.max():.4f}")
print(f"  mean={py_noise.mean():.6f} std={py_noise.std():.6f}")

# BFloat16 round-trip
py_bf16 = torch.from_numpy(py_noise).to(torch.bfloat16).float().numpy()
print(f"\nPython noise after BF16 round-trip:")
print(f"  min={py_bf16.min():.4f} max={py_bf16.max():.4f}")
print(f"  mean={py_bf16.mean():.6f} std={py_bf16.std():.6f}")
print(f"  unique values: {len(np.unique(py_bf16))}")

# C++ noise after BF16 round-trip should be the same as C++ noise
# (since it was read back from BF16 GPU tensor)
# Check if std is suspiciously low
print(f"\n=== Key comparison ===")
print(f"  C++ std:    {cpp.std():.6f} (should be ~1.0)")
print(f"  Python std: {py_noise.std():.6f}")
print(f"  Ratio:      {cpp.std()/py_noise.std():.4f}")
