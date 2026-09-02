# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Decode C++ denoised latent with Python's unpacking + VAE to isolate the issue."""
import numpy as np
import torch
from diffusers.models import AutoencoderKLFlux2

model_path = "models/flux-2/black-forest-labs_FLUX.2-klein-4B"
packed_h, packed_w = 64, 64  # for 1024x1024 (use 32,32 for 512x512)
latent_channels = 32

# Load C++ denoised latent [1, seqLen, 128]
cpp_latent = np.fromfile("d:/git_repo/mlkl/build/denoised_latent_cpp.bin", dtype=np.float32)
seq_len = packed_h * packed_w  # 1024
print(f"Loaded {cpp_latent.size} floats, expected {seq_len * 128}")
cpp_latent = cpp_latent.reshape(1, seq_len, 128)
latent = torch.from_numpy(cpp_latent).to(torch.bfloat16)
print(f"Latent shape: {latent.shape}, range=[{latent.min():.4f}, {latent.max():.4f}]")

# Unpack: [1, seqLen, 128] -> [1, 128, packedH, packedW] (NCHW packed)
latent_nchw = latent.permute(0, 2, 1).reshape(1, 128, packed_h, packed_w)

# Unpatchify: [1, 128, H, W] -> [1, 32, H*2, W*2]
B, C4, H, W = latent_nchw.shape
latent_unpatch = latent_nchw.reshape(B, C4 // 4, 2, 2, H, W)
latent_unpatch = latent_unpatch.permute(0, 1, 4, 2, 5, 3)
latent_unpatch = latent_unpatch.reshape(B, latent_channels, H * 2, W * 2)
print(f"Unpatchified: {latent_unpatch.shape}")

# VAE decode
print("Loading VAE...")
vae = AutoencoderKLFlux2.from_pretrained(
    model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
).cuda()

with torch.no_grad():
    decoded = vae.decode(latent_unpatch.cuda(), return_dict=False)[0]

print(f"Decoded: {decoded.shape}, range=[{decoded.min():.4f}, {decoded.max():.4f}]")

# Save as image
from diffusers.image_processor import VaeImageProcessor
processor = VaeImageProcessor()
image = processor.postprocess(decoded.float(), output_type="pil")[0]
image.save("test_cpp_latent_python_vae.png")
print("Saved test_cpp_latent_python_vae.png")
print("\nIf this image is vivid -> issue is in C++ unpacking or VAE")
print("If this image is pale -> issue is in C++ stepper")
