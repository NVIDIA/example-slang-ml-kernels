# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Generate Flux2 VAE decoder reference data for C++ testing."""

import argparse
import json
import os

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2


def write_tensor_bin(path: str, tensor: torch.Tensor):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    array = tensor.detach().cpu().float().numpy()
    array.tofile(path)


def main():
    parser = argparse.ArgumentParser(description="Generate Flux2 VAE decoder reference data")
    parser.add_argument(
        "--base-model",
        required=True,
        help="Path to base model directory (e.g., models/flux-2/black-forest-labs_FLUX.2-klein-4B)",
    )
    parser.add_argument("--out-dir", default="test_data/flux2/vae", help="Output directory")
    parser.add_argument("--latent-height", type=int, default=8, help="Latent height (default 8 for 64x64 output)")
    parser.add_argument("--latent-width", type=int, default=8, help="Latent width")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cuda", help="Device")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    # Load VAE
    vae = AutoencoderKLFlux2.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)

    # Generate random latent input (NCHW format, as the pipeline would produce)
    latent_channels = vae.config.latent_channels  # 32 for Flux2
    latent = torch.randn(
        1, latent_channels, args.latent_height, args.latent_width,
        device=device, dtype=torch.bfloat16,
    )

    # Run VAE decoder
    with torch.no_grad():
        # The VAE expects latents scaled by the scaling factor
        decoded = vae.decode(latent, return_dict=False)[0]

    # Save inputs and outputs
    os.makedirs(args.out_dir, exist_ok=True)

    # Save latent input in NHWC format (C++ uses NHWC internally)
    latent_nhwc = latent.permute(0, 2, 3, 1).contiguous()
    write_tensor_bin(os.path.join(args.out_dir, "latent_input.bin"), latent_nhwc)

    # Save decoded output (Diffusers outputs NCHW, convert to NHWC for C++)
    decoded_nhwc = decoded.permute(0, 2, 3, 1).contiguous()
    write_tensor_bin(os.path.join(args.out_dir, "decoded_output.bin"), decoded_nhwc)

    # Save metadata
    meta = {
        "latent_height": args.latent_height,
        "latent_width": args.latent_width,
        "latent_channels": latent_channels,
        "output_height": args.latent_height * 8,
        "output_width": args.latent_width * 8,
        "output_channels": 3,
        "seed": args.seed,
        "latent_input": "latent_input.bin",
        "decoded_output": "decoded_output.bin",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved VAE reference data to {args.out_dir}")
    print(f"  Latent: {tuple(latent.shape)} -> NHWC: {tuple(latent_nhwc.shape)}")
    print(f"  Decoded: {tuple(decoded.shape)} -> NHWC: {tuple(decoded_nhwc.shape)}")
    print(f"  Decoded range: [{decoded.min().item():.4f}, {decoded.max().item():.4f}]")


if __name__ == "__main__":
    main()
