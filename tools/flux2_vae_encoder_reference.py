# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Generate Flux2 VAE encoder reference data for C++ testing."""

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
    parser = argparse.ArgumentParser(description="Generate Flux2 VAE encoder reference data")
    parser.add_argument(
        "--base-model",
        required=True,
        help="Path to base model directory (e.g., models/flux-2/black-forest-labs_FLUX.2-klein-4B)",
    )
    parser.add_argument("--out-dir", default="test_data/flux2/vae_encoder", help="Output directory")
    parser.add_argument("--input-height", type=int, default=64, help="Input image height (default 64)")
    parser.add_argument("--input-width", type=int, default=64, help="Input image width (default 64)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cuda", help="Device")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    # Load VAE
    vae = AutoencoderKLFlux2.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)

    latent_channels = vae.config.latent_channels  # 32 for Flux2
    latent_height = args.input_height // 8
    latent_width = args.input_width // 8

    # Generate random RGB input (NCHW, bfloat16, range [-1, 1])
    rgb_input = torch.randn(
        1, 3, args.input_height, args.input_width,
        device=device, dtype=torch.bfloat16,
    )

    # Run VAE encoder (deterministic mode = mean only)
    with torch.no_grad():
        encoded = vae.encode(rgb_input)
        latent_mean = encoded.latent_dist.mode()

    # =========================================================================
    # Also produce the full encodeReferenceImage pipeline output:
    # encode -> patchify -> BN normalize -> pack
    # This matches the C++ encodeReferenceImage() function.
    # =========================================================================

    def patchify_latents(latents):
        """[B, C, H, W] -> [B, C*4, H/2, W/2] (2x2 patch packing)"""
        B, C, H, W = latents.shape
        latents = latents.view(B, C, H // 2, 2, W // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        latents = latents.reshape(B, C * 4, H // 2, W // 2)
        return latents

    def pack_latents(latents):
        """[B, C, H, W] -> [B, H*W, C] (flatten spatial + transpose)"""
        B, C, H, W = latents.shape
        return latents.reshape(B, C, H * W).permute(0, 2, 1)

    with torch.no_grad():
        # Step 1: Patchify (2x2 patches)
        patchified = patchify_latents(latent_mean)

        # Step 2: BN normalize
        bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(patchified.device, patchified.dtype)
        bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1).to(patchified.device, patchified.dtype)
            + vae.config.batch_norm_eps
        )
        normalized = (patchified - bn_mean) / bn_std

        # Step 3: Pack to sequence format
        packed = pack_latents(normalized)

    packed_h = latent_height // 2
    packed_w = latent_width // 2
    packed_seq_len = packed_h * packed_w
    packed_channels = latent_channels * 4  # 128

    # =========================================================================
    # Save all outputs
    # =========================================================================
    os.makedirs(args.out_dir, exist_ok=True)

    # Save RGB input in NHWC format (C++ uses NHWC internally)
    rgb_nhwc = rgb_input.permute(0, 2, 3, 1).contiguous()
    write_tensor_bin(os.path.join(args.out_dir, "rgb_input.bin"), rgb_nhwc)

    # Save raw encoded latent in NHWC format (for VAE encoder component test)
    latent_nhwc = latent_mean.permute(0, 2, 3, 1).contiguous()
    write_tensor_bin(os.path.join(args.out_dir, "encoded_output.bin"), latent_nhwc)

    # Save fully-processed packed output (for encodeReferenceImage pipeline test)
    # Shape: [1, packed_seq_len, 128]
    write_tensor_bin(os.path.join(args.out_dir, "packed_output.bin"), packed)

    # Save metadata
    meta = {
        "input_height": args.input_height,
        "input_width": args.input_width,
        "input_channels": 3,
        "latent_height": latent_height,
        "latent_width": latent_width,
        "latent_channels": latent_channels,
        "packed_height": packed_h,
        "packed_width": packed_w,
        "packed_seq_len": packed_seq_len,
        "packed_channels": packed_channels,
        "seed": args.seed,
        "rgb_input": "rgb_input.bin",
        "encoded_output": "encoded_output.bin",
        "packed_output": "packed_output.bin",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved VAE encoder reference data to {args.out_dir}")
    print(f"  RGB input:  {tuple(rgb_input.shape)} -> NHWC: {tuple(rgb_nhwc.shape)}")
    print(f"  Encoded:    {tuple(latent_mean.shape)} -> NHWC: {tuple(latent_nhwc.shape)}")
    print(f"  Packed:     {tuple(packed.shape)} (patchify + BN norm + pack)")
    print(f"  Encoded range: [{latent_mean.min().item():.4f}, {latent_mean.max().item():.4f}]")
    print(f"  Packed range:  [{packed.min().item():.4f}, {packed.max().item():.4f}]")


if __name__ == "__main__":
    main()
