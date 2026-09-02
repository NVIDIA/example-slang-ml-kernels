# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
PyTorch FP32 baseline for attention (FlashAttention / SDPA).

Matches unit-test/bench-flash-attention.cpp representative shapes.
We explicitly disable TF32 to focus on FP32 SIMT-ish behavior.

Usage:
  python tools/bench_pytorch_flash_attention.py --device cuda --warmup 20 --bench 50
"""

import argparse
import math
import time

import torch


SHAPES = [
    # name, B, H, Sq, Skv, D, causal
    ("unet_self_64x64_dim320", 2, 8, 64 * 64, 64 * 64, 40, False),
    ("unet_self_32x32_dim640", 2, 8, 32 * 32, 32 * 32, 80, False),
    ("unet_self_16x16_dim1280", 2, 8, 16 * 16, 16 * 16, 160, False),
    ("unet_self_8x8_dim1280", 2, 8, 8 * 8, 8 * 8, 160, False),
    ("unet_cross_64x64_dim320_kv77", 2, 8, 64 * 64, 77, 40, False),
    ("unet_cross_32x32_dim640_kv77", 2, 8, 32 * 32, 77, 80, False),
    ("unet_cross_16x16_dim1280_kv77", 2, 8, 16 * 16, 77, 160, False),
    ("unet_cross_8x8_dim1280_kv77", 2, 8, 8 * 8, 77, 160, False),
    ("clip_self_77_dim768", 2, 12, 77, 77, 64, False),
    # Match stable-diffusion.exe CLIP encoder workload (batch=1, causal)
    ("clip_self_77_dim768_causal_b1", 1, 12, 77, 77, 64, True),
]


def bench_one(device: str, dtype: torch.dtype, shape, warmup: int, bench: int):
    name, B, H, Sq, Skv, D, causal = shape
    # Use [B, H, S, D] to match MLKL kernel inputs.
    q = torch.randn((B, H, Sq, D), device=device, dtype=dtype)
    k = torch.randn((B, H, Skv, D), device=device, dtype=dtype)
    v = torch.randn((B, H, Skv, D), device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(D)

    # Warmup
    for _ in range(warmup):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=causal, scale=scale
        )
        # prevent DCE
        out.sum().backward() if False else None
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    # Bench
    t0 = time.perf_counter()
    for _ in range(bench):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=causal, scale=scale
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    ms = (t1 - t0) * 1000.0 / bench
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--bench", type=int, default=50)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = args.device
    dtype = torch.float32

    print("=== PyTorch SDPA (FlashAttention) FP32 baseline ===")
    print(f"device={device} dtype={dtype} tf32_disabled=True")
    print(f"warmup={args.warmup} bench={args.bench}")
    print()
    print(f"{'shape':28s} {'B':>3s} {'H':>3s} {'Sq':>6s} {'Skv':>6s} {'D':>4s} {'causal':>6s} {'ms/iter':>10s}")
    print("-" * 86)

    for s in SHAPES:
        name, B, H, Sq, Skv, D, causal = s
        ms = bench_one(device, dtype, s, args.warmup, args.bench)
        print(f"{name:28s} {B:3d} {H:3d} {Sq:6d} {Skv:6d} {D:4d} {int(causal):6d} {ms:10.3f}")


if __name__ == "__main__":
    main()

