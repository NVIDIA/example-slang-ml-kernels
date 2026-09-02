# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark PyTorch linear (GEMM) on CUDA for a few Stable Diffusion-relevant shapes.

This script disables TF32 so fp32 matmul doesn't use TF32 tensor-core paths:
  - torch.backends.cuda.matmul.allow_tf32 = False
  - torch.backends.cudnn.allow_tf32 = False  (not used by linear, but keep consistent)

Usage examples:
  python tools/bench_pytorch_linear.py
  python tools/bench_pytorch_linear.py --iters 200 --warmup 50
  python tools/bench_pytorch_linear.py --shape attn_64x64_C320
  python tools/bench_pytorch_linear.py --m 8192 --k 320 --n 320
  python tools/bench_pytorch_linear.py --mlkl-ms 0.123
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LinearConfig:
    name: str
    m: int
    k: int
    n: int


PRESETS: dict[str, LinearConfig] = {
    # Match unit-test/bench-linear.cpp presets (subset)
    "time_proj_320->1280_M2": LinearConfig("time_proj_320->1280_M2", 2, 320, 1280),
    "time_proj_1280->1280_M2": LinearConfig("time_proj_1280->1280_M2", 2, 1280, 1280),
    "attn_64x64_C320": LinearConfig("attn_64x64_C320", 2 * 64 * 64, 320, 320),
    "attn_32x32_C640": LinearConfig("attn_32x32_C640", 2 * 32 * 32, 640, 640),
    "attn_16x16_C1280": LinearConfig("attn_16x16_C1280", 2 * 16 * 16, 1280, 1280),
    "mlp_geglu_proj1_16x16_1280->10240": LinearConfig(
        "mlp_geglu_proj1_16x16_1280->10240", 2 * 16 * 16, 1280, 10240
    ),
    "mlp_geglu_proj2_16x16_5120->1280": LinearConfig(
        "mlp_geglu_proj2_16x16_5120->1280", 2 * 16 * 16, 5120, 1280
    ),
    "clip_qkv_154x768": LinearConfig("clip_qkv_154x768", 2 * 77, 768, 768),
    "clip_fc1_154x768->3072": LinearConfig("clip_fc1_154x768->3072", 2 * 77, 768, 3072),
    "clip_fc2_154x3072->768": LinearConfig("clip_fc2_154x3072->768", 2 * 77, 3072, 768),
}


def linear_gflops(m: int, k: int, n: int, ms: float) -> float:
    # GEMM FLOPs: 2*M*K*N
    flops = 2.0 * m * k * n
    return flops / (ms * 1e6)


def _require_torch():
    try:
        import torch  # noqa: F401
    except Exception:
        print("ERROR: Failed to import torch.")
        print("Install PyTorch with CUDA first, e.g. (example):")
        print("  pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision")
        print("")
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200, help="Timed iterations")
    ap.add_argument("--warmup", type=int, default=50, help="Warmup iterations")
    ap.add_argument("--seed", type=int, default=123, help="Random seed")
    ap.add_argument("--shape", type=str, default="attn_64x64_C320", choices=sorted(PRESETS.keys()))
    ap.add_argument("--m", type=int, default=None, help="Override M")
    ap.add_argument("--k", type=int, default=None, help="Override K")
    ap.add_argument("--n", type=int, default=None, help="Override N")
    ap.add_argument("--mlkl-ms", type=float, default=None, help="Your MLKL time (ms) to compute a ratio")
    args = ap.parse_args()

    _require_torch()
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False. Need a CUDA GPU + CUDA build of PyTorch.")
        return 2

    cfg = PRESETS[args.shape]
    m = int(args.m) if args.m is not None else cfg.m
    k = int(args.k) if args.k is not None else cfg.k
    n = int(args.n) if args.n is not None else cfg.n

    # Disable TF32 so fp32 GEMM doesn't use TF32 tensor-core paths.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass

    # Reduce noise.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    dtype = torch.float32

    # PyTorch Linear: y = x @ w.T + b, where w is [N, K], x is [M, K]
    x = torch.randn((m, k), device=device, dtype=dtype)
    w = torch.randn((n, k), device=device, dtype=dtype)
    b = torch.randn((n,), device=device, dtype=dtype)

    torch.cuda.synchronize()
    y = None
    for _ in range(max(0, args.warmup)):
        y = F.linear(x, w, b)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(max(1, args.iters)):
        y = F.linear(x, w, b)
    end.record()
    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    avg_ms = total_ms / max(1, args.iters)

    _ = float(y.sum().item())

    gflops = linear_gflops(m, k, n, avg_ms)

    print("=== PyTorch CUDA linear benchmark (FP32, TF32 disabled) ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.version.cuda}")
    print("")
    print(f"GPU:     {torch.cuda.get_device_name(0)}")
    cc = torch.cuda.get_device_capability(0)
    print(f"SM:      {cc[0]}.{cc[1]}")
    print("")
    print(f"allow_tf32 (matmul): {torch.backends.cuda.matmul.allow_tf32}")
    print(f"allow_tf32 (cudnn):  {torch.backends.cudnn.allow_tf32}")
    print("")
    print(f"Shape preset: {cfg.name}")
    print(f"Config: M={m}, K={k}, N={n}, dtype=float32")
    print(f"Warmup: {args.warmup} iters, Timed: {args.iters} iters")
    print("")
    print(f"Avg time: {avg_ms:.3f} ms")
    print(f"GFLOPS:   {gflops:.1f}")

    if args.mlkl_ms is not None and args.mlkl_ms > 0:
        ratio = avg_ms / args.mlkl_ms
        print("")
        print(f"MLKL:     {args.mlkl_ms:.3f} ms (provided)")
        print(f"Ratio:    {ratio:.2f}x (PyTorch / MLKL)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

