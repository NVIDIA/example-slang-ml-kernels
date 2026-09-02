# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark PyTorch linear (GEMM) on CUDA for SD linearTiled_cm workloads.

This script uses FP16 to encourage tensor core paths,
and measures kernel time via CUDA events.

Usage examples:
  python tools/bench_pytorch_linear_sd.py
  python tools/bench_pytorch_linear_sd.py --iters 200 --warmup 50
  python tools/bench_pytorch_linear_sd.py --cublaslt
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LinearWorkload:
    m: int
    k: int
    n: int
    slang_ms: float

    @property
    def shape_label(self) -> str:
        return f"M={self.m} K={self.k} N={self.n}"


WORKLOADS: list[LinearWorkload] = [
    LinearWorkload(2048, 640, 640, 0.029),
    LinearWorkload(512, 1280, 1280, 0.028),
    LinearWorkload(8192, 320, 320, 0.034),
    LinearWorkload(512, 5120, 1280, 0.085),
    LinearWorkload(8192, 320, 2560, 0.170),
    LinearWorkload(2048, 2560, 640, 0.069),
    LinearWorkload(512, 1280, 10240, 0.125),
    LinearWorkload(2048, 640, 5120, 0.130),
    LinearWorkload(8192, 1280, 320, 0.065),
    LinearWorkload(128, 2560, 1280, 0.026),
    LinearWorkload(2048, 640, 1920, 0.060),
    LinearWorkload(8192, 320, 960, 0.072),
    LinearWorkload(512, 2560, 1280, 0.043),
    LinearWorkload(512, 1280, 3840, 0.055),
    LinearWorkload(2048, 1920, 640, 0.060),
    LinearWorkload(8192, 640, 320, 0.045),
    LinearWorkload(128, 1280, 1280, 0.017),
    LinearWorkload(2048, 1280, 640, 0.044),
    LinearWorkload(8192, 960, 320, 0.057),
    LinearWorkload(512, 1920, 1280, 0.038),
    LinearWorkload(2048, 960, 640, 0.036),
    LinearWorkload(128, 5120, 1280, 0.043),
    LinearWorkload(154, 768, 2560, 0.019),
    LinearWorkload(154, 768, 1280, 0.014),
    LinearWorkload(154, 768, 640, 0.012),
    LinearWorkload(128, 1280, 10240, 0.045),
    LinearWorkload(77, 768, 768, 0.012),
    LinearWorkload(77, 3072, 768, 0.029),
    LinearWorkload(2048, 320, 640, 0.021),
    LinearWorkload(128, 1280, 3840, 0.023),
    LinearWorkload(512, 640, 1280, 0.018),
    LinearWorkload(262144, 256, 128, 0.242),
    LinearWorkload(77, 768, 3072, 0.016),
    LinearWorkload(65536, 512, 256, 0.167),
    LinearWorkload(4096, 512, 512, 0.030),
    LinearWorkload(4096, 4, 4, 0.006),
]


def _require_torch() -> None:
    try:
        import torch  # noqa: F401
    except Exception:
        print("ERROR: Failed to import torch.")
        print("Install PyTorch with CUDA, e.g.:")
        print("  pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision")
        raise


def _format_ms(ms: float) -> str:
    return f"{ms:.3f}"


def run_linear_ms(
    torch,
    F,
    workload: LinearWorkload,
    iters: int,
    warmup: int,
    device: str,
    dtype,
) -> float:
    # PyTorch Linear: y = x @ w.T, where w is [N, K], x is [M, K]
    x = torch.randn((workload.m, workload.k), device=device, dtype=dtype)
    w = torch.randn((workload.n, workload.k), device=device, dtype=dtype)
    b = torch.randn((workload.n,), device=device, dtype=dtype)

    torch.cuda.synchronize()
    for _ in range(max(1, warmup)):
        _ = F.linear(x, w, b)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(max(1, iters)):
        y = F.linear(x, w, b)
    end.record()
    torch.cuda.synchronize()

    _ = float(y.sum().item())

    total_ms = start.elapsed_time(end)
    return total_ms / max(1, iters)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100, help="Timed iterations per workload")
    ap.add_argument("--warmup", type=int, default=30, help="Warmup iterations per workload")
    ap.add_argument("--cublaslt", action="store_true", help="Set CUBLASLT_MATMUL_MODE=1")
    args = ap.parse_args()

    _require_torch()
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False. Need a CUDA GPU + CUDA build of PyTorch.")
        return 2

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Reduce noise.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    if args.cublaslt:
        os.environ.setdefault("CUBLASLT_MATMUL_MODE", "1")

    device = "cuda"
    dtype = torch.float16

    print("=== PyTorch CUDA linear benchmark (FP16 + tensor core) ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.version.cuda}")
    try:
        print(f"cuDNN:   {torch.backends.cudnn.version()}")
    except Exception:
        print("cuDNN:   (unknown)")
    print(f"GPU:     {torch.cuda.get_device_name(0)}")
    cc = torch.cuda.get_device_capability(0)
    print(f"SM:      {cc[0]}.{cc[1]}")
    print("")
    print(f"allow_tf32 (matmul): {torch.backends.cuda.matmul.allow_tf32}")
    print(f"allow_tf32 (cudnn):  {torch.backends.cudnn.allow_tf32}")
    print(f"cublaslt mode:        {os.environ.get('CUBLASLT_MATMUL_MODE', '0')}")
    print(f"Warmup: {args.warmup} iters, Timed: {args.iters} iters")
    print("")

    header = "|Shape|Slang Perf (ms)|PyTorch Perf (ms)|%Diff|"
    sep = "|-|-:|-:|-:|"
    print(header)
    print(sep)

    for workload in WORKLOADS:
        pytorch_ms = run_linear_ms(
            torch,
            F,
            workload,
            iters=args.iters,
            warmup=args.warmup,
            device=device,
            dtype=dtype,
        )
        diff = (pytorch_ms - workload.slang_ms) / workload.slang_ms * 100.0
        print(
            f"|{workload.shape_label}|{_format_ms(workload.slang_ms)}|"
            f"{_format_ms(pytorch_ms)}|{diff:+.1f}%|"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
