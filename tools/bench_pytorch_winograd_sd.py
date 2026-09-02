# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark PyTorch conv2d on CUDA for SD winogradDomainGemmF43_cm workloads.

This script uses FP16 + channels_last (NHWC) to encourage tensor core paths,
and measures kernel time via CUDA events.

Assumptions:
  - K=3, stride=1, pad=1
  - input H/W == output H/W (same spatial size)

Usage examples:
  python tools/bench_pytorch_winograd_sd.py
  python tools/bench_pytorch_winograd_sd.py --iters 200 --warmup 50
  python tools/bench_pytorch_winograd_sd.py --batch 2 --cudnn-benchmark
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class WinogradWorkload:
    oh: int
    ow: int
    cin: int
    cout: int
    slang_ms: float

    @property
    def shape_label(self) -> str:
        return f"OHxOW={self.oh}x{self.ow} in={self.cin} out={self.cout} k=3 s=1"

    @property
    def input_hw(self) -> tuple[int, int]:
        return self.oh, self.ow


WORKLOADS: list[WinogradWorkload] = [
    WinogradWorkload(8, 8, 1280, 1280, 0.153),
    WinogradWorkload(16, 16, 1280, 1280, 0.162),
    WinogradWorkload(8, 8, 2560, 1280, 0.272),
    WinogradWorkload(16, 16, 2560, 1280, 0.290),
    WinogradWorkload(32, 32, 640, 640, 0.051),
    WinogradWorkload(16, 16, 1920, 1280, 0.249),
    WinogradWorkload(32, 32, 1280, 1280, 0.177),
    WinogradWorkload(32, 32, 1920, 640, 0.145),
    WinogradWorkload(32, 32, 1280, 640, 0.092),
    WinogradWorkload(16, 16, 640, 1280, 0.091),
    WinogradWorkload(32, 32, 960, 640, 0.070),
    WinogradWorkload(32, 32, 320, 640, 0.036),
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


def run_conv2d_ms(
    torch,
    F,
    workload: WinogradWorkload,
    batch: int,
    iters: int,
    warmup: int,
    channels_last: bool,
    device: str,
    dtype,
) -> float:
    h, w = workload.input_hw
    x = torch.randn((batch, workload.cin, h, w), device=device, dtype=dtype)
    wgt = torch.randn((workload.cout, workload.cin, 3, 3), device=device, dtype=dtype)

    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
        wgt = wgt.contiguous(memory_format=torch.channels_last)

    torch.cuda.synchronize()
    for _ in range(max(1, warmup)):
        _ = F.conv2d(x, wgt, None, stride=1, padding=1)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(max(1, iters)):
        y = F.conv2d(x, wgt, None, stride=1, padding=1)
    end.record()
    torch.cuda.synchronize()

    _ = float(y.sum().item())

    total_ms = start.elapsed_time(end)
    return total_ms / max(1, iters)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100, help="Timed iterations per workload")
    ap.add_argument("--warmup", type=int, default=30, help="Warmup iterations per workload")
    ap.add_argument("--batch", type=int, default=2, help="Batch size (N)")
    ap.add_argument("--no-channels-last", action="store_true", help="Disable channels_last (NHWC) format")
    ap.add_argument("--cudnn-benchmark", action="store_true", help="Enable cudnn.benchmark (autotune)")
    ap.add_argument("--deterministic", action="store_true", help="Enable cudnn.deterministic (may be slower)")
    args = ap.parse_args()

    _require_torch()
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False. Need a CUDA GPU + CUDA build of PyTorch.")
        return 2

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    torch.backends.cudnn.deterministic = bool(args.deterministic)

    # Reduce noise.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

    device = "cuda"
    dtype = torch.float16
    channels_last = not args.no_channels_last

    print("=== PyTorch CUDA conv2d benchmark (FP16 + tensor core) ===")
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
    print(f"cudnn.benchmark:     {torch.backends.cudnn.benchmark}")
    print(f"cudnn.deterministic: {torch.backends.cudnn.deterministic}")
    print(f"memory_format:       {'channels_last' if channels_last else 'contiguous(NCHW)'}")
    print(f"batch size:          {args.batch}")
    print(f"Warmup: {args.warmup} iters, Timed: {args.iters} iters")
    print("")

    header = "|Shape|Slang Perf (ms)|PyTorch Perf (ms)|%Diff|"
    sep = "|-|-:|-:|-:|"
    print(header)
    print(sep)

    for workload in WORKLOADS:
        pytorch_ms = run_conv2d_ms(
            torch,
            F,
            workload,
            batch=args.batch,
            iters=args.iters,
            warmup=args.warmup,
            channels_last=channels_last,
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
