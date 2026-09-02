# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark PyTorch conv2d on CUDA for SD conv2d_cm_nhwc workloads.

This script uses FP16 + channels_last (NHWC) to encourage tensor core paths,
and measures kernel time via CUDA events.

Usage examples:
  python tools/bench_pytorch_conv2d_sd.py
  python tools/bench_pytorch_conv2d_sd.py --iters 200 --warmup 50
  python tools/bench_pytorch_conv2d_sd.py --batch 2
  python tools/bench_pytorch_conv2d_sd.py --cudnn-benchmark
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ConvWorkload:
    oh: int
    ow: int
    cin: int
    cout: int
    k: int
    stride: int
    slang_ms: float

    @property
    def shape_label(self) -> str:
        return f"OHxOW={self.oh}x{self.ow} in={self.cin} out={self.cout} k={self.k} s={self.stride}"

    @property
    def input_hw(self) -> tuple[int, int]:
        # For k=3, pad=1, assume input H/W = output * stride.
        return self.oh * self.stride, self.ow * self.stride


WORKLOADS: list[ConvWorkload] = [
    ConvWorkload(64, 64, 320, 320, 3, 1, 0.233),
    ConvWorkload(64, 64, 640, 320, 3, 1, 0.450),
    ConvWorkload(8, 8, 1280, 1280, 3, 2, 0.672),
    ConvWorkload(64, 64, 960, 320, 3, 1, 0.652),
    ConvWorkload(64, 64, 640, 640, 3, 1, 0.539),
    ConvWorkload(16, 16, 640, 640, 3, 2, 0.327),
    ConvWorkload(32, 32, 320, 320, 3, 2, 0.166),
    ConvWorkload(128, 128, 512, 512, 3, 1, 0.690),
    ConvWorkload(64, 64, 320, 4, 3, 1, 0.156),
    ConvWorkload(512, 512, 128, 128, 3, 1, 0.746),
    ConvWorkload(256, 256, 256, 256, 3, 1, 0.680),
    ConvWorkload(64, 64, 512, 512, 3, 1, 0.316),
    ConvWorkload(512, 512, 256, 256, 3, 1, 2.262),
    ConvWorkload(256, 256, 512, 512, 3, 1, 2.220),
    ConvWorkload(512, 512, 256, 128, 3, 1, 1.380),
    ConvWorkload(256, 256, 512, 256, 3, 1, 1.346),
    ConvWorkload(64, 64, 4, 320, 3, 1, 0.026),
    ConvWorkload(512, 512, 128, 3, 3, 1, 0.617),
    ConvWorkload(64, 64, 4, 512, 3, 1, 0.026),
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
    workload: ConvWorkload,
    batch: int,
    iters: int,
    warmup: int,
    channels_last: bool,
    device: str,
    dtype,
) -> float:
    h, w = workload.input_hw
    pad = 1
    x = torch.randn((batch, workload.cin, h, w), device=device, dtype=dtype)
    wgt = torch.randn((workload.cout, workload.cin, workload.k, workload.k), device=device, dtype=dtype)

    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
        wgt = wgt.contiguous(memory_format=torch.channels_last)

    # Warmup
    torch.cuda.synchronize()
    for _ in range(max(1, warmup)):
        _ = F.conv2d(x, wgt, None, stride=workload.stride, padding=pad)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(max(1, iters)):
        y = F.conv2d(x, wgt, None, stride=workload.stride, padding=pad)
    end.record()
    torch.cuda.synchronize()

    _ = float(y.sum().item())

    total_ms = start.elapsed_time(end)
    return total_ms / max(1, iters)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100, help="Timed iterations per workload")
    ap.add_argument("--warmup", type=int, default=30, help="Warmup iterations per workload")
    ap.add_argument("--batch", type=int, default=1, help="Batch size (N)")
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
