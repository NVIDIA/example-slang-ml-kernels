# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark PyTorch SDPA (FlashAttention) on CUDA for SD flashAttention_cm workloads.

This script uses FP16 to encourage tensor core paths,
and measures kernel time via CUDA events.

Usage examples:
  python tools/bench_pytorch_flash_attention_sd.py
  python tools/bench_pytorch_flash_attention_sd.py --iters 200 --warmup 50
  python tools/bench_pytorch_flash_attention_sd.py --flash-only
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class FlashWorkload:
    b: int
    h: int
    sq: int
    skv: int
    d: int
    causal: bool
    slang_ms: float

    @property
    def shape_label(self) -> str:
        causal_val = 1 if self.causal else 0
        return f"B={self.b} H={self.h} Sq={self.sq} Skv={self.skv} D={self.d} causal={causal_val}"


WORKLOADS: list[FlashWorkload] = [
    FlashWorkload(2, 8, 4096, 4096, 40, False, 0.816),
    FlashWorkload(2, 8, 1024, 1024, 80, False, 0.112),
    FlashWorkload(2, 8, 4096, 77, 40, False, 0.068),
    FlashWorkload(2, 8, 256, 256, 160, False, 0.034),
    FlashWorkload(2, 8, 1024, 77, 80, False, 0.032),
    FlashWorkload(2, 8, 256, 77, 160, False, 0.026),
    FlashWorkload(2, 8, 64, 77, 160, False, 0.023),
    FlashWorkload(2, 8, 64, 64, 160, False, 0.017),
    FlashWorkload(1, 12, 77, 77, 64, True, 0.013),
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


def run_sdpa_ms(
    torch,
    workload: FlashWorkload,
    iters: int,
    warmup: int,
    device: str,
    dtype,
) -> float:
    q = torch.randn((workload.b, workload.h, workload.sq, workload.d), device=device, dtype=dtype)
    k = torch.randn((workload.b, workload.h, workload.skv, workload.d), device=device, dtype=dtype)
    v = torch.randn((workload.b, workload.h, workload.skv, workload.d), device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(workload.d)

    torch.cuda.synchronize()
    for _ in range(max(1, warmup)):
        _ = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=workload.causal, scale=scale
        )
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(max(1, iters)):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=workload.causal, scale=scale
        )
    end.record()
    torch.cuda.synchronize()

    _ = float(out.sum().item())

    total_ms = start.elapsed_time(end)
    return total_ms / max(1, iters)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100, help="Timed iterations per workload")
    ap.add_argument("--warmup", type=int, default=30, help="Warmup iterations per workload")
    ap.add_argument("--flash-only", action="store_true", help="Disable mem-efficient and math SDPA")
    args = ap.parse_args()

    _require_torch()
    import torch

    if not torch.cuda.is_available():
        print("ERROR: torch.cuda.is_available() is False. Need a CUDA GPU + CUDA build of PyTorch.")
        return 2

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.flash_only:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)

    # Reduce noise.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

    device = "cuda"
    dtype = torch.float16

    print("=== PyTorch SDPA (FlashAttention) benchmark (FP16) ===")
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
    print(f"flash_sdp:           {torch.backends.cuda.flash_sdp_enabled()}")
    print(f"mem_efficient_sdp:   {torch.backends.cuda.mem_efficient_sdp_enabled()}")
    print(f"math_sdp:            {torch.backends.cuda.math_sdp_enabled()}")
    print(f"Warmup: {args.warmup} iters, Timed: {args.iters} iters")
    print("")

    header = "|Shape|Slang Perf (ms)|PyTorch Perf (ms)|%Diff|"
    sep = "|-|-:|-:|-:|"
    print(header)
    print(sep)

    for workload in WORKLOADS:
        pytorch_ms = run_sdpa_ms(
            torch,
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
