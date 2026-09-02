# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Compare MLKL FlashAttention (unit-test.exe) vs PyTorch SDPA (FlashAttention) on curated workloads,
and print a weighted-loss table using Stable Diffusion call counts (from an sd_profile.txt).

This script is intended to be run from the repo root on Windows.

Examples:
  python tools/compare_flashattn_perf.py
  python tools/compare_flashattn_perf.py --warmup 20 --bench 50
  python tools/compare_flashattn_perf.py --sd-profile build/Release/sd_profile.txt
  python tools/compare_flashattn_perf.py --no-pytorch   # only prints MLKL ms/iter
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Shape:
    name: str
    B: int
    H: int
    Sq: int
    Skv: int
    D: int
    causal: bool


# Keep this list in sync with:
# - unit-test/bench-flash-attention.cpp kFlashAttnBenchConfigs
# - tools/bench_pytorch_flash_attention.py SHAPES
SHAPES: List[Shape] = [
    Shape("unet_self_64x64_dim320", 2, 8, 64 * 64, 64 * 64, 40, False),
    Shape("unet_self_32x32_dim640", 2, 8, 32 * 32, 32 * 32, 80, False),
    Shape("unet_self_16x16_dim1280", 2, 8, 16 * 16, 16 * 16, 160, False),
    Shape("unet_self_8x8_dim1280", 2, 8, 8 * 8, 8 * 8, 160, False),
    Shape("unet_cross_64x64_dim320_kv77", 2, 8, 64 * 64, 77, 40, False),
    Shape("unet_cross_32x32_dim640_kv77", 2, 8, 32 * 32, 77, 80, False),
    Shape("unet_cross_16x16_dim1280_kv77", 2, 8, 16 * 16, 77, 160, False),
    Shape("unet_cross_8x8_dim1280_kv77", 2, 8, 8 * 8, 77, 160, False),
    Shape("clip_self_77_dim768", 2, 12, 77, 77, 64, False),
    Shape("clip_self_77_dim768_causal_b1", 1, 12, 77, 77, 64, True),
]


def run_cmd(args: List[str], cwd: Path) -> str:
    p = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            f"  cwd: {cwd}\n"
            f"  cmd: {' '.join(args)}\n"
            f"  exit: {p.returncode}\n"
            f"--- output ---\n{out}\n--- end ---\n"
        )
    return out


def parse_ms_table(text: str) -> Dict[str, float]:
    # Matches either:
    #   name B H Sq Skv D causal ms/iter
    # or:
    #   name ... ms/iter
    # The scripts print whitespace-separated columns.
    row_pat = re.compile(
        r"^(?P<name>\S+)\s+"
        r"(?P<B>\d+)\s+(?P<H>\d+)\s+(?P<Sq>\d+)\s+(?P<Skv>\d+)\s+(?P<D>\d+)\s+(?P<causal>\d+)\s+"
        r"(?P<ms>[0-9.]+)\s*$"
    )
    result: Dict[str, float] = {}
    for line in text.splitlines():
        m = row_pat.match(line.strip())
        if not m:
            continue
        name = m.group("name")
        ms = float(m.group("ms"))
        result[name] = ms
    return result


@dataclass
class SDVariant:
    kernel: str
    B: int
    H: int
    Sq: int
    Skv: int
    D: int
    causal: bool
    calls: int
    avg_ms: float


def parse_sd_profile(path: Path) -> List[SDVariant]:
    if not path.exists():
        return []
    # sd_profile.txt might be UTF-16 (PowerShell Tee-Object default).
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")

    # Example:
    # flashAttention2_tiled BR=8 BC=32 D=80 B=2 H=8 Sq=1024 Skv=1024 causal=0 T=float     538.02      150      3.587  91.0%
    pat = re.compile(
        r"^(flashAttention2(?:_tiled|_small)?)\s+.*?"
        r"D=(\d+)\s+B=(\d+)\s+H=(\d+)\s+Sq=(\d+)\s+Skv=(\d+)\s+causal=(\d+)\s+T=float\s+"
        r"([0-9.]+)\s+(\d+)\s+([0-9.]+)"
    )

    variants: List[SDVariant] = []
    for line in text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        kernel = m.group(1)
        D = int(m.group(2))
        B = int(m.group(3))
        H = int(m.group(4))
        Sq = int(m.group(5))
        Skv = int(m.group(6))
        causal = bool(int(m.group(7)))
        # total_ms = float(m.group(8))
        calls = int(m.group(9))
        avg_ms = float(m.group(10))
        variants.append(SDVariant(kernel, B, H, Sq, Skv, D, causal, calls, avg_ms))
    return variants


def infer_sd_kernel_for_shape(sd_variants: List[SDVariant], shape: Shape) -> Tuple[str, int, float]:
    """
    Return (kernelName, calls, avg_ms) from SD profile for the exact (B,H,Sq,Skv,D,causal).
    If multiple variants match (unlikely), pick the one with the highest calls.
    If none match, return ("", 0, 0.0).
    """
    matches = [
        v
        for v in sd_variants
        if v.B == shape.B
        and v.H == shape.H
        and v.Sq == shape.Sq
        and v.Skv == shape.Skv
        and v.D == shape.D
        and v.causal == shape.causal
    ]
    if not matches:
        return ("", 0, 0.0)
    best = max(matches, key=lambda v: v.calls)
    return (best.kernel, best.calls, best.avg_ms)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--bench", type=int, default=50)
    ap.add_argument("--unit-test", type=str, default="build/Release/unit-test.exe")
    ap.add_argument("--sd-profile", type=str, default="build/Release/sd_profile.txt")
    ap.add_argument("--pytorch-script", type=str, default="tools/bench_pytorch_flash_attention.py")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-pytorch", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    unit_test = (repo_root / args.unit_test).resolve()
    sd_profile = (repo_root / args.sd_profile).resolve()
    pyt_script = (repo_root / args.pytorch_script).resolve()

    if not unit_test.exists():
        raise FileNotFoundError(f"unit-test.exe not found at {unit_test}")
    if not pyt_script.exists() and not args.no_pytorch:
        raise FileNotFoundError(f"PyTorch bench script not found at {pyt_script}")

    # Run MLKL bench (auto algorithm).
    mlkl_out = run_cmd(
        [
            str(unit_test),
            "--bench-flashattn",
            "--kernel",
            "auto",
            "--warmup",
            str(args.warmup),
            "--bench",
            str(args.bench),
        ],
        cwd=unit_test.parent,
    )
    mlkl_ms = parse_ms_table(mlkl_out)

    # Run PyTorch bench (if enabled).
    pyt_ms: Dict[str, float] = {}
    if not args.no_pytorch:
        pyt_out = run_cmd(
            [
                sys.executable,
                str(pyt_script),
                "--device",
                args.device,
                "--warmup",
                str(args.warmup),
                "--bench",
                str(args.bench),
            ],
            cwd=repo_root,
        )
        pyt_ms = parse_ms_table(pyt_out)

    sd_variants = parse_sd_profile(sd_profile)

    # Print table.
    print()
    print("=== FlashAttention FP32: MLKL(auto) vs PyTorch SDPA ===")
    print(f"MLKL: {unit_test}  warmup={args.warmup} bench={args.bench} kernel=auto")
    if not args.no_pytorch:
        print(f"PyTorch: {pyt_script}  device={args.device} warmup={args.warmup} bench={args.bench}")
    else:
        print("PyTorch: (skipped)")
    print(f"SD profile (for call weights): {sd_profile if sd_profile.exists() else '(missing)'}")
    print()

    hdr = [
        "shape",
        "sd_kernel",
        "calls/img",
        "mlkl_ms",
        "pytorch_ms",
        "pytorch/mlkl",
        "extra_ms/img",
    ]
    print("\t".join(hdr))

    rows = []
    for s in SHAPES:
        ml = mlkl_ms.get(s.name)
        pt = pyt_ms.get(s.name) if pyt_ms else None
        sd_kernel, calls, _sd_avg = infer_sd_kernel_for_shape(sd_variants, s)

        ratio = (pt / ml) if (pt is not None and ml is not None and ml > 0) else None
        extra = (max(0.0, (ml - pt)) * calls) if (pt is not None and ml is not None) else None

        rows.append((extra if extra is not None else -1.0, s, sd_kernel, calls, ml, pt, ratio, extra))

    # Sort by extra_ms/img descending when we have PyTorch, else stable order.
    if not args.no_pytorch:
        rows.sort(key=lambda r: r[0], reverse=True)

    for _key, s, sd_kernel, calls, ml, pt, ratio, extra in rows:
        ml_s = f"{ml:.3f}" if ml is not None else "NA"
        pt_s = f"{pt:.3f}" if pt is not None else ("NA" if not args.no_pytorch else "")
        ratio_s = f"{ratio:.2f}x" if ratio is not None else ("NA" if not args.no_pytorch else "")
        extra_s = f"{extra:.1f}" if extra is not None else ("NA" if not args.no_pytorch else "")
        print(
            f"{s.name}\t{sd_kernel or 'NA'}\t{calls}\t{ml_s}\t{pt_s}\t{ratio_s}\t{extra_s}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

