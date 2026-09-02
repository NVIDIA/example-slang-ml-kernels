#!/usr/bin/env python3
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Iterable


def iter_ops(lines: Iterable[str]) -> Iterable[str]:
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        # Normalize spacing to make token extraction robust.
        parts = line.split()
        if not parts:
            continue
        # SPIR-V disassembly format: optional result id/name then Op*
        for token in parts:
            if token.startswith("Op"):
                yield token
                break


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe"):
        return data.decode("utf-16-le", errors="replace")
    if data.startswith(b"\xfe\xff"):
        return data.decode("utf-16-be", errors="replace")
    return data.decode("utf-8", errors="replace")


def count_ops(path: Path) -> Counter:
    text = _read_text(path)
    return Counter(iter_ops(text.splitlines()))


def format_counts(counts: Counter) -> str:
    lines = []
    for op, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"{op}\t{count}")
    return "\n".join(lines)


def format_diff(a: Counter, b: Counter) -> str:
    all_ops = set(a) | set(b)
    lines = []
    for op in sorted(all_ops):
        da = a.get(op, 0)
        db = b.get(op, 0)
        if da == db:
            continue
        delta = db - da
        lines.append(f"{op}\t{da}\t{db}\t{delta:+d}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Count SPIR-V instruction opcodes and diff two disassemblies."
    )
    parser.add_argument("a", type=Path, help="First SPIR-V disassembly text file")
    parser.add_argument("b", type=Path, help="Second SPIR-V disassembly text file")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file; prints to stdout if omitted",
    )
    args = parser.parse_args()

    counts_a = count_ops(args.a)
    counts_b = count_ops(args.b)

    report = []
    report.append(f"# {args.a}")
    report.append(format_counts(counts_a))
    report.append("")
    report.append(f"# {args.b}")
    report.append(format_counts(counts_b))
    report.append("")
    report.append("# diff: a b delta")
    report.append(format_diff(counts_a, counts_b))
    output = "\n".join(report).rstrip() + "\n"

    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
