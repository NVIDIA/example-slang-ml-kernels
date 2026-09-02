# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class Workload:
    m: int
    k: int
    n: int


@dataclass(frozen=True)
class Tile:
    tm: int
    tn: int
    tk: int

    def __str__(self) -> str:
        return f"{self.tm}x{self.tn}x{self.tk}"


WORKLOADS: List[Workload] = [
    Workload(2048, 640, 640),
    Workload(512, 1280, 1280),
    Workload(8192, 320, 320),
    Workload(512, 5120, 1280),
    Workload(8192, 320, 2560),
    Workload(2048, 2560, 640),
    Workload(512, 1280, 10240),
    Workload(2048, 640, 5120),
    Workload(8192, 1280, 320),
    Workload(128, 2560, 1280),
    Workload(2048, 640, 1920),
    Workload(8192, 320, 960),
    Workload(512, 2560, 1280),
    Workload(512, 1280, 3840),
    Workload(2048, 1920, 640),
    Workload(8192, 640, 320),
    Workload(128, 1280, 1280),
    Workload(2048, 1280, 640),
    Workload(8192, 960, 320),
    Workload(512, 1920, 1280),
    Workload(2048, 960, 640),
    Workload(128, 5120, 1280),
    Workload(154, 768, 2560),
    Workload(154, 768, 1280),
    Workload(154, 768, 640),
    Workload(128, 1280, 10240),
    Workload(77, 768, 768),
    Workload(77, 3072, 768),
    Workload(2048, 320, 640),
    Workload(128, 1280, 3840),
    Workload(512, 640, 1280),
    Workload(262144, 256, 128),
    Workload(77, 768, 3072),
    Workload(65536, 512, 256),
    Workload(4096, 512, 512),
    Workload(4096, 4, 4),
]


BEST_TILES: Dict[Workload, Tile] = {
    Workload(2048, 640, 640): Tile(64, 32, 64),
    Workload(512, 1280, 1280): Tile(32, 64, 64),
    Workload(8192, 320, 320): Tile(64, 64, 64),
    Workload(512, 5120, 1280): Tile(32, 64, 128),
    Workload(8192, 320, 2560): Tile(64, 64, 64),
    Workload(2048, 2560, 640): Tile(32, 64, 64),
    Workload(512, 1280, 10240): Tile(64, 64, 64),
    Workload(2048, 640, 5120): Tile(64, 64, 64),
    Workload(8192, 1280, 320): Tile(64, 64, 64),
    Workload(128, 2560, 1280): Tile(32, 32, 128),
    Workload(2048, 640, 1920): Tile(64, 64, 64),
    Workload(8192, 320, 960): Tile(64, 64, 64),
    Workload(512, 2560, 1280): Tile(32, 64, 64),
    Workload(512, 1280, 3840): Tile(64, 64, 64),
    Workload(2048, 1920, 640): Tile(32, 64, 64),
    Workload(8192, 640, 320): Tile(64, 64, 64),
    Workload(128, 1280, 1280): Tile(32, 32, 128),
    Workload(2048, 1280, 640): Tile(32, 64, 64),
    Workload(8192, 960, 320): Tile(64, 64, 64),
    Workload(512, 1920, 1280): Tile(32, 64, 128),
    Workload(2048, 960, 640): Tile(32, 64, 64),
    Workload(128, 5120, 1280): Tile(32, 32, 128),
    Workload(154, 768, 2560): Tile(32, 64, 128),
    Workload(154, 768, 1280): Tile(32, 32, 128),
    Workload(154, 768, 640): Tile(32, 32, 128),
    Workload(128, 1280, 10240): Tile(32, 64, 64),
    Workload(77, 768, 768): Tile(32, 32, 128),
    Workload(77, 3072, 768): Tile(32, 32, 128),
    Workload(2048, 320, 640): Tile(32, 64, 64),
    Workload(128, 1280, 3840): Tile(32, 64, 64),
    Workload(512, 640, 1280): Tile(32, 64, 128),
    Workload(262144, 256, 128): Tile(128, 64, 64),
    Workload(77, 768, 3072): Tile(32, 32, 128),
    Workload(65536, 512, 256): Tile(32, 128, 64),
    Workload(4096, 512, 512): Tile(64, 64, 64),
    Workload(4096, 4, 4): Tile(32, 32, 32),
}


def tree_tile(w: Workload) -> Tile:
    # 1) Extreme huge-M + skinny-N (streaming)
    if w.m >= 65536 and w.n <= 256:
        if w.n <= 128:
            return Tile(128, 64, 64)
        if w.k >= 512 and 192 <= w.n <= 256:
            return Tile(32, 128, 64)
        return Tile(128, 64, 32)

    # 2) Very small-M (latency bound)
    if w.m <= 256:
        if w.n >= 3840:
            return Tile(32, 64, 64)
        if w.n >= 2048 and w.m >= 128 and w.k <= 1024:
            return Tile(32, 64, 128)
        return Tile(32, 32, 128)

    # 3) Small-to-mid M (<=512)
    if w.m <= 512:
        if w.k >= 4096 and 1024 <= w.n <= 2048:
            return Tile(32, 64, 128)
        if 2048 <= w.k < 4096 and 1024 <= w.n <= 2048:
            return Tile(32, 64, 64)
        if w.n >= 3840 or w.k >= 4096:
            return Tile(64, 64, 64)
        if w.k >= 1920 or w.k <= 640:
            return Tile(32, 64, 128)
        return Tile(32, 64, 64)

    # 4) Mid M (<=2048)
    if w.m <= 2048:
        if w.n >= 1920:
            return Tile(64, 64, 64)
        if w.n <= 640 and 512 <= w.k <= 768:
            return Tile(64, 32, 64)
        return Tile(32, 64, 64)

    # 5) Default
    if w.k < 16 or w.n < 16:
        return Tile(32, 32, 32)
    return Tile(64, 64, 64)


def evaluate(workloads: Iterable[Workload]) -> Tuple[int, int, List[str]]:
    lines: List[str] = []
    divergences = 0
    total = 0
    for w in workloads:
        total += 1
        tree = tree_tile(w)
        best = BEST_TILES.get(w)
        if best is None:
            status = "no_best"
        else:
            status = "match" if tree == best else "DIFF"
            if tree != best:
                divergences += 1
        lines.append(
            f"M{w.m} K{w.k} N{w.n} -> tree {tree} | best {best} | {status}"
        )
    return total, divergences, lines


def main() -> None:
    total, divergences, lines = evaluate(WORKLOADS)
    print(f"total {total} divergences {divergences}")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
