# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class Workload:
    out_h: int
    out_w: int
    in_ch: int
    out_ch: int


@dataclass(frozen=True)
class Tile:
    tm: int
    tn: int
    tk: int

    def __str__(self) -> str:
        return f"{self.tm}x{self.tn}x{self.tk}"


WORKLOADS: List[Workload] = [
    Workload(8, 8, 1280, 1280),
    Workload(16, 16, 1280, 1280),
    Workload(8, 8, 2560, 1280),
    Workload(16, 16, 2560, 1280),
    Workload(32, 32, 640, 640),
    Workload(16, 16, 1920, 1280),
    Workload(32, 32, 1280, 1280),
    Workload(32, 32, 1920, 640),
    Workload(16, 16, 640, 1280),
    Workload(32, 32, 1280, 640),
    Workload(32, 32, 960, 640),
    Workload(32, 32, 320, 640),
]


BEST_TILES: Dict[Workload, Tile] = {
    Workload(8, 8, 1280, 1280): Tile(64, 128, 64),
    Workload(16, 16, 1280, 1280): Tile(32, 128, 64),
    Workload(8, 8, 2560, 1280): Tile(64, 128, 64),
    Workload(16, 16, 2560, 1280): Tile(64, 128, 32),
    Workload(32, 32, 640, 640): Tile(128, 64, 32),
    Workload(16, 16, 1920, 1280): Tile(32, 128, 64),
    Workload(32, 32, 1280, 1280): Tile(128, 64, 32),
    Workload(32, 32, 1920, 640): Tile(128, 64, 64),
    Workload(16, 16, 640, 1280): Tile(32, 128, 64),
    Workload(32, 32, 1280, 640): Tile(128, 64, 64),
    Workload(32, 32, 960, 640): Tile(128, 64, 32),
    Workload(32, 32, 320, 640): Tile(128, 64, 32),
}


def num_tiles(w: Workload, batch: int = 2) -> int:
    tiles_h = (w.out_h + 3) // 4
    tiles_w = (w.out_w + 3) // 4
    return batch * tiles_h * tiles_w


def tree_tile(w: Workload) -> Tile:
    m = num_tiles(w)
    n = w.out_ch
    k = w.in_ch

    # Small spatial (m <= 32): 8x8 prefers 64x128; 16x16 prefers 32x128
    # unless K is very large, where a smaller TK helps.
    if m <= 32:
        if k >= 2048 and (w.out_h >= 16 or w.out_w >= 16):
            return Tile(64, 128, 32)
        if w.out_h >= 16 or w.out_w >= 16:
            return Tile(32, 128, 64)
        return Tile(64, 128, 64)

    # Mid spatial (m <= 128): 32x32 outputs favor 128x64, K selects TK.
    if m <= 128:
        if n >= 1280:
            return Tile(128, 64, 32)
        if k >= 1280:
            return Tile(128, 64, 64)
        return Tile(128, 64, 32)

    # Large spatial: use 128x64, choose K based on channel depth.
    if k >= 1920:
        return Tile(128, 64, 64)
    return Tile(128, 64, 32)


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
            f"outHxW={w.out_h}x{w.out_w} in={w.in_ch} out={w.out_ch} -> "
            f"tree {tree} | best {best} | {status}"
        )
    return total, divergences, lines


def main() -> None:
    total, divergences, lines = evaluate(WORKLOADS)
    print(f"total {total} divergences {divergences}")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
