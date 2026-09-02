# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args():
    parser = argparse.ArgumentParser(description="Download Flux2 transformer weights (BF16)")
    parser.add_argument(
        "--repo",
        default="black-forest-labs/FLUX.2-klein-4B",
        help="HuggingFace repo id",
    )
    parser.add_argument(
        "--filename",
        default="diffusion_pytorch_model.safetensors",
        help="Transformer weights filename",
    )
    parser.add_argument(
        "--subfolder",
        default="transformer",
        help="Subfolder inside repo",
    )
    parser.add_argument(
        "--out-dir",
        default="models/flux-2/black-forest-labs_FLUX.2-klein-4B/transformer",
        help="Destination directory for weights",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional repo revision or commit",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    local_path = hf_hub_download(
        repo_id=args.repo,
        filename=args.filename,
        subfolder=args.subfolder,
        revision=args.revision,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
    )

    print(f"Downloaded to: {local_path}")
    print(f"Expected location: {out_dir / args.filename}")
    if not os.path.isfile(out_dir / args.filename):
        print("Warning: file not found at expected location.")


if __name__ == "__main__":
    main()
