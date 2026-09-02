#!/usr/bin/env python3
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Download model weights for MLKL Stable Diffusion and Flux 2 examples.

Flux 2 weights require only `huggingface_hub` and `safetensors`.
Stable Diffusion weights additionally require `torch`, `diffusers`, and `transformers`
(because the raw HF safetensors use different key names than our C++ code expects,
so we load through the model classes and re-export with correct naming).

To generate test reference data (for unit tests), run `generate_references.py`.

Usage:
    pip install huggingface_hub safetensors              # Flux 2 only
    pip install huggingface_hub safetensors torch diffusers transformers  # Both models
    python download_models.py

Models downloaded:
    Stable Diffusion 1.5:
      - CLIP text encoder (openai/clip-vit-large-patch14)
      - UNet (runwayml/stable-diffusion-v1-5)
      - VAE (stabilityai/sd-vae-ft-mse)
      - Tokenizer vocabulary and merges
    Flux 2 Klein 4B:
      - Transformer weights (BF16, single-file)
      - Transformer weights (FP8, single-file)
      - VAE weights
    Qwen3 4B (shared text encoder, saved to models/qwen3/4b/):
      - Text encoder weights (BF16)
      - Text encoder weights (FP8 quantized from BF16 -- requires torch)
      - Tokenizer config + tokenizer.json
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path


# ============================================================================
# Dependency check
# ============================================================================

def check_dependencies(flux2_only=False):
    """Check if required packages are installed."""
    missing = []
    try:
        import huggingface_hub
    except ImportError:
        missing.append("huggingface_hub")
    try:
        import safetensors
    except ImportError:
        missing.append("safetensors")

    if not flux2_only:
        # SD needs torch + diffusers + transformers for weight re-export
        try:
            import torch
        except ImportError:
            missing.append("torch")
        try:
            import diffusers
        except ImportError:
            missing.append("diffusers")
        try:
            import transformers
        except ImportError:
            missing.append("transformers")

    if missing:
        print("Missing required packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print(f"\nInstall with: pip install {' '.join(missing)}")
        if not flux2_only:
            print("\nOr use --flux2-only to download only Flux 2 (no torch needed)")
        sys.exit(1)


# ============================================================================
# Directory setup
# ============================================================================

def get_repo_root():
    """Get the repository root directory."""
    return Path(__file__).parent.resolve()

def ensure_dirs():
    """Create output directories."""
    repo_root = get_repo_root()
    models_dir = repo_root / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


# ============================================================================
# Stable Diffusion weight downloads
# ============================================================================

def download_sd_tokenizer(models_dir):
    """Download CLIP tokenizer vocab and merges."""
    from huggingface_hub import hf_hub_download

    print("\n=== Downloading CLIP Tokenizer ===")
    sd_dir = models_dir / "stable-diffusion"
    sd_dir.mkdir(exist_ok=True)
    repo_id = "openai/clip-vit-large-patch14"

    for filename, label in [("vocab.json", "vocab.json"), ("merges.txt", "merges.txt")]:
        target = sd_dir / filename
        if target.exists():
            print(f"  {label} already exists")
            continue
        print(f"  Downloading {label}...")
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
        shutil.copy(downloaded, target)
        print(f"  Saved: {target}")


def download_sd_clip(models_dir):
    """Download and export CLIP text encoder weights.
    
    Requires torch + transformers because the raw HF safetensors use different
    key names than what our C++ loadParams expects. We load through the model
    class and re-export state_dict to get the correct naming.
    """
    import torch
    from transformers import CLIPTextModel
    from safetensors.torch import save_file

    print("\n=== Downloading CLIP Text Encoder ===")
    sd_dir = models_dir / "stable-diffusion"
    sd_dir.mkdir(exist_ok=True)
    output_path = sd_dir / "clip.safetensors"
    if output_path.exists():
        print(f"  Already exists: {output_path}")
        return

    print("  Loading openai/clip-vit-large-patch14...")
    model = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
    model.eval()
    weights = {name: param.data.cpu().float() for name, param in model.named_parameters()}
    save_file(weights, str(output_path))
    print(f"  Saved: {output_path} ({len(weights)} tensors)")


def download_sd_unet(models_dir):
    """Download and export UNet weights.
    
    Requires torch + diffusers for correct weight key naming.
    """
    import torch
    from diffusers import UNet2DConditionModel
    from safetensors.torch import save_file

    print("\n=== Downloading UNet ===")
    sd_dir = models_dir / "stable-diffusion"
    sd_dir.mkdir(exist_ok=True)
    output_path = sd_dir / "unet.safetensors"
    if output_path.exists():
        print(f"  Already exists: {output_path}")
        return

    print("  Loading runwayml/stable-diffusion-v1-5/unet...")
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="unet", torch_dtype=torch.float32)
    unet.eval()
    weights = {k: v.float() for k, v in unet.state_dict().items()}
    save_file(weights, str(output_path))
    print(f"  Saved: {output_path} ({len(weights)} tensors)")


def download_sd_vae(models_dir):
    """Download and export VAE decoder weights.
    
    Requires torch + diffusers for correct weight key naming.
    """
    import torch
    from diffusers import AutoencoderKL
    from safetensors.torch import save_file

    print("\n=== Downloading VAE ===")
    sd_dir = models_dir / "stable-diffusion"
    sd_dir.mkdir(exist_ok=True)
    output_path = sd_dir / "vae.safetensors"
    if output_path.exists():
        print(f"  Already exists: {output_path}")
        return

    print("  Loading stabilityai/sd-vae-ft-mse...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32)
    vae.eval()
    weights = {k: v.float() for k, v in vae.state_dict().items()}
    save_file(weights, str(output_path))
    print(f"  Saved: {output_path} ({len(weights)} tensors)")


# ============================================================================
# Flux 2 weight downloads
# ============================================================================

def download_flux2(models_dir, force=False):
    """Download Flux 2 klein-4B weights and configs.

    Qwen3 text encoder and tokenizer are downloaded to models/qwen3/4b/
    so they can be shared across models. Other Flux 2 assets (transformer,
    VAE, scheduler) remain under models/flux-2/.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    repo_id = "black-forest-labs/FLUX.2-klein-4B"
    fp8_repo_id = "black-forest-labs/FLUX.2-klein-4b-fp8"
    flux_dir = models_dir / "flux-2" / "black-forest-labs_FLUX.2-klein-4B"
    qwen3_dir = models_dir / "qwen3" / "4b"
    flux_dir.mkdir(parents=True, exist_ok=True)
    qwen3_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Downloading Flux 2 klein-4B ===")
    files = list_repo_files(repo_id=repo_id)
    fp8_files = list_repo_files(repo_id=fp8_repo_id)

    required = [
        "model_index.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/tokenizer.json",
        "vae/config.json",
        "scheduler/scheduler_config.json",
    ]

    weight_files = []
    for f in files:
        if f.startswith("text_encoder/") or f.startswith("vae/") or f.startswith("transformer/"):
            if f.endswith(".safetensors") or f.endswith(".index.json"):
                weight_files.append(f)
        elif f == "ae.safetensors":
            weight_files.append(f)

    to_download = list(dict.fromkeys(required + weight_files))
    for filename in to_download:
        # Route text_encoder and tokenizer files to models/qwen3/4b/
        if filename.startswith("text_encoder/") or filename.startswith("tokenizer/"):
            local_dir = qwen3_dir
        else:
            local_dir = flux_dir
        target = local_dir / filename
        if target.exists() and not force:
            continue
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )

    # Download BF16 single-file transformer weights from the main repo
    bf16_filename = "flux-2-klein-4b.safetensors"
    if bf16_filename in files:
        target = flux_dir / bf16_filename
        if not (target.exists() and not force):
            hf_hub_download(
                repo_id=repo_id,
                filename=bf16_filename,
                local_dir=str(flux_dir),
                local_dir_use_symlinks=False,
            )
    else:
        print(f"  Warning: {bf16_filename} not found in {repo_id}")

    # Download FP8 single-file transformer weights from the FP8 repo
    fp8_filename = "flux-2-klein-4b-fp8.safetensors"
    if fp8_filename in fp8_files:
        target = flux_dir / fp8_filename
        if not (target.exists() and not force):
            hf_hub_download(
                repo_id=fp8_repo_id,
                filename=fp8_filename,
                local_dir=str(flux_dir),
                local_dir_use_symlinks=False,
            )
    else:
        print(f"  Warning: {fp8_filename} not found in {fp8_repo_id}")

    # Quantize Qwen3 text encoder weights to FP8 for side-by-side comparison.
    quantize_qwen3_fp8(qwen3_dir, force=force)

    print(f"  Saved Flux 2 files to: {flux_dir}")
    print(f"  Saved Qwen3 files to: {qwen3_dir}")


def quantize_qwen3_fp8(qwen3_dir: Path, force: bool = False):
    """Quantize Qwen3 text encoder BF16 weights to FP8 E4M3 with per-tensor scales.

    Reads the BF16 safetensors shards from text_encoder/, quantizes all linear
    projection weights (q/k/v/o_proj, gate/up/down_proj) to float8_e4m3fn with
    per-tensor weight scales, and saves the result to text_encoder_fp8/.

    Embedding weights, norm weights, and other non-projection tensors are kept
    in their original dtype (BF16).
    """
    src_dir = qwen3_dir / "text_encoder"
    dst_dir = qwen3_dir / "text_encoder_fp8"

    if dst_dir.exists() and any(dst_dir.glob("*.safetensors")) and not force:
        print(f"  Qwen3 FP8 weights already exist: {dst_dir}")
        return

    shard_files = sorted(src_dir.glob("*.safetensors"))
    if not shard_files:
        print(f"  Warning: No text_encoder safetensors found in {src_dir}; skipping FP8 quantization.")
        return

    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError:
        print("  Warning: torch + safetensors required for Qwen3 FP8 quantization; skipping.")
        print("  Install with: pip install torch safetensors")
        return

    if not hasattr(torch, "float8_e4m3fn"):
        print("  Warning: torch.float8_e4m3fn not available (requires PyTorch >= 2.1); skipping.")
        return

    # Suffixes of linear projection weight tensors to quantize
    PROJ_SUFFIXES = (
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
        "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    )

    FP8_MAX = 448.0  # max representable value in E4M3

    print(f"  Quantizing Qwen3 text encoder to FP8 E4M3...")
    dst_dir.mkdir(parents=True, exist_ok=True)

    total_quantized = 0
    total_kept = 0

    for shard_path in shard_files:
        tensors = load_file(str(shard_path))
        output_tensors = {}

        for name, tensor in tensors.items():
            if any(name.endswith(suffix) for suffix in PROJ_SUFFIXES):
                # Quantize to FP8 with per-tensor scale
                weight_f32 = tensor.float()
                max_val = weight_f32.abs().amax().clamp(min=1e-12)
                scale = (max_val / FP8_MAX).float()
                weight_scaled = (weight_f32 / scale).clamp(-FP8_MAX, FP8_MAX)
                weight_fp8 = weight_scaled.to(torch.float8_e4m3fn)

                output_tensors[name] = weight_fp8
                # Store per-tensor weight scale: replace trailing ".weight" with ".weight_scale"
                scale_name = name[:-len(".weight")] + ".weight_scale"
                output_tensors[scale_name] = scale.reshape(1)

                total_quantized += 1
            else:
                # Keep as-is (embeddings, norms, etc.)
                output_tensors[name] = tensor
                total_kept += 1

        dst_path = dst_dir / shard_path.name
        save_file(output_tensors, str(dst_path))

    # Copy config.json so the encoder can find it
    config_src = src_dir / "config.json"
    config_dst = dst_dir / "config.json"
    if config_src.exists() and (not config_dst.exists() or force):
        shutil.copy(config_src, config_dst)

    # Copy index file if present (for sharded models)
    for index_file in src_dir.glob("*.index.json"):
        dst_index = dst_dir / index_file.name
        if not dst_index.exists() or force:
            shutil.copy(index_file, dst_index)

    print(f"  Quantized {total_quantized} projection weights to FP8, kept {total_kept} tensors as-is.")
    print(f"  Saved to: {dst_dir}")


# ============================================================================
# Main
# ============================================================================

def clear_dir(path: Path):
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def main():
    parser = argparse.ArgumentParser(
        description="Download MLKL model weights (no PyTorch required)")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if files exist")
    parser.add_argument("--sd-only", action="store_true",
                        help="Only download Stable Diffusion weights")
    parser.add_argument("--flux2-only", action="store_true",
                        help="Only download Flux 2 weights")
    args = parser.parse_args()

    print("=" * 60)
    print("MLKL Model Weight Downloader")
    print("=" * 60)

    check_dependencies(flux2_only=args.flux2_only)
    models_dir = ensure_dirs()
    print(f"\nModels directory: {models_dir}")

    if args.force:
        print("\n[Force mode: will overwrite existing files]")

    # Download Stable Diffusion weights
    if not args.flux2_only:
        download_sd_tokenizer(models_dir)
        download_sd_clip(models_dir)
        download_sd_unet(models_dir)
        download_sd_vae(models_dir)

    # Download Flux 2 weights
    if not args.sd_only:
        download_flux2(models_dir, force=args.force)

    # Summary
    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)

    print(f"\nModel files in {models_dir}/:")
    for f in sorted(models_dir.glob("*")):
        if f.is_dir():
            print(f"  {f.name}/")
        else:
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  {f.name}: {size_mb:.1f} MB")

    print("\nNext steps:")
    print("  1. Build: cmake -S . -B build && cmake --build build --config Release")
    print("  2. Run:   diffusion.exe --model flux2 --gen \"your prompt\" --steps 4")
    print("")
    print("  To run unit tests, also generate reference data:")
    print("    pip install torch diffusers transformers tokenizers")
    print("    python generate_references.py")


if __name__ == "__main__":
    main()
