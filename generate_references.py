#!/usr/bin/env python3
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Generate test reference data for MLKL unit tests.

This script runs model inference to produce reference inputs/outputs
that the C++ unit tests compare against.

Prerequisites:
    pip install torch diffusers transformers safetensors tokenizers

Usage:
    python generate_references.py              # Generate all references
    python generate_references.py --sd-only    # Only Stable Diffusion references
    python generate_references.py --flux2-only # Only Flux 2 references
    python generate_references.py --force      # Regenerate even if files exist
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
import numpy as np
from pathlib import Path


# ============================================================================
# Dependency check
# ============================================================================

def check_dependencies():
    """Check if required packages are installed."""
    missing = []
    for pkg in ["torch", "transformers", "diffusers", "safetensors", "tokenizers"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print("Missing required packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print(f"\nInstall with: pip install {' '.join(missing)}")
        sys.exit(1)


# ============================================================================
# Directory setup
# ============================================================================

def get_repo_root():
    return Path(__file__).parent.resolve()


def ensure_dirs():
    repo_root = get_repo_root()
    models_dir = repo_root / "models"
    test_data_dir = repo_root / "test_data"
    test_data_dir.mkdir(exist_ok=True)
    return models_dir, test_data_dir


def save_binary(data, path):
    """Save numpy array as binary float32 file."""
    data = np.ascontiguousarray(data.astype(np.float32))
    data.tofile(path)


def save_binary_int32(data, path):
    """Save numpy array as binary int32 file."""
    data = np.ascontiguousarray(data.astype(np.int32))
    data.tofile(path)


# ============================================================================
# Stable Diffusion references
# ============================================================================

def generate_clip_test_data(test_data_dir):
    """Generate CLIP encoder test data."""
    import torch
    from transformers import CLIPTextModel, CLIPTokenizer

    print("\n=== Generating CLIP Test Data ===")

    if (test_data_dir / "clip_output.bin").exists():
        print("  CLIP test data already exists")
        return

    print("  Loading CLIP model...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    model = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
    model.eval()

    prompt = "a beautiful sunset over the mountains, digital art, highly detailed"
    tokens = tokenizer(
        prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
    )
    input_ids = tokens["input_ids"]

    save_binary(input_ids.numpy(), test_data_dir / "clip_input_tokens.bin")
    print(f"  Saved: clip_input_tokens.bin (prompt: '{prompt[:50]}...')")

    with torch.no_grad():
        outputs = model(input_ids)
        hidden_states = outputs.last_hidden_state

    save_binary(hidden_states.numpy(), test_data_dir / "clip_output.bin")
    print(f"  Saved: clip_output.bin (shape: {list(hidden_states.shape)})")


def generate_unet_test_data(test_data_dir):
    """Generate UNet test data."""
    import torch
    from diffusers import UNet2DConditionModel

    print("\n=== Generating UNet Test Data ===")

    if (test_data_dir / "unet_output.bin").exists():
        print("  UNet test data already exists")
        return

    print("  Loading UNet model...")
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-v1-5", subfolder="unet", torch_dtype=torch.float32
    )
    unet.eval()

    batch_size, height, width = 1, 64, 64
    seq_len, context_dim = 77, 768
    timestep = 500

    torch.manual_seed(42)
    latent = torch.randn(batch_size, 4, height, width)
    context = torch.randn(batch_size, seq_len, context_dim)
    timesteps = torch.tensor([timestep])

    print(f"  Running inference (timestep={timestep})...")
    with torch.no_grad():
        output = unet(latent, timesteps, encoder_hidden_states=context, return_dict=False)[0]

    latent_nhwc = latent.permute(0, 2, 3, 1).contiguous()
    output_nhwc = output.permute(0, 2, 3, 1).contiguous()

    save_binary(latent_nhwc.numpy(), test_data_dir / "unet_input_latent.bin")
    save_binary(context.numpy(), test_data_dir / "unet_input_context.bin")
    save_binary(output_nhwc.numpy(), test_data_dir / "unet_output.bin")
    with open(test_data_dir / "unet_timestep.txt", "w") as f:
        f.write(f"{timestep}\n")

    print(f"  Saved UNet test data (latent, context, output, timestep)")


def generate_vae_test_data(test_data_dir):
    """Generate VAE decoder test data."""
    import torch
    from diffusers import AutoencoderKL

    print("\n=== Generating VAE Test Data ===")

    if (test_data_dir / "vae_decoder_output.bin").exists():
        print("  VAE test data already exists")
        return

    print("  Loading VAE model...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32)
    vae.eval()

    torch.manual_seed(42)
    latent = torch.randn(1, 4, 64, 64)
    latent_scaled = latent / 0.18215

    print("  Running decoder...")
    with torch.no_grad():
        decoded = vae.decode(latent_scaled).sample
    decoded = torch.clamp(decoded, -1, 1)

    latent_nhwc = latent_scaled.permute(0, 2, 3, 1).contiguous()
    decoded_nhwc = decoded.permute(0, 2, 3, 1).contiguous()

    save_binary(latent_nhwc.numpy(), test_data_dir / "vae_latent_input.bin")
    save_binary(decoded_nhwc.numpy(), test_data_dir / "vae_decoder_output.bin")
    print(f"  Saved VAE test data")


# ============================================================================
# Flux 2 references
# ============================================================================

def generate_flux_tokenizer_reference(test_data_dir, models_dir, force=False):
    """Generate reference token IDs for Flux tokenizer tests."""
    from tokenizers import Tokenizer

    qwen3_dir = models_dir / "qwen3" / "4b"
    tokenizer_path = qwen3_dir / "tokenizer" / "tokenizer.json"
    if not tokenizer_path.exists():
        print(f"  Missing tokenizer.json: {tokenizer_path}")
        return

    out_dir = test_data_dir / "tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "reference.json"
    if out_path.exists() and not force:
        print("  Flux tokenizer reference already exists")
        return

    print("\n=== Generating Flux Tokenizer Reference ===")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    prompts = [
        "", "hello", "Hello World", "a photo of a cat",
        "numbers 123 456", "punctuation: hello, world!",
        "quotes \"test\" and apostrophes don't", "spaces   and\t tabs",
        "a painting of a dog",
        "a beautiful landscape, digital art, trending on artstation",
        "portrait of a woman, highly detailed, 8k, photorealistic",
        "cyberpunk city at night, neon lights, rain",
        "fantasy castle on a mountain, epic, cinematic lighting",
        "123", "hello123world", "2023 new year", "version 2.0", "50% off",
        "don't won't can't", "it's a test", "Hello, World!",
        "What? Why! How...", "test@email.com",
        "café résumé naïve", "日本語", "emoji 🎨",
        "  hello  world  ", "hello\nworld", "hello\tworld",
    ]

    prompt_refs = [{"text": t, "ids": tokenizer.encode(t).ids} for t in prompts]

    def format_chat(messages, add_gen):
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_gen:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    chat_cases = [
        {"messages": [{"role": "user", "content": "a cat holding a sign"}], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "You are a helpful assistant."},
                      {"role": "user", "content": "draw a mountain"}], "add_generation_prompt": True},
    ]
    chat_refs = []
    for case in chat_cases:
        formatted = format_chat(case["messages"], case["add_generation_prompt"])
        chat_refs.append({
            "messages": case["messages"],
            "add_generation_prompt": case["add_generation_prompt"],
            "formatted": formatted,
            "ids": tokenizer.encode(formatted).ids,
        })

    payload = {"prompts": prompt_refs, "chat": chat_refs}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved: {out_path}")


def generate_qwen3_encoder_reference(test_data_dir, models_dir, force=False):
    """Generate Qwen3 encoder hidden-state references."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    print("\n=== Generating Qwen3 Encoder Test Data ===")

    qwen3_dir = models_dir / "qwen3" / "4b"
    encoder_dir = qwen3_dir / "text_encoder"
    tokenizer_dir = qwen3_dir / "tokenizer"
    if not encoder_dir.exists() or not tokenizer_dir.exists():
        print(f"  Missing encoder or tokenizer directory; skipping.")
        return

    out_dir = test_data_dir / "qwen3"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not force:
        print("  Qwen3 test data already exists")
        return

    print("  Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), trust_remote_code=True, local_files_only=True, fix_mistral_regex=True)
    try:
        model = AutoModel.from_pretrained(
            str(encoder_dir), dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
    except OSError:
        config = AutoConfig.from_pretrained(str(encoder_dir), trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_config(config, trust_remote_code=True).to(dtype=torch.bfloat16)
        state_dict = {}
        for shard in sorted(encoder_dir.glob("*.safetensors")):
            state_dict.update(load_file(str(shard)))
        model_keys = list(model.state_dict().keys())
        if any(k.startswith("model.") for k in state_dict) and not any(k.startswith("model.") for k in model_keys):
            state_dict = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
        elif not any(k.startswith("model.") for k in state_dict) and any(k.startswith("model.") for k in model_keys):
            state_dict = {f"model.{k}": v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"  Missing keys: {len(missing)}; unexpected: {len(unexpected)}")
            return
    model.eval()

    prompts = [
        "a photo of a cat sitting on a chair",
        "a beautiful landscape, digital art, trending on artstation",
    ]
    layers = [9, 18, 27]  # HF hidden_states indices (1-based)
    payload = {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "layer_indexing": "1-based",
        "layers": layers,
        "batch_size": 1,
        "hidden_size": getattr(model.config, "hidden_size", None),
        "num_layers": getattr(model.config, "num_hidden_layers", None),
        "prompts": [],
    }

    for idx, text in enumerate(prompts):
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask", None)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=True, use_cache=False, return_dict=True)

        hidden_states = outputs.hidden_states
        if hidden_states is None:
            print("  Model did not return hidden_states; skipping.")
            return

        seq_len = input_ids.shape[1]
        ids_path = f"prompt_{idx:02d}_input_ids.bin"
        save_binary_int32(input_ids.cpu().numpy(), out_dir / ids_path)

        hidden_entries = []
        for layer_idx in layers:
            if layer_idx >= len(hidden_states):
                print(f"  Layer {layer_idx} out of range; skipping.")
                return
            hs = hidden_states[layer_idx].float().cpu().numpy()
            out_name = f"prompt_{idx:02d}_layer_{layer_idx:02d}.bin"
            save_binary(hs, out_dir / out_name)
            hidden_entries.append({"layer": layer_idx, "file": out_name})

        payload["prompts"].append({
            "text": text, "seq_len": int(seq_len),
            "input_ids": ids_path, "hidden_states": hidden_entries,
        })
        print(f"  Saved prompt {idx}: seq_len={seq_len}")

    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Saved: {meta_path}")


def generate_flux2_denoiser_reference(test_data_dir, models_dir, force=False):
    """Generate Flux2 FP8 denoiser test data."""
    print("\n=== Generating Flux 2 Denoiser Test Data ===")

    out_dir = test_data_dir / "flux2" / "denoiser"
    if (out_dir / "meta.json").exists() and not force:
        print("  Flux 2 denoiser test data already exists")
        return

    flux_dir = models_dir / "flux-2" / "black-forest-labs_FLUX.2-klein-4B"
    fp8_patched = flux_dir / "flux-2-klein-4b-fp8-patched.safetensors"
    fp8_original = flux_dir / "flux-2-klein-4b-fp8.safetensors"
    fp8_path = fp8_patched if fp8_patched.exists() else fp8_original
    if not fp8_path.exists():
        print("  FP8 weights not found; skipping.")
        return

    repo_root = get_repo_root()
    script = repo_root / "tools" / "flux2_fp8_reference.py"
    if not script.exists():
        print(f"  Script not found: {script}")
        return

    cmd = [sys.executable, str(script),
           "--fp8-weights", str(fp8_path),
           "--base-model", str(flux_dir),
           "--out-dir", str(out_dir)]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(repo_root))
    if result.returncode != 0:
        print(f"  Warning: denoiser reference generation failed (exit {result.returncode})")


def generate_flux2_vae_reference(test_data_dir, models_dir, force=False):
    """Generate Flux2 VAE decoder test data."""
    print("\n=== Generating Flux 2 VAE Test Data ===")

    out_dir = test_data_dir / "flux2" / "vae"
    if (out_dir / "meta.json").exists() and not force:
        print("  Flux 2 VAE test data already exists")
        return

    flux_dir = models_dir / "flux-2" / "black-forest-labs_FLUX.2-klein-4B"
    if not (flux_dir / "vae" / "diffusion_pytorch_model.safetensors").exists():
        print("  VAE weights not found; skipping.")
        return

    repo_root = get_repo_root()
    script = repo_root / "tools" / "flux2_vae_reference.py"
    if not script.exists():
        print(f"  Script not found: {script}")
        return

    cmd = [sys.executable, str(script),
           "--base-model", str(flux_dir),
           "--out-dir", str(out_dir)]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(repo_root))
    if result.returncode != 0:
        print(f"  Warning: VAE reference generation failed (exit {result.returncode})")


def generate_flux2_vae_encoder_reference(test_data_dir, models_dir, force=False):
    """Generate Flux2 VAE encoder test data."""
    print("\n=== Generating Flux 2 VAE Encoder Test Data ===")

    out_dir = test_data_dir / "flux2" / "vae_encoder"
    if (out_dir / "meta.json").exists() and not force:
        print("  Flux 2 VAE encoder test data already exists")
        return

    flux_dir = models_dir / "flux-2" / "black-forest-labs_FLUX.2-klein-4B"
    if not (flux_dir / "vae" / "diffusion_pytorch_model.safetensors").exists():
        print("  VAE weights not found; skipping.")
        return

    repo_root = get_repo_root()
    script = repo_root / "tools" / "flux2_vae_encoder_reference.py"
    if not script.exists():
        print(f"  Script not found: {script}")
        return

    cmd = [sys.executable, str(script),
           "--base-model", str(flux_dir),
           "--out-dir", str(out_dir)]
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(repo_root))
    if result.returncode != 0:
        print(f"  Warning: VAE encoder reference generation failed (exit {result.returncode})")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate test reference data for MLKL unit tests (requires PyTorch)")
    parser.add_argument("--force", action="store_true", help="Regenerate even if files exist")
    parser.add_argument("--sd-only", action="store_true", help="Only SD references")
    parser.add_argument("--flux2-only", action="store_true", help="Only Flux 2 references")
    args = parser.parse_args()

    print("=" * 60)
    print("MLKL Test Reference Generator")
    print("=" * 60)

    check_dependencies()
    models_dir, test_data_dir = ensure_dirs()
    print(f"\nModels directory: {models_dir}")
    print(f"Test data directory: {test_data_dir}")

    if not args.flux2_only:
        generate_clip_test_data(test_data_dir)
        generate_unet_test_data(test_data_dir)
        generate_vae_test_data(test_data_dir)

    if not args.sd_only:
        generate_flux_tokenizer_reference(test_data_dir, models_dir, force=args.force)
        generate_qwen3_encoder_reference(test_data_dir, models_dir, force=args.force)
        generate_flux2_denoiser_reference(test_data_dir, models_dir, force=args.force)
        generate_flux2_vae_reference(test_data_dir, models_dir, force=args.force)
        generate_flux2_vae_encoder_reference(test_data_dir, models_dir, force=args.force)

    print("\n" + "=" * 60)
    print("Reference generation complete!")
    print("=" * 60)
    print(f"\nTest data in {test_data_dir}/:")
    for f in sorted(test_data_dir.glob("**/*")):
        if f.is_file():
            rel = f.relative_to(test_data_dir)
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  {rel}: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
