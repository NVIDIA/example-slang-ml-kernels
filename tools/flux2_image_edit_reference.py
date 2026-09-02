# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Diagnostic: run Flux2 Klein image editing pipeline in Python and save intermediates.

Generates reference data for step-by-step comparison against the C++ implementation.
Saves: text embeddings, reference latent (packed+normalized), noise latent,
and denoiser output at each step.

Usage:
    python tools/flux2_image_edit_reference.py \
        --base-model models/flux-2/black-forest-labs_FLUX.2-klein-4B \
        --image E:\ref.png \
        --prompt "a white background with a green rectangle in the center" \
        --out-dir test_data/flux2/image_edit_debug \
        --seed 1377 --steps 4
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image


def write_tensor_bin(path: str, tensor: torch.Tensor):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    array = tensor.detach().cpu().float().numpy()
    array.tofile(path)


def main():
    parser = argparse.ArgumentParser(description="Generate Flux2 image editing reference data")
    parser.add_argument("--base-model", required=True, help="Path to Flux2 Klein model dir")
    parser.add_argument("--image", required=True, help="Reference image path")
    parser.add_argument("--prompt", default="a white background with a green rectangle in the center")
    parser.add_argument("--out-dir", default="test_data/flux2/image_edit_debug")
    parser.add_argument("--seed", type=int, default=1377)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=0, help="Output width (0 = match ref image)")
    parser.add_argument("--height", type=int, default=0, help="Output height (0 = match ref image)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # =========================================================================
    # Load pipeline
    # =========================================================================
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to(device)

    # Set chat template if missing (local tokenizer may not have it embedded)
    if not getattr(pipe.tokenizer, "chat_template", None):
        pipe.tokenizer.chat_template = (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )

    # =========================================================================
    # Load and preprocess reference image (matching pipeline behavior)
    # =========================================================================
    ref_img = Image.open(args.image).convert("RGB")
    img_w, img_h = ref_img.size
    print(f"Reference image: {args.image} ({img_w}x{img_h})")

    # Cap at 1M pixels
    if img_w * img_h > 1024 * 1024:
        scale = (1024 * 1024 / (img_w * img_h)) ** 0.5
        img_w = int(img_w * scale)
        img_h = int(img_h * scale)

    # Round to multiple of 16
    multiple_of = pipe.vae_scale_factor * 2  # 16
    img_w = (img_w // multiple_of) * multiple_of
    img_h = (img_h // multiple_of) * multiple_of

    ref_img = pipe.image_processor.preprocess(ref_img, height=img_h, width=img_w, resize_mode="crop")
    ref_img = ref_img.to(device=device, dtype=torch.bfloat16)
    print(f"Preprocessed: {ref_img.shape} range [{ref_img.min():.2f}, {ref_img.max():.2f}]")

    # Save preprocessed image (NCHW -> NHWC)
    ref_nhwc = ref_img.permute(0, 2, 3, 1).contiguous()
    write_tensor_bin(os.path.join(args.out_dir, "ref_image_nhwc.bin"), ref_nhwc)

    # =========================================================================
    # Encode reference image (matching _encode_vae_image + prepare_image_latents)
    # =========================================================================
    image_latents, image_latent_ids = pipe.prepare_image_latents(
        images=[ref_img], batch_size=1, generator=torch.Generator(device).manual_seed(args.seed),
        device=device, dtype=torch.bfloat16)

    print(f"Reference latent (packed+normalized): {image_latents.shape}")
    write_tensor_bin(os.path.join(args.out_dir, "ref_latent_packed.bin"), image_latents)

    # Save position IDs
    write_tensor_bin(os.path.join(args.out_dir, "ref_latent_ids.bin"), image_latent_ids.float())
    print(f"Reference latent IDs: {image_latent_ids.shape}")
    print(f"  T range: [{image_latent_ids[0,:,0].min():.0f}, {image_latent_ids[0,:,0].max():.0f}]")
    print(f"  H range: [{image_latent_ids[0,:,1].min():.0f}, {image_latent_ids[0,:,1].max():.0f}]")
    print(f"  W range: [{image_latent_ids[0,:,2].min():.0f}, {image_latent_ids[0,:,2].max():.0f}]")

    # =========================================================================
    # Encode text prompt
    # =========================================================================
    out_width = args.width if args.width > 0 else img_w
    out_height = args.height if args.height > 0 else img_h
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=args.prompt, device=device, max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27))

    print(f"Text embeddings: {prompt_embeds.shape}")
    write_tensor_bin(os.path.join(args.out_dir, "text_embeds.bin"), prompt_embeds)
    write_tensor_bin(os.path.join(args.out_dir, "text_ids.bin"), text_ids.float())

    # =========================================================================
    # Prepare noise latent
    # =========================================================================
    num_channels = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1, num_latents_channels=num_channels,
        height=out_height, width=out_width,
        dtype=torch.bfloat16, device=device,
        generator=torch.Generator(device).manual_seed(args.seed))

    print(f"Noise latent: {latents.shape}")
    write_tensor_bin(os.path.join(args.out_dir, "noise_latent.bin"), latents)
    write_tensor_bin(os.path.join(args.out_dir, "noise_latent_ids.bin"), latent_ids.float())
    print(f"  Latent IDs T range: [{latent_ids[0,:,0].min():.0f}, {latent_ids[0,:,0].max():.0f}]")
    print(f"  Latent IDs H range: [{latent_ids[0,:,1].min():.0f}, {latent_ids[0,:,1].max():.0f}]")
    print(f"  Latent IDs W range: [{latent_ids[0,:,2].min():.0f}, {latent_ids[0,:,2].max():.0f}]")

    # =========================================================================
    # Run the pipeline and save the final output
    # =========================================================================
    print(f"\nRunning full pipeline (steps={args.steps})...")
    generator = torch.Generator(device).manual_seed(args.seed)
    result = pipe(
        image=[Image.open(args.image).convert("RGB")],
        prompt=args.prompt,
        height=out_height,
        width=out_width,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=generator,
        output_type="np",
    )
    output_image = result.images[0]  # [H, W, 3] numpy float32 in [0, 1]
    write_tensor_bin(os.path.join(args.out_dir, "output_image.bin"),
                     torch.from_numpy(output_image))

    # Save as PNG too
    from PIL import Image as PILImage
    output_pil = PILImage.fromarray((output_image * 255).clip(0, 255).astype(np.uint8))
    output_pil.save(os.path.join(args.out_dir, "output_python.png"))

    # =========================================================================
    # Save metadata
    # =========================================================================
    meta = {
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "ref_width": img_w,
        "ref_height": img_h,
        "output_width": out_width,
        "output_height": out_height,
        "ref_seq_len": image_latents.shape[1],
        "noise_seq_len": latents.shape[1],
        "text_seq_len": prompt_embeds.shape[1],
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved all reference data to {args.out_dir}/")
    print(f"  output_python.png - the Python pipeline output (ground truth)")
    print(f"  Compare this visually against the C++ output to check for drift.")


if __name__ == "__main__":
    main()
