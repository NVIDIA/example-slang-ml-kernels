# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Benchmark Flux2 Klein using the standard Diffusers Flux2KleinPipeline."""
import argparse
import time
import torch
from diffusers import Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models import AutoencoderKLFlux2, Flux2Transformer2DModel
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM


DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Flux2 Klein with Diffusers pipeline")
    parser.add_argument("--base-model", default="models/flux-2/black-forest-labs_FLUX.2-klein-4B")
    parser.add_argument("--qwen3-model", default="models/qwen3/4b",
                        help="Path to Qwen3 text encoder + tokenizer directory")
    parser.add_argument("--prompt", default="A macro shot of a sapphire crystal lens with etched circuits, neon lighting")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--warmup", type=int, default=0, help="Number of warmup runs")
    parser.add_argument("--output", default="bench_diffusers.png")
    args = parser.parse_args()

    print(f"Loading pipeline from {args.base_model}...")
    t_load_start = time.perf_counter()

    tokenizer = Qwen2TokenizerFast.from_pretrained(
        args.qwen3_model, subfolder="tokenizer", local_files_only=True, fix_mistral_regex=True)
    if not tokenizer.chat_template:
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE

    text_encoder = Qwen3ForCausalLM.from_pretrained(
        args.qwen3_model, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
    transformer = Flux2Transformer2DModel.from_pretrained(
        args.base_model, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True)
    vae = AutoencoderKLFlux2.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)

    pipe = Flux2KleinPipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer, is_distilled=True)

    if args.vae_tiling:
        pipe.vae.enable_tiling()
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")

    t_load_end = time.perf_counter()
    print(f"Pipeline loaded in {(t_load_end - t_load_start)*1000:.0f} ms")

    # Warmup
    for i in range(args.warmup):
        print(f"Warmup {i+1}/{args.warmup}...")
        gen = torch.Generator("cpu").manual_seed(args.seed)
        with torch.inference_mode():
            pipe(prompt=args.prompt, num_inference_steps=min(args.steps, 2),
                 guidance_scale=0.0, height=args.height, width=args.width,
                 generator=gen, output_type="latent")
        torch.cuda.synchronize()

    # Timed run
    print(f"\nGenerating {args.width}x{args.height}, {args.steps} steps...")
    gen = torch.Generator("cpu").manual_seed(args.seed)

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=0.0,
            height=args.height,
            width=args.width,
            generator=gen,
        )

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    wall_ms = (t_end - t_start) * 1000
    print(f"\nWall clock: {wall_ms:.1f} ms ({args.width}x{args.height}, {args.steps} steps)")
    print(f"  Per step: {wall_ms / args.steps:.1f} ms")

    image = result.images[0]
    image.save(args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
