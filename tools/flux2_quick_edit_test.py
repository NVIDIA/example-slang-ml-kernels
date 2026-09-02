# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Quick test: run Flux2 Klein image editing and save the output for visual comparison."""

import argparse
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="a white background with a green rectangle in the center")
    parser.add_argument("--output", default="output_python.png")
    parser.add_argument("--seed", type=int, default=1377)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()

    pipe = Flux2KleinPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.enable_model_cpu_offload()

    if not getattr(pipe.tokenizer, "chat_template", None):
        pipe.tokenizer.chat_template = (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )

    ref = Image.open(args.image).convert("RGB")
    print(f"Input: {ref.size}, prompt: {args.prompt!r}, seed: {args.seed}, steps: {args.steps}")

    result = pipe(
        image=[ref],
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(args.seed),
    ).images[0]

    result.save(args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
