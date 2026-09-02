#!/usr/bin/env python3
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""
Profile PyTorch Stable Diffusion 1.5 GPU kernels.

Defaults match stable-diffusion.exe (30 steps, CFG, FP16).
"""

import argparse

import torch


def configure_tensor_cores(allow_tf32: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def load_pipeline(use_fp16: bool, enable_xformers: bool):
    try:
        from diffusers import StableDiffusionPipeline, DDIMScheduler
    except ImportError as exc:
        raise RuntimeError(
            "Please install diffusers: pip install diffusers transformers accelerate"
        ) from exc

    scheduler = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        clip_sample=False,
        set_alpha_to_one=False,
    )

    torch_dtype = torch.float16 if use_fp16 else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        scheduler=scheduler,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cuda")

    if enable_xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("[OK] xformers memory efficient attention enabled")
        except Exception as exc:
            print(f"[--] xformers not available: {exc}")
    else:
        print("[--] xformers disabled by user")

    pipe.set_progress_bar_config(disable=True)
    return pipe


def run_generation(pipe, prompt: str, height: int, width: int, steps: int, guidance: float, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.inference_mode():
        return pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
            output_type="pil",
        )


def benchmark_end_to_end(pipe, prompt: str, height: int, width: int, steps: int, guidance: float, seed: int):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    run_generation(pipe, prompt, height, width, steps, guidance, seed)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def timed_cuda_run(pipe, prompt: str, height: int, width: int, steps: int, guidance: float, seed: int):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    run_generation(pipe, prompt, height, width, steps, guidance, seed)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile PyTorch Stable Diffusion 1.5 kernels")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps (default: 30)")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG guidance scale")
    parser.add_argument("--seed", type=int, default=1377, help="Random seed")
    parser.add_argument("--height", type=int, default=512, help="Image height")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs (not profiled)")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp16", dest="fp16", action="store_true", help="Use FP16 (default)")
    precision.add_argument("--fp32", dest="fp16", action="store_false", help="Use FP32")
    parser.set_defaults(fp16=True)
    parser.add_argument("--no-tf32", action="store_true", help="Disable TF32 tensor cores")
    parser.add_argument("--no-xformers", action="store_true", help="Disable xformers attention")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. GPU profiling requires CUDA.")

    configure_tensor_cores(allow_tf32=not args.no_tf32)

    print("=" * 60)
    print("PyTorch Stable Diffusion 1.5 Kernel Profiler")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Steps: {args.steps}")
    print(f"CFG scale: {args.guidance}")
    print(f"Precision: {'FP16' if args.fp16 else 'FP32'}")
    print(f"TF32: {'enabled' if not args.no_tf32 else 'disabled'}")
    print(f"xformers: {'disabled' if args.no_xformers else 'enabled'}")
    print()

    pipe = load_pipeline(use_fp16=args.fp16, enable_xformers=not args.no_xformers)

    prompt = "a beautiful sunset over mountains, digital art, highly detailed"

    for i in range(args.warmup):
        run_generation(pipe, prompt, args.height, args.width, args.steps, args.guidance, args.seed + i)
    if args.warmup:
        torch.cuda.synchronize()
        print(f"Warmed up ({args.warmup} runs).")

    elapsed_ms = benchmark_end_to_end(
        pipe, prompt, args.height, args.width, args.steps, args.guidance, args.seed + 100
    )
    print(f"\nEnd-to-end time: {elapsed_ms:.1f} ms ({elapsed_ms/args.steps:.1f} ms/step)")

    print("\nSecond timed CUDA run (no profiler)...")
    second_elapsed_ms = timed_cuda_run(
        pipe, prompt, args.height, args.width, args.steps, args.guidance, args.seed + 200
    )
    print(
        f"Second run end-to-end CUDA time: {second_elapsed_ms:.1f} ms "
        f"({second_elapsed_ms/args.steps:.1f} ms/step)"
    )


if __name__ == "__main__":
    main()
