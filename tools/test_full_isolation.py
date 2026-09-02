# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Test: Python pipeline with C++ embeddings at 512x512 — use PIPELINE, not manual loop."""
import numpy as np
import torch
from diffusers import Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models import AutoencoderKLFlux2, Flux2Transformer2DModel
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

model_path = "models/flux-2/black-forest-labs_FLUX.2-klein-4B"
qwen3_path = "models/qwen3/4b"
build_dir = "d:/git_repo/mlkl/build"
steps = 4
seed = 42

# Load C++ embeddings
cpp_embed = np.fromfile(f"{build_dir}/text_embed_cpp.bin", dtype=np.float32).reshape(1, 512, 7680)
cpp_embed_tensor = torch.from_numpy(cpp_embed).to(torch.bfloat16)
print(f"C++ embed: {cpp_embed_tensor.shape}, range=[{cpp_embed_tensor.min():.2f}, {cpp_embed_tensor.max():.2f}]")

# Load pipeline
print("Loading pipeline...")
tokenizer = Qwen2TokenizerFast.from_pretrained(f"{qwen3_path}/tokenizer")
tokenizer.chat_template = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
text_encoder = Qwen3ForCausalLM.from_pretrained(f"{qwen3_path}/text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
transformer = Flux2Transformer2DModel.from_pretrained(f"{model_path}/transformer", torch_dtype=torch.bfloat16, local_files_only=True)
vae = AutoencoderKLFlux2.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
pipe = Flux2KleinPipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, transformer=transformer, is_distilled=True)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

# Test 1: Pipeline with C++ embeddings at 512x512
print("\n=== Pipeline + C++ embeddings + Python noise (512x512) ===")
gen = torch.Generator("cpu").manual_seed(seed)
result = pipe(
    prompt=None, prompt_embeds=cpp_embed_tensor.to(pipe._execution_device),
    num_inference_steps=steps, guidance_scale=0.0, generator=gen,
    height=512, width=512,
).images[0]
result.save("test_pipeline_cpp_embed_512.png")
print("Saved test_pipeline_cpp_embed_512.png")

# Test 2: Pipeline with Python's own prompt (for reference)
print("\n=== Pipeline + Python prompt + Python noise (512x512) ===")
gen = torch.Generator("cpu").manual_seed(seed)
result2 = pipe(
    prompt="a beautiful crystal ball on a wood table lit by natural sunlight at sunset",
    num_inference_steps=steps, guidance_scale=0.0, generator=gen,
    height=512, width=512,
).images[0]
result2.save("test_pipeline_python_prompt_512.png")
print("Saved test_pipeline_python_prompt_512.png")

print("\nCompare both images. If #1 (C++ embed) is pale but #2 (Python prompt) is vivid,")
print("the C++ embeddings are the problem.")
