# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Run Python Flux2 pipeline using C++ text embeddings to isolate the issue."""
import numpy as np
import torch
from diffusers import Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models import AutoencoderKLFlux2, Flux2Transformer2DModel
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

model_path = "models/flux-2/black-forest-labs_FLUX.2-klein-4B"
qwen3_path = "models/qwen3/4b"
steps = 4
seed = 42

# Load pipeline components
print("Loading pipeline...")
tokenizer = Qwen2TokenizerFast.from_pretrained(f"{qwen3_path}/tokenizer")
# Set chat template manually (Flux2 Klein tokenizer doesn't ship with one)
tokenizer.chat_template = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
text_encoder = Qwen3ForCausalLM.from_pretrained(
    f"{qwen3_path}/text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
transformer = Flux2Transformer2DModel.from_pretrained(
    f"{model_path}/transformer", torch_dtype=torch.bfloat16, local_files_only=True)
vae = AutoencoderKLFlux2.from_pretrained(
    model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)

pipe = Flux2KleinPipeline(
    scheduler=scheduler, vae=vae, text_encoder=text_encoder,
    tokenizer=tokenizer, transformer=transformer, is_distilled=True,
)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()

# Test 1: Normal Python pipeline
print("\n=== Test 1: Normal Python pipeline ===")
gen = torch.Generator("cpu").manual_seed(seed)
result_normal = pipe(
    prompt="a beautiful crystal ball on a wood table lit by natural sunlight at sunset",
    num_inference_steps=steps, guidance_scale=0.0, generator=gen,
    height=1024, width=1024,
).images[0]
result_normal.save("test_python_normal_1024.png")
print("Saved test_python_normal.png")

# Test 2: Python pipeline with C++ text embeddings
print("\n=== Test 2: Python pipeline with C++ embeddings ===")
try:
    cpp_embed = np.fromfile("D:\\git_repo\\mlkl\\build\\text_embed_cpp.bin", dtype=np.float32).reshape(1, 512, 7680)
    cpp_embed_tensor = torch.from_numpy(cpp_embed).to(dtype=torch.bfloat16, device=pipe._execution_device)
    print(f"Loaded C++ embedding: shape={cpp_embed_tensor.shape}, device={cpp_embed_tensor.device}, range=[{cpp_embed_tensor.min():.2f}, {cpp_embed_tensor.max():.2f}]")

    gen = torch.Generator("cpu").manual_seed(seed)
    result_cpp_embed = pipe(
        prompt=None, prompt_embeds=cpp_embed_tensor,
        num_inference_steps=steps, guidance_scale=0.0, generator=gen,
        height=512, width=512,
    ).images[0]
    result_cpp_embed.save("test_python_with_cpp_embed.png")
    print("Saved test_python_with_cpp_embed.png")
except FileNotFoundError:
    print("text_embed_cpp.bin not found. Run C++ pipeline first.")
except Exception as e:
    print(f"Error: {e}")

print("\nCompare test_python_normal.png vs test_python_with_cpp_embed.png")
print("If both are vivid -> issue is in C++ stepper/unpacking/VAE")
print("If cpp_embed version is pale -> issue is in C++ text embeddings")
