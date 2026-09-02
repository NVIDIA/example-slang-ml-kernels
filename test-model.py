# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from safetensors.torch import load_file

# 1. Load the BF16 shell
base_repo = "black-forest-labs/FLUX.2-klein-4B"
transformer = Flux2Transformer2DModel.from_pretrained(
    base_repo, subfolder="transformer", torch_dtype=torch.bfloat16
)

# 2. Load the raw FP8 weights
ckpt_path = "models/flux-2/black-forest-labs_FLUX.2-klein-4B/flux-2-klein-4b-fp8.safetensors"
state_dict = load_file(ckpt_path)

# 3. THE FIX: Manually inject weights as Float8
# This avoids the 'upcast on arrival' because we replace the Parameter object
with torch.no_grad():
    for name, param in transformer.named_parameters():
        if name in state_dict:
            # We filter out the 'scale' keys to avoid the 1D tensor error
            if "scale" not in name:
                # Cast the weight to the native FP8 type and wrap in a Parameter
                fp8_weight = state_dict[name].to(torch.float8_e4m3fn)
                param.data = fp8_weight
                # Ensure the param doesn't try to auto-cast back to the shell's dtype
                param.requires_grad = False

# 4. Pipeline setup
pipe = Flux2KleinPipeline.from_pretrained(
    base_repo, transformer=transformer, torch_dtype=torch.bfloat16
).to("cuda")

# 5. VERIFICATION (Look for ~7.5 GB VRAM)
print(f"Verified Weight DType: {transformer.transformer_blocks[0].attn.to_q.weight.dtype}")
print(f"Current VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# 6. Generate
image = pipe(
    prompt="A macro shot of a sapphire crystal lens with etched circuits, neon lighting",
    num_inference_steps=4,
    guidance_scale=0.0,
    max_sequence_length=512,
).images[0]
image.save("flux_true_fp8.png")