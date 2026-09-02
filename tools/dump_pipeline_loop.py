# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Dump the full Flux2KleinPipeline.__call__ source to find what we're missing."""
import inspect
from diffusers import Flux2KleinPipeline
source = inspect.getsource(Flux2KleinPipeline.__call__)
with open("pipeline_call_source.txt", "w") as f:
    f.write(source)
print(f"Saved {len(source)} chars to pipeline_call_source.txt")
print("Search for the denoising loop (look for 'for i' or 'timesteps')")
