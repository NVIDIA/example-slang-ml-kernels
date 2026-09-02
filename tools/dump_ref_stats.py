# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Load reference intermediate .bin files and print stats matching C++ dumpTensorStats format."""
import numpy as np
import os, sys

test_dir = os.path.join(os.path.dirname(__file__), "..", "test_data", "qwen3")

def dump_stats(data, label):
    count = data.size
    mean = data.mean()
    std = data.std()
    mn = data.min()
    mx = data.max()
    f4 = data.flatten()[:4]
    print(f"  [{label}] count={count} mean={mean:.6f} std={std:.6f} "
          f"min={mn:.4f} max={mx:.4f} first4=[{' '.join(f'{v:.4f}' for v in f4)}]")

def load_ref(name):
    path = os.path.join(test_dir, name)
    if not os.path.exists(path):
        return None
    return np.fromfile(path, dtype=np.float32)

# Layer to dump (default 0, or pass as argument)
layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
prompt = int(sys.argv[2]) if len(sys.argv) > 2 else 0

prefix = f"debug_prompt_{prompt:02d}_layer_{layer:02d}"

# Map of reference file suffixes to C++ label names
stages = [
    ("embed",      "embedding_output"),
    ("layer_in",   "block_input"),
    ("normed1",    "after_inputNorm"),
    ("q_normed",   "attn_qNorm"),  # Note: ref has q_normed AFTER qk-norm, not after proj
    ("k_normed",   "attn_kNorm"),
    ("k_states",   "attn_kProj"),
    ("v_states",   "attn_vProj"),
    ("q_rot",      "attn_qRoPE"),
    ("k_rot",      "attn_kRoPE"),
    ("attn_ctx",   "attn_flashAttn"),
    ("attn_out",   "attn_outProj"),
    ("residual1",  "after_residual1"),
    ("normed2",    "after_postAttnNorm"),
    ("mlp_out",    "after_mlp"),
    ("layer_out",  "block_output"),
]

print(f"=== Reference stats for layer {layer}, prompt {prompt} ===")
for suffix, label in stages:
    fname = f"{prefix}_{suffix}.bin"
    data = load_ref(fname)
    if data is not None:
        dump_stats(data, label)
    else:
        print(f"  [{label}] (file not found: {fname})")

# Also check if there's a standalone embed file (layer-independent)
if layer == 0:
    embed = load_ref(f"debug_prompt_{prompt:02d}_embed.bin")
    if embed is not None:
        print(f"\n=== Standalone embedding (debug_prompt_{prompt:02d}_embed.bin) ===")
        dump_stats(embed, "standalone_embed")
