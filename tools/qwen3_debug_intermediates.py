# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Dump per-layer intermediate tensor stats from Qwen3 encoder for comparison with C++ debug output.

Uses the EXACT same input_ids as the C++ test (from binary files), not re-tokenized text.
"""
import numpy as np
import torch
import json, os, sys

model_path = "models/qwen3/4b"
test_data_dir = "test_data/qwen3"
debug_layer = 0  # Which layer to dump detailed stats for


def dump_stats(t: torch.Tensor, label: str):
    """Print stats matching C++ dumpTensorStats format."""
    f = t.float().flatten()
    count = f.numel()
    mean = f.mean().item()
    std = f.std().item()
    mn = f.min().item()
    mx = f.max().item()
    f4 = f[:4].tolist() if count >= 4 else f.tolist()
    print(f"  [{label}] count={count} mean={mean:.6f} std={std:.6f} "
          f"min={mn:.4f} max={mx:.4f} first4=[{' '.join(f'{v:.4f}' for v in f4)}]")


# Load test metadata
meta_path = os.path.join(test_data_dir, "meta.json")
with open(meta_path, "r") as f:
    meta = json.load(f)

prompt_info = meta["prompts"][0]  # First prompt
seq_len = prompt_info["seq_len"]
text = prompt_info["text"]
input_ids_file = os.path.join(test_data_dir, prompt_info["input_ids"])

# Load the exact same input IDs the C++ test uses
input_ids_np = np.fromfile(input_ids_file, dtype=np.int32)
print(f"Prompt: \"{text}\"")
print(f"seq_len from meta: {seq_len}")
print(f"Input IDs from file ({len(input_ids_np)} tokens): {input_ids_np.tolist()}")

input_ids = torch.tensor(input_ids_np, dtype=torch.long).unsqueeze(0)  # [1, seq_len]

# Load model
from transformers import Qwen3ForCausalLM
print(f"\nLoading model from {model_path}/text_encoder ...")
model = Qwen3ForCausalLM.from_pretrained(
    f"{model_path}/text_encoder", torch_dtype=torch.bfloat16, local_files_only=True,
    device_map="cpu"
).eval()

hidden_size = model.config.hidden_size
num_heads = model.config.num_attention_heads
num_kv_heads = model.config.num_key_value_heads
head_dim = model.config.head_dim if hasattr(model.config, 'head_dim') else hidden_size // num_heads
print(f"Config: hidden_size={hidden_size}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}")

# Step 1: Get embedding output (same as C++: embed_tokens lookup, no position embedding yet)
with torch.no_grad():
    hidden = model.model.embed_tokens(input_ids).to(torch.bfloat16)

flat_hidden = hidden.reshape(-1, hidden_size)
dump_stats(flat_hidden, "embedding_output")

# Step 2: Layer 0 forward pass with intermediates
print(f"\n=== Layer {debug_layer} intermediates ===")
layer = model.model.layers[debug_layer]
bsz = 1

h = hidden.clone()  # [1, seq_len, hidden_size]
residual = h

# Input norm (RMS norm)
normed = layer.input_layernorm(h)
dump_stats(normed.reshape(-1, hidden_size), "after_inputNorm")

# Self attention - manual forward
attn = layer.self_attn

# Q, K, V projections
q = attn.q_proj(normed)
k = attn.k_proj(normed)
v = attn.v_proj(normed)

# Reshape: [bsz, seq, heads*head_dim] -> [bsz, heads, seq, head_dim]
q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
k = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
v = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

dump_stats(q.reshape(-1, head_dim), "attn_qProj")
dump_stats(k.reshape(-1, head_dim), "attn_kProj")
dump_stats(v.reshape(-1, head_dim), "attn_vProj")

# QK norm (Qwen3 has q_norm and k_norm as RMS norm)
q_normed = attn.q_norm(q)
k_normed = attn.k_norm(k)

dump_stats(q_normed.reshape(-1, head_dim), "attn_qNorm")
dump_stats(k_normed.reshape(-1, head_dim), "attn_kNorm")

# RoPE - find the rotary embedding (might be on model or on attention)
if hasattr(attn, 'rotary_emb'):
    rotary_emb = attn.rotary_emb
elif hasattr(model.model, 'rotary_emb'):
    rotary_emb = model.model.rotary_emb
else:
    raise RuntimeError("Cannot find rotary_emb on model or attention layer")

position_ids = torch.arange(seq_len, device=q.device).unsqueeze(0)
cos, sin = rotary_emb(q_normed, position_ids)

# Apply rotary pos emb
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
q_rot, k_rot = apply_rotary_pos_emb(q_normed, k_normed, cos, sin)

dump_stats(q_rot.reshape(-1, head_dim), "attn_qRoPE")
dump_stats(k_rot.reshape(-1, head_dim), "attn_kRoPE")

# Flash attention (manual SDPA, no causal mask -- C++ uses flash attention without causal mask)
# Note: C++ test runs encoder with causal=false (default FlashAttentionDynParams)
scale = 1.0 / (head_dim ** 0.5)

# GQA expansion
num_kv_groups = num_heads // num_kv_heads
if num_kv_groups > 1:
    k_exp = k_rot.unsqueeze(2).expand(-1, -1, num_kv_groups, -1, -1)
    k_exp = k_exp.reshape(bsz, num_heads, seq_len, head_dim)
    v_exp = v.unsqueeze(2).expand(-1, -1, num_kv_groups, -1, -1)
    v_exp = v_exp.reshape(bsz, num_heads, seq_len, head_dim)
else:
    k_exp = k_rot
    v_exp = v

attn_weights = torch.matmul(q_rot, k_exp.transpose(-2, -1)) * scale

# Try both with and without causal mask, print both
print("  --- Attention: NO causal mask ---")
attn_w_nc = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
attn_out_nc = torch.matmul(attn_w_nc, v_exp)
attn_out_nc_perm = attn_out_nc.transpose(1, 2)  # [bsz, seq, heads, head_dim]
dump_stats(attn_out_nc_perm.reshape(-1, num_heads * head_dim), "attn_flashAttn_noCausal")

# Output projection (no causal)
attn_flat_nc = attn_out_nc_perm.reshape(bsz, seq_len, num_heads * head_dim)
out_proj_nc = attn.o_proj(attn_flat_nc)
dump_stats(out_proj_nc.reshape(-1, hidden_size), "attn_outProj_noCausal")

print("  --- Attention: WITH causal mask ---")
causal_mask = torch.triu(torch.full((seq_len, seq_len), float('-inf'), device=q.device), diagonal=1)
attn_w_c = torch.softmax(attn_weights + causal_mask, dim=-1, dtype=torch.float32).to(q.dtype)
attn_out_c = torch.matmul(attn_w_c, v_exp)
attn_out_c_perm = attn_out_c.transpose(1, 2)
dump_stats(attn_out_c_perm.reshape(-1, num_heads * head_dim), "attn_flashAttn_causal")

# Output projection (causal)
attn_flat_c = attn_out_c_perm.reshape(bsz, seq_len, num_heads * head_dim)
out_proj_c = attn.o_proj(attn_flat_c)
dump_stats(out_proj_c.reshape(-1, hidden_size), "attn_outProj_causal")

# Continue with NO causal for rest (C++ uses non-causal flash attention)
print("  --- Continuing with NO causal mask ---")
out_proj = out_proj_nc

# Residual 1
after_res1 = residual + out_proj
dump_stats(after_res1.reshape(-1, hidden_size), "after_residual1")

# Post-attention norm + MLP
normed2 = layer.post_attention_layernorm(after_res1)
mlp = layer.mlp
gate = mlp.gate_proj(normed2)
up = mlp.up_proj(normed2)
mlp_out = mlp.down_proj(torch.nn.functional.silu(gate) * up)
dump_stats(mlp_out.reshape(-1, hidden_size), "after_mlp")

# Block output
block_out = after_res1 + mlp_out
dump_stats(block_out.reshape(-1, hidden_size), "block_output")

# Also print causal version of full block
print("  --- Full block with CAUSAL mask ---")
after_res1_c = residual + out_proj_c
dump_stats(after_res1_c.reshape(-1, hidden_size), "after_residual1_causal")
normed2_c = layer.post_attention_layernorm(after_res1_c)
gate_c = mlp.gate_proj(normed2_c)
up_c = mlp.up_proj(normed2_c)
mlp_out_c = mlp.down_proj(torch.nn.functional.silu(gate_c) * up_c)
dump_stats(mlp_out_c.reshape(-1, hidden_size), "after_mlp_causal")
block_out_c = after_res1_c + mlp_out_c
dump_stats(block_out_c.reshape(-1, hidden_size), "block_output_causal")

# Run full model to get hidden states at layers 9, 18, 27 for comparison
print(f"\n=== Full model hidden states (using model's own forward) ===")
with torch.no_grad():
    output = model(input_ids=input_ids,
                   output_hidden_states=True, use_cache=False)

# hidden_states[0] = embedding output, hidden_states[i] = output of layer i-1
for li in [0, 1, 9, 18, 27]:
    idx = li + 1  # +1 because index 0 is embedding
    if idx < len(output.hidden_states):
        hs = output.hidden_states[idx]
        dump_stats(hs.reshape(-1, hidden_size), f"layer_{li}_output")

# Also dump embedding from model
dump_stats(output.hidden_states[0].reshape(-1, hidden_size), "model_embedding_output")
