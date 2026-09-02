# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Compare C++ text embeddings with Python reference."""
import numpy as np
import torch
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

prompt = "a beautiful crystal ball on a wood table lit by natural sunlight at sunset"
qwen3_path = "models/qwen3/4b"
max_seq = 512
layers = [9, 18, 27]  # HF hidden_states indices

# Load tokenizer and model
tok = Qwen2TokenizerFast.from_pretrained(f"{qwen3_path}/tokenizer")
model = Qwen3ForCausalLM.from_pretrained(
    f"{qwen3_path}/text_encoder", torch_dtype=torch.bfloat16, local_files_only=True,
    device_map="auto"
).eval()

# Format prompt (same as C++ pipeline)
text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
inputs = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=max_seq)
input_ids = inputs["input_ids"].to(model.device)
attention_mask = inputs["attention_mask"].to(model.device)

print(f"Input IDs (first 25): {input_ids[0, :25].tolist()}")
print(f"Non-pad tokens: {attention_mask.sum().item()}")

# Run encoder
with torch.no_grad():
    output = model(input_ids=input_ids, attention_mask=attention_mask,
                   output_hidden_states=True, use_cache=False)

# Stack and reshape hidden states (same as Flux2 pipeline)
out = torch.stack([output.hidden_states[k] for k in layers], dim=1)  # [1, 3, 512, 2560]
B, N, S, D = out.shape
embed = out.permute(0, 2, 1, 3).reshape(B, S, N * D).float().cpu()  # [1, 512, 7680]
print(f"Embedding shape: {embed.shape}")
print(f"Embedding range: [{embed.min():.4f}, {embed.max():.4f}], mean={embed.mean():.6f}")

# Save Python reference
embed_np = embed.numpy().flatten()
embed_np.tofile("text_embed_python.bin")
print(f"Saved text_embed_python.bin ({embed_np.size} floats)")

# Load and compare with C++ embedding
try:
    cpp_data = np.fromfile("D:\\git_repo\\mlkl\\build\\text_embed_cpp.bin", dtype=np.float32)
    print(f"\nC++ embedding: {cpp_data.size} floats, range=[{cpp_data.min():.4f}, {cpp_data.max():.4f}], mean={cpp_data.mean():.6f}")

    if cpp_data.size != embed_np.size:
        print(f"SIZE MISMATCH: C++={cpp_data.size} vs Python={embed_np.size}")
    else:
        diff = np.abs(cpp_data - embed_np)
        print(f"Max abs diff: {diff.max():.6f}")
        print(f"Mean abs diff: {diff.mean():.6f}")
        
        # Check per-position (first 22 real tokens vs rest)
        embed_2d = embed_np.reshape(512, -1)
        cpp_2d = cpp_data.reshape(512, -1)
        
        for pos in [0, 10, 21, 22, 100, 511]:
            py_norm = np.linalg.norm(embed_2d[pos])
            cpp_norm = np.linalg.norm(cpp_2d[pos])
            d = np.linalg.norm(embed_2d[pos] - cpp_2d[pos])
            cos = np.dot(embed_2d[pos], cpp_2d[pos]) / (py_norm * cpp_norm + 1e-8)
            print(f"  pos={pos:3d}: py_norm={py_norm:.2f} cpp_norm={cpp_norm:.2f} diff_norm={d:.4f} cos={cos:.6f}")
except FileNotFoundError:
    print("\ntext_embed_cpp.bin not found. Run the C++ pipeline first.")
