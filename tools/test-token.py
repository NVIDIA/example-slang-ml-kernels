# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from transformers import Qwen2TokenizerFast

tok = Qwen2TokenizerFast.from_pretrained("models/qwen3/4b/tokenizer")

prompt = "a beautiful crystal ball on a wood table lit by natural sunlight at sunset"

# Method 1: Manual chat formatting (what the Flux2 pipeline does internally)
# The pipeline calls apply_chat_template which formats as:
# <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n
text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
print("Manual template:", repr(text))
ids = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)["input_ids"][0]
non_pad = (ids != tok.pad_token_id).sum().item()
print(f"Tokens ({non_pad} non-pad):", ids[:30].tolist())
print(f"Pad token id: {tok.pad_token_id}")

# Method 2: Try with chat template from Qwen3 base
try:
    from transformers import AutoTokenizer
    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    text3 = tok3.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("\nQwen3 template:", repr(text3))
except Exception as e:
    print(f"\nQwen3 template failed: {e}")
