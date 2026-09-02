# Flux 2 Klein — MLKL Implementation

A complete text-to-image pipeline for the [Flux 2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) model, running entirely on GPU via MLKL's Slang compute kernels.

## Get Started

### Prerequisites

- Windows 10/11 with a Vulkan-capable GPU (tested on RTX 4090)
- Visual Studio 2022 (C++20)
- CMake 3.20+
- Python 3.11+ with `huggingface_hub` and `safetensors` (for downloading Flux 2 weights)

### 1. Clone and set up submodules

```bash
git clone <repo-url>
cd mlkl
setup.bat          # Windows
# or: ./setup.sh   # Linux/macOS
```

### 2. Download model weights

```bash
pip install huggingface_hub safetensors
python download_models.py --flux2-only
```

This downloads Flux 2 model weights (no PyTorch required):
- Flux 2 Klein 4B transformer weights (FP8 quantized)
- Qwen3 text encoder weights
- Flux 2 VAE decoder weights
- Tokenizer vocabulary

It also patches the FP8 weights to fix the final AdaLN layer mismatch.

To run unit tests, additionally generate reference data (requires PyTorch):
```bash
pip install torch diffusers transformers tokenizers
python generate_references.py
```

### 3. Build

```bash
cmake -S . -B build
cmake --build build --config Release
```

This produces:
- `build/Release/diffusion.exe` — CLI tool
- `build/Release/diffusion-studio.exe` — GUI application
- `build/Release/flux-2.dll` — Model library

### 4. Generate an image

**CLI:**
```bash
# 512x512 (fast, ~2s)
diffusion.exe --model flux2 --gen "a crystal ball on a sandy beach at sunset" --steps 4

# 1024x1024 (~7s)
diffusion.exe --model flux2 --gen "a crystal ball on a sandy beach at sunset" --steps 4 --width 1024 --height 1024

# With profiling
diffusion.exe --model flux2 --gen "prompt" --steps 4 --profile --warmup-runs 1
```

**GUI (Diffusion Studio):**
```bash
diffusion-studio.exe
```
Select "Flux 2 Klein (FP8)" from the Model dropdown, type a prompt, and click Generate.

### 5. Run tests

```bash
diffusion.exe --model flux2 --test
```

---

## Architecture Overview

Flux 2 Klein is a flow-matching diffusion transformer (MMDiT) that generates images from text prompts. The pipeline consists of five stages:

```
Prompt → [Tokenizer] → [Qwen3 Encoder] → text embeddings
                                              ↓
Gaussian noise → [Denoiser (4 Euler steps)] → denoised latent
                                              ↓
                  [BN Denormalize] → [Unpatchify] → [VAE Decoder] → RGB Image
```

### Key parameters (Klein 4B)

| Parameter | Value |
|-----------|-------|
| Latent channels | 32 (packed to 128 via 2x2 patches) |
| Transformer blocks | 5 double-stream + 20 single-stream |
| Attention heads | 24 (head dim = 128) |
| Inner dimension | 3072 |
| Text encoder | Qwen3 (36 layers, hidden=2560) |
| Joint attention dim | 7680 (3 × 2560, from encoder layers 8, 17, 26) |
| RoPE | 4-axis (T, H, W, L), theta=2000, dims=[32,32,32,32] |
| VAE | 32 latent channels → 8× spatial upsample → RGB |
| Precision | FP8 (E4M3) weights, BFloat16 activations |
| Default steps | 4 (distilled model) |

---

## Component Details

### Tokenizer

**Class:** `QwenTokenizer` ([`qwen-tokenizer.h`](qwen-tokenizer.h))

Byte-level BPE tokenizer compatible with Qwen2TokenizerFast. Loads `tokenizer.json` and `tokenizer_config.json`.

```cpp
QwenTokenizer tokenizer;
tokenizer.load(tokenizerJsonPath, tokenizerConfigPath);

// Format prompt with Qwen chat template
List<QwenTokenizer::ChatMessage> messages;
messages.add({"user", prompt});
String formatted = tokenizer.formatChat(messages, true);

// Encode to token IDs
List<int> tokens = tokenizer.encode(formatted, false, 512);
```

The chat template wraps the user prompt as:
```
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
```

### Qwen3 Text Encoder

**Class:** `Qwen3Encoder` ([`qwen-encoder.h`](qwen-encoder.h) / [`qwen-encoder.cpp`](qwen-encoder.cpp))

A 36-layer causal transformer that produces text embeddings. For Flux 2, we capture hidden states from 3 intermediate layers (8, 17, 26 — 0-based) and concatenate them to form a 7680-dimensional text embedding:

```
hidden_states[8]  → [B, seqLen, 2560]  ─┐
hidden_states[17] → [B, seqLen, 2560]  ─┤→ concat → [B, seqLen, 7680]
hidden_states[26] → [B, seqLen, 2560]  ─┘
```

Only 27 of the 36 layers are loaded (the remaining 9 are unused). The encoder runs the full 512-token padded sequence with causal attention (via FlashAttention with `isCausal=true`).

**Key implementation details:**
- Uses `Qwen3HiddenStateCapture` to capture intermediate hidden states during the forward pass
- The captured tensors are blitted into slices of the final `[1, 512, 7680]` text embedding tensor
- Weights loaded from SafeTensors shards in `text_encoder/`

### Denoiser (Flux2 Transformer)

**Classes:** `Flux2Denoiser`, `Flux2DoubleBlock`, `Flux2SingleBlock`, `Flux2JointAttention` ([`flux-denoiser.h`](flux-denoiser.h) / [`flux-denoiser.cpp`](flux-denoiser.cpp))

The core MMDiT (Multi-Modal Diffusion Transformer) that predicts the velocity field for flow matching. Architecture:

```
img_input [B, seqLen, 128] → imgIn linear → [B, seqLen, 3072]
txt_input [B, 512, 7680]   → txtIn linear → [B, 512, 3072]
timestep (scalar)           → sinusoidal embed → time_in MLP → temb [B, 3072]

For each double block (×5):
  ├─ Modulate img/txt with temb (shift, scale, gate)
  ├─ Joint attention (img+txt concatenated Q/K/V)
  │   ├─ QK Norm (RMSNorm per head)
  │   ├─ Multi-axis RoPE (4-axis: T, H, W, L)
  │   └─ FlashAttention
  ├─ SwiGLU MLP on img stream
  └─ SwiGLU MLP on txt stream

Concatenate txt + img → combined [B, totalSeq, 3072]

For each single block (×20):
  ├─ Modulate combined with temb
  ├─ Parallel attention + SwiGLU MLP
  │   ├─ Fused QKV + MLP input projection
  │   ├─ QK Norm + RoPE
  │   ├─ FlashAttention
  │   └─ SwiGLU activation on MLP branch
  └─ Fused attention + MLP output projection

Final: AdaLayerNorm → linear → output [B, seqLen, 128]
```

**Key implementation details:**
- `Flux2SharedKernels` — elementwise kernels shared across blocks (modulation, gate-add, SwiGLU)
- `Flux2JointAttention` — encapsulates FlashAttention with RoPE, shared by all double blocks
- RoPE writes directly into combined Q/K tensors via `Context::sinkOffset()`, eliminating intermediate blits
- FP8 weights with per-tensor input/weight/output scales
- Timestep embedding computed on GPU via `Context::sinusoidalEmbedding()` kernel builder

### Flow Matching Stepper

**Implemented in:** `Flux2ImageGenerator::generateImage` ([`flux-image-generator.cpp`](flux-image-generator.cpp))

Euler discrete scheduler with resolution-dependent sigma shifting:

```cpp
// Compute empirical mu based on image sequence length
mu = compute_empirical_mu(seqLen, steps);

// Apply exponential time shift to linear sigmas
sigma_shifted = exp(mu) / (exp(mu) + (1/sigma_linear - 1))

// Euler step: x_{i+1} = x_i + (sigma_next - sigma) * v_theta(x_i, sigma_i)
```

For 4 steps at 512×512 (mu ≈ 2.03), the shifted sigmas are approximately:
```
[1.000, 0.958, 0.884, 0.717, 0.000]
```

The schedule concentrates steps at higher noise levels, with the final step covering the largest sigma range.

### VAE Decoder

**Class:** `VAEDecoder` ([`examples/vae/vae-decoder.h`](../vae/vae-decoder.h) / [`examples/vae/vae-decoder.cpp`](../vae/vae-decoder.cpp))

Shared between Stable Diffusion 1.5 and Flux 2 via `VAEDecoderConfig`. The Flux 2 configuration uses `latentChannels=32` and `BFloat16` element type.

```
latent [B, 64, 64, 32] NHWC
  → post_quant_conv (1×1, 32→32)
  → conv_in (3×3, 32→512)
  → mid_block: ResNet → Self-Attention → ResNet
  → up_block_0: 3×ResNet (512→512), upsample 2×
  → up_block_1: 3×ResNet (512→512), upsample 2×
  → up_block_2: 3×ResNet (512→256), upsample 2×
  → up_block_3: 3×ResNet (256→128), no upsample
  → GroupNorm → SiLU → conv_out (3×3, 128→3)
  → output [B, 512, 512, 3] NHWC
```

**Flux 2-specific:** Before VAE decode, a BatchNorm denormalization is applied to the denoised latent:
```
latent = latent * bn_std + bn_mean
```
where `bn_std = sqrt(bn.running_var + eps)` and `bn_mean = bn.running_mean` from the VAE weights.

### Latent Packing / Unpacking

The transformer operates on packed latents where 2×2 spatial patches are flattened into the channel dimension:

```
Pack:   [B, 32, H, W] → patchify → [B, 128, H/2, W/2] → flatten → [B, (H/2)*(W/2), 128]
Unpack: [B, seqLen, 128] → reshape [B, H/2, W/2, 32, 2, 2] → permute [B, H, W, 32] NHWC
```

The unpacking is implemented as a rank-6 blit with permutation `[0, 1, 4, 2, 5, 3]`.

---

## File Structure

```
examples/flux-2/
├── flux-image-generator.h/cpp  — Full pipeline: tokenize → encode → denoise → VAE
├── flux-denoiser.h/cpp         — MMDiT transformer (double + single stream blocks)
├── flux-denoiser-test.h/cpp    — Denoiser unit tests
├── flux-vae-test.cpp           — VAE decoder unit test
├── flux-model-resource.h       — Model file paths
├── qwen-encoder.h/cpp          — Qwen3 text encoder
├── qwen-encoder-test.h/cpp     — Encoder unit tests
├── qwen-tokenizer.h/cpp        — Byte-level BPE tokenizer
├── tokenizer-test.h/cpp        — Tokenizer unit tests
├── main.cpp                    — DLL API exports + test runner
└── README.md                   — This file

examples/vae/
├── vae-decoder.h/cpp           — Shared VAE decoder (SD 1.5 + Flux 2)

shared/
└── diffusion_model_api.h       — C API for model DLLs

tools/
├── flux2_fp8_reference.py      — Python reference for denoiser tests
├── flux2_vae_reference.py      — Python reference for VAE tests
├── flux2_generate_image.py     — Python image generation (for comparison)
└── bench_flux2_diffusers.py    — Diffusers pipeline benchmark
```
