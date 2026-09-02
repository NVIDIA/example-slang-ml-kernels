# Features

An overview of the kernels, data types, weight loading support, and source layout of MLKL.

## Supported Kernels

### Linear Algebra

| Kernel | Description |
|--------|-------------|
| **LinearKernel** | Fully-connected layer: `Out = In @ W^T + Bias`. Supports tiled matrix multiplication with configurable tile sizes. Input: `[Batch, InDim]`, Output: `[Batch, OutDim]`. |
| **BatchGemmKernel** | Batched matrix multiplication: `alpha * A[i] @ B[i] + beta * C[i]`. Supports transpose flags for A and B. Input: `[Batch, M, K]` and `[Batch, K, N]`, Output: `[Batch, M, N]`. |

### Convolution

| Kernel | Description |
|--------|-------------|
| **Conv2DKernel** | 2D convolution with configurable kernel size, stride, and padding. Supports BatchNorm fusion. Layout: NHWC `[Batch, Height, Width, Channels]`. |
| **TransposedConv2DKernel** | Transposed 2D convolution (deconvolution) for upsampling. Layout: NHWC `[Batch, Height, Width, Channels]`. |

### Normalization

| Kernel | Description |
|--------|-------------|
| **GroupNormKernel** | Group Normalization for NHWC tensors. Normalizes across `(H, W, C/G)` for each `(batch, group)`, then applies learnable scale (gamma) and bias (beta). |
| **LayerNormKernel** | Layer Normalization. Normalizes across the last dimension (features) for each row, with learnable gamma and beta. Input: `[NumRows, NumFeatures]`. |
| **RMSNormKernel** | Root Mean Square Normalization (used in LLaMA, Gemma, Mistral). Normalizes by RMS without mean subtraction. Only gamma parameter (no beta). Input: `[NumRows, NumFeatures]`. |
| **SoftmaxKernel** | Row-wise softmax. Input: `[Rows, Cols]`, Output: `[Rows, Cols]` where each row sums to 1.0. |

### Attention

| Kernel | Description |
|--------|-------------|
| **FlashAttentionKernel** | Flash Attention 2 implementation: `softmax(Q @ K^T / sqrt(d)) @ V`. Memory-efficient with O(1) memory overhead. Supports fused input/output permutations. Input: `[B, H, S, D]` (planar layout). |
| **CrossAttentionKernel** | Complete cross-attention module with Q/K/V projections, Flash Attention core, and output projection with residual connection. |

### Tensor Operations

| Kernel | Description |
|--------|-------------|
| **ElementwiseKernel** | Fused elementwise operations via expression tree composition. Supports activations (ReLU, Sigmoid, Tanh, SiLU, GELU), arithmetic (+, -, *, /), and composites (clamp, lerp, leakyRelu). |

All kernels support prologue and epilogue fusion via the expression API. See [Kernel Fusion](kernel-fusion.md) for details.

## Data Types

All kernels support input/output and weights of different precisions:

| Type | Description |
|------|-------------|
| **Float32** | Single precision (default) |
| **Float16** | Half precision for memory efficiency |
| **BFloat16** | 16-bit brain-float — same dynamic range as float32, fewer mantissa bits |
| **Int32** | Integer operations where applicable |
| **FloatE4M3** | 8-bit floating point (4-bit exponent, 3-bit mantissa) |
| **FloatE5M2** | 8-bit floating point (5-bit exponent, 2-bit mantissa) |

## Model Weight Loading

### SafeTensors Support

The library includes a `WeightFile` class (via the public `mlkl.h` API) for loading model weights directly from the [SafeTensors](https://github.com/huggingface/safetensors) format, the standard format used by Hugging Face models.

```cpp
auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors,
                                       "model.safetensors");

// Load weights directly into kernel buffers with automatic type conversion
conv.loadTorchParams(weights, "conv1");
linear.loadTorchParams(weights, "fc");
groupNorm.loadTorchParams(weights, "norm");
```

**Features:**
- **Zero-copy file access** via memory mapping (no large allocations)
- **Automatic type conversion** from source dtype (F16/BF16/F32) to kernel's element type
- **Dimension permutation** for weight layout transformations (e.g., PyTorch OIHW to engine IHWO)
- **Cross-platform** support (Windows, Linux, macOS)

**Supported dtypes:** F32, F16, BF16, FP8_E4M3, FP8_E5M2, I8, I16, I32, I64, U8, U16, U32, U64, BOOL

## File Structure

- `/src/mlkl.slang` — main Slang module file containing the implementations of various machine learning kernels.
- `/src/kernels.h` — C++ header that provides declarations for the Slang kernels, allowing them to be called from C++ code. The C++ host logic for launching and managing these kernels is built on top of `slang-rhi`, a graphics hardware abstraction layer that tightly integrates the Slang shading language for GPU programming.
- Each kernel implementation is separated into three files in `/src/`:
  - `<kernel-name>.slang` — Slang GPU code
  - `<kernel-name>.h` — C++ declarations
  - `<kernel-name>.cpp` — C++ host logic for launching the kernel
- `/include/mlkl/mlkl.h` — public header-only C++ API (RAII wrappers, builder pattern, expression types).
- `/examples/` — example applications and model implementations:
  - `/examples/stable-diffusion/` — Stable Diffusion 1.5 model (CLIP encoder, UNet, VAE decoder, tokenizer)
  - `/examples/flux-2/` — Flux 2 Klein 4B model (Qwen encoder, flow-matching denoiser, VAE decoder)
  - `/examples/diffusion-cli/` — CLI front-end (`diffusion.exe`)
  - `/examples/diffusion-studio/` — ImGui-based GUI front-end (`diffusion-studio.exe`)
  - `/examples/vae/` — Standalone VAE encoder/decoder utilities
  - `/examples/shared/` — Shared utilities (e.g., DDIM sampler) used across examples
  - `/examples/simple-unet/` — Minimal UNet example for learning and testing
  - `/examples/conditioned-unet/` — Conditioned UNet example
