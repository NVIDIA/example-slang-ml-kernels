# (Unofficial) Slang Machine Learning Kernel Library

A collection of GPU machine learning kernels written in [Slang](https://shader-slang.com/), with a C++ host API for building inference pipelines with explicit kernel fusion. Includes complete Stable Diffusion 1.5 and Flux-2 Klein implementations, plus CLI and GUI tools for text-to-image generation.

![Diffusion Studio](docs/diffusion-studio.jpg)

**Disclaimer**: This work is exploratory, and is not a part of the Slang project. Use at your own risk.

Do not use MLKL in security-sensitive contexts, including web services or other externally exposed services.

## Key Features

- **Slang Kernels for Model Inferencing** — Linear, Conv2D, FlashAttention, GroupNorm, LayerNorm, RMSNorm, Softmax, BatchGemm, and more. See [Features](docs/features.md).
- **Explicit Kernel Fusion** — Fuse activations, residual adds, and permutations into kernel prologues/epilogues using a C++ expression API — no shader code required. See [Kernel Fusion](docs/kernel-fusion.md).
- **Multiple Precisions** — Float32, Float16, BFloat16, and FP8 (E4M3 / E5M2).
- **SafeTensors Weight Loading** — Zero-copy memory-mapped loading with automatic dtype conversion.
- **Diffusion Model Implementations** — Stable Diffusion 1.5 and Flux-2 Klein 4B, runnable via `diffusion.exe` (CLI) or `diffusion-studio.exe` (GUI). See [Examples](docs/examples.md).

## Quick Start

```bash
git clone <repo-url>
cd mlkl

# One-time setup (downloads Slang toolchain and dependencies)
setup.bat        # Windows
./setup.sh       # Linux / macOS

# Build
build.bat        # Windows
./build.sh       # Linux / macOS
```

For a walkthrough of writing your first inference program with MLKL, see the [Getting Started](docs/getting-started.md) guide.

## Diffusion Tools

The repository ships two standalone tools for text-to-image generation:

- **`diffusion.exe`** — command-line driver. Generate images with a single command.
- **`diffusion-studio.exe`** — interactive ImGui-based GUI with live preview, model selection, and PNG export.

```bash
# Download model weights first
python download_models.py

# Stable Diffusion 1.5
diffusion.exe --model sd15 --gen "a beautiful sunset over mountains" --steps 30

# Flux 2 Klein
diffusion.exe --model flux2 --gen "a crystal ball on a sandy beach" --steps 4
```

See [Examples](docs/examples.md) for full usage details, build instructions, and all CLI flags.

## Documentation

- [Getting Started](docs/getting-started.md) — build the library and run your first inference
- [Features](docs/features.md) — supported kernels, data types, weight loading, and project layout
- [Examples](docs/examples.md) — diffusion models, CLI/GUI tools, and other example programs
- [Kernel Fusion](docs/kernel-fusion.md) — design philosophy and the expression-based fusion API
