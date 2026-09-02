# Examples

MLKL ships with complete implementations of two text-to-image diffusion models plus two front-end tools for running them. This page covers how to build and use these tools, describes the included models, and briefly introduces the smaller learning examples.

## Architecture

Each diffusion model is compiled as a shared library (DLL / .so) that exports a standard C ABI defined in `shared/diffusion_model_api.h`. Two front-end executables load these model DLLs at runtime:

- **`diffusion.exe`** — command-line driver
- **`diffusion-studio.exe`** — interactive ImGui-based GUI

This plugin design means new models can be added by implementing the same C API — both front-ends will load them without changes.

## Building

After following the [Getting Started](getting-started.md) build steps, the following executables are produced in `build/Release/`:

| Executable | Description |
|------------|-------------|
| `diffusion.exe` | CLI image generator |
| `diffusion-studio.exe` | GUI image generator |
| `stable-diffusion.dll` | Stable Diffusion 1.5 model |
| `flux-2.dll` | Flux 2 Klein 4B model |

## Downloading Model Weights

Model weights must be downloaded before running any diffusion example:

```bash
# Install Python dependencies
pip install huggingface_hub safetensors torch diffusers transformers

# Download all model weights (Stable Diffusion 1.5 + Flux 2)
python download_models.py

# Or Flux 2 only (no torch needed)
python download_models.py --flux2-only
```

## Diffusion Models

### Stable Diffusion 1.5

Classic latent diffusion with a CLIP ViT-L/14 text encoder, UNet denoiser, and VAE decoder. Generates 512x512 images using DDIM sampling (default 30 steps).

The implementation demonstrates MLKL's IExpr kernel fusion system extensively — fusing activations, residual adds, and permutations into convolution and attention kernels to reduce kernel launches by roughly 50%.

See [`examples/stable-diffusion/readme.md`](../examples/stable-diffusion/readme.md) for a detailed architecture walkthrough and fusion breakdown.

### Flux 2 Klein 4B

A flow-matching diffusion transformer (MMDiT) with:
- Qwen3 text encoder (36 layers, joint attention capturing layers 8, 17, 26)
- FP8 quantized transformer (5 double-stream + 20 single-stream blocks)
- VAE decoder (32 latent channels, BFloat16)

Generates 512x512 or 1024x1024 images with 4 Euler steps (distilled model).

See [`examples/flux-2/README.md`](../examples/flux-2/README.md) for setup details and architecture notes.

---

## diffusion.exe (CLI)

`diffusion.exe` is the command-line tool for generating images. It dynamically loads a model DLL, runs inference, and writes the output as a PNG file.

### Basic Usage

```bash
# Stable Diffusion 1.5 (default model)
diffusion.exe --model sd15 --gen "a beautiful sunset over mountains" --steps 30

# Flux 2 Klein
diffusion.exe --model flux2 --gen "a crystal ball on a sandy beach" --steps 4
```

### All Flags

| Flag | Description | Default |
|------|-------------|---------|
| `--model <name>` | Model to load. `sd15` maps to `stable-diffusion`, `flux2` maps to `flux-2`. You can also pass a DLL name directly. | `sd15` |
| `--gen <prompt>` | Text prompt for image generation. | (none) |
| `-o <path>`, `--output <path>` | Output PNG file path. | `result.png` |
| `--steps <int>` | Number of denoising steps. 0 uses the model default (SD: 30, Flux: 4). | `0` |
| `--seed <int>` | Random seed for reproducible results. | `1377` |
| `--guidance <float>` | Classifier-free guidance scale. 0 uses the model default (SD: 7.5, Flux: 0). | `0` |
| `--precision <mode>` | Weight/execution precision: `fp16`, `fp32`, `bf16`, `fp8`, or `auto`. | `auto` |
| `--width <int>` | Output image width (Flux 2 only). Must be a multiple of 16. | model default |
| `--height <int>` | Output image height (Flux 2 only). Must be a multiple of 16. | model default |
| `--image <path>` | Reference image for image-to-image editing (Flux 2 Klein). Scaled to fit within 1M pixels, rounded to 16px multiples. | (none) |
| `--profile` | Enable GPU kernel profiling. Prints timing after inference. | off |
| `--profile-stages` | Enable per-stage profiling (implies `--profile`). | off |
| `--warmup-runs <int>` | Number of warmup runs before the profiled run (uses 2 steps per warmup). | `0` |
| `--test` | Run the model's built-in test suite instead of generating an image. | off |

### Examples

```bash
# Generate with Stable Diffusion, custom seed and output path
diffusion.exe --model sd15 --gen "a cat sitting on a windowsill" --seed 42 -o cat.png

# Generate with Flux 2 at 1024x1024
diffusion.exe --model flux2 --gen "a crystal ball on a sandy beach" --steps 4 --width 1024 --height 1024

# Profile Flux 2 with a warmup run
diffusion.exe --model flux2 --gen "a forest path" --steps 4 --profile --warmup-runs 1

# Image-to-image editing with Flux 2
diffusion.exe --model flux2 --gen "make it look like a watercolor painting" --image photo.png --steps 4
```

---

## diffusion-studio.exe (GUI)

`diffusion-studio.exe` is an interactive ImGui-based application for text-to-image generation with live preview.

### Features

- **Model selector** — dropdown that auto-discovers available model DLLs in the executable directory
- **Prompt input** — text field with sample prompts
- **Resolution selector** — 512x512 / 1024x1024 (available resolutions depend on the model)
- **Precision selector** — choose from available precision modes per model
- **Generation controls** — seed, step count, guidance scale
- **Real-time image preview** — generated image displays in the window as soon as inference completes
- **Save to PNG** — native file dialog for saving the result
- **Clipboard support** — copy/paste images
- **Image-to-image** — load a reference image for image editing (on supported models)
- **Cancellation** — cancel a running generation at any time

### Usage

1. Build the project (see [Getting Started](getting-started.md)).
2. Download model weights: `python download_models.py`.
3. Run `build/Release/diffusion-studio.exe`.
4. Select a model from the dropdown, enter a prompt, and click **Generate**.

The GUI runs inference on a background worker thread so the UI stays responsive during generation.

---

## Other Examples

The `examples/` directory also contains smaller programs useful for learning and testing:

| Directory | Description |
|-----------|-------------|
| `examples/simple-unet/` | Minimal UNet for unconditional MNIST digit generation (32x32). Includes a PyTorch training script and reference data. |
| `examples/vae/` | Standalone VAE encoder/decoder shared by Stable Diffusion and Flux 2. Configurable for different latent channel counts and precisions. |
| `examples/shared/` | Shared utilities — DDIM sampler and the diffusion model C API header. |

## Adding a New Model

To add a new diffusion model:

1. Create a new DLL project that implements the C API from `shared/diffusion_model_api.h`.
2. Export these functions: `getModelInfo`, `initModel`, `getContext`, `getOutputResolution`, `setOutputResolution`, `runInference`, `destroyModel`, `testMain`.
3. Place the built DLL alongside `diffusion.exe` / `diffusion-studio.exe` — both tools auto-discover model DLLs at runtime.
