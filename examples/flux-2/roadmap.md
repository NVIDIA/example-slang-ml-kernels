Flux 2 MLKL Roadmap

Goal
- Add a new self-contained model module `flux-2.dll` that implements
  `shared/diffusion_model_api.h` and runs via `diffusion.exe` and
  `diffusion-studio.exe`.
- Use MLKL kernels only (no external runtime dependencies).
- Use Python only for downloading weights and generating reference data.
- Drive component validation via `testMain` in the DLL.

Non-goals
- No Python or external inference at runtime.
- No dependency on Hugging Face runtime, tokenizers, or GPU kernels.

Step 0: FP8 enablement (required)
- Goal: consume FP8 weights directly, use tensor cores in FP8,
  and keep activations/intermediates in FP16 for the first pass.
- Extend MLKL kernel stack to support FP8 inputs/outputs and accumulation.
- Define allowed compute paths per kernel (FP8 -> FP16/FP32 accum).
- Add unit tests that validate FP8 kernels vs BF16 references.
- Status: linear kernel now support fp8 input and output types.

Step 1: Repo scaffolding for Flux
- Create `examples/flux-2/` module and add CMake target for `flux-2.dll`.
- Implement `initModel/runInference/destroyModel/testMain` in
  `examples/flux-2/main.cpp`, matching `shared/diffusion_model_api.h`.
- Build a minimal `FluxImageGenerator` class (parallel to SD).
- Add a `flux-2` config entry in CLI tooling if needed.

Step 2: Weight download + reference data tooling (Python only)
- Add a Python script to:
  - download Flux2 klein-4B weights (transformer, VAE, text encoder),
  - keep FP8 weights in safetensors for direct loading,
  - export small reference tensors (per-layer) for unit tests.
- Add Python scripts to generate reference outputs for each new kernel.

Step 3: Kernel/primitive gaps (MLKL)
Required primitives for Flux2 blocks:
- RoPE (multi-axis positional embedding)
- QK RMSNorm (RMSNorm applied to Q and K separately)
- AdaLN modulation (shift/scale/gate from time embedding)
- Flow-matching sampler (Euler update schedule)

FP8 support (cross-cutting):
- Extend tensor types to include FP8 formats (e4m3, e5m2 as needed).
- Update kernel inputs/outputs to accept FP8 weights and activations.
- Add FP8 GEMM/linear/attention paths (tensor-core) with FP16/FP32 accum.
- Add type-conversion kernels for FP8 <-> FP16 where required.

Implementation locations:
- `src/rope.h/.cpp` (or a Slang kernel in `src/*.slang`)
- `src/attention-helpers.h/.cpp` (QKNorm, AdaLN helpers)
- `examples/shared/flow-match-sampler.h` (parallel to `ddim-sampler.h`)

Step 4: Text tokenizer + Qwen3-4B encoder (self-contained)
Tokenizer
- Implement Qwen2TokenizerFast-compatible BPE
- Handle special tokens and chat template formatting
- Add unit tests for tokenization roundtrips and special tokens

Encoder (Qwen3-4B)
- Implement decoder-only transformer stack (no LM head or sampling)
- Support RoPE, RMSNorm, attention, MLP, residuals
- Extract hidden states at layers 9/18/27 and concatenate
- Add unit tests comparing hidden states to Python reference

Step 5: Flux2 transformer (image model)
Blocks
- Implement DoubleStreamBlock and SingleStreamBlock
- Wire AdaLN, QKNorm, RoPE, and attention
- Add tests per block and end-to-end on small shapes

Step 6: Flux2 VAE
- Implement AutoencoderKLFlux2 blocks and load weights
- Add unit tests for encoder/decoder on small images

Step 7: Sampler and pipeline
- Implement FlowMatchEulerDiscreteScheduler (as in reference)
- Wire sampler into `FluxImageGenerator`
- Validate with reference outputs for small latent sizes

Step 8: Integration and validation
- Add `testMain` cases for each component:
  - tokenizer
  - text encoder
  - RoPE
  - QKNorm
  - AdaLN
  - transformer blocks
  - VAE
  - sampler
  - full end-to-end pipeline
- Run `diffusion.exe` and `diffusion-studio.exe` with `flux-2.dll`.

Acceptance Criteria
- `flux-2.dll` loads via the shared C API.
- All unit tests pass in `testMain`.
- End-to-end generation matches Python reference within tolerance.
- No runtime dependencies outside MLKL and standard libs.


## TODO - cleanups
- the model download script for flux-2 should be consolidated with the download_models.py in root.