# Flux 2 denoiser debug log

Purpose: track attempts and outcomes to avoid repeating.

## Status (current)
- Double-block MLP outputs (`double_blocks.0.img_mlp_out`, `double_blocks.0.txt_mlp_out`) still mismatch.
- Single-block inputs (`single_blocks.0.txt_in`) already mismatched, likely propagated from double-block outputs.

## Experiments tried

### MLP activation / split ordering
- Double + single MLP activation switched to GELU (tanh approx) + split order up->gate.
  - Result: significantly worse errors (large regressions).
- Reverted to SiLU with split order gate->up for all MLPs.
  - Result: returned to prior baseline (best so far).
- Tried only double-block split order up->gate (SiLU).
  - Result: worse; reverted back to gate->up.

### FP32 compute in linear kernels
- Single-block `linear1`/`linear2` compute type set to Float32 for BF16/FP16.
  - Result: no meaningful improvement.
- Double-block MLP compute type set to Float32 for BF16/FP16.
  - Result: no meaningful improvement.

### Reference attention path / precision
- Reference attention path (BatchGemm + Softmax + BatchGemm) in C++.
  - Result: removed flash-attn mismatch; attention captures now acceptable.
- Added manual attention in Python + TF32 disabled.
  - Result: improved attention diagnostics; softmax still sensitive, thresholds relaxed.

### RoPE / QKV concat issues
- Implemented 4-axis interleaved RoPE in C++ to match Python.
- Fixed `blit` sourceSize and `preserveOutOfBounds` in QKV concat/splits.
  - Result: QKV/rotary captures now match well.

### Captures added for diagnosis
- Single-block: `combined_in`, `txt_in`, `img_in`, `qkv_mlp_in`, `mlp_hidden`.
- Double-block: `img_mlp_in`, `txt_mlp_in`.
  - Note: ensure these are present in `meta.json` after regen.

### New isolated test
- Added `testFlux2DenoiserSingleProj` to run `single_blocks.0.proj_out` in isolation using
  PyTorch-captured `single_blocks.0.attn_out` and `single_blocks.0.mlp_out` as inputs.
  - Invoked in `--test` mode under "Flux 2 Denoiser Single Proj Test".
- Added `testFlux2DenoiserDoubleMlp` to run `double_blocks.0.{img,txt}_mlp_out` in isolation using
  PyTorch-captured `double_blocks.0.{img,txt}_mlp_in` as inputs.
  - Runs before the main denoiser test under "Flux 2 Denoiser Double MLP Test".
- Added `testFlux2DenoiserDoubleTxtAttn` to run `double_blocks.0.txt_attn_raw` in isolation using
  PyTorch-captured `double_blocks.0.{q,k,v}_combined` as inputs.
  - Runs before the main denoiser test under "Flux 2 Denoiser Double Txt Attn Test".
- Added `testFlux2DenoiserDoubleMod` to compare the modulation params that feed the double-block MLP
  (`double_blocks.0.{img,txt}_mlp_scale/shift`) against PyTorch captures.
  - Runs before the double MLP test under "Flux 2 Denoiser Double Mod Test".

## Next hypotheses
- The mismatch is introduced before single-block (already visible in `single_blocks.0.txt_in`).
- Focus on double-block MLP pipeline or modulation weights feeding `img_out` / `txt_out`.

## New diagnostics
- Added captures for modulation parameters feeding double-block MLP:
  - `double_blocks.0.img_mlp_scale`, `double_blocks.0.img_mlp_shift`
  - `double_blocks.0.txt_mlp_scale`, `double_blocks.0.txt_mlp_shift`
- Added captures for modulation raw outputs and timestep embedding:
  - `temb`, `double_blocks.0.mod_img`, `double_blocks.0.mod_txt`
  - Included in `testFlux2DenoiserDoubleMod` so they are always printed.
- Added captures for timestep embedding intermediates:
  - `time_proj` (raw sinusoidal embedding), `temb1` (first linear output)
  - Included in `testFlux2DenoiserDoubleMod` output.

## Latest run summary
- `testFlux2DenoiserSingleProj` (isolated `single_blocks.0.proj_out`) PASSED.
  - This rules out `proj_out` as the primary failure point.
- Main denoiser test still fails; first clear drift remains:
  - `double_blocks.0.{img,txt}_mlp_out` mismatches (nmse ~0.02–0.09).
  - `single_blocks.0.txt_in` mismatch is large, consistent with propagation from double blocks.

