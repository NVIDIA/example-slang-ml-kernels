# Flux 2 Workarounds (MLKL Kernel Gaps)

This file records the current Flux 2 denoiser workarounds that exist due to missing or incomplete MLKL kernel support.
Each item lists the gap, the workaround used, and where it shows up in the code.

## Workarounds list

1) Fused weight partitioning for `ParallelLinearKernel`
   - Gap: No direct path to load fused weights and partition them on GPU.
   - Workaround: Slice fused weights on CPU, upload per-partition, and `blit` into a packed tensor.
   - Layout: Safetensors store linear weights as `[Out, In]` (PyTorch layout). MLKL stores weights on GPU as
     transposed `[In, Out_total]` where `Out_total = outputVectorLength * numPartitions`.
   - Impact: Extra CPU work + multiple GPU blits.
   - Location: `examples/flux-2/flux-denoiser.cpp` (helper `loadParallelWeights*` and `loadSingleBlockLinear1`).

2) Joint attention over text + image tokens
   - Gap: FlashAttention has no "joint" input path (concatenate Q/K/V inside kernel).
   - Workaround: Allocate Q/K/V combined buffers and manually `blit` the text and image segments; split outputs after attention.
   - Impact: Extra buffer allocations and several `blit` copies per block.
   - Location: `examples/flux-2/flux-denoiser.cpp` (double-stream attention path).

3) Mixed-axis RoPE (text 1D + image 2D)
   - Gap: RoPE kernel does not natively handle mixed 1D/2D sequences in a single call.
   - Workaround: Split Q/K into text and image ranges, run RoPE twice, then reassemble with `blit`.
   - Impact: Extra allocations and `blit` traffic for every block.
   - Location: `examples/flux-2/flux-denoiser.cpp` (single-stream attention path).

4) LayerNorm without affine parameters
   - Gap: No "no-affine" option in `LayerNormKernel`.
   - Workaround: Allocate gamma=1 and beta=0 buffers and bind them as if affine were enabled.
   - Impact: Extra persistent buffers and setup for each norm instance.
   - Location: `examples/flux-2/flux-denoiser.cpp` (`initLayerNormNoAffine` helper).

5) Flux2 timestep embedding (sin/cos) on GPU
   - Gap: No GPU kernel matching Flux2's timestep embedding + projection flow.
   - Workaround: Compute sin/cos embedding on CPU, upload to GPU, then run the linear layers.
   - Impact: CPU work + CPU→GPU transfer every call.
   - Location: `examples/flux-2/flux-denoiser.cpp` (time embedding setup in `queueExecute`).

6) Fused "attn + MLP concat + proj" (single-stream blocks)
   - Gap: No kernel that takes attention output + MLP output and projects in one pass.
   - Workaround: Concatenate with `blit` into a temporary buffer, then run a standard linear projection.
   - Impact: Extra allocation and `blit` copies.
   - Location: `examples/flux-2/flux-denoiser.cpp` (single-stream block projection).
