# Kernel Fusion

## Philosophy

Kernel fusion in MLKL is **explicitly controlled by the user**. Rather than relying on compiler magic or runtime JIT compilation, users specify exactly what operations should be fused into the prologue and epilogue of each "big kernel" (convolution, linear, attention, etc.).

This is achieved through two complementary mechanisms:
- **`Expr` (IExpr)** — Defines input transformations (prologue) that run before the main kernel computation
- **`SinkExpr` (ISink)** — Defines output transformations (epilogue) that run after the main kernel computation

**Key benefit**: All fusion is specified in **100% C++** — you never need to write or modify GPU shader code.

## How It Works

When you create a kernel, you can optionally provide `Expr` and `SinkExpr` arguments via the builder API to define fused operations:

```cpp
// Without fusion: just a convolution
auto conv = ctx.conv2d(elementType, inCh, outCh).kernel(kernelSize).stride(stride).build();

// With epilogue fusion: convolution + ReLU in a single kernel launch
auto convRelu = ctx.conv2d(elementType, inCh, outCh).kernel(kernelSize).stride(stride)
    .outputExpr(relu(ctx.exprKernelOutput())).build();

// With prologue fusion: SiLU into convolution input
auto convSilu = ctx.conv2d(elementType, inCh, outCh).kernel(3).stride(1).padding(1)
    .inputExpr(silu(ctx.exprBuffer(0))).build();

// With both: SiLU input + residual add output
auto convFused = ctx.conv2d(elementType, inCh, outCh).kernel(3).stride(1).padding(1)
    .inputExpr(silu(ctx.exprBuffer(0)))
    .outputExpr(ctx.exprKernelOutput() + ctx.exprBuffer(1))
    .build();
```

The fused operations execute within the same GPU kernel launch — no intermediate buffers, no extra memory traffic.

## Expression Types

### Input Expressions (`Expr`)

These define how data flows into the kernel:

| Expression | Description |
|------------|-------------|
| `ctx.exprBuffer(index)` | Reference to input tensor at `index` in the `inputs` array passed to `queueExecute` |
| `ctx.exprConstant(v)` | Static compile-time constant value |
| `ctx.exprUniformConstant(index)` | Runtime scalar at `index` in the `uniformConstants` array passed to `queueExecute` |
| `ctx.exprKernelOutput()` | The raw output of the kernel (for epilogue fusion) |

### Tensor Operations

| Expression | Description |
|------------|-------------|
| `permute(expr, dims)` | Reorder dimensions (e.g., NHWC to NCHW) |
| `transpose(expr, d0, d1)` | Swap two dimensions |
| `broadcast(expr, shapeOf)` | Broadcast to match another tensor's shape |
| `gather(table, indices)` | Index into a lookup table |
| `concat(left, right, axis)` | Concatenate along an axis |
| `upsample(expr, factor)` | Spatial upsampling (nearest-neighbor) |
| `upsample2x(expr)` | Convenience for 2x nearest-neighbor upsampling |

### Math Operations

| Expression | Description |
|------------|-------------|
| `expr + expr`, `expr - expr` | Addition, subtraction |
| `expr * expr`, `expr / expr` | Multiplication, division |
| `-expr` | Negation |
| `min(a, b)`, `max(a, b)` | Element-wise min/max |
| `exp(x)`, `log(x)` | Exponential, natural log |
| `sin(x)`, `cos(x)` | Trigonometric functions |
| `sqrt(x)`, `rsqrt(x)` | Square root, reciprocal square root |
| `pow(base, exp)` | Power function |
| `abs(x)` | Absolute value |
| `floor(x)`, `ceil(x)` | Rounding functions |

### Activation Functions

| Expression | Description |
|------------|-------------|
| `relu(x)` | ReLU: `max(0, x)` |
| `sigmoid(x)` | Sigmoid: `1 / (1 + exp(-x))` |
| `tanh(x)` | Hyperbolic tangent |
| `silu(x)` | SiLU/Swish: `x * sigmoid(x)` |
| `gelu(x)` | GELU: `0.5 * x * (1 + erf(x / sqrt(2)))` |
| `leakyRelu(x, alpha)` | Leaky ReLU: `max(x, x * alpha)` |
| `clamp(x, min, max)` | Clamp to range |
| `lerp(a, b, t)` | Linear interpolation |

### Output Sink Expressions (`SinkExpr`)

These define how data is written to the output buffer:

| Expression | Description |
|------------|-------------|
| `ctx.sinkBuffer()` | Write directly to output buffer |
| `ctx.sinkPermute(ctx.sinkBuffer(), dims, rank)` | Permute dimensions on write |

## ElementwiseKernel

For purely elementwise operations without a "big kernel" core, use `ElementwiseKernel`:

```cpp
// Create a fused elementwise operation
Expr x = ctx.exprBuffer(0);
Expr result = silu(x * 0.5f + x);  // Custom activation
auto kernel = ctx.elementwise(elementType, result).build();

// Execute
kernel.queueExecute(task, output, {input});
```

Multiple inputs are supported:

```cpp
Expr a = ctx.exprBuffer(0);  // inputs[0]
Expr b = ctx.exprBuffer(1);  // inputs[1]
Expr result = a * b + sqrt(abs(a - b));
auto kernel = ctx.elementwise(elementType, result).build();

// Execute with multiple inputs
kernel.queueExecute(task, output, {tensorA, tensorB});
```

## Real-World Example: Flash Attention with Fused Permutations

Flash Attention expects planar layout `[B, H, S, D]` but your data might be in interleaved format `[B, S, H, D]`. Instead of launching separate permutation kernels, fuse the permutations:

```cpp
// Output sink: permute planar -> interleaved on write
SinkExpr sink = permute(ctx.sinkBuffer(), {0, 2, 1, 3});  // [B,H,S,D] -> [B,S,H,D]

auto attn = ctx.flashAttention(elementType, headDim, numHeads)
    .sinkExpr(sink)
    .build();

// At runtime, Q/K/V are passed as inputs to queueExecute
attn.queueExecute(task, output, {q, k, v});
```

This executes the permutations "for free" within the attention kernel — no extra memory bandwidth.
