# Getting Started

This guide walks you through building MLKL from source and writing a simple inference program that loads a model and runs a forward pass with fused activations.

## Prerequisites

- A GPU with Vulkan support
- CMake 3.20+
- A C++17 compiler (MSVC, GCC, or Clang)
- Python 3 (only needed for downloading model weights)

## Building the Library

```bash
# Clone the repository
git clone <repo-url>
cd mlkl

# One-time setup — downloads the Slang toolchain and dependencies
setup.bat        # Windows
./setup.sh       # Linux / macOS

# Build the library, unit tests, and example executables
build.bat        # Windows
./build.sh       # Linux / macOS
```

Build outputs land in `build/Release/`.

## Testing Your Build

Run the full test suite:

```bash
# Windows
test.bat

# Linux / macOS
./test.sh
```

This runs unit tests followed by end-to-end tests for Stable Diffusion 1.5 and Flux 2 (both with and without cooperative matrix / tensor core paths). You should see `All tests passed!` for each stage.

**Note:** The Stable Diffusion and Flux 2 end-to-end tests require at least 16 GB of GPU memory.

To run individual test suites:

```bash
# Unit tests only
build/Release/unit-test.exe

# Stable Diffusion end-to-end test
build/Release/diffusion.exe --model sd15 --test

# Flux 2 end-to-end test
build/Release/diffusion.exe --model flux2 --test
```

## Your First Inference: A Fused MLP

The example below demonstrates the core MLKL workflow: creating a context, loading weights, building kernels with fused activations, and running inference. We will construct a simple two-layer MLP where each linear layer has a ReLU activation fused directly into the kernel — no separate activation kernel launch needed.

### 1. Include the Header

MLKL exposes its entire C++ API through a single header-only file:

```cpp
#include <mlkl/mlkl.h>
using namespace mlkl;
```

### 2. Create a Context

The `Context` is the central object. It manages the GPU device, kernels, tensors, and command recording. Constructing one creates a Vulkan device internally.

```cpp
mlkl::Context ctx;
```

### 3. Load Weights

Model weights in [SafeTensors](https://github.com/huggingface/safetensors) format can be loaded with zero-copy memory mapping:

```cpp
auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors,
                                       "my_mlp.safetensors");
```

### 4. Build Kernels with Fused Activations

Use the builder pattern to create linear kernels. The `.outputExpr()` call fuses a ReLU activation into the kernel epilogue — it executes inside the same GPU dispatch with no intermediate buffer.

```cpp
// First layer: Linear (784 → 256) + ReLU
auto layer1 = ctx.linear(ElementType::Float16, ElementType::Float16)
                  .outputExpr(relu(ctx.exprKernelOutput()))
                  .build();

// Second layer: Linear (256 → 10), no activation
auto layer2 = ctx.linear(ElementType::Float16, ElementType::Float16)
                  .build();
```

### 5. Load Parameters

`loadTorchParams` auto-discovers weight and bias tensors using PyTorch naming conventions (e.g. `layers.0.weight`, `layers.0.bias`):

```cpp
layer1.loadTorchParams(weights, "layers.0");
layer2.loadTorchParams(weights, "layers.1");
```

### 6. Prepare Input Data

Create a persistent GPU tensor for the input and allocate scratch memory for intermediate results:

```cpp
// Upload input data (batch=1, features=784) to the GPU
std::vector<float> inputData(784, 0.0f);
// ... fill inputData with your values ...
auto inputTensor = ctx.createTensorFromFloat(
    ElementType::Float16, Shape(1, 784), inputData.data(), inputData.size());

// Scratch scope: intermediate tensors are freed when `scope` goes out of scope
Context::ScratchScope scope(ctx);
auto hidden = ctx.allocScratchTensor(ElementType::Float16, Shape(1, 256));
auto output = ctx.allocScratchTensor(ElementType::Float16, Shape(1, 10));
```

### 7. Queue and Execute

Record kernel dispatches into a `Task`, then submit the command buffer to the GPU:

```cpp
auto task = ctx.createTask();

// Layer 1: linear + fused ReLU
layer1.queueExecute(task, hidden, inputTensor.getView());

// Layer 2: linear (no activation)
layer2.queueExecute(task, output, hidden);

// Submit to GPU and wait for completion
task.execute();
```

### 8. Read Results

Read the output tensor back to the CPU as float32:

```cpp
std::vector<float> result = ctx.readTensorAsFloat(output);
for (int i = 0; i < 10; i++)
    printf("output[%d] = %f\n", i, result[i]);
```

### Putting It All Together

```cpp
#include <mlkl/mlkl.h>
#include <cstdio>
#include <vector>

using namespace mlkl;

int main()
{
    // Create context (initializes Vulkan device)
    Context ctx;

    // Load SafeTensors weights
    auto weights = ctx.loadWeightsFromFile(WeightFileType::Safetensors,
                                           "my_mlp.safetensors");

    // Build kernels: linear + fused ReLU for layer 1, plain linear for layer 2
    auto layer1 = ctx.linear(ElementType::Float16, ElementType::Float16)
                      .outputExpr(relu(ctx.exprKernelOutput()))
                      .build();
    auto layer2 = ctx.linear(ElementType::Float16, ElementType::Float16)
                      .build();

    // Load weights from SafeTensors into kernel buffers
    layer1.loadTorchParams(weights, "layers.0");
    layer2.loadTorchParams(weights, "layers.1");

    // Prepare input
    std::vector<float> inputData(784, 1.0f);
    auto inputTensor = ctx.createTensorFromFloat(
        ElementType::Float16, Shape(1, 784), inputData.data(), inputData.size());

    // Allocate scratch for intermediates
    Context::ScratchScope scope(ctx);
    auto hidden = ctx.allocScratchTensor(ElementType::Float16, Shape(1, 256));
    auto output = ctx.allocScratchTensor(ElementType::Float16, Shape(1, 10));

    // Record and execute
    auto task = ctx.createTask();
    layer1.queueExecute(task, hidden, inputTensor.getView());
    layer2.queueExecute(task, output, hidden);
    task.execute();

    // Read back results
    std::vector<float> result = ctx.readTensorAsFloat(output);
    for (int i = 0; i < 10; i++)
        printf("output[%d] = %f\n", i, result[i]);

    return 0;
}
```

## Next Steps

- Learn about all supported kernels and data types in [Features](features.md).
- See how to run the diffusion model examples in [Examples](examples.md).
- Understand the fusion expression system in depth in [Kernel Fusion](kernel-fusion.md).
