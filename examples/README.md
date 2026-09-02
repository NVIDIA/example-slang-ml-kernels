# Examples

This folder contains command-line and UI example applications that load model DLLs using a
shared C ABI defined in `shared/diffusion_model_api.h`.

Before running any diffusion examples, download the model weights:
```
python download_models.py
```

## diffusion.exe

`diffusion.exe` is the command-line driver. It dynamically loads a model DLL via
`Slang::SharedLibrary::load()` and calls the standard API functions:

- `initModel(rhi::IDevice*, config, outHandle)`
- `runInference(handle, params, outBuffer)`
- `getOutputResolution(handle, outWidth, outHeight)`
- `destroyModel(handle)`
- `testMain(argc, argv)`

The executable creates a device using the same helper as `InferencingContext`:
`createDefaultDevice(...)`, and it writes the output PNG (the DLL only returns a GPU buffer).

### Usage

```
diffusion.exe -model sd15 --profile --gen "a mountain lake at sunrise" -o result.png
```

Supported flags (current):
- `-model <name>`: model name to load; default `sd15` maps to `stable-diffusion`
- `--profile`, `--profile-stages`
- `--precision fp16|fp32`, `--fp16`, `--fp32`
- `--seed <int>`, `--steps <int>`, `--guidance <float>`
- `--test` (forwards to model DLL `testMain`)

## diffusion-studio.exe

`diffusion-studio.exe` is the UI application. It uses `WindowedAppBase` + ImGui with a custom
Slang RHI renderer. It loads `stable-diffusion` through `Slang::SharedLibrary::load()` and
uses the same C ABI as the CLI. The app reads back the output buffer, converts to RGBA8,
and displays it in the window.

### Usage

1. Build and run `diffusion-studio.exe`.
2. Edit the prompt, select precision, set seed, and click **Generate**.

## Model DLLs

`stable-diffusion.dll` implements the C ABI in `shared/diffusion_model_api.h`.
Future model DLLs should export the same symbols so both `diffusion.exe` and
`diffusion-studio.exe` can load them without changes.
