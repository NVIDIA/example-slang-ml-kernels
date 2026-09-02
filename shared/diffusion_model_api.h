// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef _WIN32
#ifdef DIFFUSION_MODEL_EXPORTS
#define DIFFUSION_MODEL_API __declspec(dllexport)
#else
#define DIFFUSION_MODEL_API __declspec(dllimport)
#endif
#else
#define DIFFUSION_MODEL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
#include "slang-rhi.h"
namespace mlkl
{
class IContext;
}
extern "C"
{
#endif

    // Opaque handle for a loaded diffusion model instance.
    typedef struct DiffusionModelHandle DiffusionModelHandle;

    // Progress callback: called with current step and total steps.
    typedef void (*DiffusionProgressCallback)(int progress, int maxProgress, void* userData);
    // Status callback: called with a human-readable status string.
    typedef void (*DiffusionStatusCallback)(const char* status, void* userData);

    // Cancellation token: set cancelled=1 from any thread to request cancellation.
    typedef struct DiffusionCancellationToken
    {
        volatile int cancelled; // 0 = running, 1 = cancel requested
    } DiffusionCancellationToken;

    // Return codes from runInference.
    typedef enum DiffusionResult
    {
        DiffusionResult_Success = 0,
        DiffusionResult_Error = 1,
        DiffusionResult_Cancelled = 2,
    } DiffusionResult;

    // Precision mode for model weights and execution.
    typedef enum ModelPrecision
    {
        ModelPrecision_Auto = 0, // Model chooses best available precision
        ModelPrecision_Fp32 = 1,
        ModelPrecision_Fp16 = 2,
        ModelPrecision_BF16 = 3,
        ModelPrecision_FP8 = 4,
    } ModelPrecision;

    // Static model metadata returned by getModelInfo().
    // Describes the model's capabilities and defaults without requiring GPU initialization.
    typedef struct DiffusionModelInfo
    {
        // Display name shown in UI (e.g. "Flux 2 Klein").
        const char* displayName;
        // Default output resolution. 0 = no preference.
        int defaultWidth;
        int defaultHeight;
        // Default and maximum number of denoising steps.
        int defaultSteps;
        int maxSteps;
        // Default guidance scale (CFG). 0.0 = unused.
        float defaultGuidanceScale;
        // Default numerical precision.
        ModelPrecision precision;
        // Available resolution options for UI. 0-terminated, up to 4 entries.
        int numResolutionOptions;
        int resolutionOptions[4];
        int defaultResolutionIndex;
        // True if the model supports reference image input for image editing.
        bool supportsImagePrompt;
        // Available precision options for UI, up to 4 entries.
        int numPrecisionOptions;
        ModelPrecision precisionOptions[4];
        int defaultPrecisionIndex;
    } DiffusionModelInfo;

    // Descriptor for initializing a diffusion model.
    typedef struct DiffusionModelDesc
    {
        // MLKL context (required). The model DLL shares this context with the host.
        mlkl::IContext* context;
        // Reserved, must be null.
        void* reserved;
        // Path to the model directory; if null, the model uses its default lookup logic.
        const char* modelsDir;
        // Precision mode for model weights and execution.
        ModelPrecision precision;
        // Output image width. 0 = model default.
        int width;
        // Output image height. 0 = model default.
        int height;
        // Enable scratch allocator leak checks when non-zero.
        int checkScratchLeaks;
        // Break on scratch allocator leak when non-zero.
        int breakOnScratchLeak;
        // Optional progress/status callbacks for reporting init progress to the host.
        DiffusionProgressCallback progressCallback;
        DiffusionStatusCallback statusCallback;
        void* callbackUserData;
    } DiffusionModelDesc;

    // Parameters for a single inference run.
    typedef struct DiffusionRunParams
    {
        // Text prompt to drive generation.
        const char* prompt;
        // Output file path for the generated image (optional, model may ignore).
        const char* outputPath;
        // Random seed used for sampling.
        unsigned int seed;
        // Number of denoising steps to run. 0 = model default.
        int steps;
        // Guidance scale (CFG) used during sampling.
        float guidanceScale;
        // Optional progress/status callbacks for reporting inference progress to the host.
        DiffusionProgressCallback progressCallback;
        DiffusionStatusCallback statusCallback;
        void* callbackUserData;
        // Optional cancellation token. Model checks this after each denoising step.
        DiffusionCancellationToken* cancellationToken;
        // Optional reference image for image editing (Flux2 Klein).
        // Points to RGB float data [H, W, 3] in range [0, 1]. NULL = text-only generation.
        const float* referenceImageData;
        int referenceImageWidth;
        int referenceImageHeight;
    } DiffusionRunParams;

    // Query static model metadata. No GPU init needed.
    DIFFUSION_MODEL_API void getModelInfo(DiffusionModelInfo* outInfo);

    // Initialize a model instance and return a handle.
    DIFFUSION_MODEL_API int initModel(
        const DiffusionModelDesc* desc,
        DiffusionModelHandle** outHandle);

    // Get the IContext owned by the model (public COM interface).
    DIFFUSION_MODEL_API mlkl::IContext* getContext(DiffusionModelHandle* handle);

    // Query the output resolution of the model.
    DIFFUSION_MODEL_API int getOutputResolution(
        DiffusionModelHandle* handle,
        int* outWidth,
        int* outHeight);

    // Reconfigure output resolution for an already initialized model instance.
    // This should only update runtime shape-dependent state and must not reload model weights.
    DIFFUSION_MODEL_API int setOutputResolution(
        DiffusionModelHandle* handle,
        int width,
        int height);

    // Run inference using the provided parameters and return the output buffer.
    DIFFUSION_MODEL_API int runInference(
        DiffusionModelHandle* handle,
        const DiffusionRunParams* params,
        rhi::IBuffer** outBuffer);

    // Destroy a model instance created by initModel.
    DIFFUSION_MODEL_API void destroyModel(DiffusionModelHandle* handle);

    // Run the model's test suite using command-line arguments.
    DIFFUSION_MODEL_API int testMain(int argc, char** argv);

#ifdef __cplusplus
}

// ============================================================================
// C++ helper for progress/status reporting (shared by all model implementations)
// ============================================================================

#include <atomic>
#include <cstdarg>
#include <cstdio>

// C++ wrapper for DiffusionCancellationToken with atomic semantics.
struct CancellationToken
{
    std::atomic<int> cancelled{0};
    void requestCancel() { cancelled.store(1, std::memory_order_release); }
    bool isCancelRequested() const { return cancelled.load(std::memory_order_acquire) != 0; }
    void reset() { cancelled.store(0, std::memory_order_release); }

    // Expose as a C-compatible token (reinterpret the atomic<int> as volatile int).
    DiffusionCancellationToken* asCToken()
    {
        static_assert(sizeof(std::atomic<int>) == sizeof(int), "atomic<int> layout mismatch");
        return reinterpret_cast<DiffusionCancellationToken*>(&cancelled);
    }
};

struct DiffusionCallbacks
{
    DiffusionProgressCallback progressCallback = nullptr;
    DiffusionStatusCallback statusCallback = nullptr;
    void* userData = nullptr;

    void set(DiffusionProgressCallback progress, DiffusionStatusCallback status, void* ud)
    {
        progressCallback = progress;
        statusCallback = status;
        userData = ud;
    }

    void reportStatus(const char* status) const
    {
        if (statusCallback)
            statusCallback(status, userData);
    }

    void reportProgress(int current, int max) const
    {
        if (progressCallback)
            progressCallback(current, max, userData);
    }

    // Formatted status: reportStatusf("Loading %s...", name)
    void reportStatusf(const char* fmt, ...) const
    {
        if (!statusCallback)
            return;
        char buf[256];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        statusCallback(buf, userData);
    }
};

#endif
