// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-platform.h"
#include "imgui.h"
#include "shared/diffusion_model_api.h"
#include "slang-rhi.h"

#include <string>
#include <vector>

// ============================================================================
// Model API function pointers (loaded from DLL)
// ============================================================================

struct ModelApi
{
    void (*getModelInfo)(DiffusionModelInfo* outInfo) = nullptr;
    int (*initModel)(const DiffusionModelDesc* desc, DiffusionModelHandle** outHandle) = nullptr;
    mlkl::IContext* (*getContext)(DiffusionModelHandle* handle) = nullptr;
    int (*getOutputResolution)(DiffusionModelHandle* handle, int* outWidth, int* outHeight) =
        nullptr;
    int (*setOutputResolution)(DiffusionModelHandle* handle, int width, int height) = nullptr;
    int (*runInference)(
        DiffusionModelHandle* handle,
        const DiffusionRunParams* params,
        rhi::IBuffer** outBuffer) = nullptr;
    void (*destroyModel)(DiffusionModelHandle* handle) = nullptr;
    int (*testMain)(int argc, char** argv) = nullptr;
};

// ============================================================================
// Model entry: DLL name + info populated from getModelInfo()
// ============================================================================

struct ModelEntry
{
    const char* dllName = nullptr;
    DiffusionModelInfo info = {};
    bool available = false;
    Slang::SharedLibrary::Handle moduleHandle = nullptr;
    ModelApi api = {};
};

// Per-frame snapshot of worker state, read under lock at the start of each frame.
struct FrameState
{
    std::string statusText;
    std::vector<std::string> progressLines;
    int progressCurrent = 0;
    int progressMax = 0;
    bool isWorking = false;
};

// Mutable UI state passed to drawing functions so they can respond to user input.
struct UiState
{
    // Models
    std::vector<ModelEntry>* models = nullptr;
    int selectedModelIndex = -1;
    int selectedResolutionIndex = 0;
    int selectedPrecisionIndex = 0;

    // Generation settings
    int seed = 42;
    int steps = 4;
    float guidanceScale = 0.0f;
    std::string* prompt = nullptr;
    int samplePromptIndex = 0;

    // Image prompt
    bool modelSupportsImagePrompt = false; // from DiffusionModelInfo
    bool imagePromptEnabled = false;       // checkbox state
    rhi::ITextureView* refImageTextureView = nullptr; // preview texture (RGBA8)
    int refImageWidth = 0;
    int refImageHeight = 0;

    // Output image
    rhi::ITextureView* outputTextureView = nullptr;
    int outputWidth = 0;
    int outputHeight = 0;
    bool hasImageData = false; // true if m_lastImageData is non-empty

    // Actions (set by UI functions, read by app)
    bool wantGenerate = false;
    bool wantSave = false;
    bool wantCancel = false;
    bool wantLoadRefImage = false;
    bool wantPasteRefImage = false;
    bool wantCopyOutputToRef = false;
    bool wantClearRefImage = false;
    bool wantCopyToClipboard = false;
};

// Draw the left control panel (model selector, resolution, steps, CFG, seed, prompt, buttons).
void drawControlPanel(UiState& ui, float uiScale, float panelWidth, float statusBarHeight);

// Draw the image preview area with optional progress overlay.
void drawImagePreview(UiState& ui, const FrameState& frame, float uiScale, float statusBarHeight);

// Draw the status bar at the bottom (spinner, status text, cancel button).
void drawStatusBar(UiState& ui, const FrameState& frame, float uiScale);
