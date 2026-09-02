// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

// Platform-free harness utilities, split out of example-base.cpp so that headless
// targets (unit-test and the CLI examples) do not link the windowing translation
// unit (WindowedAppBase) and its platform:: dependency. This is the seed of the
// MLKL-owned application harness that will replace the vendored example-base
// scaffolding; only diffusion-studio still depends on the windowing TU.

#include "mlkl-app-base.h"

#include "slang.h"

#include <chrono>

#ifdef _WIN32
#include <windows.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

int64_t getCurrentTime()
{
    return std::chrono::high_resolution_clock::now().time_since_epoch().count();
}

int64_t getTimerFrequency()
{
    return std::chrono::high_resolution_clock::period::den;
}

#ifdef _WIN32
void _Win32OutputDebugString(const char* str)
{
    OutputDebugStringW(Slang::String(str).toWString().begin());
}
#endif

#define ENABLE_RENDERDOC 1

#if ENABLE_RENDERDOC
#include "external/slang-rhi/external/renderdoc/renderdoc_app.h"

static RENDERDOC_API_1_6_0* renderdoc_api = nullptr;
void initializeRenderDoc()
{
    if (renderdoc_api)
        return;

#if SLANG_WINDOWS_FAMILY
    auto module = LoadLibraryW(L"renderdoc.dll");
    if (!module)
    {
        return;
    }

    pRENDERDOC_GetAPI RENDERDOC_GetAPI =
        (pRENDERDOC_GetAPI)GetProcAddress(module, "RENDERDOC_GetAPI");
    int ret = RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_6_0, (void**)&renderdoc_api);
    if (ret != 1 || renderdoc_api == nullptr)
    {
        printf("failed to use renderdoc\n");
        renderdoc_api = nullptr;
        return;
    }
    printf("loaded renderdoc\n");
#endif
}

void renderDocBeginFrame()
{
    initializeRenderDoc();
    if (renderdoc_api)
    {
        renderdoc_api->StartFrameCapture(nullptr, nullptr);
    }
}

void renderDocEndFrame()
{
    if (renderdoc_api)
    {
        renderdoc_api->EndFrameCapture(nullptr, nullptr);
        fgetc(stdin);
    }
}
#else
void initializeRenderDoc() {}
void renderDocBeginFrame() {}
void renderDocEndFrame() {}
#endif
