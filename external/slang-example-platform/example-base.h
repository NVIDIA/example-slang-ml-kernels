/*
 * SPDX-FileCopyrightText: Copyright (c) 2016, Carnegie Mellon University and NVIDIA Corporation.
 * SPDX-FileCopyrightText: Copyright (c) 2024, The Khronos Group, Inc.
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */
#pragma once

#include "mlkl-app-base.h"
#include "platform/window.h"
#include "slang-rhi.h"

#define SLANG_STRINGIFY(x) #x
#define SLANG_EXPAND_STRINGIFY(x) SLANG_STRINGIFY(x)

#ifdef _WIN32
#define EXAMPLE_MAIN(innerMain)                                   \
    extern const char* const g_logFileName =                      \
        "log-" SLANG_EXPAND_STRINGIFY(SLANG_EXAMPLE_NAME) ".txt"; \
    PLATFORM_UI_MAIN(innerMain);

#else
#define EXAMPLE_MAIN(innerMain) PLATFORM_UI_MAIN(innerMain)
#endif // _WIN32

static const float kIdentity[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

struct WindowedAppBase : public TestBase
{
protected:
    static const int kSwapchainImageCount = 2;

    Slang::RefPtr<platform::Window> gWindow;
    uint32_t windowWidth;
    uint32_t windowHeight;

    Slang::ComPtr<rhi::IDevice> gDevice;
    Slang::ComPtr<rhi::ICommandQueue> gQueue;
    Slang::ComPtr<rhi::ISurface> gSurface;

    Slang::List<Slang::ComPtr<rhi::ITexture>> gOfflineTextures;

    Slang::Result initializeBase(
        const char* title,
        int width,
        int height,
        rhi::IDevice* device);

    void mainLoop();

    Slang::ComPtr<rhi::ITextureView> createTextureFromFile(
        Slang::String fileName,
        int& textureWidth,
        int& textureHeight);

    void createOfflineTextures();

    virtual void windowSizeChanged();

protected:
    virtual void renderFrame(rhi::ITexture* texture) = 0;

public:
    platform::Window* getWindow() { return gWindow.Ptr(); }
    virtual void finalize() { gQueue->waitOnHost(); }
    void offlineRender();
};
