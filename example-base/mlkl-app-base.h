// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

// MLKL-original harness utilities: the platform-agnostic surface that the CLI
// and headless examples (and unit-test) need, factored out of the Slang-derived
// example-base.h so those targets carry no dependency on the vendored windowing
// harness. Definitions live in mlkl-app-base.cpp and image-writer.cpp, both
// MLKL-owned. The (Slang-derived) example-base.h includes this header for the
// GUI target until the windowing layer is rewritten (Phase C-platform/windowing).

#include "core/slang-basic.h"
#include "core/slang-io.h"
#include "test-base.h"

#include <cstdint>
#include <cstdio>
#include <slang.h>

#if defined(_WIN32)
// Defined in mlkl-app-base.cpp: mirrors the text to the attached debugger via
// OutputDebugString.
void _Win32OutputDebugString(const char* str);
#endif

// Print a formatted error to stdout, and (on Windows) to the debugger output.
template<typename... TArgs>
inline void reportError(const char* format, TArgs... args)
{
    std::printf(format, args...);
#if defined(_WIN32)
    char buffer[4096];
    std::snprintf(buffer, sizeof(buffer), format, args...);
    _Win32OutputDebugString(buffer);
#endif
}

template<typename... TArgs>
inline void log(const char* format, TArgs... args)
{
    reportError(format, args...);
}

// Dump a Slang diagnostics blob if one was produced; no-op otherwise.
inline void diagnoseIfNeeded(slang::IBlob* diagnosticsBlob)
{
    if (diagnosticsBlob != nullptr)
    {
        reportError("%s", (const char*)diagnosticsBlob->getBufferPointer());
    }
}

// High-resolution timing (definitions in mlkl-app-base.cpp).
int64_t getCurrentTime();
int64_t getTimerFrequency();

// RenderDoc frame-capture hooks; no-ops when RenderDoc is unavailable
// (definitions in mlkl-app-base.cpp).
void renderDocBeginFrame();
void renderDocEndFrame();

// PNG writers (definitions in image-writer.cpp). The float overload maps
// [-1, 1] to [0, 255] per channel.
void writeImagePNG(const char* filename, int width, int height, int numChannels, const void* data);
void writeImagePNG(
    const char* filename,
    int width,
    int height,
    int numChannels,
    const Slang::List<float>& imageData);

// Resolves a resource file by probing a few parent directories, optionally
// under a base subdirectory. Returns the input name unchanged if not found.
struct ExampleResources
{
    Slang::String baseDir;

    explicit ExampleResources(const Slang::String& dir)
        : baseDir(dir)
    {
    }

    Slang::String resolveResource(const char* fileName) const
    {
        static const Slang::List<Slang::String> searchPrefixes{"../", "../../", "../../../"};

        for (const Slang::String& prefix : searchPrefixes)
        {
            Slang::StringBuilder withBaseDir;
            withBaseDir << prefix << "/" << baseDir << "/" << fileName;
            if (Slang::File::exists(withBaseDir.getBuffer()))
                return withBaseDir.toString();

            Slang::StringBuilder withoutBaseDir;
            withoutBaseDir << prefix << "/" << fileName;
            if (Slang::File::exists(withoutBaseDir.getBuffer()))
                return withoutBaseDir.toString();
        }

        return fileName;
    }
};
