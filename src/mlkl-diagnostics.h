// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdio>
#include <slang.h>

// MLKL-owned diagnostics helpers. These are MLKL-original replacements for the
// equivalents that used to be pulled from the (Slang-derived) example-base
// harness header, so the library carries no compile-time dependency on the
// example / windowing scaffolding.

#if defined(_WIN32)
// Defined in example-base/mlkl-app-base.cpp (MLKL-owned): mirrors the text to
// the attached debugger via OutputDebugString.
void _Win32OutputDebugString(const char* str);
#endif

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

inline void diagnoseIfNeeded(slang::IBlob* diagnosticsBlob)
{
    if (diagnosticsBlob != nullptr)
    {
        reportError("%s", (const char*)diagnosticsBlob->getBufferPointer());
    }
}
