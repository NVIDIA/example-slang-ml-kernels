// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-string-util.h"
#include "slang-com-ptr.h"
#include "slang.h"

using Slang::ComPtr;

// Minimal test-harness base for the example programs: detects a test-mode
// command-line flag and can dump per-entry-point shader hashes for golden
// comparison. MLKL-original replacement for the Slang example scaffolding of
// the same name.
class TestBase
{
public:
    // Scans the command line for the test-mode flag. Returns 0.
    int parseOption(int argc, char** argv);

    // Prints the compiled hash of each entry point (across all targets) so
    // test runs can diff shader codegen deterministically.
    void printEntrypointHashes(
        int entryPointCount,
        int targetCount,
        ComPtr<slang::IComponentType>& composedProgram);

    bool isTestMode() const { return m_isTestMode; }

private:
    bool m_isTestMode = false;
    uint64_t m_callIndex = 0;
};
