// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "test-base.h"

#include <cstring>

#if defined(_WIN32)
// clang-format off
// Include order is significant: windows.h must precede shellapi.h.
#include <windows.h>
#include <shellapi.h>
// clang-format on
#endif

namespace
{
const char* const kTestModeFlag = "--test-mode";
}

int TestBase::parseOption(int argc, char** argv)
{
#if defined(_WIN32)
    // Re-derive argv from the raw command line so the flag is detected even for
    // entry points (e.g. the GUI harness) that do not forward a UTF-8 argv.
    int wideArgc = 0;
    wchar_t** wideArgv = CommandLineToArgvW(GetCommandLineW(), &wideArgc);
    if (wideArgv != nullptr)
    {
        for (int i = 0; i < wideArgc; ++i)
        {
            if (wcscmp(wideArgv[i], L"--test-mode") == 0)
            {
                m_isTestMode = true;
                break;
            }
        }
        LocalFree(wideArgv);
        return 0;
    }
#endif

    for (int i = 0; i < argc; ++i)
    {
        if (argv[i] != nullptr && std::strcmp(argv[i], kTestModeFlag) == 0)
        {
            m_isTestMode = true;
            break;
        }
    }

    return 0;
}

void TestBase::printEntrypointHashes(
    int entryPointCount,
    int targetCount,
    ComPtr<slang::IComponentType>& composedProgram)
{
    for (int targetIndex = 0; targetIndex < targetCount; ++targetIndex)
    {
        for (int entryPointIndex = 0; entryPointIndex < entryPointCount; ++entryPointIndex)
        {
            ComPtr<slang::IBlob> hashBlob;
            composedProgram->getEntryPointHash(entryPointIndex, targetIndex, hashBlob.writeRef());

            Slang::StringBuilder line;
            line << "callIdx: " << m_callIndex << ", entrypoint: " << entryPointIndex
                 << ", target: " << targetIndex << ", hash: ";
            ++m_callIndex;

            const uint8_t* bytes = (const uint8_t*)hashBlob->getBufferPointer();
            const size_t byteCount = hashBlob->getBufferSize();
            for (size_t i = 0; i < byteCount; ++i)
            {
                line << Slang::StringUtil::makeStringWithFormat("%.2X", bytes[i]);
            }

            fprintf(stdout, "%s\n", line.begin());
        }
    }
}
