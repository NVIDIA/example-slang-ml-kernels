// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file dllmain.cpp
/// @brief DLL entry point for the MLKL COM DLL.
///
/// Provides the mlklCreateContext() exported function that creates an
/// IContext backed by the internal InferencingContext engine.
///
/// This file is compiled only as part of the mlkl shared library target
/// (not the static mlkl-impl target). When MLKL_DYNAMIC and MLKL_EXPORT
/// are defined, mlklCreateContext becomes a DLL-exported symbol.

#include "../context-impl.h"
#include "../tensor-impl.h"
#include "../weight-file-impl.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

extern "C" MLKL_API SlangResult mlklCreateContext(const ContextDesc* desc, IContext** outContext)
{
    if (!outContext)
        return SLANG_E_INVALID_ARG;
    *outContext = nullptr;

    try
    {
#if IMMEDIATE_MODE
        printf(
            "WARNING: IMMEDIATE_MODE is enabled (inference-context.h). "
            "This is for debugging only and will result in significantly lower performance.\n\n");
#endif

        size_t poolSize = desc ? desc->scratchPoolSize : (1024ULL * 1024 * 1024);
        bool tensorCore = desc ? desc->useTensorCore : true;

        Slang::RefPtr<InferencingContext> ctx;
        if (desc && desc->existingDevice)
            ctx = new InferencingContext(desc->existingDevice, poolSize, tensorCore);
        else
        {
            rhi::DeviceType deviceType = desc ? desc->deviceType : rhi::DeviceType::Vulkan;
            ctx = new InferencingContext(deviceType, poolSize, tensorCore);
        }

        auto* impl = new ContextImpl(Slang::_Move(ctx));
        impl->addRef();
        *outContext = impl;
        return SLANG_OK;
    }
    catch (const Slang::Exception&)
    {
        return SLANG_FAIL;
    }
    catch (const std::exception&)
    {
        return SLANG_FAIL;
    }
}

} // namespace mlkl
