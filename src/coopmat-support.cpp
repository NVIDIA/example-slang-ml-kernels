// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "inference-context.h"
#include "kernel-base.h"

namespace mlkl
{

using namespace Slang;

namespace
{
static bool toRhiComponentType(ElementType t, rhi::CooperativeMatrixComponentType& out)
{
    switch (t)
    {
    case ElementType::Float16:
        out = rhi::CooperativeMatrixComponentType::Float16;
        return true;
    case ElementType::Float32:
        out = rhi::CooperativeMatrixComponentType::Float32;
        return true;
    case ElementType::BFloat16:
        out = rhi::CooperativeMatrixComponentType::Bfloat16;
        return true;
    case ElementType::FloatE4M3:
        out = rhi::CooperativeMatrixComponentType::FloatE4M3;
        return true;
    case ElementType::FloatE5M2:
        out = rhi::CooperativeMatrixComponentType::FloatE5M2;
        return true;
    case ElementType::Int8:
        out = rhi::CooperativeMatrixComponentType::Int8;
        return true;
    case ElementType::UInt8:
        out = rhi::CooperativeMatrixComponentType::Uint8;
        return true;
    case ElementType::Int16:
        out = rhi::CooperativeMatrixComponentType::Int16;
        return true;
    case ElementType::UInt16:
        out = rhi::CooperativeMatrixComponentType::Uint16;
        return true;
    case ElementType::Int32:
        out = rhi::CooperativeMatrixComponentType::Int32;
        return true;
    case ElementType::UInt32:
        out = rhi::CooperativeMatrixComponentType::Uint32;
        return true;
    default:
        return false;
    }
}
} // namespace

bool isCoopMatSupported(
    InferencingContext* ctx,
    ElementType aType,
    ElementType bType,
    ElementType cType,
    ElementType resultType,
    int m,
    int n,
    int k,
    bool requireWorkgroupScope)
{
    if (m <= 0 || n <= 0 || k <= 0)
        return false;

    rhi::CooperativeMatrixComponentType rhiAType;
    rhi::CooperativeMatrixComponentType rhiBType;
    rhi::CooperativeMatrixComponentType rhiCType;
    rhi::CooperativeMatrixComponentType rhiResultType;
    if (!toRhiComponentType(aType, rhiAType) || !toRhiComponentType(bType, rhiBType) ||
        !toRhiComponentType(cType, rhiCType) || !toRhiComponentType(resultType, rhiResultType))
    {
        return false;
    }

    if (!ctx || !ctx->getDevice())
        return false;

    rhi::CooperativeMatrixDesc desc = {};
    desc.m = (uint32_t)m;
    desc.n = (uint32_t)n;
    desc.k = (uint32_t)k;
    desc.aType = rhiAType;
    desc.bType = rhiBType;
    desc.cType = rhiCType;
    desc.resultType = rhiResultType;
    desc.scope = requireWorkgroupScope ? rhi::CooperativeMatrixScope::Workgroup
                                       : rhi::CooperativeMatrixScope::Subgroup;

    bool supported = false;
    if (SLANG_FAILED(ctx->getDevice()->isCooperativeMatrixSupported(desc, &supported)))
        return false;

    return supported;
}

} // namespace mlkl
