// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-basic.h"
#include "core/slang-com-object.h"
#include "exceptions.h"
#include "inference-context.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

using namespace Slang;

// ============================================================================
// KernelBase -- COM-enabled base for all user-facing kernel classes.
//
// Inherits from IKernel (the COM interface) and ComObject (which provides
// RefObject-compatible reference counting). Existing code that uses
// RefPtr<SomeKernel> continues to work unchanged.
//
// Derived classes only need to change their base from RefObject to KernelBase.
// The COM IKernel methods have default implementations that return
// SLANG_E_NOT_IMPLEMENTED; concrete kernels can override them as needed.
// ============================================================================

class KernelBase : public IKernel, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    IKernel* getInterface(const SlangUUID& uuid)
    {
        if (uuid == IKernel::getTypeGuid())
            return static_cast<IKernel*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<IKernel*>(this);
        return nullptr;
    }

    // -- Default IKernel implementations (override in subclasses as needed) --

    SLANG_NO_THROW SlangResult SLANG_MCALL getInputSlotCount(uint32_t* outCount) override
    {
        if (outCount)
            *outCount = 0;
        return SLANG_E_NOT_IMPLEMENTED;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL getUniformConstantSlotCount(uint32_t* outCount) override
    {
        if (outCount)
            *outCount = 0;
        return SLANG_OK;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterCount(uint32_t* outCount) override
    {
        if (outCount)
            *outCount = 0;
        return SLANG_OK;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL getParameterInfo(
        uint32_t /*index*/, ParameterInfo* /*outInfo*/) override
    {
        return SLANG_E_NOT_IMPLEMENTED;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL loadParams(
        IWeightFile* /*file*/,
        const WeightBinding* /*bindings*/,
        uint32_t /*bindingCount*/) override
    {
        return SLANG_E_NOT_AVAILABLE;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL loadParamFromTensorView(
        const WeightTensorViewBinding* /*bindings*/,
        uint32_t /*bindingCount*/) override
    {
        return SLANG_E_NOT_AVAILABLE;
    }

    SLANG_NO_THROW SlangResult SLANG_MCALL queueExecute(
        ITask* /*task*/,
        const TensorView* /*output*/,
        const TensorView* /*inputs*/,
        uint32_t /*inputCount*/,
        const float* /*uniformConstants*/,
        uint32_t /*uniformConstantCount*/,
        const void* /*dynamicParams*/) override
    {
        return SLANG_E_NOT_IMPLEMENTED;
    }

protected:
    // Write an error message to the owning context's last-error slot.
    // Takes the context pointer explicitly since derived classes may name their
    // context member differently.
    void setLastError(InferencingContext* ctx, const String& msg)
    {
        if (ctx) ctx->setLastError(msg);
    }
    void setLastError(InferencingContext* ctx, const char* msg)
    {
        if (ctx) ctx->setLastError(msg);
    }
};

inline void validateTensorElementType(
    const TensorView& tv,
    const char* name,
    ElementType expectedType,
    const char* kernelName)
{
    if (tv && tv.elementType != expectedType)
    {
        StringBuilder sb;
        sb << kernelName << ": " << name << " element type mismatch. Expected "
           << getSlangElementTypeName(expectedType) << " but got "
           << getSlangElementTypeName(tv.elementType);
        throw TypeMismatchException(sb.produceString());
    }
}

inline bool isElementTypeSupportedByCoopMat(ElementType t)
{
    switch (t)
    {
    case ElementType::Float16:
    case ElementType::BFloat16:
    case ElementType::FloatE4M3:
    case ElementType::FloatE5M2:
        return true;
    default:
        return false;
    }
}

bool isCoopMatSupported(
    InferencingContext* ctx,
    ElementType aType,
    ElementType bType,
    ElementType cType,
    ElementType resultType,
    int m,
    int n,
    int k,
    bool requireWorkgroupScope);

} // namespace mlkl
