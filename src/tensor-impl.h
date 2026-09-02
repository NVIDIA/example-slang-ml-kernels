// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file tensor-impl.h
/// @brief TensorComImpl -- COM wrapper around the internal TensorImpl class.
///
/// Implements ITensor by holding a RefPtr<TensorImpl> and delegating getView().
/// Created by ContextImpl::createTensor().

#pragma once

#include "core/slang-com-object.h"
#include "tensor.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

using namespace Slang;

class TensorComImpl : public ITensor, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    ITensor* getInterface(const SlangUUID& uuid)
    {
        if (uuid == ITensor::getTypeGuid())
            return static_cast<ITensor*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<ITensor*>(this);
        return nullptr;
    }

    TensorComImpl(RefPtr<TensorImpl> tensor)
        : m_tensor(_Move(tensor))
    {
    }

    /// Access the underlying TensorImpl (internal use only).
    TensorImpl* getInternalTensor() const { return m_tensor; }

    // -- ITensor --

    SLANG_NO_THROW SlangResult SLANG_MCALL getView(TensorView* outView) override
    {
        if (!outView)
            return SLANG_E_INVALID_ARG;
        *outView = m_tensor->getView();
        return SLANG_OK;
    }

private:
    RefPtr<TensorImpl> m_tensor;
};

} // namespace mlkl
