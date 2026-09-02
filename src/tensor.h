// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../core/slang-basic.h"
#include "exceptions.h"

#include <mlkl/mlkl-com.h>

#include <cstring>
#include <initializer_list>

namespace mlkl
{

// Shape, ElementType, TensorView (base) are defined in mlkl-com.h.
// This file adds internal-only constructors, helpers, and types.

// ============================================================================
// Shape -- internal-only constructors and helpers
// ============================================================================

// Construct Shape from Slang::ArrayView<int>
inline Shape makeShape(Slang::ArrayView<int> d)
{
    Shape s;
    for (auto v : d)
        s.dims[s.rank++] = v;
    return s;
}

// Construct Shape from std::initializer_list<int>
inline Shape makeShape(const std::initializer_list<int>& d)
{
    Shape s;
    for (auto v : d)
        s.dims[s.rank++] = v;
    return s;
}

// Get dims as an ArrayView (internal convenience).
inline Slang::ArrayView<int> getDims(const Shape& shape)
{
    return Slang::ArrayView<int>((int*)shape.dims, shape.rank);
}

Slang::Array<uint32_t, 8> computeDenseStrides(const Shape& shape);

// ============================================================================
// ElementType -- internal helpers (getElementTypeSize is in mlkl-com.h)
// ============================================================================

// Returns the Slang type name for the given element type.
// Used when generating shader type specializations.
inline const char* getSlangElementTypeName(ElementType elementType)
{
    switch (elementType)
    {
    case ElementType::Float32:
        return "float";
    case ElementType::Float16:
        return "half";
    case ElementType::Int32:
        return "int";
    case ElementType::UInt32:
        return "uint";
    case ElementType::Int8:
        return "int8_t";
    case ElementType::UInt8:
        return "uint8_t";
    case ElementType::Int16:
        return "int16_t";
    case ElementType::UInt16:
        return "uint16_t";
    case ElementType::FloatE4M3:
        return "FloatE4M3";
    case ElementType::FloatE5M2:
        return "FloatE5M2";
    case ElementType::BFloat16:
        return "BFloat16";
    default:
        throw TypeMismatchException("Unsupported element type for Slang shader");
    }
}


// ============================================================================
// WeightData (internal only)
// ============================================================================

struct WeightData
{
    ElementType elementType = ElementType::Float32;
    Slang::List<uint8_t> ownedStorage;
    uint8_t* data = nullptr;
    size_t size = 0;

    WeightData() = default;
    WeightData(const WeightData&) = default;
    WeightData& operator=(const WeightData&) = default;
    WeightData(WeightData&&) noexcept = default;
    WeightData& operator=(WeightData&&) noexcept = default;
    WeightData(ElementType type, const void* srcData, size_t srcSize)
        : elementType(type), data((uint8_t*)srcData), size(srcSize)
    {
    }

    WeightData(ElementType type, Slang::List<uint8_t>&& owned)
        : elementType(type)
        , ownedStorage(_Move(owned))
        , data(ownedStorage.getBuffer())
        , size(ownedStorage.getCount())
    {
    }

    WeightData(const Slang::List<float>& src)
        : elementType(ElementType::Float32)
    {
        ownedStorage.setCount(src.getCount() * sizeof(float));
        memcpy(ownedStorage.getBuffer(), src.getBuffer(), ownedStorage.getCount());
        data = ownedStorage.getBuffer();
        size = ownedStorage.getCount();
    }

    WeightData(const float* src, size_t count)
        : elementType(ElementType::Float32)
    {
        ownedStorage.setCount(count * sizeof(float));
        memcpy(ownedStorage.getBuffer(), src, ownedStorage.getCount());
        data = ownedStorage.getBuffer();
        size = ownedStorage.getCount();
    }

    WeightData(ElementType type, size_t byteCount, bool zeroInit)
        : elementType(type)
    {
        ownedStorage.setCount((Slang::Index)byteCount);
        if (zeroInit)
            memset(ownedStorage.getBuffer(), 0, ownedStorage.getCount());
        data = ownedStorage.getBuffer();
        size = ownedStorage.getCount();
    }

    const uint8_t* getData() const { return data; }
    uint8_t* getData() { return data; }
    size_t getSize() const { return size; }

    explicit operator bool() const { return data != nullptr && size > 0; }

    static WeightData fromOwned(ElementType type, Slang::List<uint8_t>&& src)
    {
        return WeightData(type, _Move(src));
    }

    void ensureOwned()
    {
        if (ownedStorage.getCount() == 0 && data && size > 0)
        {
            ownedStorage.setCount((Slang::Index)size);
            memcpy(ownedStorage.getBuffer(), data, size);
            data = ownedStorage.getBuffer();
        }
    }
};

// ============================================================================
// TensorView -- fully defined in mlkl-com.h.
// Internal-only: TensorView(const TensorImpl&) constructor declared here.
// ============================================================================

// ============================================================================
// TensorImpl (internal, ref-counted)
// ============================================================================

class TensorImpl : public Slang::RefObject
{
public:
    Slang::ComPtr<rhi::IBuffer> buffer;
    ElementType elementType = ElementType::Float32;
    Shape shape = {};
    TensorImpl() = default;
    size_t getElementSize() const { return getElementTypeSize(elementType); }
    size_t getBufferSize() const { return shape.getElementCount() * getElementSize(); }
    BufferView getBufferView() const { return BufferView(buffer.get(), 0, getBufferSize()); }
    TensorView getView() const
    {
        return TensorView(getBufferView(), elementType, shape);
    }
};

} // namespace mlkl
