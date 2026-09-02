// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file weight-file-impl.h
/// @brief WeightFileImpl -- COM wrapper around SafeTensorsReader.
///
/// Implements IWeightFile as an opaque handle. Callers pass this
/// handle to IKernel::loadParams(). The underlying SafeTensorsReader
/// is accessed internally by kernel implementations.

#pragma once

#include "core/slang-com-object.h"
#include "safetensors-reader.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

using namespace Slang;

class WeightFileImpl : public IWeightFile, public ComObject
{
public:
    SLANG_COM_OBJECT_IUNKNOWN_ALL

    IWeightFile* getInterface(const SlangUUID& uuid)
    {
        if (uuid == IWeightFile::getTypeGuid())
            return static_cast<IWeightFile*>(this);
        if (uuid == ISlangUnknown::getTypeGuid())
            return static_cast<IWeightFile*>(this);
        return nullptr;
    }

    WeightFileImpl(RefPtr<SafeTensorsReader> reader)
        : m_reader(_Move(reader))
    {
    }

    /// Access the underlying SafeTensorsReader (internal use only).
    SafeTensorsReader* getReader() const { return m_reader; }

    // -- IWeightFile --

    SLANG_NO_THROW SlangResult SLANG_MCALL
    getWeightInfo(const char* name, WeightInfo* outInfo) override
    {
        if (!name || !outInfo)
            return SLANG_E_INVALID_ARG;
        auto nameSlice = UnownedStringSlice(name);
        const SafeTensorInfo* info = m_reader->getTensorInfo(nameSlice);
        if (!info)
            return SLANG_E_NOT_FOUND;
        WeightData wd = m_reader->getTensorData(nameSlice);
        outInfo->elementType = info->dtype;
        outInfo->shape = info->shape;
        outInfo->data = wd.data;
        outInfo->dataSize = (uint64_t)wd.size;
        return SLANG_OK;
    }

private:
    RefPtr<SafeTensorsReader> m_reader;
};

} // namespace mlkl
