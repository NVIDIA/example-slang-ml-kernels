// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-basic.h"

namespace mlkl
{

/// RAII wrapper for a read-only memory-mapped file.
///
/// This is MLKL-owned code. It originally lived as an NVIDIA addition inside
/// Slang's vendored `example-base/core/slang-io.{h,cpp}` (the `MappedFile`
/// class plus a `File::map` method). It was moved here so the vendored Slang
/// I/O sources carry no local edit and can be sourced pristine from an external
/// Slang dependency.
class MappedFile
{
public:
    MappedFile() = default;
    ~MappedFile() { unmap(); }

    // Non-copyable
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    // Movable
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    /// Get pointer to mapped data
    const void* getData() const { return m_data; }
    void* getData() { return m_data; }

    /// Get size of mapped file in bytes
    size_t getSize() const { return m_size; }

    /// Check if file is mapped
    bool isMapped() const { return m_data != nullptr; }

    /// Unmap the file (called automatically by destructor)
    void unmap();

    /// Memory-map a file for reading.
    /// @param fileName Path to the file
    /// @param outMappedFile Output mapped file object (RAII - unmaps on destruction)
    /// @return SLANG_OK on success
    static SlangResult map(const Slang::String& fileName, MappedFile& outMappedFile);

private:
    void* m_data = nullptr;
    size_t m_size = 0;

#if SLANG_WINDOWS_FAMILY
    void* m_fileHandle = nullptr;
    void* m_mappingHandle = nullptr;
#else
    int m_fd = -1;
#endif
};

} // namespace mlkl
