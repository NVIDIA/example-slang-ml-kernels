// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-basic.h"
#include "exceptions.h"

#include <mlkl/mlkl-com.h>

#include <vector>

namespace mlkl
{

// BufferView is now defined in mlkl-com.h.

class InferencingContext;

class StackAllocator : public Slang::RefObject
{
public:
    struct Snapshot
    {
        size_t pageIndex = 0;
        size_t offset = 0;
        size_t stackDepth = 0;
    };

    struct Stats
    {
        // Current live state
        size_t pageCount = 0;
        size_t currentPageIndex = 0;
        size_t currentPageOffset = 0;
        size_t totalCapacityBytes = 0; // sum(page.capacity) over all pages ever created
        size_t currentUsedBytes = 0;   // sum(page.currentOffset) over pages[0..currentPageIndex]

        // Lifetime counters (since last resetStats())
        uint64_t allocCallCount = 0;
        uint64_t pageAddCount = 0;
        size_t requestedBytesTotal = 0; // sum(requested size) (may overflow on very long runs)
        size_t maxSingleRequestBytes = 0;

        // Peaks (since last resetStats())
        size_t peakCurrentUsedBytes = 0;
        size_t peakPageCount = 0;
        size_t peakTotalCapacityBytes = 0;
    };

    struct State
    {
        size_t pageIndex;
        size_t offset;
    };

private:
    InferencingContext* context;
    size_t defaultPageSize;

    struct Page
    {
        Slang::ComPtr<rhi::IBuffer> buffer;
        size_t capacity;
        size_t currentOffset;
    };

    // All pages created so far. We reuse them instead of destroying them.
    std::vector<Page> pages;

    // The index of the page we are currently writing to
    size_t currentPageIndex = 0;

    // Stack for push/pop
    std::vector<State> stateStack;

    // Helper to add a new page
    void addPage(size_t minSize);

public:
    StackAllocator(
        InferencingContext* ctx,
        size_t defaultPageSize = 1024 * 1024 * 64); // 64MB Default

    // Main API
    BufferView allocate(size_t size, size_t alignment = 256);

    void push();
    void pop();

    // Clear everything (e.g., at end of frame)
    void reset();

    // Instrumentation (cheap, for tracing scratch allocation behavior)
    void resetStats();
    Stats getStats() const;
    Snapshot getSnapshot() const;

private:
    void updatePeaks();
    size_t computeCurrentUsedBytes() const;

    // Stats (mutable so getStats() can compute derived values without const_cast)
    Stats stats;
};

} // namespace mlkl
