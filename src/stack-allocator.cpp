// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "stack-allocator.h"

#include "inference-context.h"

#include <algorithm>

namespace mlkl
{

StackAllocator::StackAllocator(InferencingContext* ctx, size_t defaultPageSize)
    : context(ctx), defaultPageSize(defaultPageSize)
{
    resetStats();
    // Create the first page immediately
    addPage(defaultPageSize);
}

void StackAllocator::addPage(size_t minSize)
{
    size_t size = std::max(defaultPageSize, minSize);

    // Create GPU buffer
    auto buf = context->createPersistentBuffer(nullptr, size, "StackAllocator_Page");

    Page p;
    p.buffer = buf;
    p.capacity = size;
    p.currentOffset = 0;

    pages.push_back(p);

    stats.pageAddCount++;
    stats.pageCount = pages.size();
    stats.totalCapacityBytes += size;
    updatePeaks();
}

BufferView StackAllocator::allocate(size_t size, size_t alignment)
{
    Page* current = &pages[currentPageIndex];

    stats.allocCallCount++;
    stats.requestedBytesTotal += size;
    stats.maxSingleRequestBytes = std::max(stats.maxSingleRequestBytes, size);

    // 1. Align the offset
    size_t alignedOffset = (current->currentOffset + alignment - 1) & ~(alignment - 1);

    // 2. Check if it fits in current page
    if (alignedOffset + size > current->capacity)
    {
        // Does NOT fit. Move forward through the page pool until we find one
        // that can satisfy this request, otherwise append a new page.
        size_t nextIndex = currentPageIndex + 1;
        while (nextIndex < pages.size())
        {
            if (size <= pages[nextIndex].capacity)
                break;
            nextIndex++;
        }

        if (nextIndex >= pages.size())
        {
            // No reusable page can fit this request. Grow the pool.
            addPage(size);
            nextIndex = pages.size() - 1;
        }

        currentPageIndex = nextIndex;
        current = &pages[currentPageIndex];
        current->currentOffset = 0; // Reset reused/new page
        alignedOffset = 0;          // New page starts at 0
    }

    // 3. Commit allocation
    current->currentOffset = alignedOffset + size;

    stats.currentPageIndex = currentPageIndex;
    stats.currentPageOffset = current->currentOffset;
    updatePeaks();

    return BufferView{current->buffer.get(), alignedOffset, size};
}

void StackAllocator::push()
{
    // Save exactly where we are
    State s;
    s.pageIndex = currentPageIndex;
    s.offset = pages[currentPageIndex].currentOffset;
    stateStack.push_back(s);
}

void StackAllocator::pop()
{
    if (stateStack.empty())
        throw RuntimeErrorException("StackAllocator: Pop without Push");

    State s = stateStack.back();
    stateStack.pop_back();

    // Restore State
    currentPageIndex = s.pageIndex;
    pages[currentPageIndex].currentOffset = s.offset;

    // Note: We do NOT destroy pages > currentPageIndex.
    // We keep them in 'pages' vector to reuse them in the next alloc() sequence.
    // This is the "Pool" behavior.
}

void StackAllocator::reset()
{
    stateStack.clear();
    currentPageIndex = 0;
    pages[0].currentOffset = 0;
    // Again, keep all allocated pages alive for next frame.
}

void StackAllocator::resetStats()
{
    stats = {};
    stats.pageCount = pages.size();
    stats.currentPageIndex = currentPageIndex;
    stats.currentPageOffset = pages.empty() ? 0 : pages[currentPageIndex].currentOffset;

    // Recompute capacity from existing pages (resetStats() is used at runtime, not just in ctor).
    size_t cap = 0;
    for (auto& p : pages)
        cap += p.capacity;
    stats.totalCapacityBytes = cap;

    // Initialize peaks to current values so "peak since reset" is meaningful.
    stats.currentUsedBytes = computeCurrentUsedBytes();
    stats.peakCurrentUsedBytes = stats.currentUsedBytes;
    stats.peakPageCount = stats.pageCount;
    stats.peakTotalCapacityBytes = stats.totalCapacityBytes;
}

size_t StackAllocator::computeCurrentUsedBytes() const
{
    // "Used" is only meaningful up to currentPageIndex; pages after that may contain stale offsets
    // from previous frames/scopes.
    size_t used = 0;
    if (pages.empty())
        return 0;
    size_t end = std::min(currentPageIndex, pages.size() - 1);
    for (size_t i = 0; i <= end; i++)
    {
        used += pages[i].currentOffset;
    }
    return used;
}

void StackAllocator::updatePeaks()
{
    stats.pageCount = pages.size();
    stats.currentPageIndex = currentPageIndex;
    stats.currentPageOffset = pages.empty() ? 0 : pages[currentPageIndex].currentOffset;
    stats.currentUsedBytes = computeCurrentUsedBytes();

    stats.peakCurrentUsedBytes = std::max(stats.peakCurrentUsedBytes, stats.currentUsedBytes);
    stats.peakPageCount = std::max(stats.peakPageCount, stats.pageCount);
    stats.peakTotalCapacityBytes = std::max(stats.peakTotalCapacityBytes, stats.totalCapacityBytes);
}

StackAllocator::Stats StackAllocator::getStats() const
{
    // Return a copy with derived currentUsedBytes filled in.
    Stats out = stats;
    out.pageCount = pages.size();
    out.currentPageIndex = currentPageIndex;
    out.currentPageOffset = pages.empty() ? 0 : pages[currentPageIndex].currentOffset;
    out.currentUsedBytes = computeCurrentUsedBytes();
    out.totalCapacityBytes = out.totalCapacityBytes; // already tracked via addPage()
    return out;
}

StackAllocator::Snapshot StackAllocator::getSnapshot() const
{
    Snapshot s;
    s.pageIndex = currentPageIndex;
    s.offset = pages.empty() ? 0 : pages[currentPageIndex].currentOffset;
    s.stackDepth = stateStack.size();
    return s;
}

} // namespace mlkl
