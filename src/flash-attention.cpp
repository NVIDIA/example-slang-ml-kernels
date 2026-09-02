// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "flash-attention.h"

#include "kernel-base.h"
#include "kernel-com-bridge.h"

#include <cstdint>

namespace mlkl
{

using namespace Slang;

static bool fitsSharedMemoryBudgetBytes(int bc, int headDim, size_t budgetBytes)
{
    // Current shader stages s_K and s_V as [bc][headDim] of T.UnpackedType.
    // For Float32, bytes = 2 * bc * headDim * 4.
    // This is conservative for other element types.
    size_t bytes = 2ull * (size_t)bc * (size_t)headDim * sizeof(float);
    return bytes <= budgetBytes;
}

static size_t estimateFlashAttentionCmSharedBytes(int br, int bc, int bk, int headDim)
{
    size_t bytes = 0;
    bytes += (size_t)br * (size_t)headDim * sizeof(float); // Oacc (float)
    bytes +=
        (size_t)br * 6ull * sizeof(float); // m_prev, l_prev, m_tile, l_tile, exp_prev, exp_tile
    return bytes;
}

int findValidHeadDim(int headDim)
{
    if (headDim <= 32)
        return 32;
    if (headDim <= 64)
        return 64;
    if (headDim <= 128)
        return 128;
    if (headDim <= 256)
        return 256;
    if (headDim <= 512)
        return 512;
    throw KernelValidationException(
        "FlashAttentionKernel: headDim exceeds maximum supported value (512). Use standard "
        "attention (BatchGemm + Softmax) for larger head dimensions.");
}

// --------------------------------------------------------------------------
// Predefined tile configurations per algorithm family.
// Each selection result maps to a linear index into these arrays.
// --------------------------------------------------------------------------

struct FaTileConfig
{
    int br;
    int bc;
};
struct FaCmTileConfig
{
    int br;
    int bc;
    int bk;
};

static const FaTileConfig kLargeTiles[] = {
    {128, 64},
    {128, 32},
    {64, 32},
    {32, 32},
};
static constexpr int kLargeTileCount = (int)(sizeof(kLargeTiles) / sizeof(kLargeTiles[0]));

static const FaTileConfig kSmallTiles[] = {
    {8, 64},
    {8, 32},
    {4, 32},
};
static constexpr int kSmallTileCount = (int)(sizeof(kSmallTiles) / sizeof(kSmallTiles[0]));

static const int kTiledBrCandidates[] = {16, 8, 4};
static constexpr int kTiledBrCount =
    (int)(sizeof(kTiledBrCandidates) / sizeof(kTiledBrCandidates[0]));

static const FaCmTileConfig kCmTiles[] = {
    {64, 64, 64},
    {32, 256, 64},
    {32, 128, 64},
    {32, 64, 64},
    {32, 32, 32},
};
static constexpr int kCmTileCount = (int)(sizeof(kCmTiles) / sizeof(kCmTiles[0]));

static int log2WaveSize(uint32_t ws)
{
    int log2 = 0;
    while (ws > 1)
    {
        ws >>= 1;
        log2++;
    }
    return log2;
}

static int findLargeTileIndex(int br, int bc)
{
    for (int i = 0; i < kLargeTileCount; i++)
        if (kLargeTiles[i].br == br && kLargeTiles[i].bc == bc)
            return i;
    return -1;
}

static int findSmallTileIndex(int br, int bc)
{
    for (int i = 0; i < kSmallTileCount; i++)
        if (kSmallTiles[i].br == br && kSmallTiles[i].bc == bc)
            return i;
    return -1;
}

static int findTiledBrIndex(int br)
{
    for (int i = 0; i < kTiledBrCount; i++)
        if (kTiledBrCandidates[i] == br)
            return i;
    return -1;
}

static int findCmTileIndex(int br, int bc, int bk)
{
    for (int i = 0; i < kCmTileCount; i++)
        if (kCmTiles[i].br == br && kCmTiles[i].bc == bc && kCmTiles[i].bk == bk)
            return i;
    return -1;
}

FlashAttentionKernel::FlashAttentionKernel(
    InferencingContext* ctx,
    ElementType elementType,
    ElementType computeElementType,
    ExprImpl q,
    ExprImpl k,
    ExprImpl v,
    ExprImpl outFunc,
    int br,
    int bc,
    int d,
    SinkExprImpl sinkExpr,
    FlashAttentionAlgorithm algorithm,
    bool isCausal)
    : context(ctx)
    , elementType(elementType)
    , computeElementType(computeElementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, elementType))
    , qExpr(q)
    , kExpr(k)
    , vExpr(v)
    , outFuncExpr(outFunc)
    , blockSizeR(br)
    , blockSizeC(bc)
    , headDim(d)
    , isCausal(isCausal)
    , sinkExpr(sinkExpr)
    , algorithm(algorithm)
{
    // Validate headDim to prevent shared memory overflow
    // FlashAttention uses shared memory proportional to blockSize * headDim
    constexpr int kMaxHeadDim = 256;
    if (d > kMaxHeadDim)
    {
        throw KernelValidationException(
            String("FlashAttentionKernel: headDim (") + String(d) +
            ") exceeds maximum supported value (" + String(kMaxHeadDim) +
            "). Use standard attention (BatchGemm + Softmax) for larger head dimensions.");
    }

    // 1. Compile expressions into linear programs
    int globalRegCounter = 0;
    qProgram = compileExprToInputProgram(qExpr, &globalRegCounter, 4);
    kProgram = compileExprToInputProgram(kExpr, &globalRegCounter, 4);
    vProgram = compileExprToInputProgram(vExpr, &globalRegCounter, 4);
    outFuncProgram = compileExprToOutputProgram(outFuncExpr, &globalRegCounter, 4);
    qProgram.name = "flashAttention.qProgram";
    kProgram.name = "flashAttention.kProgram";
    vProgram.name = "flashAttention.vProgram";
    outFuncProgram.name = "flashAttention.outputProgram";

    auto isContiguousBuffer = [](const ProgramNode& program) -> bool
    {
        return program.linearNodes.getCount() == 1 && program.rootNode &&
               program.linearNodes[0].Ptr() == program.rootNode &&
               dynamic_cast<ContiguousBufferNode*>(program.rootNode) != nullptr;
    };

    qIsContiguousBuffer = isContiguousBuffer(qProgram);
    kIsContiguousBuffer = isContiguousBuffer(kProgram);
    vIsContiguousBuffer = isContiguousBuffer(vProgram);

    // 2. Store specialization argument components for deferred pipeline compilation.
    // Order: blockSizeR, blockSizeC, headDimension, T, TCompute, TQ, TK, TV, TSink, FOut
    String elemTypeName = getSlangElementTypeName(elementType);
    String computeElemTypeName = getSlangElementTypeName(computeElementType);

    // Tail args are invariant across tilings (everything except br/bc).
    typeArgsTail.add(String(headDim));
    typeArgsTail.add(elemTypeName);
    typeArgsTail.add(computeElemTypeName);
    typeArgsTail.add(qProgram.getSlangTypeName(elementType));
    typeArgsTail.add(kProgram.getSlangTypeName(elementType));
    typeArgsTail.add(vProgram.getSlangTypeName(elementType));
    typeArgsTail.add(sinkExpr.node->getSlangTypeName(elementType, outFuncProgram.outputRank));
    typeArgsTail.add(outFuncProgram.getSlangTypeName(elementType));

    // CoopMat-specific type arg strings.
    specHeadDimCm = String(findValidHeadDim(headDim));
    specElemTypeCm = getSlangElementTypeName(elementType);
    specSinkTypeCm = sinkExpr.node->getSlangTypeName(elementType, outFuncProgram.outputRank);
    specOutTypeCm = outFuncProgram.getSlangTypeName(elementType);

    // 3. Probe device capabilities.
    waveSize = ctx->getWaveSize();
    if (waveSize == 0)
        waveSize = 32; // fallback
    cmEligible = isElementTypeSupportedByCoopMat(elementType) && ctx->isTensorCoreEnabled();

    // 4. Pre-size pipeline slot arrays (all null — compiled lazily).
    pipelinesLarge.setCount(kLargeTileCount);
    pipelinesSmall.setCount(kSmallTileCount * 8);
    pipelinesTiled.setCount(kTiledBrCount * 8);
    pipelinesCm.setCount(kCmTileCount * 4);

    // 5. Populate cmCandidates for bench enumeration (validation only, no compilation).
    if (cmEligible)
    {
        constexpr size_t kSmemBudgetBytesCm = 48 * 1024;
        int paddedHeadDim = findValidHeadDim(headDim);
        for (int ti = 0; ti < kCmTileCount; ti++)
        {
            auto& tile = kCmTiles[ti];
            if (tile.bk > paddedHeadDim)
                continue;
            if (!isCoopMatSupported(
                    ctx,
                    elementType,
                    elementType,
                    ElementType::Float32,
                    ElementType::Float32,
                    tile.br,
                    tile.bc,
                    tile.bk,
                    true))
                continue;
            size_t smemBytes =
                estimateFlashAttentionCmSharedBytes(tile.br, tile.bc, tile.bk, paddedHeadDim);
            if (smemBytes > kSmemBudgetBytesCm)
                continue;

            for (bool specCausal : {false, true})
            {
                for (bool specAligned : {false, true})
                {
                    CmCandidateInfo info;
                    info.tileIndex = ti;
                    info.br = tile.br;
                    info.bc = tile.bc;
                    info.bk = tile.bk;
                    info.isCausal = specCausal;
                    info.seqAligned = specAligned;
                    cmCandidates.add(info);
                }
            }
        }
    }

    // Pipelines are compiled lazily on first use in pickPipelineVariant().
}

// --------------------------------------------------------------------------
// Lazy pipeline compilation — ensure methods
// --------------------------------------------------------------------------

rhi::IComputePipeline* FlashAttentionKernel::ensureLargePipeline(int tileIndex)
{
    auto& slot = pipelinesLarge[tileIndex];
    if (slot)
        return slot.get();

    constexpr size_t kSmemBudget = 48 * 1024;
    int br = kLargeTiles[tileIndex].br;
    int bc = kLargeTiles[tileIndex].bc;
    if (!fitsSharedMemoryBudgetBytes(bc, headDim, kSmemBudget))
        return nullptr;

    List<String> args;
    args.add(String(br));
    args.add(String(bc));
    for (auto& s : typeArgsTail)
        args.add(s);
    slot = context->createComputePipeline("flashAttention2", args.getArrayView());
    return slot.get();
}

rhi::IComputePipeline* FlashAttentionKernel::ensureSmallPipeline(int tileIndex, int waveLog2)
{
    auto& slot = pipelinesSmall[tileIndex * 8 + waveLog2];
    if (slot)
        return slot.get();

    constexpr size_t kSmemBudget = 48 * 1024;
    int br = kSmallTiles[tileIndex].br;
    int bc = kSmallTiles[tileIndex].bc;
    uint32_t ws = 1u << waveLog2;
    if (!fitsSharedMemoryBudgetBytes(bc, headDim, kSmemBudget))
        return nullptr;

    List<String> args;
    args.add(String(br));
    args.add(String(ws));
    args.add(String(bc));
    for (auto& s : typeArgsTail)
        args.add(s);
    slot = context->createComputePipeline("flashAttention2_small", args.getArrayView());
    return slot.get();
}

rhi::IComputePipeline* FlashAttentionKernel::ensureTiledPipeline(int brIndex, int waveLog2)
{
    auto& slot = pipelinesTiled[brIndex * 8 + waveLog2];
    if (slot)
        return slot.get();

    constexpr size_t kSmemBudget = 48 * 1024;
    int br = kTiledBrCandidates[brIndex];
    int bc = 1 << waveLog2;
    uint32_t maxThreads = context->getDevice()->getInfo().limits.maxComputeThreadsPerGroup;
    if ((uint32_t)(br * bc) > maxThreads)
        return nullptr;
    if (!fitsSharedMemoryBudgetBytes(bc, headDim, kSmemBudget))
        return nullptr;

    List<String> args;
    args.add(String(br));
    args.add(String(bc));
    for (auto& s : typeArgsTail)
        args.add(s);
    slot = context->createComputePipeline("flashAttention2_tiled", args.getArrayView());
    return slot.get();
}

rhi::IComputePipeline* FlashAttentionKernel::ensureCmPipeline(
    int tileIndex,
    bool causal,
    bool aligned)
{
    auto& slot = pipelinesCm[tileIndex * 4 + (causal ? 2 : 0) + (aligned ? 1 : 0)];
    if (slot)
        return slot.get();

    constexpr size_t kSmemBudget = 48 * 1024;
    auto& tile = kCmTiles[tileIndex];
    int paddedHeadDim = findValidHeadDim(headDim);

    if (tile.bk > paddedHeadDim)
        return nullptr;
    if (!isCoopMatSupported(
            context,
            elementType,
            elementType,
            ElementType::Float32,
            ElementType::Float32,
            tile.br,
            tile.bc,
            tile.bk,
            true))
        return nullptr;
    size_t smemBytes =
        estimateFlashAttentionCmSharedBytes(tile.br, tile.bc, tile.bk, paddedHeadDim);
    if (smemBytes > kSmemBudget)
        return nullptr;

    List<String> args;
    args.add(String(256)); // wgSize always 256
    args.add(String(tile.br));
    args.add(String(tile.bc));
    args.add(String(tile.bk));
    args.add(specHeadDimCm);
    args.add(causal ? "true" : "false");
    args.add(aligned ? "true" : "false");
    args.add(specElemTypeCm);
    args.add(specSinkTypeCm);
    args.add(specOutTypeCm);
    slot = context->createComputePipeline("flashAttention_cm", args.getArrayView());
    return slot.get();
}

// --------------------------------------------------------------------------

int FlashAttentionKernel::getCmVariantCount() const
{
    return (int)cmCandidates.getCount();
}

bool FlashAttentionKernel::getCmVariantInfo(
    int index,
    int& br,
    int& bc,
    int& bk,
    bool& isCausal,
    bool& seqAligned) const
{
    if (index < 0 || index >= (int)cmCandidates.getCount())
        return false;
    const CmCandidateInfo& info = cmCandidates[(Index)index];
    br = info.br;
    bc = info.bc;
    bk = info.bk;
    isCausal = info.isCausal;
    seqAligned = info.seqAligned;
    return true;
}

void FlashAttentionKernel::setCmVariantOverride(int index)
{
    cmVariantOverride = index;
}


FlashAttentionKernel::PipelineSelection FlashAttentionKernel::pickPipelineVariant(
    uint32_t seqLenQ,
    uint32_t seqLenKV,
    bool isCausal)
{
    int wl2 = log2WaveSize(waveSize);

    // Helper: try to compile and return a Large pipeline for a specific tile.
    auto tryLarge = [&](int br, int bc) -> PipelineSelection
    {
        int ti = findLargeTileIndex(br, bc);
        if (ti < 0)
            return {};
        if (auto* p = ensureLargePipeline(ti))
            return {p, br, bc, 0, false, "flashAttention2"};
        return {};
    };

    // Helper: try to compile and return a Small pipeline for a specific tile.
    auto trySmall = [&](int br, int bc) -> PipelineSelection
    {
        int ti = findSmallTileIndex(br, bc);
        if (ti < 0)
            return {};
        if (auto* p = ensureSmallPipeline(ti, wl2))
            return {p, br, bc, 0, false, "flashAttention2_small"};
        return {};
    };

    // Helper: try to compile and return a Tiled pipeline for a specific br.
    auto tryTiled = [&](int br) -> PipelineSelection
    {
        int bi = findTiledBrIndex(br);
        if (bi < 0)
            return {};
        if (auto* p = ensureTiledPipeline(bi, wl2))
            return {p, br, (int)waveSize, 0, false, "flashAttention2_tiled"};
        return {};
    };

    // Helper: try to pick the best CM variant by searching cmCandidates.
    auto tryPickCmRule = [&]() -> PipelineSelection
    {
        if (cmCandidates.getCount() == 0)
            return {};

        // Determine desired tile based on sequence length heuristics.
        int desiredBr = 0, desiredBc = 0, desiredBk = 64;
        if (seqLenKV >= 2048)
        {
            desiredBr = 32;
            desiredBc = 256;
        }
        else if (seqLenKV >= 512)
        {
            desiredBr = 64;
            desiredBc = 64;
        }
        else
        {
            if (isCausal)
            {
                desiredBr = 32;
                desiredBc = 128;
            }
            else if (headDim >= 128)
            {
                desiredBr = 32;
                desiredBc = (seqLenKV >= 72) ? 128 : 64;
            }
            else
            {
                desiredBr = 64;
                desiredBc = 64;
            }
        }

        auto absInt = [](int v) { return v < 0 ? -v : v; };

        // Score all validated candidates and pick the best.
        const CmCandidateInfo* best = nullptr;
        int bestScore = 0;
        for (Index i = 0; i < cmCandidates.getCount(); i++)
        {
            const CmCandidateInfo& cm = cmCandidates[i];
            if (cm.isCausal != isCausal)
                continue;

            bool aligned = (seqLenQ % (uint32_t)cm.br) == 0 && (seqLenKV % (uint32_t)cm.bc) == 0;
            if (cm.seqAligned && !aligned)
                continue;

            int score = absInt(cm.br - desiredBr) + absInt(cm.bc - desiredBc);
            if (cm.bk != desiredBk)
                score += 1000;
            if (!aligned)
                score += 100;
            // Prefer aligned variant when sequence is aligned.
            if (aligned && !cm.seqAligned)
                score += 50;

            if (!best || score < bestScore ||
                (score == bestScore && (cm.br * cm.bc) > (best->br * best->bc)))
            {
                best = &cm;
                bestScore = score;
            }
        }

        if (best)
        {
            if (auto* p = ensureCmPipeline(best->tileIndex, best->isCausal, best->seqAligned))
                return {p, best->br, best->bc, best->bk, true, "flashAttention_cm"};
        }
        return {};
    };

    auto tryPickCmFiltered = [&](int brFilter, int bcFilter) -> PipelineSelection
    {
        // First pass: prefer aligned variant.
        for (Index i = 0; i < cmCandidates.getCount(); i++)
        {
            const CmCandidateInfo& cm = cmCandidates[i];
            if (cm.isCausal != isCausal)
                continue;
            if (brFilter > 0 && cm.br != brFilter)
                continue;
            if (bcFilter > 0 && cm.bc != bcFilter)
                continue;
            bool aligned = (seqLenQ % (uint32_t)cm.br) == 0 && (seqLenKV % (uint32_t)cm.bc) == 0;
            if (cm.seqAligned != aligned)
                continue;
            if (auto* p = ensureCmPipeline(cm.tileIndex, cm.isCausal, cm.seqAligned))
                return {p, cm.br, cm.bc, cm.bk, true, "flashAttention_cm"};
        }
        // Second pass: any match.
        for (Index i = 0; i < cmCandidates.getCount(); i++)
        {
            const CmCandidateInfo& cm = cmCandidates[i];
            if (cm.isCausal != isCausal)
                continue;
            if (brFilter > 0 && cm.br != brFilter)
                continue;
            if (bcFilter > 0 && cm.bc != bcFilter)
                continue;
            if (auto* p = ensureCmPipeline(cm.tileIndex, cm.isCausal, cm.seqAligned))
                return {p, cm.br, cm.bc, cm.bk, true, "flashAttention_cm"};
        }
        return {};
    };

    // --- CM path ---
    if ((algorithm == FlashAttentionAlgorithm::Auto || algorithm == FlashAttentionAlgorithm::Cm) &&
        cmEligible && cmCandidates.getCount() > 0 && qIsContiguousBuffer && kIsContiguousBuffer &&
        vIsContiguousBuffer)
    {
        // Bench override: force a specific cm candidate by index.
        if (cmVariantOverride >= 0 && cmVariantOverride < (int)cmCandidates.getCount())
        {
            const CmCandidateInfo& cm = cmCandidates[(Index)cmVariantOverride];
            if (cm.isCausal == isCausal)
            {
                bool aligned =
                    (seqLenQ % (uint32_t)cm.br) == 0 && (seqLenKV % (uint32_t)cm.bc) == 0;
                if (cm.seqAligned == aligned)
                {
                    if (auto* p = ensureCmPipeline(cm.tileIndex, cm.isCausal, cm.seqAligned))
                        return {p, cm.br, cm.bc, cm.bk, true, "flashAttention_cm"};
                }
            }
        }
        int brFilter = (algorithm == FlashAttentionAlgorithm::Cm) ? blockSizeR : 0;
        int bcFilter = (algorithm == FlashAttentionAlgorithm::Cm) ? blockSizeC : 0;
        if (blockSizeR == 0 && blockSizeC == 0)
        {
            auto sel = tryPickCmRule();
            if (sel.pipeline)
                return sel;
        }
        else
        {
            auto sel = tryPickCmFiltered(brFilter, bcFilter);
            if (sel.pipeline)
                return sel;
        }
        // Fall back to first available CM candidate.
        for (Index i = 0; i < cmCandidates.getCount(); i++)
        {
            const CmCandidateInfo& cm = cmCandidates[i];
            if (auto* p = ensureCmPipeline(cm.tileIndex, cm.isCausal, cm.seqAligned))
                return {p, cm.br, cm.bc, cm.bk, true, "flashAttention_cm"};
        }
    }

    // --- Forced algorithms ---
    if (algorithm == FlashAttentionAlgorithm::Large)
    {
        // If user specified fixed tile, use that; otherwise try preference order.
        if (blockSizeR > 0 && blockSizeC > 0)
        {
            auto sel = tryLarge(blockSizeR, blockSizeC);
            if (sel.pipeline)
                return sel;
        }
        for (int i = 0; i < kLargeTileCount; i++)
            if (auto* p = ensureLargePipeline(i))
                return {p, kLargeTiles[i].br, kLargeTiles[i].bc, 0, false, "flashAttention2"};
        return {};
    }
    if (algorithm == FlashAttentionAlgorithm::Cm)
    {
        // Already tried CM above; nothing else to do.
        return {};
    }
    if (algorithm == FlashAttentionAlgorithm::Small)
    {
        // Prefer bc=64 if available, else try bc=32 variants.
        auto sel = trySmall(8, 64);
        if (sel.pipeline)
            return sel;
        sel = trySmall(8, 32);
        if (sel.pipeline)
            return sel;
        sel = trySmall(4, 32);
        if (sel.pipeline)
            return sel;
        return {};
    }
    if (algorithm == FlashAttentionAlgorithm::Tiled)
    {
        // If user specified br, try just that; otherwise use preference order.
        if (blockSizeR > 0)
        {
            auto sel = tryTiled(blockSizeR);
            if (sel.pipeline)
                return sel;
        }
        int preferred = (seqLenQ >= 512) ? 16 : 8;
        for (int br : {preferred, 16, 8, 4})
        {
            auto sel = tryTiled(br);
            if (sel.pipeline)
                return sel;
        }
        return {};
    }

    // --- Auto mode: prefer tiled/small for short sequences ---
    if (blockSizeR == 0 && blockSizeC == 0)
    {
        bool preferSmall = (seqLenQ <= 256) && (headDim >= 128);

        if (preferSmall)
        {
            // For large headDim (e.g. 160), bc=32 is the only safe option under 48KB.
            auto sel = trySmall(8, 32);
            if (!sel.pipeline)
                sel = trySmall(8, 64);
            if (!sel.pipeline)
                sel = trySmall(4, 32);
            if (sel.pipeline)
                return sel;
        }

        if (seqLenQ <= 1024)
        {
            // Try tiled first.
            int preferred = (seqLenQ >= 512) ? 16 : 8;
            for (int br : {preferred, 16, 8, 4})
            {
                auto sel = tryTiled(br);
                if (sel.pipeline)
                    return sel;
            }
            // Fallback to small kernel if tiled is unavailable.
            bool wantBC64 =
                (seqLenKV >= 512) && fitsSharedMemoryBudgetBytes(64, headDim, 48 * 1024);
            if (wantBC64)
            {
                auto sel = trySmall(8, 64);
                if (sel.pipeline)
                    return sel;
            }
            for (auto& tile : kSmallTiles)
            {
                auto sel = trySmall(tile.br, tile.bc);
                if (sel.pipeline)
                    return sel;
            }
        }
    }

    // --- Large kernel fallback ---
    // Fixed tile override.
    if (blockSizeR > 0 && blockSizeC > 0)
    {
        auto sel = tryLarge(blockSizeR, blockSizeC);
        if (sel.pipeline)
            return sel;
        // Compile custom (non-predefined) tile as Large index 0 slot would not match.
        // Fall through to preference order.
    }

    // Heuristic preference order.
    bool largeS = (seqLenQ >= 2048) && (seqLenKV >= 2048);
    bool canUseBC64 = fitsSharedMemoryBudgetBytes(64, headDim, 48 * 1024);

    if (largeS && canUseBC64)
    {
        auto sel = tryLarge(128, 64);
        if (sel.pipeline)
            return sel;
    }
    for (auto& tile : kLargeTiles)
    {
        auto sel = tryLarge(tile.br, tile.bc);
        if (sel.pipeline)
            return sel;
    }

    // Ultimate fallback: force {32,32}.
    if (auto* p = ensureLargePipeline(findLargeTileIndex(32, 32)))
        return {p, 32, 32, 0, false, "flashAttention2"};

    return {};
}

void FlashAttentionKernel::packParamsCm(
    ParameterWriter& writer,
    EvalContext& evalCtx,
    SinkExprEvalContext& sinkEvalCtx,
    uint32_t seqLenQ,
    uint32_t seqLenKV,
    uint32_t numHeadsQ,
    uint32_t numHeadsKV,
    uint32_t batchSize,
    float scale,
    bool isCausal)
{
    SLANG_UNUSED(batchSize);

    auto getBufferAddress = [&](const ProgramNode& program, const char* name) -> uint64_t
    {
        if (program.bufferNodes.getCount() != 1 || !program.rootNode ||
            program.bufferNodes[0] != program.rootNode)
        {
            throw KernelValidationException(
                String("FlashAttentionKernel: ") + name +
                " must be a single contiguous buffer for flashAttention_cm.");
        }
        auto& tv = evalCtx.getBufferInput(program.bufferNodes[0]->sequenceNumber);
        if (!tv)
        {
            throw WeightNotExistException(
                String("FlashAttentionKernel: missing input buffer for ") + name + ".");
        }
        return tv.getDeviceAddress();
    };

    uint64_t qAddr = getBufferAddress(qProgram, "Q");
    uint64_t kAddr = getBufferAddress(kProgram, "K");
    uint64_t vAddr = getBufferAddress(vProgram, "V");

    writer.beginStruct();
    writer.writePointer(qAddr);
    writer.writePointer(kAddr);
    writer.writePointer(vAddr);

    outFuncProgram.pack(writer, evalCtx);
    sinkExpr.node->pack(writer, sinkEvalCtx);

    writer.write(seqLenQ);
    writer.write(seqLenKV);
    writer.write(numHeadsQ);
    writer.write(numHeadsKV);
    writer.write(headDim);
    writer.write(scale);

    uint32_t causalVal = isCausal ? 1 : 0;
    writer.write(causalVal);
    writer.endStruct();
}

void FlashAttentionKernel::packParamsGeneric(
    ParameterWriter& writer,
    EvalContext& evalCtx,
    SinkExprEvalContext& sinkEvalCtx,
    uint32_t seqLenQ,
    uint32_t seqLenKV,
    uint32_t numHeadsQ,
    uint32_t numHeadsKV,
    uint32_t batchSize,
    float scale,
    bool isCausal)
{
    SLANG_UNUSED(batchSize);

    // Pack according to FlashAttentionParams struct layout (CDataLayout)
    writer.beginStruct();
    // 1. Expressions (TQ, TK, TV, FOut)
    qProgram.pack(writer, evalCtx);
    kProgram.pack(writer, evalCtx);
    vProgram.pack(writer, evalCtx);
    outFuncProgram.pack(writer, evalCtx);

    sinkExpr.node->pack(writer, sinkEvalCtx);

    // 2. Fixed members
    writer.write(seqLenQ);
    writer.write(seqLenKV);
    writer.write(numHeadsQ);
    writer.write(numHeadsKV);
    writer.write(scale);

    // bool is declared as uint(4 bytes) in Slang cbuffer
    uint32_t causalVal = isCausal ? 1 : 0;
    writer.write(causalVal);

    writer.endStruct();
}

void FlashAttentionKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    EvalContext& evalCtx,
    uint32_t seqLenQ,
    uint32_t seqLenKV,
    uint32_t numHeadsQ,
    uint32_t numHeadsKV,
    uint32_t batchSize,
    float scale,
    bool isCausal)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "FlashAttentionKernel");
    for (Index i = 0; i < evalCtx.bufferInputs.getCount(); i++)
    {
        auto& tv = evalCtx.bufferInputs[i];
        if (tv)
            validateTensorElementType(tv, "input", elementType, "FlashAttentionKernel");
    }

    // Validate that Q, K, V expressions resolve to expected shapes [B, H, S, D]
    // after any permutations are applied. This catches shape format mismatches.
    if (numHeadsKV == 0 || numHeadsQ == 0 || (numHeadsQ % numHeadsKV) != 0)
    {
        throw KernelValidationException(
            "FlashAttention: numHeadsQ must be a positive multiple of numHeadsKV.");
    }
    Shape expectedQ{(int)batchSize, (int)numHeadsQ, (int)seqLenQ, headDim};
    Shape expectedKV{(int)batchSize, (int)numHeadsKV, (int)seqLenKV, headDim};

    Shape actualQ = qExpr.node->resolveShape(evalCtx);
    Shape actualK = kExpr.node->resolveShape(evalCtx);
    Shape actualV = vExpr.node->resolveShape(evalCtx);

    if (actualQ != expectedQ)
    {
        StringBuilder sb;
        sb << "FlashAttention: Q shape mismatch. Expected [B=" << batchSize << ", H=" << numHeadsQ
           << ", S=" << seqLenQ << ", D=" << headDim << "] but got [" << actualQ[0] << ", "
           << actualQ[1] << ", " << actualQ[2] << ", " << actualQ[3]
           << "]. Check that input is in the correct format.";
        throw ShapeMismatchException(sb.toString());
    }
    if (actualK != expectedKV)
    {
        StringBuilder sb;
        sb << "FlashAttention: K shape mismatch. Expected [B=" << batchSize << ", H=" << numHeadsKV
           << ", S=" << seqLenKV << ", D=" << headDim << "] but got [" << actualK[0] << ", "
           << actualK[1] << ", " << actualK[2] << ", " << actualK[3]
           << "]. Check that input is in the correct format.";
        throw ShapeMismatchException(sb.toString());
    }
    if (actualV != expectedKV)
    {
        StringBuilder sb;
        sb << "FlashAttention: V shape mismatch. Expected [B=" << batchSize << ", H=" << numHeadsKV
           << ", S=" << seqLenKV << ", D=" << headDim << "] but got [" << actualV[0] << ", "
           << actualV[1] << ", " << actualV[2] << ", " << actualV[3]
           << "]. Check that input is in the correct format.";
        throw ShapeMismatchException(sb.toString());
    }

    PipelineSelection selection = pickPipelineVariant(seqLenQ, seqLenKV, isCausal);
    if (!selection.pipeline)
        throw KernelValidationException(
            "FlashAttentionKernel: no valid pipeline variants available.");

    uint32_t br = (uint32_t)selection.br;
    uint32_t bc = (uint32_t)selection.bc;

    List<uint8_t> paramData;
    ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
    SinkExprEvalContext sinkEvalCtx;
    sinkEvalCtx.outputBuffer = output;
    sinkEvalCtx.logicalShape = Shape{(int)batchSize, (int)numHeadsQ, (int)seqLenQ, (int)headDim};

    if (selection.isCm)
    {
        packParamsCm(
            writer,
            evalCtx,
            sinkEvalCtx,
            seqLenQ,
            seqLenKV,
            numHeadsQ,
            numHeadsKV,
            batchSize,
            scale,
            isCausal);
    }
    else
    {
        packParamsGeneric(
            writer,
            evalCtx,
            sinkEvalCtx,
            seqLenQ,
            seqLenKV,
            numHeadsQ,
            numHeadsKV,
            batchSize,
            scale,
            isCausal);
    }

    // Dispatch:
    // X = Row blocks
    // Y = Heads
    // Z = Batch
    uint32_t gridX = (seqLenQ + br - 1) / br;
    uint32_t gridY = numHeadsQ;
    uint32_t gridZ = batchSize;

    const char* labelOverride = nullptr;
    String label;
    if (task.context->isCollectingPerfMeasurements())
    {
        StringBuilder sb;
        sb << selection.entryPoint;
        if (String(selection.entryPoint) == "flashAttention2_small")
        {
            sb << " WPB=" << br;
            sb << " BC=" << bc;
        }
        else
        {
            sb << " BR=" << br;
            sb << " BC=" << bc;
            if (selection.isCm)
                sb << " BK=" << selection.bk;
        }
        sb << " D=" << headDim << " B=" << batchSize << " Hq=" << numHeadsQ << " Hkv=" << numHeadsKV
           << " Sq=" << seqLenQ << " Skv=" << seqLenKV << " causal=" << (isCausal ? 1 : 0)
           << " T=" << getSlangElementTypeName(elementType);
        label = sb.toString();
        labelOverride = label.getBuffer();
    }

    task.dispatchKernel(selection.pipeline, gridX, gridY, gridZ, paramData, labelOverride);
}

// ============================================================================
// IKernel overrides
// ============================================================================

SlangResult FlashAttentionKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    uint32_t slots = countProgramInputSlots(qProgram);
    slots = mergeSlotCount(slots, countProgramInputSlots(kProgram));
    slots = mergeSlotCount(slots, countProgramInputSlots(vProgram));
    slots = mergeSlotCount(slots, countProgramInputSlots(outFuncProgram));
    *outCount = slots;
    return SLANG_OK;
}

SlangResult FlashAttentionKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    uint32_t slots = countProgramUniformConstantSlots(qProgram);
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(kProgram));
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(vProgram));
    slots = mergeSlotCount(slots, countProgramUniformConstantSlots(outFuncProgram));
    *outCount = slots;
    return SLANG_OK;
}

SlangResult FlashAttentionKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output || !dynamicParams)
        return SLANG_E_INVALID_ARG;
    auto* header = static_cast<const DynParamHeader*>(dynamicParams);
    if (header->structType != DynParamType::FlashAttention)
        return SLANG_E_INVALID_ARG;
    auto* params = static_cast<const FlashAttentionDynParams*>(dynamicParams);
    try
    {
        EvalContext ctx;
        ctx.bufferInputs = ConstArrayView<TensorView>(inputs, inputCount);
        ctx.uniformConstants = ConstArrayView<float>(uniformConstants, uniformConstantCount);

        float scale = params->scale;
        if (scale == 0.0f)
            scale = 1.0f / sqrtf((float)headDim);

        queueExecuteImpl(
            *asTask(task), *output, ctx,
            params->seqLenQ, params->seqLenKV,
            params->numHeadsQ, params->numHeadsKV,
            params->batchSize, scale, isCausal);
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
    catch (const std::exception& e)
    {
        setLastError(context, e.what());
        return SLANG_FAIL;
    }
}

} // namespace mlkl
