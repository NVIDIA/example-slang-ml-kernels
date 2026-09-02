// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "linear.h"

#include "exceptions.h"
#include "kernel-base.h"
#include "kernel-com-bridge.h"
#include "safetensors-reader.h"

namespace mlkl
{

using namespace Slang;

namespace
{
// Must match THREAD_M/THREAD_N in `linear.slang` linearTiled.
static const int kLinearTiledThreadM = 4;
static const int kLinearTiledThreadN = 4;
} // namespace


static const int kTransposePerm[2] = {1, 0};


static uint32_t pickCoopMatWgSize(int tileM, int tileN, int tileK)
{
    auto isMultipleOf16 = [](int v) { return (v & 15) == 0; };
    if (!isMultipleOf16(tileM) || !isMultipleOf16(tileN) || !isMultipleOf16(tileK))
        return 0;
    if (tileM < 32)
        return 0;
    // Empirical constraints on this backend:
    // - WG=128 supports tileN/tileK >= 16
    // - WG=256 requires tileN >= 16 and tileK >= 32
    if (tileN >= 32 && tileK >= 32)
        return 256;
    if (tileN >= 16 && tileK >= 16)
        return 128;
    return 0;
}

struct CmTileChoice
{
    int tileM = 0;
    int tileN = 0;
    int tileK = 0;
};

static bool pickCmTileRuleBased(int m, int n, int k, CmTileChoice& out)
{
    // Extreme huge-M + skinny-N (streaming)
    if (m >= 65536 && n <= 256)
    {
        if (n <= 128)
        {
            out = {128, 64, 64};
            return true;
        }
        if (k >= 512 && n >= 192 && n <= 256)
        {
            out = {32, 128, 64};
            return true;
        }
        out = {128, 64, 32};
        return true;
    }

    // Very small-M (latency bound)
    if (m <= 256)
    {
        if (n >= 3840)
        {
            out = {32, 64, 64};
            return true;
        }
        if (n >= 2048 && m >= 128 && k <= 1024)
        {
            out = {32, 64, 128};
            return true;
        }
        out = {32, 32, 128};
        return true;
    }

    // Small-to-mid M (<=512)
    if (m <= 512)
    {
        if (k >= 4096 && n >= 1024 && n <= 2048)
        {
            out = {32, 64, 128};
            return true;
        }
        if (k >= 2048 && k < 4096 && n >= 1024 && n <= 2048)
        {
            out = {32, 64, 64};
            return true;
        }
        if (n >= 3840 || k >= 4096)
        {
            out = {64, 64, 64};
            return true;
        }
        if (k >= 1920 || k <= 640)
        {
            out = {32, 64, 128};
            return true;
        }
        out = {32, 64, 64};
        return true;
    }

    // Mid M (<=2048)
    if (m <= 2048)
    {
        if (n >= 1920)
        {
            out = {64, 64, 64};
            return true;
        }
        if (n <= 640 && k >= 512 && k <= 768)
        {
            out = {64, 32, 64};
            return true;
        }
        out = {32, 64, 64};
        return true;
    }

    // Default
    if (k < 16 || n < 16)
    {
        out = {32, 32, 32};
        return true;
    }
    out = {64, 64, 64};
    return true;
}

// Predefined CM tile configs — all tiles that pickCmTileRuleBased can return,
// plus the auto-tile default (64,64,32).
struct LinearCmTileConfig
{
    int tileM;
    int tileN;
    int tileK;
};

static const LinearCmTileConfig kLinearCmTiles[] = {
    {128, 64, 64}, // 0
    {32, 128, 64}, // 1
    {128, 64, 32}, // 2
    {32, 64, 64},  // 3
    {32, 64, 128}, // 4
    {32, 32, 128}, // 5
    {64, 64, 64},  // 6
    {64, 32, 64},  // 7
    {32, 32, 32},  // 8
    {64, 64, 32},  // 9 - auto default
};
static constexpr int kLinearCmTileCount = (int)(sizeof(kLinearCmTiles) / sizeof(kLinearCmTiles[0]));

static int findLinearCmTileIndex(int m, int n, int k)
{
    for (int i = 0; i < kLinearCmTileCount; i++)
        if (kLinearCmTiles[i].tileM == m && kLinearCmTiles[i].tileN == n &&
            kLinearCmTiles[i].tileK == k)
            return i;
    return -1;
}

LinearKernel::LinearKernel(
    InferencingContext* context,
    ElementType inputElementType,
    ElementType weightElementType,
    ExprImpl inputExpr,
    ExprImpl outputExpr,
    SinkExprImpl sinkExpr,
    int inputVectorLength,
    int outputVectorLength,
    int tileM,
    int tileN,
    int tileK,
    bool useScales)
    : context(context)
    , inputElementType(inputElementType)
    , weightElementType(weightElementType)
    , storageElementType(resolveSinkStorageElementType(sinkExpr, inputElementType))
    , inputVectorLength(inputVectorLength)
    , outputVectorLength(outputVectorLength)
    , sinkExpr(sinkExpr)
    , tileM(tileM)
    , tileN(tileN)
    , tileK(tileK)
    , useScales(useScales)
{
    // Default bias type: same as input, except FP8 uses Float16 (FP8 bias would lose precision).
    // loadParams() overrides this with the actual bias format from the file.
    biasElementType =
        (inputElementType == ElementType::FloatE4M3 || inputElementType == ElementType::FloatE5M2)
            ? ElementType::Float16
            : inputElementType;
    autoTileEnabled = (tileM == 0 && tileN == 0 && tileK == 0);
    if (!autoTileEnabled)
    {
        if (tileM < 2)
            throw KernelValidationException("LinearKernel: tileM must be >= 2");
        if (tileN < 2)
            throw KernelValidationException("LinearKernel: tileN must be >= 2");
        if (tileK < 2)
            throw KernelValidationException("LinearKernel: tileK must be >= 2");
    }
    else
    {
        this->tileM = 64;
        this->tileN = 64;
        this->tileK = 32;
        tileM = this->tileM;
        tileN = this->tileN;
        tileK = this->tileK;
    }

    int globalRegCounter = 0;
    inputProgram = compileExprToInputProgram(inputExpr, &globalRegCounter, 2);
    outputProgram = compileExprToOutputProgram(outputExpr, &globalRegCounter, 2);
    inputProgram.name = "linear.inputProgram";
    outputProgram.name = "linear.outputProgram";

    // Store type names for deferred pipeline compilation.
    specInputElemType = getSlangElementTypeName(inputElementType);
    specWeightElemType = getSlangElementTypeName(weightElementType);
    specBiasElemType = getSlangElementTypeName(biasElementType);
    specInputType = inputProgram.getSlangTypeName(inputElementType);
    specSinkType = sinkExpr.node->getSlangTypeName(
        inputElementType,
        outputProgram.outputRank,
        inputElementType);
    specOutType = outputProgram.getSlangTypeName(inputElementType);

    const uint32_t maxThreads = context->getDevice()->getInfo().limits.maxComputeThreadsPerGroup;

    const bool isFp8Input =
        (inputElementType == ElementType::FloatE4M3 || inputElementType == ElementType::FloatE5M2);
    const bool isFp8Weight =
        (weightElementType == ElementType::FloatE4M3 ||
         weightElementType == ElementType::FloatE5M2);
    const bool isFp8Any = isFp8Input || isFp8Weight;

    bool coopMatEligible = isElementTypeSupportedByCoopMat(inputElementType) &&
                           isElementTypeSupportedByCoopMat(weightElementType) &&
                           context->isTensorCoreEnabled() && ((inputVectorLength & 3) == 0) &&
                           ((outputVectorLength & 3) == 0);

    // Step 1: Check cooperative matrix support (without compiling).
    // For the default tile, verify the device actually supports the coopmat combo.
    if (coopMatEligible)
    {
        bool cmOk = true;
        if (isFp8Any)
        {
            // Vulkan coopmat fp8 requires K granularity 32 and M/N multiples of 16.
            if ((tileK & 31) != 0 || (tileM & 15) != 0 || (tileN & 15) != 0)
                cmOk = false;
        }
        // The cm kernel converts matA to weightElementType before MMA,
        // so hardware sees weightElementType for both A and B.
        // Accumulator and result are always Float32.
        if (cmOk && isCoopMatSupported(
                        context,
                        weightElementType,
                        weightElementType,
                        ElementType::Float32,
                        ElementType::Float32,
                        tileM,
                        tileN,
                        tileK,
                        true))
        {
            uint32_t wgSize = pickCoopMatWgSize(tileM, tileN, tileK);
            if (wgSize > 0 && wgSize <= maxThreads)
                useCoopMat = true;
        }
    }

    // Step 2: Check tiled (non-cm) viability (always, as fallback for cm).
    {
        int threadsX = tileN / kLinearTiledThreadN;
        int threadsY = tileM / kLinearTiledThreadM;
        if (threadsX < 1)
            threadsX = 1;
        if (threadsY < 1)
            threadsY = 1;
        const uint32_t tiledThreads = (uint32_t)threadsX * (uint32_t)threadsY;
        if (tiledThreads <= maxThreads)
        {
            tiledViable = true;
        }
        else
        {
            logInfo(
                "LinearKernel: skip linearTiled (WG=%ux%u=%u exceeds max %u)\n",
                (uint32_t)threadsX,
                (uint32_t)threadsY,
                tiledThreads,
                maxThreads);
        }
    }

    // Pre-size cm pipeline slots (all null — compiled lazily).
    pipelinesCm.setCount(kLinearCmTileCount * 2);

    // Pipelines are compiled lazily on first use in queueExecute().
}

rhi::IComputePipeline* LinearKernel::ensureGemvPipeline()
{
    if (!gemvPipeline)
    {
        String args[] = {
            String(tileM),
            String(tileN),
            String(tileK),
            String(useScales ? "true" : "false"),
            specInputElemType,
            specWeightElemType,
            specBiasElemType,
            specInputType,
            specSinkType,
            specOutType};
        gemvPipeline = context->createComputePipeline("linearGemv", makeConstArrayView(args));
    }
    return gemvPipeline.get();
}

rhi::IComputePipeline* LinearKernel::ensureTiledPipeline()
{
    if (!tiledPipeline)
    {
        String args[] = {
            String(tileM),
            String(tileN),
            String(tileK),
            String(useScales ? "true" : "false"),
            specInputElemType,
            specWeightElemType,
            specBiasElemType,
            specInputType,
            specSinkType,
            specOutType};
        tiledPipeline = context->createComputePipeline("linearTiled", makeConstArrayView(args));
    }
    return tiledPipeline.get();
}

rhi::IComputePipeline* LinearKernel::ensureCmPipeline(
    int tileM,
    int tileN,
    int tileK,
    bool inBounds)
{
    // Look up slot: predefined array for known tiles, explicit fallback for custom tiles.
    int ti = findLinearCmTileIndex(tileM, tileN, tileK);
    int explicitIdx = inBounds ? 1 : 0;
    bool usePredefined = (ti >= 0);
    int slotIdx = usePredefined ? (ti * 2 + explicitIdx) : explicitIdx;

    auto& slot = usePredefined ? pipelinesCm[slotIdx] : cmExplicitPipelines[slotIdx];
    if (slot)
        return slot.get();

    // Validate this tile combination against device capabilities.
    const bool isFp8Any =
        (inputElementType == ElementType::FloatE4M3 || inputElementType == ElementType::FloatE5M2 ||
         weightElementType == ElementType::FloatE4M3 ||
         weightElementType == ElementType::FloatE5M2);
    if (isFp8Any)
    {
        if ((tileK & 31) != 0 || (tileM & 15) != 0 || (tileN & 15) != 0)
            return nullptr;
    }
    if (!isCoopMatSupported(
            context,
            weightElementType,
            weightElementType,
            ElementType::Float32,
            ElementType::Float32,
            tileM,
            tileN,
            tileK,
            true))
        return nullptr;

    uint32_t wgSize = pickCoopMatWgSize(tileM, tileN, tileK);
    if (wgSize == 0 || wgSize > context->getDevice()->getInfo().limits.maxComputeThreadsPerGroup)
        return nullptr;

    String args[] = {
        String(wgSize),
        String(tileM),
        String(tileN),
        String(tileK),
        String(inBounds ? "true" : "false"),
        String(useScales ? "true" : "false"),
        specInputElemType,
        specWeightElemType,
        specBiasElemType,
        specInputType,
        specSinkType,
        specOutType};
    slot = context->createComputePipeline("linearTiled_cm", makeConstArrayView(args));
    return slot.get();
}


void LinearKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    const EvalContext& ctx,
    LinearAlgorithm algorithm)
{
    // Validate element types
    validateTensorElementType(output, "output", storageElementType, "LinearKernel");
    for (auto bufferNode : inputProgram.bufferNodes)
        validateTensorElementType(
            ctx.getBufferInput(bufferNode->sequenceNumber),
            "input",
            inputElementType,
            "LinearKernel");

    // Validate Input/Output Shapes.
    auto inputShape = inputProgram.resolveShape(ctx);
    int batchSize = inputShape[0];
    if (inputShape.getRank() != 2)
    {
        throw ShapeMismatchException("Input tensor must be rank 2 (batch_size, input_size).");
    }
    if (inputShape.dims[inputShape.rank - 1] != inputVectorLength)
    {
        throw ShapeMismatchException("Input tensor's last dimension does not match input size.");
    }
    if (inputShape.getRank() > 1)
    {
        if (inputShape[0] != batchSize)
            throw ShapeMismatchException(
                "Input tensor's batch size does not match output batch size.");
    }
    else
    {
        if (batchSize != 1)
            throw ShapeMismatchException("Input tensor is missing batch dimension.");
    }

    int outputSize = outputVectorLength;

    // 2. Prepare Parameter Data (depends on weights pointer chosen per-kernel)
    auto buildParamData = [&](uint64_t weightsAddr) -> List<uint8_t>
    {
        List<uint8_t> paramData;
        ParameterWriter writer(paramData, getLayoutRules(context->getDeviceType()));
        writer.beginStruct();

        // A. Pack inputProgram (TIn)
        logInfo("LinearParams pack: start=%zu\n", paramData.getCount());
        inputProgram.pack(writer, ctx);
        logInfo("LinearParams pack: after inputProgram=%zu\n", paramData.getCount());

        // B. Pack outputProgram (FOut)
        outputProgram.pack(writer, ctx);
        logInfo("LinearParams pack: after outputProgram=%zu\n", paramData.getCount());

        // C. Pack Sink (TSink)
        SinkExprEvalContext sinkCtx;
        sinkCtx.outputBuffer = output;
        sinkCtx.logicalShape = Shape{batchSize, outputSize};
        sinkCtx.bufferInputs = ctx.bufferInputs;
        sinkCtx.uniformConstants = ctx.uniformConstants;
        this->sinkExpr.node->pack(writer, sinkCtx);
        logInfo("LinearParams pack: after sink=%zu\n", paramData.getCount());

        // D. Pack Weight and Bias Pointers
        writer.writePointer(weightsAddr);
        writer.writePointer(
            biasesTensor ? biasesTensor->getView().getDeviceAddress() : (uint64_t)0);
        logInfo("LinearParams pack: after weights/bias=%zu\n", paramData.getCount());

        // E. Pack Scales (inputScale is pre-inverted; outputScale is fully combined)
        float combinedOutputScale = inputScale * weightScale * outputScale;
        float invInputScale = (inputScale != 0.0f) ? (1.0f / inputScale) : 0.0f;
        writer.write(invInputScale);
        writer.write(combinedOutputScale);
        logInfo("LinearParams pack: after scales=%zu\n", paramData.getCount());

        // F. Pack Scalars (M, K, N, has_bias)
        writer.write((uint32_t)batchSize);         // M
        writer.write((uint32_t)inputVectorLength); // K
        writer.write((uint32_t)outputSize);        // N
        writer.write((uint32_t)(biasesTensor ? 1 : 0));
        writer.endStruct();
        logInfo(
            "LinearParams pack: final=%zu (maxAlign=%zu)\n",
            paramData.getCount(),
            writer.maxAlignment);
        return paramData;
    };

    // Determine effective algorithm
    LinearAlgorithm effectiveAlgorithm = algorithm;
    if (algorithm == LinearAlgorithm::Auto)
    {
        // Use GEMV for small M (rows). This is great for tiny projections (e.g. time embedding
        // M=2), but tends to lose badly once M grows (e.g. CLIP shapes prefer tiled GEMM on this
        // backend).
        static const int GEMV_TINY_MAX_M = 32;

        if (batchSize <= GEMV_TINY_MAX_M)
            effectiveAlgorithm = LinearAlgorithm::Gemv;
        else
            effectiveAlgorithm = LinearAlgorithm::Tiled;
    }

    if (effectiveAlgorithm == LinearAlgorithm::Tiled && !useCoopMat && !tiledViable)
    {
        if (algorithm == LinearAlgorithm::Tiled)
            throw KernelValidationException("LinearKernel: tiled pipeline unavailable.");
        effectiveAlgorithm = LinearAlgorithm::Gemv;
    }

    if (effectiveAlgorithm == LinearAlgorithm::Gemv)
    {
        auto* pipeline = ensureGemvPipeline();

        // Warp-cooperative GEMV dispatch:
        // - Block has 8 warps (256 threads)
        // - Each warp handles 4 output columns
        // - Dispatch: x = ceil(N / 32), y = M, z = 1
        static const int GEMV_COLS_PER_BLOCK = 32; // Must match linearGemv constants
        int gridX = (outputSize + GEMV_COLS_PER_BLOCK - 1) / GEMV_COLS_PER_BLOCK;
        const char* labelOverride = nullptr;
        String label;
        if (task.context->isCollectingPerfMeasurements())
        {
            String inputLabel = inputProgram.rootNode
                                    ? inputProgram.rootNode->toStringWithContext(&ctx, 1)
                                    : String("null");
            SinkExprEvalContext sinkCtx;
            sinkCtx.outputBuffer = output;
            sinkCtx.logicalShape = Shape{batchSize, outputSize};
            sinkCtx.bufferInputs = ctx.bufferInputs;
            sinkCtx.uniformConstants = ctx.uniformConstants;
            String sinkLabel =
                sinkExpr.node ? sinkExpr.node->toStringWithContext(&sinkCtx, 1) : String("null");
            label =
                (StringBuilder() << "linearGemv TM=" << tileM << " TN=" << tileN << " TK=" << tileK
                                 << " M=" << batchSize << " K=" << inputVectorLength
                                 << " N=" << outputSize
                                 << " Tin=" << getSlangElementTypeName(inputElementType)
                                 << " In=" << inputLabel << " Sink=" << sinkLabel);
            labelOverride = label.getBuffer();
        }
        auto paramData = buildParamData(weightsTensor->getView().getDeviceAddress());
        task.dispatchKernel(
            pipeline,
            (uint32_t)gridX,
            (uint32_t)batchSize,
            1,
            paramData,
            labelOverride);
    }
    else
    {
        // Tiled GEMM
        rhi::IComputePipeline* pipeline = nullptr;
        int tM = tileM;
        int tN = tileN;
        int tK = tileK;
        bool cmInBoundsUsed = false;
        bool usingCm = false;

        if (useCoopMat && task.context->isTensorCoreEnabled())
        {
            // Pick tile size: use rule-based selection when auto-tiling, else use explicit tile.
            if (autoTileEnabled)
            {
                CmTileChoice ruleChoice;
                if (pickCmTileRuleBased(batchSize, outputSize, inputVectorLength, ruleChoice))
                {
                    tM = ruleChoice.tileM;
                    tN = ruleChoice.tileN;
                    tK = ruleChoice.tileK;
                }
            }

            bool inputInBounds = (batchSize % tM) == 0 && (inputVectorLength % tK) == 0 &&
                                 ((inputVectorLength & 3) == 0);
            bool weightInBounds =
                (outputSize % tN) == 0 && (inputVectorLength % tK) == 0 && ((outputSize & 3) == 0);

            bool wantInBounds = false;
            if (cmBoundsOverride == LinearCmBoundsOverride::ForceGeneral)
                wantInBounds = false;
            else if (cmBoundsOverride == LinearCmBoundsOverride::ForceInBounds)
                wantInBounds = true;
            else
                wantInBounds = (inputInBounds && weightInBounds);

            pipeline = ensureCmPipeline(tM, tN, tK, wantInBounds);
            if (pipeline)
            {
                cmInBoundsUsed = wantInBounds;
                usingCm = true;
            }
        }

        // Fall back to tiled (non-cm) if cm was not available or tile not supported.
        if (!pipeline)
        {
            tM = tileM;
            tN = tileN;
            tK = tileK;
            pipeline = ensureTiledPipeline();
        }

        int gridX = (outputSize + tN - 1) / tN;
        int gridY = (batchSize + tM - 1) / tM;
        const char* labelOverride = nullptr;
        String label;
        if (task.context->isCollectingPerfMeasurements())
        {
            String inputLabel = inputProgram.rootNode
                                    ? inputProgram.rootNode->toStringWithContext(&ctx, 1)
                                    : String("null");
            SinkExprEvalContext sinkCtx;
            sinkCtx.outputBuffer = output;
            sinkCtx.logicalShape = Shape{batchSize, outputSize};
            sinkCtx.bufferInputs = ctx.bufferInputs;
            sinkCtx.uniformConstants = ctx.uniformConstants;
            String sinkLabel =
                sinkExpr.node ? sinkExpr.node->toStringWithContext(&sinkCtx, 1) : String("null");
            label =
                (StringBuilder() << (usingCm ? "linearTiled_cm" : "linearTiled") << " TM=" << tM
                                 << " TN=" << tN << " TK=" << tK << " M=" << batchSize
                                 << " K=" << inputVectorLength << " N=" << outputSize
                                 << " Tin=" << getSlangElementTypeName(inputElementType)
                                 << " In=" << inputLabel << " Sink=" << sinkLabel
                                 << (cmInBoundsUsed ? " IB" : ""));
            labelOverride = label.getBuffer();
        }
        auto paramData = buildParamData(weightsTensor->getView().getDeviceAddress());
        task.dispatchKernel(
            pipeline,
            (uint32_t)gridX,
            (uint32_t)gridY,
            1,
            paramData,
            labelOverride);
    }
}

// ============================================================================
// ParallelLinearKernel
// ============================================================================

ParallelLinearKernel::ParallelLinearKernel(
    InferencingContext* context,
    ElementType inputElementType,
    ElementType weightElementType,
    ExprImpl inputExpr,
    ExprImpl outputExpr,
    SinkExprImpl sinkExpr,
    int inputVectorLength,
    int outputVectorLength,
    int numPartitions,
    int tileM,
    int tileN,
    int tileK,
    bool useScales)
    : context(context)
    , inputElementType(inputElementType)
    , weightElementType(weightElementType)
    , inputExpr(inputExpr)
    , outputExpr(outputExpr)
    , sinkExpr(sinkExpr)
    , inputVectorLength(inputVectorLength)
    , outputVectorLength(outputVectorLength)
    , numPartitions(numPartitions)
    , tileM(tileM)
    , tileN(tileN)
    , tileK(tileK)
    , useScales(useScales)
{
    if (numPartitions <= 0)
        throw KernelValidationException("ParallelLinearKernel: numPartitions must be > 0");
    if (inputVectorLength <= 0 || outputVectorLength <= 0)
        throw KernelValidationException("ParallelLinearKernel: invalid vector length");

    partitionedSink = partition(sinkExpr, 1, (uint32_t)outputVectorLength);
    inner = new LinearKernel(
        context,
        inputElementType,
        weightElementType,
        inputExpr,
        outputExpr,
        partitionedSink,
        inputVectorLength,
        outputVectorLength * numPartitions,
        tileM,
        tileN,
        tileK,
        useScales);
}

void ParallelLinearKernel::queueExecuteImpl(
    InferencingTask& task,
    TensorView output,
    const EvalContext& ctx,
    LinearAlgorithm algorithm)
{
    inner->weightsTensor = weightsTensor;
    inner->biasesTensor = biasesTensor;
    inner->inputScale = inputScale;
    inner->weightScale = weightScale;
    inner->outputScale = outputScale;
    inner->queueExecuteImpl(task, output, ctx, algorithm);
}

// ============================================================================
// ParallelLinearKernel -- IKernel overrides
// ============================================================================

SlangResult ParallelLinearKernel::getInputSlotCount(uint32_t* outCount)
{
    return inner->getInputSlotCount(outCount);
}

SlangResult ParallelLinearKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    return inner->getUniformConstantSlotCount(outCount);
}

SlangResult ParallelLinearKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = (uint32_t)(numPartitions * 2); // N weights + N biases
    return SLANG_OK;
}

SlangResult ParallelLinearKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    uint32_t total = (uint32_t)(numPartitions * 2);
    if (index >= total)
        return SLANG_E_INVALID_ARG;

    // Thread-local suffix buffers (max 16 partitions should be plenty).
    static thread_local char suffixBufs[32][64];

    if (index < (uint32_t)numPartitions)
    {
        outInfo->role = ParameterName::Weight;
        outInfo->required = true;
        snprintf(suffixBufs[index], 64, ".%d.weight", (int)index);
        outInfo->defaultSuffix = suffixBufs[index];
    }
    else
    {
        int biasIdx = (int)index - numPartitions;
        outInfo->role = ParameterName::Bias;
        outInfo->required = false;
        snprintf(suffixBufs[index], 64, ".%d.bias", biasIdx);
        outInfo->defaultSuffix = suffixBufs[index];
    }
    return SLANG_OK;
}

SlangResult ParallelLinearKernel::loadParams(
    IWeightFile* file,
    const WeightBinding* bindings,
    uint32_t bindingCount)
{
    if (!file || !bindings)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Collect weight/bias bindings in order, and pick up FP8 scale bindings.
        List<String> weightNames;
        List<String> biasNames;
        const char* wsName = nullptr;
        const char* isName = nullptr;
        const char* osName = nullptr;
        for (uint32_t i = 0; i < bindingCount; i++)
        {
            if (bindings[i].role == ParameterName::Weight)
                weightNames.add(String(bindings[i].tensorName));
            else if (bindings[i].role == ParameterName::Bias)
                biasNames.add(String(bindings[i].tensorName));
            else if (bindings[i].role == ParameterName::WeightScale && !wsName)
                wsName = bindings[i].tensorName;
            else if (bindings[i].role == ParameterName::InputScale && !isName)
                isName = bindings[i].tensorName;
            else if (bindings[i].role == ParameterName::OutputScale && !osName)
                osName = bindings[i].tensorName;
        }

        if (weightNames.getCount() != numPartitions)
            return SLANG_E_INVALID_ARG;
        if (biasNames.getCount() != 0 && biasNames.getCount() != numPartitions)
            return SLANG_E_INVALID_ARG;

        // Read FP8 scales from weight file if provided.
        if (wsName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(wsName, &info)))
                weightScale = readScalarFloat(info);
        }
        if (isName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(isName, &info)))
                inputScale = readScalarFloat(info);
        }
        if (osName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(osName, &info)))
                outputScale = readScalarFloat(info);
        }

        auto* reader = getReader(file);

        // Use the bias element type that the inner kernel was compiled with.
        ElementType biasElemType = inner->biasElementType;

        Shape srcShape(outputVectorLength, inputVectorLength);
        Shape destShape(inputVectorLength, outputVectorLength * numPartitions);
        weightsTensor =
            context
                ->createTensor(weightElementType, destShape, 0, nullptr, "parallel_linear_weights");
        if (!weightsTensor)
            return SLANG_FAIL;

        if (biasNames.getCount() > 0)
        {
            // Log if file bias precision is lower than the compiled pipeline expects.
            for (Index i = 0; i < biasNames.getCount(); i++)
            {
                if (biasNames[i].getLength() > 0 &&
                    reader->hasTensor(biasNames[i].getUnownedSlice()))
                {
                    const SafeTensorInfo* info =
                        reader->getTensorInfo(biasNames[i].getUnownedSlice());
                    if (info && getElementTypeSize(info->dtype) < getElementTypeSize(biasElemType))
                    {
                        logInfo(
                            "ParallelLinearKernel::loadParams: bias precision (%s) is lower "
                            "than expected (%s), converting to %s\n",
                            getSlangElementTypeName(info->dtype),
                            getSlangElementTypeName(biasElemType),
                            getSlangElementTypeName(biasElemType));
                    }
                    break;
                }
            }
            biasesTensor = context->createTensor(
                biasElemType,
                Shape(outputVectorLength * numPartitions),
                0,
                nullptr,
                "parallel_linear_biases");
            if (!biasesTensor)
                return SLANG_FAIL;
        }
        else
        {
            biasesTensor = nullptr;
        }

        int zeroOffset2[2] = {0, 0};
        int perm[2] = {1, 0};
        int zeroOffset1[1] = {0};

        auto task = context->createTask();
        List<RefPtr<TensorImpl>> tempSources;
        tempSources.setCount(0);

        for (Index i = 0; i < weightNames.getCount(); i++)
        {
            const SafeTensorInfo* weightInfo =
                reader->getTensorInfo(weightNames[i].getUnownedSlice());
            if (!weightInfo || weightInfo->shape.getRank() != 2 ||
                weightInfo->shape[0] != outputVectorLength ||
                weightInfo->shape[1] != inputVectorLength)
            {
                return SLANG_E_INVALID_ARG;
            }
            WeightData weights = reader->getTensorData(weightNames[i].getUnownedSlice());
            RefPtr<TensorImpl> srcTensor = context->uploadOrConvertTensorWithShape(
                weights,
                weightElementType,
                srcShape,
                "parallel_linear_weights_src");
            if (!srcTensor)
                return SLANG_FAIL;
            tempSources.add(srcTensor);

            int destOffset[2] = {0, int(i) * outputVectorLength};
            context->blit(
                task,
                weightsTensor->getView(),
                makeConstArrayView(destOffset),
                srcTensor->getView(),
                makeConstArrayView(zeroOffset2),
                srcShape,
                makeConstArrayView(perm),
                true);

            if (biasesTensor && biasNames[i].getLength() > 0 &&
                reader->hasTensor(biasNames[i].getUnownedSlice()))
            {
                const SafeTensorInfo* biasInfo =
                    reader->getTensorInfo(biasNames[i].getUnownedSlice());
                if (!biasInfo || biasInfo->shape.getRank() != 1 ||
                    biasInfo->shape[0] != outputVectorLength)
                {
                    return SLANG_E_INVALID_ARG;
                }
                WeightData bias = reader->getTensorData(biasNames[i].getUnownedSlice());
                RefPtr<TensorImpl> biasTensor = context->uploadOrConvertTensorWithShape(
                    bias,
                    biasElemType,
                    Shape(outputVectorLength),
                    "parallel_linear_bias_src");
                if (!biasTensor)
                    return SLANG_FAIL;
                tempSources.add(biasTensor);
                int biasDestOffset[1] = {int(i) * outputVectorLength};
                int biasPerm[1] = {0};
                context->blit(
                    task,
                    biasesTensor->getView(),
                    makeConstArrayView(biasDestOffset),
                    biasTensor->getView(),
                    makeConstArrayView(zeroOffset1),
                    Shape(outputVectorLength),
                    makeConstArrayView(biasPerm),
                    true);
            }
        }

        task.execute();

        inner->weightsTensor = weightsTensor;
        inner->biasesTensor = biasesTensor;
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

SlangResult ParallelLinearKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Propagate weights/scales to inner kernel.
        inner->weightsTensor = weightsTensor;
        inner->biasesTensor = biasesTensor;
        inner->inputScale = inputScale;
        inner->weightScale = weightScale;
        inner->outputScale = outputScale;

        // Delegate to inner LinearKernel's COM queueExecute.
        return inner->queueExecute(
            task,
            output,
            inputs,
            inputCount,
            uniformConstants,
            uniformConstantCount,
            dynamicParams);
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

// ============================================================================
// LinearKernel -- IKernel overrides
// ============================================================================

static const ParameterInfo kLinearParams[] = {
    {ParameterName::Weight, true, ".weight"},
    {ParameterName::Bias, false, ".bias"},
    {ParameterName::WeightScale, false, ".weight_scale"},
    {ParameterName::InputScale, false, ".input_scale"},
    {ParameterName::OutputScale, false, ".output_scale"},
};
static const uint32_t kLinearParamCount = sizeof(kLinearParams) / sizeof(kLinearParams[0]);

SlangResult LinearKernel::getInputSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount =
        mergeSlotCount(countProgramInputSlots(inputProgram), countProgramInputSlots(outputProgram));
    return SLANG_OK;
}

SlangResult LinearKernel::getUniformConstantSlotCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = mergeSlotCount(
        countProgramUniformConstantSlots(inputProgram),
        countProgramUniformConstantSlots(outputProgram));
    return SLANG_OK;
}

SlangResult LinearKernel::getParameterCount(uint32_t* outCount)
{
    if (!outCount)
        return SLANG_E_INVALID_ARG;
    *outCount = kLinearParamCount;
    return SLANG_OK;
}

SlangResult LinearKernel::getParameterInfo(uint32_t index, ParameterInfo* outInfo)
{
    if (!outInfo)
        return SLANG_E_INVALID_ARG;
    if (index >= kLinearParamCount)
        return SLANG_E_INVALID_ARG;
    *outInfo = kLinearParams[index];
    return SLANG_OK;
}

SlangResult LinearKernel::loadParams(
    IWeightFile* file,
    const WeightBinding* bindings,
    uint32_t bindingCount)
{
    if (!file || !bindings)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Validate all binding roles
        String error;
        SLANG_RETURN_ON_FAIL(validateBindingRoles(
            bindings,
            bindingCount,
            kLinearParams,
            kLinearParamCount,
            "LinearKernel",
            error));

        const char* weightName = findBinding(bindings, bindingCount, ParameterName::Weight);
        const char* biasName = findBinding(bindings, bindingCount, ParameterName::Bias);
        if (!weightName)
            return SLANG_E_INVALID_ARG;

        // Validate that BiasScale isn't provided without Bias
        if (findBinding(bindings, bindingCount, ParameterName::BiasScale) && !biasName)
            return SLANG_E_INVALID_ARG;

        auto* reader = getReader(file);
        UnownedStringSlice wSlice(weightName);

        // Verify weight shape (or infer dimensions if not specified at creation time).
        const SafeTensorInfo* weightInfo = reader->getTensorInfo(wSlice);
        if (!weightInfo || weightInfo->shape.getRank() != 2)
            return SLANG_E_INVALID_ARG;

        if (outputVectorLength == 0)
            outputVectorLength = weightInfo->shape[0];
        if (inputVectorLength == 0)
            inputVectorLength = weightInfo->shape[1];

        if (weightInfo->shape[0] != outputVectorLength || weightInfo->shape[1] != inputVectorLength)
            return SLANG_E_INVALID_ARG;

        logInfo(
            "Loading Linear Layer from SafeTensors: inputSize=%d, outputSize=%d\n",
            inputVectorLength,
            outputVectorLength);

        // Read weights: SafeTensors linear weights are [N, K] (out, in).
        // Store transposed [K, N] on GPU for coalesced weight loads.
        WeightData weights = reader->getTensorData(wSlice);
        Shape sourceShape(outputVectorLength, inputVectorLength);
        Shape destShape(inputVectorLength, outputVectorLength);

        weightsTensor =
            context->createTensor(weightElementType, destShape, 0, nullptr, "linear_weights");
        if (!weightsTensor)
            return SLANG_FAIL;

        context->blit(
            weightsTensor->getView(),
            weights,
            sourceShape,
            makeConstArrayView(kTransposePerm));

        // Read bias if provided.
        if (biasName)
        {
            UnownedStringSlice bSlice(biasName);
            if (bSlice.getLength() > 0 && reader->hasTensor(bSlice))
            {
                const SafeTensorInfo* biasInfo = reader->getTensorInfo(bSlice);
                if (!biasInfo)
                    return SLANG_FAIL;
                if (getElementTypeSize(biasInfo->dtype) < getElementTypeSize(biasElementType))
                {
                    logInfo(
                        "LinearKernel::loadParams: bias precision (%s) is lower than expected "
                        "(%s), converting to %s\n",
                        getSlangElementTypeName(biasInfo->dtype),
                        getSlangElementTypeName(biasElementType),
                        getSlangElementTypeName(biasElementType));
                }
                WeightData bias = reader->getTensorData(bSlice);
                biasesTensor =
                    context->uploadOrConvertTensor(bias, biasElementType, "linear_biases");
            }
            else
            {
                biasesTensor = nullptr;
            }
        }
        else
        {
            biasesTensor = nullptr;
        }

        // Load optional quantization scales
        const char* wsName = findBinding(bindings, bindingCount, ParameterName::WeightScale);
        const char* isName = findBinding(bindings, bindingCount, ParameterName::InputScale);
        const char* osName = findBinding(bindings, bindingCount, ParameterName::OutputScale);
        if (wsName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(wsName, &info)))
                weightScale = readScalarFloat(info);
        }
        if (isName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(isName, &info)))
                inputScale = readScalarFloat(info);
        }
        if (osName)
        {
            WeightInfo info;
            if (SLANG_SUCCEEDED(file->getWeightInfo(osName, &info)))
                outputScale = readScalarFloat(info);
        }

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

SlangResult LinearKernel::queueExecute(
    ITask* task,
    const TensorView* output,
    const TensorView* inputs,
    uint32_t inputCount,
    const float* uniformConstants,
    uint32_t uniformConstantCount,
    const void* dynamicParams)
{
    if (!task || !output)
        return SLANG_E_INVALID_ARG;
    try
    {
        // Apply per-dispatch quantization scales from DynParams.
        if (dynamicParams)
        {
            auto* header = static_cast<const DynParamHeader*>(dynamicParams);
            if (header->structType == DynParamType::Linear)
            {
                auto* params = static_cast<const LinearDynParams*>(dynamicParams);
                inputScale = params->inputScale;
                weightScale = params->weightScale;
                outputScale = params->outputScale;
            }
        }

        EvalContext ctx;
        ctx.bufferInputs = ConstArrayView<TensorView>(inputs, inputCount);
        ctx.uniformConstants = ConstArrayView<float>(uniformConstants, uniformConstantCount);
        queueExecuteImpl(*asTask(task), *output, ctx, algorithmOverride);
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

// ============================================================================
// loadParamFromTensorView -- LinearKernel
// ============================================================================

static RefPtr<TensorImpl> tensorImplFromView(const TensorView& view)
{
    RefPtr<TensorImpl> impl = new TensorImpl();
    impl->buffer = view.bufferView.buffer;
    impl->elementType = view.elementType;
    impl->shape = view.shape;
    return impl;
}

SlangResult LinearKernel::loadParamFromTensorView(
    const WeightTensorViewBinding* bindings,
    uint32_t bindingCount)
{
    if (!bindings)
        return SLANG_E_INVALID_ARG;
    try
    {
        for (uint32_t i = 0; i < bindingCount; i++)
        {
            switch (bindings[i].role)
            {
            case ParameterName::Weight:
                weightsTensor = tensorImplFromView(bindings[i].view);
                break;
            case ParameterName::Bias:
                biasesTensor = tensorImplFromView(bindings[i].view);
                break;
            case ParameterName::InputScale:
                inputScale = bindings[i].constantValue;
                break;
            case ParameterName::WeightScale:
                weightScale = bindings[i].constantValue;
                break;
            case ParameterName::OutputScale:
                outputScale = bindings[i].constantValue;
                break;
            default:
                return SLANG_E_INVALID_ARG;
            }
        }
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
}

// ============================================================================
// loadParamFromTensorView -- ParallelLinearKernel
// ============================================================================

SlangResult ParallelLinearKernel::loadParamFromTensorView(
    const WeightTensorViewBinding* bindings,
    uint32_t bindingCount)
{
    if (!bindings)
        return SLANG_E_INVALID_ARG;
    try
    {
        for (uint32_t i = 0; i < bindingCount; i++)
        {
            switch (bindings[i].role)
            {
            case ParameterName::Weight:
                weightsTensor = tensorImplFromView(bindings[i].view);
                break;
            case ParameterName::Bias:
                biasesTensor = tensorImplFromView(bindings[i].view);
                break;
            case ParameterName::InputScale:
                inputScale = bindings[i].constantValue;
                break;
            case ParameterName::WeightScale:
                weightScale = bindings[i].constantValue;
                break;
            case ParameterName::OutputScale:
                outputScale = bindings[i].constantValue;
                break;
            default:
                return SLANG_E_INVALID_ARG;
            }
        }
        return SLANG_OK;
    }
    catch (const Slang::Exception& e)
    {
        setLastError(context, e.Message);
        return SLANG_FAIL;
    }
}

} // namespace mlkl
