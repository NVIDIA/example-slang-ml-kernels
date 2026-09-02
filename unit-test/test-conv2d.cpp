// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "conv2d.h"
#include "example-base/test-utils.h"
#include "test-framework.h"
#include "test-kernels.h"

#include <random>

using namespace mlkl;
enum class InputExprKind
{
    Offset,
};

struct Conv2DWorkload
{
    int N;
    int H;
    int W;
    int Cin;
    int Cout;
    int K;
    int S;
    int P;
};

static uint16_t floatToHalfBits(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));

    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exponent = int32_t((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFF;

    if (exponent <= 0)
    {
        if (exponent < -10)
            return (uint16_t)sign;
        mantissa |= 0x800000;
        uint32_t shift = uint32_t(1 - exponent);
        uint32_t mant = mantissa >> shift;
        if (mantissa & (1u << (shift - 1)))
            mant += (mant & 1u);
        return (uint16_t)(sign | (mant >> 13));
    }
    else if (exponent >= 31)
    {
        return (uint16_t)(sign | 0x7C00);
    }

    mantissa = mantissa + 0x1000;
    if (mantissa & 0x800000)
    {
        mantissa = 0;
        exponent += 1;
        if (exponent >= 31)
            return (uint16_t)(sign | 0x7C00);
    }

    return (uint16_t)(sign | (uint32_t(exponent) << 10) | (mantissa >> 13));
}

static float halfBitsToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;

    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            uint32_t bits = sign;
            float f;
            memcpy(&f, &bits, sizeof(float));
            return f;
        }
        exponent = 1;
        while ((mantissa & 0x400) == 0)
        {
            mantissa <<= 1;
            exponent--;
        }
        mantissa &= 0x3FF;
        exponent = exponent - 15 + 127;
    }
    else if (exponent == 31)
    {
        uint32_t bits = sign | 0x7F800000 | (mantissa << 13);
        float f;
        memcpy(&f, &bits, sizeof(float));
        return f;
    }
    else
    {
        exponent = exponent - 15 + 127;
    }

    uint32_t bits = sign | (uint32_t(exponent) << 23) | (mantissa << 13);
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

static float quantizeHalfScalar(float x)
{
    return halfBitsToFloat(floatToHalfBits(x));
}

static float applyInputExpr(InputExprKind kind, float x)
{
    return kind == InputExprKind::Offset ? (x + 0.125f) : x;
}

static Index idxNHWC(int n, int h, int w, int c, int H, int W, int C)
{
    return ((Index(n) * H + h) * W + w) * C + c;
}

static Index idxNCHW(int n, int c, int h, int w, int H, int W, int C)
{
    return ((Index(n) * C + c) * H + h) * W + w;
}

static void cpuConv2D(
    const Conv2DWorkload& wl,
    const List<float>& input,
    const List<float>& weightsIOKO,
    const List<float>& bias,
    TensorLayout layout,
    InputExprKind inputExpr,
    float outputOffset,
    List<float>& output)
{
    int OH = (wl.H + wl.P * 2 - wl.K) / wl.S + 1;
    int OW = (wl.W + wl.P * 2 - wl.K) / wl.S + 1;

    output.setCount(Index(wl.N) * OH * OW * wl.Cout);
    memset(output.getBuffer(), 0, sizeof(float) * output.getCount());

    for (int n = 0; n < wl.N; ++n)
    {
        for (int oh = 0; oh < OH; ++oh)
        {
            for (int ow = 0; ow < OW; ++ow)
            {
                for (int oc = 0; oc < wl.Cout; ++oc)
                {
                    float sum = bias[oc];
                    for (int kh = 0; kh < wl.K; ++kh)
                    {
                        for (int kw = 0; kw < wl.K; ++kw)
                        {
                            int ih = oh * wl.S + kh - wl.P;
                            int iw = ow * wl.S + kw - wl.P;
                            if (ih < 0 || ih >= wl.H || iw < 0 || iw >= wl.W)
                                continue;
                            for (int ic = 0; ic < wl.Cin; ++ic)
                            {
                                Index inIdx = (layout == TensorLayout::NHWC)
                                                  ? idxNHWC(n, ih, iw, ic, wl.H, wl.W, wl.Cin)
                                                  : idxNCHW(n, ic, ih, iw, wl.H, wl.W, wl.Cin);
                                float inVal = input[inIdx];
                                inVal = applyInputExpr(inputExpr, inVal);
                                int64_t wIdx = ((int64_t)ic * wl.K + kh) * wl.K * wl.Cout +
                                               (int64_t)kw * wl.Cout + oc;
                                float wVal = weightsIOKO[wIdx];
                                sum += inVal * wVal;
                            }
                        }
                    }

                    Index outIdx = (layout == TensorLayout::NHWC)
                                       ? idxNHWC(n, oh, ow, oc, OH, OW, wl.Cout)
                                       : idxNCHW(n, oc, oh, ow, OH, OW, wl.Cout);
                    output[outIdx] = sum + outputOffset;
                }
            }
        }
    }
}

static void cpuConv2DHalfAccum(
    const Conv2DWorkload& wl,
    const List<float>& input,
    const List<float>& weightsIOKO,
    const List<float>& bias,
    TensorLayout layout,
    InputExprKind inputExpr,
    float outputOffset,
    List<float>& output)
{
    int OH = (wl.H + wl.P * 2 - wl.K) / wl.S + 1;
    int OW = (wl.W + wl.P * 2 - wl.K) / wl.S + 1;

    output.setCount(Index(wl.N) * OH * OW * wl.Cout);
    memset(output.getBuffer(), 0, sizeof(float) * output.getCount());

    for (int n = 0; n < wl.N; ++n)
    {
        for (int oh = 0; oh < OH; ++oh)
        {
            for (int ow = 0; ow < OW; ++ow)
            {
                for (int oc = 0; oc < wl.Cout; ++oc)
                {
                    float sum = quantizeHalfScalar(bias[oc]);
                    for (int kh = 0; kh < wl.K; ++kh)
                    {
                        for (int kw = 0; kw < wl.K; ++kw)
                        {
                            int ih = oh * wl.S + kh - wl.P;
                            int iw = ow * wl.S + kw - wl.P;
                            if (ih < 0 || ih >= wl.H || iw < 0 || iw >= wl.W)
                                continue;
                            for (int ic = 0; ic < wl.Cin; ++ic)
                            {
                                Index inIdx = (layout == TensorLayout::NHWC)
                                                  ? idxNHWC(n, ih, iw, ic, wl.H, wl.W, wl.Cin)
                                                  : idxNCHW(n, ic, ih, iw, wl.H, wl.W, wl.Cin);
                                float inVal = applyInputExpr(inputExpr, input[inIdx]);
                                inVal = quantizeHalfScalar(inVal);
                                float wVal = weightsIOKO
                                    [((int64_t)ic * wl.K + kh) * wl.K * wl.Cout +
                                     (int64_t)kw * wl.Cout + oc];
                                wVal = quantizeHalfScalar(wVal);
                                float prod = quantizeHalfScalar(inVal * wVal);
                                sum = quantizeHalfScalar(sum + prod);
                            }
                        }
                    }

                    Index outIdx = (layout == TensorLayout::NHWC)
                                       ? idxNHWC(n, oh, ow, oc, OH, OW, wl.Cout)
                                       : idxNCHW(n, oc, oh, ow, OH, OW, wl.Cout);
                    output[outIdx] = quantizeHalfScalar(sum + outputOffset);
                }
            }
        }
    }
}


static bool isWinogradEligible(const Conv2DWorkload& wl)
{
    bool aligned = (wl.Cin % 4 == 0) && (wl.Cout % 4 == 0);
    return wl.K == 3 && wl.S == 1 && wl.P == 1 && aligned;
}

static void initRandomDiscrete(List<float>& data, int count, uint32_t seed)
{
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, 3);
    static const float kValues[] = {0.25f, 0.5f, 0.75f, 1.0f};
    data.setCount(count);
    for (int i = 0; i < count; ++i)
        data[i] = kValues[dist(gen)];
}

struct PreparedWorkload
{
    Conv2DWorkload wl;
    List<float> inputNHWC;
    List<float> weights;
    List<float> bias;
    List<float> inputNHWC_f16;
    List<float> weights_f16;
    List<float> bias_f16;
    bool f16Ready = false;
    List<float> inputPacked[2];
    bool inputPackedReady[2] = {false, false};
    List<float> inputPacked_f16[2];
    bool inputPackedF16Ready[2] = {false, false};
    RefPtr<TensorImpl> inputTensor[2][2];
    List<float> expected[2][2][2];
    bool expectedReady[2][2][2] = {
        {{false, false}, {false, false}},
        {{false, false}, {false, false}}};
};

static int layoutIndex(TensorLayout layout)
{
    return layout == TensorLayout::NHWC ? 0 : 1;
}
static int exprIndex(InputExprKind expr)
{
    return expr == InputExprKind::Offset ? 0 : 0;
}
static int dtypeIndex(ElementType type)
{
    return type == ElementType::Float16 ? 0 : 1;
}

static void quantizeToHalf(const List<float>& src, List<float>& dst)
{
    List<uint16_t> tmp;
    floatToHalf(src, tmp);
    halfToFloat(tmp, dst);
}

static void prepareF16Data(PreparedWorkload& data)
{
    if (data.f16Ready)
        return;
    quantizeToHalf(data.inputNHWC, data.inputNHWC_f16);
    quantizeToHalf(data.weights, data.weights_f16);
    quantizeToHalf(data.bias, data.bias_f16);
    data.f16Ready = true;
}

static void prepareInputPacked(PreparedWorkload& data, TensorLayout layout)
{
    int l = layoutIndex(layout);
    if (data.inputPackedReady[l])
        return;
    data.inputPacked[l].setCount(data.inputNHWC.getCount());
    const Conv2DWorkload& wl = data.wl;
    for (int n = 0; n < wl.N; ++n)
    {
        for (int h = 0; h < wl.H; ++h)
        {
            for (int w = 0; w < wl.W; ++w)
            {
                for (int c = 0; c < wl.Cin; ++c)
                {
                    Index srcIdx = idxNHWC(n, h, w, c, wl.H, wl.W, wl.Cin);
                    Index dstIdx = (layout == TensorLayout::NHWC)
                                       ? idxNHWC(n, h, w, c, wl.H, wl.W, wl.Cin)
                                       : idxNCHW(n, c, h, w, wl.H, wl.W, wl.Cin);
                    data.inputPacked[l][dstIdx] = data.inputNHWC[srcIdx];
                }
            }
        }
    }
    data.inputPackedReady[l] = true;
}

static void prepareInputPackedF16(PreparedWorkload& data, TensorLayout layout)
{
    int l = layoutIndex(layout);
    if (data.inputPackedF16Ready[l])
        return;
    prepareInputPacked(data, layout);
    quantizeToHalf(data.inputPacked[l], data.inputPacked_f16[l]);
    data.inputPackedF16Ready[l] = true;
}

static TensorView getInputTensor(
    InferencingContext* ctx,
    PreparedWorkload& data,
    TensorLayout layout,
    ElementType elementType)
{
    int l = layoutIndex(layout);
    int d = dtypeIndex(elementType);
    if (data.inputTensor[l][d])
        return data.inputTensor[l][d]->getView();

    prepareInputPacked(data, layout);
    Shape inputShape = (layout == TensorLayout::NHWC)
                           ? Shape(data.wl.N, data.wl.H, data.wl.W, data.wl.Cin)
                           : Shape(data.wl.N, data.wl.Cin, data.wl.H, data.wl.W);

    if (elementType == ElementType::Float16)
    {
        List<uint16_t> inputHalf;
        floatToHalf(data.inputPacked[l], inputHalf);
        data.inputTensor[l][d] = ctx->createTensor(
            ElementType::Float16,
            inputShape,
            inputHalf.getCount() * sizeof(uint16_t),
            inputHalf.getBuffer());
    }
    else if (elementType == ElementType::BFloat16)
    {
        WeightData wd(
            ElementType::Float32,
            data.inputPacked[l].getBuffer(),
            data.inputPacked[l].getCount() * sizeof(float));
        data.inputTensor[l][d] = ctx->uploadOrConvertTensorWithShape(
            wd,
            ElementType::BFloat16,
            inputShape,
            "conv2d_input_bf16");
    }
    else
    {
        data.inputTensor[l][d] = ctx->createTensor(
            ElementType::Float32,
            inputShape,
            data.inputPacked[l].getCount() * sizeof(float),
            data.inputPacked[l].getBuffer());
    }

    return data.inputTensor[l][d]->getView();
}

static const List<float>& getExpectedOutput(
    PreparedWorkload& data,
    InputExprKind inputExpr,
    TensorLayout layout,
    ElementType elementType,
    ConvolutionAlgorithm algorithm)
{
    int e = exprIndex(inputExpr);
    int l = layoutIndex(layout);
    int d = dtypeIndex(elementType);
    if (!data.expectedReady[e][l][d])
    {
        const List<float>* input = &data.inputNHWC;
        const List<float>* weights = &data.weights;
        const List<float>* bias = &data.bias;
        if (layout == TensorLayout::NCHW)
        {
            if (elementType == ElementType::Float16)
            {
                prepareInputPackedF16(data, layout);
                input = &data.inputPacked_f16[l];
            }
            else
            {
                prepareInputPacked(data, layout);
                input = &data.inputPacked[l];
            }
        }
        if (elementType == ElementType::Float16)
        {
            prepareF16Data(data);
            weights = &data.weights_f16;
            bias = &data.bias_f16;
            if (layout == TensorLayout::NHWC)
                input = &data.inputNHWC_f16;
        }
        cpuConv2D(
            data.wl,
            *input,
            *weights,
            *bias,
            layout,
            inputExpr,
            -0.25f,
            data.expected[e][l][d]);
        data.expectedReady[e][l][d] = true;
    }
    return data.expected[e][l][d];
}

static SlangResult runConv2DCase(
    InferencingContext* ctx,
    PreparedWorkload& data,
    ConvolutionAlgorithm algorithm,
    TensorLayout layout,
    ElementType elementType,
    InputExprKind inputExpr)
{
    const Conv2DWorkload& wl = data.wl;
    int OH = (wl.H + wl.P * 2 - wl.K) / wl.S + 1;
    int OW = (wl.W + wl.P * 2 - wl.K) / wl.S + 1;

    String algoName = (algorithm == ConvolutionAlgorithm::GemmCoopMat)
                          ? "GemmCoopMat"
                          : (algorithm == ConvolutionAlgorithm::Winograd ? "Winograd" : "Gemm");
    String layoutName = (layout == TensorLayout::NHWC) ? "NHWC" : "NCHW";
    String dtypeName = (elementType == ElementType::Float16) ? "F16" : "F32";
    String testName =
        (StringBuilder() << "conv2d_matrix/" << algoName << "/" << layoutName << "/" << dtypeName
                         << "/N" << wl.N << "_H" << wl.H << "_W" << wl.W << "_C" << wl.Cin << "_K"
                         << wl.Cout << "_k" << wl.K << "_s" << wl.S << "_p" << wl.P)
            .produceString();

    // Build expressions
    ExprImpl inputExprNode = ExprImpl(ctx->getOrCreateBufferExprNode(0)) + 0.125f;
    ExprImpl outputExprNode = kernelOutput() - 0.25f;

    Conv2DKernelDescInternal desc;
    desc.kernelSize = wl.K;
    desc.stride = wl.S;
    desc.padding = wl.P;
    desc.inChannels = wl.Cin;
    desc.outChannels = wl.Cout;
    desc.n = wl.N;
    desc.h = wl.H;
    desc.w = wl.W;
    desc.algorithm = algorithm;
    desc.layout = layout;
    desc.elementType = elementType;
    desc.inputExpr = inputExprNode;
    desc.outputExpr = outputExprNode;
    desc.sinkExpr = bufferSink();
    desc.name = "conv2d_matrix";

    Conv2DKernel kernel(ctx, desc);

    kernel.pendingWeights = WeightData(data.weights);
    kernel.pendingBiases = WeightData(data.bias);
    kernel.pendingLayout = WeightLayout::IKKO;

    TensorView inputBuffer = getInputTensor(ctx, data, layout, elementType);

    Shape outputShape = (layout == TensorLayout::NHWC)
                            ? Shape(wl.N, OH, OW, wl.Cout)
                            : Shape(wl.N, wl.Cout, OH, OW);
    auto outputBuffer = ctx->allocScratchTensor(elementType, outputShape, "test_output");

    auto task = ctx->createTask();
    queueExecuteCom(kernel, task, outputBuffer, inputBuffer);
    task.execute();

    // CPU reference
    const List<float>& expected =
        getExpectedOutput(data, inputExpr, layout, elementType, algorithm);

    bool ok = (elementType == ElementType::Float16) ? checkOutputHalf(ctx, outputBuffer, expected)
                                                    : checkOutput(ctx, outputBuffer, expected);

    if (!ok)
    {
        printf("[FAILED] %s: output mismatch\n", testName.getBuffer());
        return SLANG_FAIL;
    }
    return SLANG_OK;
}

MLKL_TEST(Conv2DMatrix)
{
    auto* ctx = testCtx->inferencingCtx;

    Conv2DWorkload workloads[] = {
        {1, 64, 64, 64, 128, 1, 1, 0},  // 1x1, p=0
        {1, 32, 32, 64, 64, 3, 1, 1},   // 3x3, p=1
        {2, 64, 64, 128, 128, 3, 1, 1}, // 3x3, p=1 (tuned)
    };

    InputExprKind inputExprs[] = {InputExprKind::Offset};

    ConvolutionAlgorithm algorithms[] = {
        ConvolutionAlgorithm::Gemm,
        ConvolutionAlgorithm::Winograd,
        ConvolutionAlgorithm::GemmCoopMat,
    };

    for (const auto& wl : workloads)
    {
        PreparedWorkload data;
        data.wl = wl;
        // Use deterministic discrete values in [0.25, 1.0] to reduce FP16 noise while
        // still exercising a range of values.
        uint32_t seed = uint32_t(wl.N * 131 + wl.H * 17 + wl.W * 7 + wl.Cin * 3 + wl.Cout);
        initRandomDiscrete(data.inputNHWC, wl.N * wl.H * wl.W * wl.Cin, seed + 1);
        initRandomDiscrete(data.weights, wl.K * wl.K * wl.Cin * wl.Cout, seed + 2);
        initRandomDiscrete(data.bias, wl.Cout, seed + 3);

        for (auto inputExpr : inputExprs)
        {
            for (auto algo : algorithms)
            {
                for (int layoutIdx = 0; layoutIdx < 2; ++layoutIdx)
                {
                    TensorLayout layout = layoutIdx == 0 ? TensorLayout::NHWC : TensorLayout::NCHW;

                    // Layout support
                    if (algo != ConvolutionAlgorithm::GemmCoopMat && layout != TensorLayout::NHWC)
                        continue;

                    // CoopMat requires tensor cores enabled
                    if (algo == ConvolutionAlgorithm::GemmCoopMat && !ctx->isTensorCoreEnabled())
                        continue;

                    // Winograd eligibility
                    if (algo == ConvolutionAlgorithm::Winograd && !isWinogradEligible(wl))
                        continue;

                    for (ElementType elementType : {ElementType::Float16, ElementType::Float32})
                    {
                        if (algo == ConvolutionAlgorithm::GemmCoopMat &&
                            elementType != ElementType::Float16)
                            continue;

                        SLANG_RETURN_ON_FAIL(
                            runConv2DCase(ctx, data, algo, layout, elementType, inputExpr));
                    }
                }
            }
        }
    }

    return SLANG_OK;
}

// ============================================================================
// BFloat16 Conv2D: compare Gemm vs GemmCoopMat
// ============================================================================
MLKL_TEST(Conv2DBFloat16Cm)
{
    auto* ctx = testCtx->inferencingCtx;

    if (!ctx->isTensorCoreEnabled())
    {
        printf("  TensorImpl cores not available, skipping.\n");
        return SLANG_OK;
    }

    Conv2DWorkload workloads[] = {
        {1, 32, 32, 64, 64, 3, 1, 1},   // 3x3 typical VAE size
        {1, 16, 16, 128, 128, 3, 1, 1}, // 3x3 deeper
        {1, 64, 64, 32, 64, 3, 1, 1},   // 3x3 early layer
    };

    for (const auto& wl : workloads)
    {
        PreparedWorkload data;
        data.wl = wl;
        uint32_t seed = uint32_t(wl.N * 131 + wl.H * 17 + wl.W * 7 + wl.Cin * 3 + wl.Cout);
        initRandomDiscrete(data.inputNHWC, wl.N * wl.H * wl.W * wl.Cin, seed + 1);
        initRandomDiscrete(data.weights, wl.K * wl.K * wl.Cin * wl.Cout, seed + 2);
        initRandomDiscrete(data.bias, wl.Cout, seed + 3);

        int OH = (wl.H + wl.P * 2 - wl.K) / wl.S + 1;
        int OW = (wl.W + wl.P * 2 - wl.K) / wl.S + 1;
        size_t outSize = (size_t)wl.N * OH * OW * wl.Cout;

        // Run Gemm (reference)
        List<float> gemmResult;
        {
            Conv2DKernelDescInternal desc;
            desc.kernelSize = wl.K;
            desc.stride = wl.S;
            desc.padding = wl.P;
            desc.inChannels = wl.Cin;
            desc.outChannels = wl.Cout;
            desc.n = wl.N;
            desc.h = wl.H;
            desc.w = wl.W;
            desc.algorithm = ConvolutionAlgorithm::Gemm;
            desc.layout = TensorLayout::NHWC;
            desc.elementType = ElementType::BFloat16;
            desc.inputExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
            desc.outputExpr = kernelOutput();
            desc.sinkExpr = bufferSink();
            desc.name = "conv2d_bf16_gemm";

            Conv2DKernel kernel(ctx, desc);
            kernel.pendingWeights = WeightData(data.weights);
            kernel.pendingBiases = WeightData(data.bias);
            kernel.pendingLayout = WeightLayout::IKKO;

            TensorView inputBuf =
                getInputTensor(ctx, data, TensorLayout::NHWC, ElementType::BFloat16);
            auto outputBuf = ctx->allocScratchTensor(
                ElementType::BFloat16, Shape(wl.N, OH, OW, wl.Cout), "bf16_gemm_output");

            auto task = ctx->createTask();
            queueExecuteCom(kernel, task, outputBuf, inputBuf);
            task.execute();

            gemmResult = ctx->readTensorAsFloat(outputBuf);
        }

        // Run GemmCoopMat
        List<float> cmResult;
        {
            Conv2DKernelDescInternal desc;
            desc.kernelSize = wl.K;
            desc.stride = wl.S;
            desc.padding = wl.P;
            desc.inChannels = wl.Cin;
            desc.outChannels = wl.Cout;
            desc.n = wl.N;
            desc.h = wl.H;
            desc.w = wl.W;
            desc.algorithm = ConvolutionAlgorithm::GemmCoopMat;
            desc.layout = TensorLayout::NHWC;
            desc.elementType = ElementType::BFloat16;
            desc.inputExpr = ExprImpl(ctx->getOrCreateBufferExprNode(0));
            desc.outputExpr = kernelOutput();
            desc.sinkExpr = bufferSink();
            desc.name = "conv2d_bf16_cm";

            Conv2DKernel kernel(ctx, desc);
            kernel.pendingWeights = WeightData(data.weights);
            kernel.pendingBiases = WeightData(data.bias);
            kernel.pendingLayout = WeightLayout::IKKO;

            TensorView inputBuf =
                getInputTensor(ctx, data, TensorLayout::NHWC, ElementType::BFloat16);
            auto outputBuf = ctx->allocScratchTensor(
                ElementType::BFloat16, Shape(wl.N, OH, OW, wl.Cout), "bf16_cm_output");

            auto task = ctx->createTask();
            queueExecuteCom(kernel, task, outputBuf, inputBuf);
            task.execute();

            cmResult = ctx->readTensorAsFloat(outputBuf);
        }

        // Compare
        if (gemmResult.getCount() != cmResult.getCount())
        {
            printf(
                "  [FAILED] N=%d H=%d W=%d Cin=%d Cout=%d K=%d: size mismatch\n",
                wl.N,
                wl.H,
                wl.W,
                wl.Cin,
                wl.Cout,
                wl.K);
            return SLANG_FAIL;
        }

        auto matchLabel = StringUtil::makeStringWithFormat(
            "BF16 CM vs Gemm N=%d H=%d W=%d Cin=%d Cout=%d K=%d",
            wl.N,
            wl.H,
            wl.W,
            wl.Cin,
            wl.Cout,
            wl.K);
        if (!checkTensorMatch(cmResult, gemmResult, 0.999, 0.001, 5.0f, matchLabel.getBuffer()))
        {
            // Print first few values on failure
            int dumpCount = gemmResult.getCount() < 8 ? (int)gemmResult.getCount() : 8;
            for (int d = 0; d < dumpCount; d++)
                printf(
                    "    [%d] CM=%.6f Gemm=%.6f diff=%.6f\n",
                    d,
                    cmResult[d],
                    gemmResult[d],
                    cmResult[d] - gemmResult[d]);
            printf("  [FAILED]\n");
            return SLANG_FAIL;
        }
    }

    return SLANG_OK;
}
