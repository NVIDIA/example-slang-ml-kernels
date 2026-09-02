// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file mlkl.h
/// @brief MLKL user-side C++ wrappers (header-only).
///
/// Provides RAII C++ wrappers around the MLKL COM interfaces defined
/// in mlkl-com.h. These classes use Slang::ComPtr for automatic
/// reference counting and throw mlkl::Error on failure.
///
/// @par Quick Start
/// @code
///     mlkl::Context ctx;
///
///     // Load weights
///     auto weights = ctx.loadWeightsFromFile(mlkl::WeightFileType::Safetensors,
///                                           "model.safetensors");
///
///     // Create a linear kernel with fused ReLU via builder pattern
///     auto kernel = ctx.linear(mlkl::ElementType::Float16, mlkl::ElementType::Float16)
///                       .outputExpr(mlkl::relu(ctx.exprKernelOutput()))
///                       .build();
///     kernel.loadTorchParams(weights, "layers.0.linear");
///
///     // Allocate scratch and run
///     mlkl::Context::ScratchScope scope(ctx);
///     auto output = ctx.allocScratchTensor(mlkl::ElementType::Float16,
///                                         mlkl::Shape(1, 768));
///     auto task = ctx.createTask();
///     kernel.queueExecute(task, output, inputView);
///     task.execute();
/// @endcode
///
/// @par Error Handling
/// All wrapper methods check the SlangResult returned by COM calls and
/// throw mlkl::Error if the call fails. The error message is retrieved
/// from IContext::getLastError() when available.

#pragma once

#include <mlkl/mlkl-com.h>
#include <slang-com-ptr.h>

#include <cstdio>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlkl
{

// ============================================================================
// Error
// ============================================================================

/// Exception thrown when an MLKL COM call fails.
class Error : public std::runtime_error
{
public:
    SlangResult result; ///< The failing SlangResult code.

    Error(SlangResult r, const char* msg)
        : std::runtime_error(msg ? msg : "MLKL error")
        , result(r)
    {
    }

    /// Construct with a short method name and an optional detail message from getLastError().
    Error(SlangResult r, const char* method, const char* detail)
        : std::runtime_error(buildMessage(method, detail))
        , result(r)
    {
    }

private:
    static std::string buildMessage(const char* method, const char* detail)
    {
        std::string msg = method ? method : "MLKL error";
        if (detail && detail[0])
        {
            msg += ": ";
            msg += detail;
        }
        return msg;
    }
};

// ============================================================================
// Utility
// ============================================================================

/// Convert a ParameterName enum to a human-readable string.
inline const char* getParameterNameString(ParameterName name)
{
    switch (name)
    {
    case ParameterName::Weight:      return "Weight";
    case ParameterName::Bias:        return "Bias";
    case ParameterName::Gamma:       return "Gamma";
    case ParameterName::Beta:        return "Beta";
    case ParameterName::WeightScale: return "WeightScale";
    case ParameterName::BiasScale:   return "BiasScale";
    case ParameterName::InputScale:  return "InputScale";
    case ParameterName::OutputScale: return "OutputScale";
    default:                         return "Unknown";
    }
}

// ============================================================================
// Forward declarations
// ============================================================================

class Context;
class Expr;
class SinkExpr;
class Kernel;
class Task;
class Tensor;
class WeightFile;

// Builder forward declarations (defined after Kernel).
class LinearKernelBuilder;
class ElementwiseKernelBuilder;
class Conv2DKernelBuilder;
class TransposedConv2DKernelBuilder;
class FlashAttentionKernelBuilder;
class BatchGemmKernelBuilder;
class SoftmaxKernelBuilder;
class LayerNormKernelBuilder;
class RMSNormKernelBuilder;
class GroupNormKernelBuilder;
class ParallelLinearKernelBuilder;
class RopeKernelBuilder;
class SinusoidalEmbeddingKernelBuilder;

// ============================================================================
// Expr -- Expression handle with operator overloads
// ============================================================================

/// Lightweight expression handle wrapping a COM-refcounted IExprNode.
/// Holds a back-pointer to IContext so derived nodes can be created
/// through COM calls. Provides arithmetic operators for fluent expression
/// building (e.g. `a + broadcast(b, a)`).
class Expr
{
public:
    Expr() = default;
    Expr(Slang::ComPtr<IExprNode> node, IContext* ctx) : m_node(node), m_ctx(ctx) {}

    /// Access the underlying COM pointer.
    IExprNode* get() const { return m_node; }
    /// Access the owning context.
    IContext*   ctx() const { return m_ctx; }
    /// Implicit conversion for descriptor struct assignments (e.g. desc.outputExpr = expr).
    operator IExprNode*() const { return m_node; }
    explicit operator bool() const { return m_node != nullptr; }

    // -- Arithmetic operators (Expr op Expr) --
    Expr operator+(const Expr& r) const { return binary(BinaryOp::Add, r); }
    Expr operator-(const Expr& r) const { return binary(BinaryOp::Sub, r); }
    Expr operator*(const Expr& r) const { return binary(BinaryOp::Mul, r); }
    Expr operator/(const Expr& r) const { return binary(BinaryOp::Div, r); }

    // -- Unary negate --
    Expr operator-() const { return unary(UnaryOp::Neg); }

    // -- Scalar overloads (Expr op float) --
    Expr operator+(float r) const { return *this + constant(r); }
    Expr operator-(float r) const { return *this - constant(r); }
    Expr operator*(float r) const { return *this * constant(r); }
    Expr operator/(float r) const { return *this / constant(r); }

private:
    Slang::ComPtr<IExprNode> m_node;
    IContext* m_ctx = nullptr;

    Expr binary(BinaryOp op, const Expr& r) const
    {
        Slang::ComPtr<IExprNode> result;
        m_ctx->exprBinary(op, m_node, r.m_node, result.writeRef());
        return Expr(result, m_ctx);
    }

    Expr unary(UnaryOp op) const
    {
        Slang::ComPtr<IExprNode> result;
        m_ctx->exprUnary(op, m_node, result.writeRef());
        return Expr(result, m_ctx);
    }

    Expr constant(float v) const
    {
        Slang::ComPtr<IExprNode> result;
        m_ctx->exprConstant(v, result.writeRef());
        return Expr(result, m_ctx);
    }
};

// -- Scalar-on-left overloads --
inline Expr operator+(float l, const Expr& r) { return r + l; }
inline Expr operator-(float l, const Expr& r) { return (-r) + l; }
inline Expr operator*(float l, const Expr& r) { return r * l; }
inline Expr operator/(float l, const Expr& r)
{
    Slang::ComPtr<IExprNode> lNode;
    r.ctx()->exprConstant(l, lNode.writeRef());
    return Expr(lNode, r.ctx()) / r;
}

// ============================================================================
// SinkExpr -- Sink expression handle
// ============================================================================

/// Lightweight sink expression handle wrapping a COM-refcounted ISinkNode.
class SinkExpr
{
public:
    SinkExpr() = default;
    SinkExpr(Slang::ComPtr<ISinkNode> node, IContext* ctx) : m_node(node), m_ctx(ctx) {}

    ISinkNode* get() const { return m_node; }
    IContext*   ctx() const { return m_ctx; }
    operator ISinkNode*() const { return m_node; }
    explicit operator bool() const { return m_node != nullptr; }

private:
    Slang::ComPtr<ISinkNode> m_node;
    IContext* m_ctx = nullptr;
};

// ============================================================================
// Free functions -- unary operations
// ============================================================================

inline Expr relu(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Relu, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr sigmoid(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Sigmoid, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr tanh(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Tanh, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr silu(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Silu, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr gelu(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Gelu, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr exp(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Exp, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr log(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Log, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr sin(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Sin, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr cos(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Cos, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr sqrt(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Sqrt, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr rsqrt(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Rsqrt, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr abs(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Abs, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr floor(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Floor, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

inline Expr ceil(const Expr& e)
{
    Slang::ComPtr<IExprNode> r;
    e.ctx()->exprUnary(UnaryOp::Ceil, e.get(), r.writeRef());
    return Expr(r, e.ctx());
}

/// QuickGELU activation (used by CLIP): f(x) = x * sigmoid(1.702 * x).
/// This is a faster approximation of GELU used in OpenAI's CLIP model.
inline Expr quickGelu(const Expr& e)
{
    Slang::ComPtr<IExprNode> cNode;
    e.ctx()->exprConstant(1.702f, cNode.writeRef());
    return e * sigmoid(Expr(cNode, e.ctx()) * e);
}

// ============================================================================
// Free functions -- multi-argument expression builders
// ============================================================================

/// Broadcast `inner` to match the shape of `shapeOf`.
inline Expr broadcast(const Expr& inner, const Expr& shapeOf)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprBroadcast(inner.get(), shapeOf.get(), r.writeRef());
    return Expr(r, inner.ctx());
}

/// Concatenate `left` and `right` along `axis`.
inline Expr concat(const Expr& left, const Expr& right, int32_t axis)
{
    Slang::ComPtr<IExprNode> r;
    left.ctx()->exprConcat(left.get(), right.get(), axis, r.writeRef());
    return Expr(r, left.ctx());
}

/// Index expression returning the coordinate along `axis`.
inline Expr index(const Expr& shapeRef, int32_t axis = 0)
{
    Slang::ComPtr<IExprNode> r;
    shapeRef.ctx()->exprIndex(shapeRef.get(), axis, r.writeRef());
    return Expr(r, shapeRef.ctx());
}

/// Gather rows from `table` using `indices`.
/// Pass `indicesElementType` when the indices buffer has a different element type than the
/// computation type (e.g., ElementType::Int32 for integer token IDs).
inline Expr gather(
    const Expr& table, const Expr& indices,
    ElementType indicesElementType = ElementType::Unknown)
{
    Slang::ComPtr<IExprNode> r;
    table.ctx()->exprGather(table.get(), indices.get(), indicesElementType, r.writeRef());
    return Expr(r, table.ctx());
}

/// Slice `inner` along `axis` starting at `start` for `count` elements.
inline Expr slice(const Expr& inner, int32_t axis, int32_t start, int32_t count)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprSlice(inner.get(), axis, start, count, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Transpose `inner` by swapping dimensions `dim0` and `dim1`.
inline Expr transpose(const Expr& inner, int32_t dim0, int32_t dim1)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprTranspose(inner.get(), dim0, dim1, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Reshape `inner` to match `targetShape` with the given target rank.
inline Expr reshape(const Expr& inner, const Expr& targetShape,
                    int32_t targetRank, int32_t innerRank, bool pow2)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprReshape(
        inner.get(), targetShape.get(), targetRank, innerRank, pow2, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Permute dimensions of `inner` according to `dims`.
inline Expr permute(const Expr& inner, const int32_t* dims, uint32_t dimCount)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprPermute(inner.get(), dims, dimCount, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Duplicate (tile) `inner` along `axis` by `count` times.
/// E.g., duplicate(input, 0, 2) with input [1,H,W,C] -> output [2,H,W,C].
inline Expr duplicate(const Expr& inner, int32_t axis, int32_t count)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprDuplicate(inner.get(), axis, count, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Nearest-neighbor upsample spatial dimensions by the given factor.
inline Expr upsample(const Expr& inner, uint32_t factor,
                     uint32_t heightDim = 1, uint32_t widthDim = 2)
{
    Slang::ComPtr<IExprNode> r;
    inner.ctx()->exprUpsample(inner.get(), factor, heightDim, widthDim, r.writeRef());
    return Expr(r, inner.ctx());
}

/// Convenience: 2x nearest-neighbor upsampling (most common case).
inline Expr upsample2x(const Expr& inner) { return upsample(inner, 2); }

/// Convenience: slice along the last dimension.
inline Expr sliceLastDim(const Expr& inner, int32_t start, int32_t count)
{
    return slice(inner, -1, start, count);
}

// ============================================================================
// Task -- RAII wrapper for ITask
// ============================================================================

/// Command recording handle.
/// Created by Context::createTask(). Call execute() to submit and wait.
class Task
{
public:
    Task() = default;
    Task(Slang::ComPtr<ITask> task, IContext* ctx) : m_task(task), m_ctx(ctx) {}

    /// Submit the recorded command buffer and wait for GPU completion.
    void execute()
    {
        SlangResult r = m_task->execute();
        if (SLANG_FAILED(r))
            throwError(r, "ITask::execute failed");
    }

    /// Get the underlying COM pointer (for passing to kernel dispatches).
    ITask* get() const { return m_task; }
    ITask* operator->() const { return m_task; }
    explicit operator bool() const { return m_task != nullptr; }

private:
    Slang::ComPtr<ITask> m_task;
    IContext* m_ctx = nullptr;

    void throwError(SlangResult r, const char* method)
    {
        throw Error(r, method, m_ctx ? m_ctx->getLastError() : nullptr);
    }
};

// ============================================================================
// Tensor -- RAII wrapper for ITensor
// ============================================================================

/// Persistent GPU tensor handle.
/// Created by Context::createTensor(). Owns the underlying GPU buffer.
class Tensor
{
public:
    Tensor() = default;
    Tensor(Slang::ComPtr<ITensor> tensor, IContext* ctx) : m_tensor(tensor), m_ctx(ctx) {}

    /// Get a TensorView describing this tensor.
    TensorView getView() const
    {
        TensorView view;
        SlangResult r = m_tensor->getView(&view);
        if (SLANG_FAILED(r))
            throwError(r, "ITensor::getView failed");
        return view;
    }

    /// Implicit conversion to TensorView for convenience.
    operator TensorView() const { return getView(); }

    ITensor* get() const { return m_tensor; }
    ITensor* operator->() const { return m_tensor; }
    explicit operator bool() const { return m_tensor != nullptr; }

private:
    Slang::ComPtr<ITensor> m_tensor;
    IContext* m_ctx = nullptr;

    void throwError(SlangResult r, const char* method) const
    {
        throw Error(r, method, m_ctx ? m_ctx->getLastError() : nullptr);
    }
};

// ============================================================================
// WeightFile -- RAII wrapper for IWeightFile
// ============================================================================

/// Opaque handle to a loaded weight file.
/// Created by Context::loadWeightsFromFile().
/// May be released after all loadParams() calls have returned.
class WeightFile
{
public:
    WeightFile() = default;
    WeightFile(Slang::ComPtr<IWeightFile> file, IContext* ctx) : m_file(file), m_ctx(ctx) {}

    /// Query a tensor by name. Throws on error (not on "not found").
    /// Returns true if the tensor exists, false otherwise.
    bool getWeightInfo(const char* name, WeightInfo* outInfo) const
    {
        SlangResult r = m_file->getWeightInfo(name, outInfo);
        if (r == SLANG_E_NOT_FOUND)
            return false;
        if (SLANG_FAILED(r))
            throwError(r, "IWeightFile::getWeightInfo failed");
        return true;
    }

    /// Check if a tensor exists.
    bool hasTensor(const char* name) const
    {
        WeightInfo info;
        return getWeightInfo(name, &info);
    }

    /// Read a single scalar value from a weight tensor, converting to T.
    /// Returns defaultValue if the tensor does not exist.
    template<typename T>
    T readScalar(const char* name, T defaultValue = T{}) const
    {
        WeightInfo info;
        if (!getWeightInfo(name, &info))
            return defaultValue;
        float f = 0.0f;
        SlangResult r = m_ctx->convertElementType(
            &f, sizeof(f), ElementType::Float32,
            info.data, info.dataSize, info.elementType, 1);
        if (SLANG_FAILED(r))
            throwError(r, "WeightFile::readScalar");
        return static_cast<T>(f);
    }

    IWeightFile* get() const { return m_file; }
    IWeightFile* operator->() const { return m_file; }
    explicit operator bool() const { return m_file != nullptr; }

private:
    Slang::ComPtr<IWeightFile> m_file;
    IContext* m_ctx = nullptr;

    void throwError(SlangResult r, const char* method) const
    {
        throw Error(r, method, m_ctx ? m_ctx->getLastError() : nullptr);
    }
};

// ============================================================================
// Kernel -- RAII wrapper for IKernel
// ============================================================================

/// Unified kernel handle.
/// Created by Context::create*Kernel() methods.
class Kernel
{
public:
    Kernel() = default;
    Kernel(Slang::ComPtr<IKernel> kernel, IContext* ctx) : m_kernel(kernel), m_ctx(ctx) {}

    /// Load parameters by explicit role-to-tensor-name bindings.
    void loadParams(const WeightFile& file, const WeightBinding* bindings, uint32_t count)
    {
        SlangResult r = m_kernel->loadParams(file.get(), bindings, count);
        if (SLANG_FAILED(r) && r != SLANG_E_NOT_AVAILABLE)
            throwError(r, "IKernel::loadParams failed");
    }

    /// Load parameters from GPU tensor views or scalar constants.
    void loadParamFromTensorView(const WeightTensorViewBinding* bindings, uint32_t count)
    {
        SlangResult r = m_kernel->loadParamFromTensorView(bindings, count);
        if (SLANG_FAILED(r) && r != SLANG_E_NOT_AVAILABLE)
            throwError(r, "IKernel::loadParamFromTensorView failed");
    }

    /// Load parameters using PyTorch naming conventions.
    /// Automatically discovers the kernel's expected parameter roles via
    /// getParameterCount()/getParameterInfo(), constructs tensor names as
    /// prefix + defaultSuffix, and binds them.
    /// Throws if a required parameter is not found in the weight file.
    void loadTorchParams(const WeightFile& file, const char* prefix)
    {
        uint32_t paramCount = 0;
        SlangResult r = m_kernel->getParameterCount(&paramCount);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::getParameterCount failed");
        if (paramCount == 0)
            return; // Kernel has no loadable parameters.

        // Build bindings from the kernel's parameter table.
        // Use a fixed-size buffer (kernels have few parameters).
        WeightBinding bindings[16];
        uint32_t bindingCount = 0;

        for (uint32_t i = 0; i < paramCount && i < 16; i++)
        {
            ParameterInfo info;
            r = m_kernel->getParameterInfo(i, &info);
            if (SLANG_FAILED(r))
                throwError(r, "IKernel::getParameterInfo failed");

            // Construct the full tensor name: prefix + defaultSuffix.
            static thread_local char nameBuffers[16][512];
            char* buf = nameBuffers[i];
            snprintf(buf, 512, "%s%s", prefix, info.defaultSuffix);

            if (info.required)
            {
                // Required: must exist in the file.
                WeightInfo wi;
                if (!file.getWeightInfo(buf, &wi))
                {
                    char errBuf[1024];
                    snprintf(errBuf, sizeof(errBuf),
                        "loadTorchParams: required parameter '%s' not found at '%s'",
                        getParameterNameString(info.role), buf);
                    throw Error(SLANG_E_NOT_FOUND, errBuf);
                }
                bindings[bindingCount++] = { info.role, buf };
            }
            else
            {
                // Optional: include only if it exists.
                if (file.hasTensor(buf))
                    bindings[bindingCount++] = { info.role, buf };
            }
        }

        if (bindingCount > 0)
            loadParams(file, bindings, bindingCount);
    }

    /// Get the number of parameter roles this kernel accepts.
    uint32_t getParameterCount() const
    {
        uint32_t count = 0;
        SlangResult r = m_kernel->getParameterCount(&count);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::getParameterCount failed");
        return count;
    }

    /// Get metadata for the i-th parameter role.
    ParameterInfo getParameterInfo(uint32_t index) const
    {
        ParameterInfo info;
        SlangResult r = m_kernel->getParameterInfo(index, &info);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::getParameterInfo failed");
        return info;
    }

    /// Queue a kernel dispatch.
    void queueExecute(
        const Task& task,
        const TensorView& output,
        const TensorView* inputs,
        uint32_t inputCount,
        const float* uniformConstants = nullptr,
        uint32_t uniformConstantCount = 0,
        const void* dynamicParams = nullptr)
    {
        SlangResult r = m_kernel->queueExecute(
            task.get(), &output, inputs, inputCount,
            uniformConstants, uniformConstantCount, dynamicParams);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::queueExecute failed");
    }

    /// Queue with a single input (no uniform constants).
    void queueExecute(
        const Task& task,
        const TensorView& output,
        const TensorView& input,
        const void* dynamicParams = nullptr)
    {
        queueExecute(task, output, &input, 1, nullptr, 0, dynamicParams);
    }

    /// Queue with multiple inputs (initializer list).
    void queueExecute(
        const Task& task,
        const TensorView& output,
        std::initializer_list<TensorView> inputs,
        const float* uniformConstants = nullptr,
        uint32_t uniformConstantCount = 0)
    {
        queueExecute(task, output, inputs.begin(), (uint32_t)inputs.size(),
                     uniformConstants, uniformConstantCount);
    }

    /// Queue with multiple inputs and uniform constants (initializer lists).
    void queueExecute(
        const Task& task,
        const TensorView& output,
        std::initializer_list<TensorView> inputs,
        std::initializer_list<float> uniformConstants)
    {
        queueExecute(task, output, inputs.begin(), (uint32_t)inputs.size(),
                     uniformConstants.begin(), (uint32_t)uniformConstants.size());
    }

    /// Get the number of input buffer slots.
    uint32_t getInputSlotCount() const
    {
        uint32_t count = 0;
        SlangResult r = m_kernel->getInputSlotCount(&count);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::getInputSlotCount failed");
        return count;
    }

    /// Get the number of uniform constant slots.
    uint32_t getUniformConstantSlotCount() const
    {
        uint32_t count = 0;
        SlangResult r = m_kernel->getUniformConstantSlotCount(&count);
        if (SLANG_FAILED(r))
            throwError(r, "IKernel::getUniformConstantSlotCount failed");
        return count;
    }

    IKernel* get() const { return m_kernel; }
    IKernel* operator->() const { return m_kernel; }
    explicit operator bool() const { return m_kernel != nullptr; }

private:
    Slang::ComPtr<IKernel> m_kernel;
    IContext* m_ctx = nullptr;

    void throwError(SlangResult r, const char* method) const
    {
        throw Error(r, method, m_ctx ? m_ctx->getLastError() : nullptr);
    }
};

// ============================================================================
// Kernel Builders
// ============================================================================
//
// Fluent builder pattern for constructing kernels.  Builders store Expr and
// SinkExpr fields **by value**, keeping COM references alive until .build()
// extracts the raw pointers into the COM descriptor.  This eliminates the
// dangling-pointer footgun that arises when temporaries are assigned directly
// to IExprNode* descriptor fields.
//
// Usage:
//     auto kernel = ctx.linear(ElementType::Float32, ElementType::Float32)
//                       .outputExpr(relu(ctx.exprKernelOutput()))
//                       .build();

class LinearKernelBuilder
{
public:
    LinearKernelBuilder(IContext* ctx, ElementType inputType, ElementType weightType)
        : m_ctx(ctx), m_inputType(inputType), m_weightType(weightType) {}

    LinearKernelBuilder& inputExpr(Expr e)          { m_inputExpr = std::move(e); return *this; }
    LinearKernelBuilder& outputExpr(Expr e)         { m_outputExpr = std::move(e); return *this; }
    LinearKernelBuilder& sinkExpr(SinkExpr e)       { m_sinkExpr = std::move(e); return *this; }
    LinearKernelBuilder& inputVectorLength(int32_t v)  { m_inputVecLen = v; return *this; }
    LinearKernelBuilder& outputVectorLength(int32_t v) { m_outputVecLen = v; return *this; }
    LinearKernelBuilder& tileM(int32_t v) { m_tileM = v; return *this; }
    LinearKernelBuilder& tileN(int32_t v) { m_tileN = v; return *this; }
    LinearKernelBuilder& tileK(int32_t v) { m_tileK = v; return *this; }
    LinearKernelBuilder& useScales(bool v = true)   { m_useScales = v; return *this; }

    Kernel build()
    {
        LinearKernelDesc d{};
        d.inputElementType  = m_inputType;
        d.weightElementType = m_weightType;
        d.inputExpr  = m_inputExpr.get();
        d.outputExpr = m_outputExpr.get();
        d.sinkExpr   = m_sinkExpr.get();
        d.inputVectorLength  = m_inputVecLen;
        d.outputVectorLength = m_outputVecLen;
        d.tileM = m_tileM;  d.tileN = m_tileN;  d.tileK = m_tileK;
        d.useScales = m_useScales;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createLinearKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createLinearKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_inputType, m_weightType;
    Expr m_inputExpr, m_outputExpr;
    SinkExpr m_sinkExpr;
    int32_t m_inputVecLen = 0, m_outputVecLen = 0;
    int32_t m_tileM = 0, m_tileN = 0, m_tileK = 0;
    bool m_useScales = false;
};

class ElementwiseKernelBuilder
{
public:
    ElementwiseKernelBuilder(IContext* ctx, Expr rootExpr, int32_t rank)
        : m_ctx(ctx), m_rootExpr(std::move(rootExpr)), m_rank(rank) {}

    ElementwiseKernelBuilder& type(ElementType t) { m_elementType = t; return *this; }
    ElementwiseKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        ElementwiseKernelDesc d{};
        d.elementType = m_elementType;
        d.rootExpr    = m_rootExpr.get();
        d.rank        = m_rank;
        d.sinkExpr    = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createElementwiseKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createElementwiseKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    Expr m_rootExpr;
    SinkExpr m_sinkExpr;
    int32_t m_rank;
    ElementType m_elementType = ElementType::Float32;
};

class Conv2DKernelBuilder
{
public:
    Conv2DKernelBuilder(IContext* ctx, ElementType elementType, int32_t inCh, int32_t outCh)
        : m_ctx(ctx), m_elementType(elementType), m_inChannels(inCh), m_outChannels(outCh) {}

    Conv2DKernelBuilder& kernel(int32_t v)     { m_kernelSize = v; return *this; }
    Conv2DKernelBuilder& stride(int32_t v)     { m_stride = v; return *this; }
    Conv2DKernelBuilder& padding(int32_t v)    { m_padding = v; return *this; }
    Conv2DKernelBuilder& shape(int32_t n, int32_t h, int32_t w)
    { m_n = n; m_h = h; m_w = w; return *this; }
    Conv2DKernelBuilder& layout(TensorLayout l)           { m_layout = l; return *this; }
    Conv2DKernelBuilder& algorithm(ConvolutionAlgorithm a) { m_algorithm = a; return *this; }
    Conv2DKernelBuilder& disableCoopMat(bool v = true)     { m_disableCoopMat = v; return *this; }
    Conv2DKernelBuilder& inputExpr(Expr e)    { m_inputExpr = std::move(e); return *this; }
    Conv2DKernelBuilder& outputExpr(Expr e)   { m_outputExpr = std::move(e); return *this; }
    Conv2DKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        Conv2DKernelDesc d{};
        d.elementType = m_elementType;
        d.algorithm   = m_algorithm;
        d.layout      = m_layout;
        d.kernelSize  = m_kernelSize;
        d.stride      = m_stride;
        d.padding     = m_padding;
        d.inChannels  = m_inChannels;
        d.outChannels = m_outChannels;
        d.n = m_n;  d.h = m_h;  d.w = m_w;
        d.disableCoopMat = m_disableCoopMat;
        d.inputExpr  = m_inputExpr.get();
        d.outputExpr = m_outputExpr.get();
        d.sinkExpr   = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createConv2DKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createConv2DKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    ConvolutionAlgorithm m_algorithm = ConvolutionAlgorithm::Auto;
    TensorLayout m_layout = TensorLayout::Unknown;
    int32_t m_kernelSize = 0, m_stride = 0, m_padding = 0;
    int32_t m_inChannels, m_outChannels;
    int32_t m_n = 0, m_h = 0, m_w = 0;
    bool m_disableCoopMat = false;
    Expr m_inputExpr, m_outputExpr;
    SinkExpr m_sinkExpr;
};

class TransposedConv2DKernelBuilder
{
public:
    TransposedConv2DKernelBuilder(IContext* ctx, ElementType elementType,
                                  int32_t inCh, int32_t outCh)
        : m_ctx(ctx), m_elementType(elementType), m_inChannels(inCh), m_outChannels(outCh) {}

    TransposedConv2DKernelBuilder& kernel(int32_t v)   { m_kernelSize = v; return *this; }
    TransposedConv2DKernelBuilder& stride(int32_t v)   { m_stride = v; return *this; }
    TransposedConv2DKernelBuilder& padding(int32_t v)  { m_padding = v; return *this; }
    TransposedConv2DKernelBuilder& tileSize(int32_t v) { m_tileSize = v; return *this; }
    TransposedConv2DKernelBuilder& inputExpr(Expr e)   { m_inputExpr = std::move(e); return *this; }
    TransposedConv2DKernelBuilder& outputExpr(Expr e)  { m_outputExpr = std::move(e); return *this; }
    TransposedConv2DKernelBuilder& sinkExpr(SinkExpr e){ m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        TransposedConv2DKernelDesc d{};
        d.elementType = m_elementType;
        d.tileSize    = m_tileSize;
        d.kernelSize  = m_kernelSize;
        d.stride      = m_stride;
        d.padding     = m_padding;
        d.inChannels  = m_inChannels;
        d.outChannels = m_outChannels;
        d.inputExpr   = m_inputExpr.get();
        d.outputExpr  = m_outputExpr.get();
        d.sinkExpr    = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createTransposedConv2DKernel(&d, k.writeRef());
        if (SLANG_FAILED(r))
            throw Error(r, "createTransposedConv2DKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_tileSize = 16, m_kernelSize = 0, m_stride = 0, m_padding = 0;
    int32_t m_inChannels, m_outChannels;
    Expr m_inputExpr, m_outputExpr;
    SinkExpr m_sinkExpr;
};

class FlashAttentionKernelBuilder
{
public:
    FlashAttentionKernelBuilder(IContext* ctx, ElementType elementType,
                                int32_t headDim, int32_t numHeads)
        : m_ctx(ctx), m_elementType(elementType), m_headDim(headDim), m_numHeads(numHeads) {}

    FlashAttentionKernelBuilder& causal(bool v = true) { m_causal = v; return *this; }
    FlashAttentionKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        FlashAttentionKernelDesc d{};
        d.elementType = m_elementType;
        d.headDim     = m_headDim;
        d.numHeads    = m_numHeads;
        d.causal      = m_causal;
        d.sinkExpr    = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createFlashAttentionKernel(&d, k.writeRef());
        if (SLANG_FAILED(r))
            throw Error(r, "createFlashAttentionKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_headDim, m_numHeads;
    bool m_causal = false;
    SinkExpr m_sinkExpr;
};

class BatchGemmKernelBuilder
{
public:
    BatchGemmKernelBuilder(IContext* ctx, ElementType elementType,
                           int32_t M, int32_t N, int32_t K)
        : m_ctx(ctx), m_elementType(elementType), m_M(M), m_N(N), m_K(K) {}

    BatchGemmKernelBuilder& transposeB(bool v = true) { m_transposeB = v; return *this; }

    Kernel build()
    {
        BatchGemmKernelDesc d{};
        d.elementType = m_elementType;
        d.M = m_M;  d.N = m_N;  d.K = m_K;
        d.transposeB = m_transposeB;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createBatchGemmKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createBatchGemmKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_M, m_N, m_K;
    bool m_transposeB = false;
};

class SoftmaxKernelBuilder
{
public:
    SoftmaxKernelBuilder(IContext* ctx, ElementType elementType)
        : m_ctx(ctx), m_elementType(elementType) {}

    SoftmaxKernelBuilder& axis(int32_t v) { m_axis = v; return *this; }

    Kernel build()
    {
        SoftmaxKernelDesc d{};
        d.elementType = m_elementType;
        d.axis        = m_axis;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createSoftmaxKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createSoftmaxKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_axis = -1;
};

class LayerNormKernelBuilder
{
public:
    LayerNormKernelBuilder(IContext* ctx, ElementType elementType, int32_t normDim)
        : m_ctx(ctx), m_elementType(elementType), m_normDim(normDim) {}

    LayerNormKernelBuilder& inputExpr(Expr e)    { m_inputExpr = std::move(e); return *this; }
    LayerNormKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }
    LayerNormKernelBuilder& epsilon(float v)     { m_epsilon = v; return *this; }

    Kernel build()
    {
        LayerNormKernelDesc d{};
        d.elementType = m_elementType;
        d.inputExpr   = m_inputExpr.get();
        d.sinkExpr    = m_sinkExpr.get();
        d.normDim     = m_normDim;
        d.epsilon     = m_epsilon;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createLayerNormKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createLayerNormKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_normDim;
    float m_epsilon = 1e-5f;
    Expr m_inputExpr;
    SinkExpr m_sinkExpr;
};

class RMSNormKernelBuilder
{
public:
    RMSNormKernelBuilder(IContext* ctx, ElementType elementType, int32_t normDim)
        : m_ctx(ctx), m_elementType(elementType), m_normDim(normDim) {}

    RMSNormKernelBuilder& inputExpr(Expr e)    { m_inputExpr = std::move(e); return *this; }
    RMSNormKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }
    RMSNormKernelBuilder& epsilon(float v)     { m_epsilon = v; return *this; }

    Kernel build()
    {
        RMSNormKernelDesc d{};
        d.elementType = m_elementType;
        d.inputExpr   = m_inputExpr.get();
        d.sinkExpr    = m_sinkExpr.get();
        d.normDim     = m_normDim;
        d.epsilon     = m_epsilon;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createRMSNormKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createRMSNormKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_normDim;
    float m_epsilon = 1e-5f;
    Expr m_inputExpr;
    SinkExpr m_sinkExpr;
};

class GroupNormKernelBuilder
{
public:
    GroupNormKernelBuilder(IContext* ctx, ElementType elementType,
                           int32_t numGroups, int32_t numChannels)
        : m_ctx(ctx), m_elementType(elementType)
        , m_numGroups(numGroups), m_numChannels(numChannels) {}

    GroupNormKernelBuilder& epsilon(float v)      { m_epsilon = v; return *this; }
    GroupNormKernelBuilder& inputExpr(Expr e)     { m_inputExpr = std::move(e); return *this; }
    GroupNormKernelBuilder& sinkExpr(SinkExpr e)  { m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        GroupNormKernelDesc d{};
        d.elementType = m_elementType;
        d.numGroups   = m_numGroups;
        d.numChannels = m_numChannels;
        d.epsilon     = m_epsilon;
        d.inputExpr   = m_inputExpr.get();
        d.sinkExpr    = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createGroupNormKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createGroupNormKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_numGroups, m_numChannels;
    float m_epsilon = 1e-5f;
    Expr m_inputExpr;
    SinkExpr m_sinkExpr;
};

class ParallelLinearKernelBuilder
{
public:
    ParallelLinearKernelBuilder(IContext* ctx, ElementType inputType, ElementType weightType,
                                int32_t numPartitions)
        : m_ctx(ctx), m_inputType(inputType), m_weightType(weightType)
        , m_numPartitions(numPartitions) {}

    ParallelLinearKernelBuilder& inputExpr(Expr e)          { m_inputExpr = std::move(e); return *this; }
    ParallelLinearKernelBuilder& outputExpr(Expr e)         { m_outputExpr = std::move(e); return *this; }
    ParallelLinearKernelBuilder& sinkExpr(SinkExpr e)       { m_sinkExpr = std::move(e); return *this; }
    ParallelLinearKernelBuilder& inFeatures(int32_t v)      { m_inFeatures = v; return *this; }
    ParallelLinearKernelBuilder& outFeatures(int32_t v)     { m_outFeatures = v; return *this; }
    ParallelLinearKernelBuilder& tileM(int32_t v) { m_tileM = v; return *this; }
    ParallelLinearKernelBuilder& tileN(int32_t v) { m_tileN = v; return *this; }
    ParallelLinearKernelBuilder& tileK(int32_t v) { m_tileK = v; return *this; }
    ParallelLinearKernelBuilder& useScales(bool v = true)   { m_useScales = v; return *this; }

    Kernel build()
    {
        ParallelLinearKernelDesc d{};
        d.inputElementType  = m_inputType;
        d.weightElementType = m_weightType;
        d.inputExpr  = m_inputExpr.get();
        d.outputExpr = m_outputExpr.get();
        d.sinkExpr   = m_sinkExpr.get();
        d.inFeatures     = m_inFeatures;
        d.outFeatures    = m_outFeatures;
        d.numPartitions  = m_numPartitions;
        d.tileM = m_tileM;  d.tileN = m_tileN;  d.tileK = m_tileK;
        d.useScales = m_useScales;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createParallelLinearKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createParallelLinearKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_inputType, m_weightType;
    Expr m_inputExpr, m_outputExpr;
    SinkExpr m_sinkExpr;
    int32_t m_inFeatures = 0, m_outFeatures = 0;
    int32_t m_numPartitions;
    int32_t m_tileM = 0, m_tileN = 0, m_tileK = 0;
    bool m_useScales = false;
};

class RopeKernelBuilder
{
public:
    RopeKernelBuilder(IContext* ctx, ElementType elementType, int32_t headDim)
        : m_ctx(ctx), m_elementType(elementType), m_headDim(headDim) {}

    RopeKernelBuilder& theta(float v) { m_theta = v; return *this; }
    RopeKernelBuilder& sinkExpr(SinkExpr e) { m_sinkExpr = std::move(e); return *this; }

    Kernel build()
    {
        RopeKernelDesc d{};
        d.elementType = m_elementType;
        d.headDim     = m_headDim;
        d.theta       = m_theta;
        d.sinkExpr    = m_sinkExpr.get();
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createRopeKernel(&d, k.writeRef());
        if (SLANG_FAILED(r)) throw Error(r, "createRopeKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_headDim;
    float m_theta = 10000.0f;
    SinkExpr m_sinkExpr;
};

class SinusoidalEmbeddingKernelBuilder
{
public:
    SinusoidalEmbeddingKernelBuilder(IContext* ctx, ElementType elementType, int32_t embeddingDim)
        : m_ctx(ctx), m_elementType(elementType), m_embeddingDim(embeddingDim) {}

    SinusoidalEmbeddingKernelBuilder& maxPeriod(float v) { m_maxPeriod = v; return *this; }
    SinusoidalEmbeddingKernelBuilder& flipSinToCos(bool v) { m_flipSinToCos = v; return *this; }

    Kernel build()
    {
        SinusoidalEmbeddingKernelDesc d{};
        d.elementType  = m_elementType;
        d.embeddingDim = m_embeddingDim;
        d.maxPeriod    = m_maxPeriod;
        d.flipSinToCos = m_flipSinToCos;
        Slang::ComPtr<IKernel> k;
        SlangResult r = m_ctx->createSinusoidalEmbeddingKernel(&d, k.writeRef());
        if (SLANG_FAILED(r))
            throw Error(r, "createSinusoidalEmbeddingKernel", m_ctx->getLastError());
        return Kernel(k, m_ctx);
    }

private:
    IContext* m_ctx;
    ElementType m_elementType;
    int32_t m_embeddingDim;
    float m_maxPeriod = 10000.0f;
    bool m_flipSinToCos = true;
};

// ============================================================================
// Context -- RAII wrapper for IContext
// ============================================================================

/// Central factory and resource manager.
/// Created via mlklCreateContext(). All objects created through this
/// context must be released before the context is destroyed.
class Context
{
public:
    /// Create a new MLKL context with the given configuration.
    explicit Context(const ContextDesc& desc = {})
    {
        SlangResult r = mlklCreateContext(&desc, m_ctx.writeRef());
        if (SLANG_FAILED(r))
            throw Error(r, "mlklCreateContext failed");
    }

    /// Wrap an existing IContext COM pointer.
    explicit Context(Slang::ComPtr<IContext> ctx) : m_ctx(ctx) {}

    // ----------------------------------------------------------------
    // Error retrieval
    // ----------------------------------------------------------------

    /// Retrieve the last error message (or nullptr if none).
    const char* getLastError() const { return m_ctx->getLastError(); }

    // ----------------------------------------------------------------
    // Expression factories (leaf nodes -- return Expr)
    // ----------------------------------------------------------------

    /// Create a buffer expression node at the given input slot index.
    Expr exprBuffer(int32_t index)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprBuffer(index, node.writeRef()), "exprBuffer");
        return Expr(node, m_ctx);
    }

    /// Create a contiguous buffer expression node.
    Expr exprContiguousBuffer(int32_t index)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprContiguousBuffer(index, node.writeRef()), "exprContiguousBuffer");
        return Expr(node, m_ctx);
    }

    /// Create a strided buffer expression node.
    Expr exprStridedBuffer(int32_t index)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprStridedBuffer(index, node.writeRef()), "exprStridedBuffer");
        return Expr(node, m_ctx);
    }

    /// Create a compile-time constant expression.
    Expr exprConstant(float value)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprConstant(value, node.writeRef()), "exprConstant");
        return Expr(node, m_ctx);
    }

    /// Create a runtime uniform constant expression at the given slot index.
    Expr exprUniformConstant(int32_t index)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprUniformConstant(index, node.writeRef()), "exprUniformConstant");
        return Expr(node, m_ctx);
    }

    /// Create a kernel-output expression (for epilogue fusion).
    Expr exprKernelOutput()
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprKernelOutput(node.writeRef()), "exprKernelOutput");
        return Expr(node, m_ctx);
    }

    /// Create a duplicate (tile) expression.
    Expr exprDuplicate(const Expr& inner, int32_t axis, int32_t count)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprDuplicate(inner.get(), axis, count, node.writeRef()), "exprDuplicate");
        return Expr(node, m_ctx);
    }

    /// Create a nearest-neighbor upsample expression.
    Expr exprUpsample(const Expr& inner, uint32_t factor,
                      uint32_t heightDim = 1, uint32_t widthDim = 2)
    {
        Slang::ComPtr<IExprNode> node;
        check(m_ctx->exprUpsample(inner.get(), factor, heightDim, widthDim, node.writeRef()),
              "exprUpsample");
        return Expr(node, m_ctx);
    }

    /// Convenience: 2x nearest-neighbor upsample.
    Expr exprUpsample2x(const Expr& inner) { return exprUpsample(inner, 2); }

    // ----------------------------------------------------------------
    // Sink factories (return SinkExpr)
    // ----------------------------------------------------------------

    /// Create a buffer sink.
    SinkExpr sinkBuffer(ElementType storageType = ElementType::Unknown)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkBuffer(storageType, node.writeRef()), "sinkBuffer");
        return SinkExpr(node, m_ctx);
    }

    /// Create a contiguous buffer sink.
    SinkExpr sinkContiguousBuffer(
        ElementType storageType = ElementType::Unknown)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkContiguousBuffer(storageType, node.writeRef()),
              "sinkContiguousBuffer");
        return SinkExpr(node, m_ctx);
    }

    /// Create a strided buffer sink.
    SinkExpr sinkStridedBuffer(
        ElementType storageType = ElementType::Unknown)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkStridedBuffer(storageType, node.writeRef()), "sinkStridedBuffer");
        return SinkExpr(node, m_ctx);
    }

    /// Create a subregion sink.
    SinkExpr sinkSubregion(
        int32_t totalElements, ElementType storageType = ElementType::Unknown)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkSubregion(totalElements, storageType, node.writeRef()),
              "sinkSubregion");
        return SinkExpr(node, m_ctx);
    }

    /// Create a permute sink.
    SinkExpr sinkPermute(
        const SinkExpr& child, const int32_t* dims, uint32_t dimCount)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkPermute(child.get(), dims, dimCount, node.writeRef()), "sinkPermute");
        return SinkExpr(node, m_ctx);
    }

    /// Create a reshape sink.
    SinkExpr sinkReshape(
        const SinkExpr& child, const Expr& targetShapeExpr,
        int32_t targetRank, bool areDimsPowOf2)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkReshape(
            child.get(), targetShapeExpr.get(), targetRank, areDimsPowOf2, node.writeRef()),
            "sinkReshape");
        return SinkExpr(node, m_ctx);
    }

    /// Create an offset sink.
    SinkExpr sinkOffset(
        const SinkExpr& child, int32_t dimIndex, const Expr& offsetExpr,
        int32_t physicalDimSize)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkOffset(
            child.get(), dimIndex, offsetExpr.get(), physicalDimSize, node.writeRef()),
            "sinkOffset");
        return SinkExpr(node, m_ctx);
    }

    /// Create a partition sink.
    SinkExpr sinkPartition(
        const SinkExpr& child, uint32_t dimIndex, uint32_t partitionSize)
    {
        Slang::ComPtr<ISinkNode> node;
        check(m_ctx->sinkPartition(child.get(), dimIndex, partitionSize, node.writeRef()),
              "sinkPartition");
        return SinkExpr(node, m_ctx);
    }

    // ----------------------------------------------------------------
    // Kernel factories
    // ----------------------------------------------------------------

    Kernel createLinearKernel(const LinearKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createLinearKernel(&desc, k.writeRef()), "createLinearKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createElementwiseKernel(const ElementwiseKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createElementwiseKernel(&desc, k.writeRef()), "createElementwiseKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createConv2DKernel(const Conv2DKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createConv2DKernel(&desc, k.writeRef()), "createConv2DKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createTransposedConv2DKernel(const TransposedConv2DKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createTransposedConv2DKernel(&desc, k.writeRef()),
              "createTransposedConv2DKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createFlashAttentionKernel(const FlashAttentionKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createFlashAttentionKernel(&desc, k.writeRef()),
              "createFlashAttentionKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createBatchGemmKernel(const BatchGemmKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createBatchGemmKernel(&desc, k.writeRef()), "createBatchGemmKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createSoftmaxKernel(const SoftmaxKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createSoftmaxKernel(&desc, k.writeRef()), "createSoftmaxKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createLayerNormKernel(const LayerNormKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createLayerNormKernel(&desc, k.writeRef()), "createLayerNormKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createRMSNormKernel(const RMSNormKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createRMSNormKernel(&desc, k.writeRef()), "createRMSNormKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createGroupNormKernel(const GroupNormKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createGroupNormKernel(&desc, k.writeRef()), "createGroupNormKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createParallelLinearKernel(const ParallelLinearKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createParallelLinearKernel(&desc, k.writeRef()),
              "createParallelLinearKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createRopeKernel(const RopeKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createRopeKernel(&desc, k.writeRef()), "createRopeKernel");
        return Kernel(k, m_ctx);
    }

    Kernel createSinusoidalEmbeddingKernel(const SinusoidalEmbeddingKernelDesc& desc)
    {
        Slang::ComPtr<IKernel> k;
        check(m_ctx->createSinusoidalEmbeddingKernel(&desc, k.writeRef()),
              "createSinusoidalEmbeddingKernel");
        return Kernel(k, m_ctx);
    }

    // ----------------------------------------------------------------
    // Kernel builders (fluent API -- expression-lifetime safe)
    // ----------------------------------------------------------------

    LinearKernelBuilder linear(ElementType inputType, ElementType weightType)
    { return LinearKernelBuilder(m_ctx, inputType, weightType); }

    ElementwiseKernelBuilder elementwise(Expr rootExpr, int32_t rank)
    { return ElementwiseKernelBuilder(m_ctx, std::move(rootExpr), rank); }

    Conv2DKernelBuilder conv2d(ElementType elementType, int32_t inChannels, int32_t outChannels)
    { return Conv2DKernelBuilder(m_ctx, elementType, inChannels, outChannels); }

    TransposedConv2DKernelBuilder transposedConv2d(
        ElementType elementType, int32_t inChannels, int32_t outChannels)
    { return TransposedConv2DKernelBuilder(m_ctx, elementType, inChannels, outChannels); }

    FlashAttentionKernelBuilder flashAttention(
        ElementType elementType, int32_t headDim, int32_t numHeads)
    { return FlashAttentionKernelBuilder(m_ctx, elementType, headDim, numHeads); }

    BatchGemmKernelBuilder batchGemm(
        ElementType elementType, int32_t M, int32_t N, int32_t K)
    { return BatchGemmKernelBuilder(m_ctx, elementType, M, N, K); }

    SoftmaxKernelBuilder softmax(ElementType elementType)
    { return SoftmaxKernelBuilder(m_ctx, elementType); }

    LayerNormKernelBuilder layerNorm(ElementType elementType, int32_t normDim)
    { return LayerNormKernelBuilder(m_ctx, elementType, normDim); }

    RMSNormKernelBuilder rmsNorm(ElementType elementType, int32_t normDim)
    { return RMSNormKernelBuilder(m_ctx, elementType, normDim); }

    GroupNormKernelBuilder groupNorm(
        ElementType elementType, int32_t numGroups, int32_t numChannels)
    { return GroupNormKernelBuilder(m_ctx, elementType, numGroups, numChannels); }

    ParallelLinearKernelBuilder parallelLinear(
        ElementType inputType, ElementType weightType, int32_t numPartitions)
    { return ParallelLinearKernelBuilder(m_ctx, inputType, weightType, numPartitions); }

    RopeKernelBuilder rope(ElementType elementType, int32_t headDim)
    { return RopeKernelBuilder(m_ctx, elementType, headDim); }

    SinusoidalEmbeddingKernelBuilder sinusoidalEmbedding(ElementType elementType, int32_t embeddingDim)
    { return SinusoidalEmbeddingKernelBuilder(m_ctx, elementType, embeddingDim); }

    // ----------------------------------------------------------------
    // Resource management
    // ----------------------------------------------------------------

    /// Create a command recording task.
    Task createTask()
    {
        Slang::ComPtr<ITask> t;
        check(m_ctx->createTask(t.writeRef()), "createTask");
        return Task(t, m_ctx);
    }

    /// Create a persistent GPU tensor, optionally initialized with data.
    Tensor createTensor(
        ElementType elementType,
        const Shape& shape,
        const void* data = nullptr,
        uint64_t dataSize = 0,
        const char* label = nullptr)
    {
        Slang::ComPtr<ITensor> t;
        check(m_ctx->createTensor(
            elementType, &shape, data, dataSize, label, t.writeRef()),
            "createTensor");
        return Tensor(t, m_ctx);
    }

    /// Create a persistent GPU tensor from float data, converting to elementType on the GPU.
    /// If elementType is Float32, the data is uploaded directly.
    /// Otherwise, uploads as Float32 first, then converts via GPU blit.
    Tensor createTensorFromFloat(
        ElementType elementType,
        const Shape& shape,
        const float* data,
        size_t floatCount,
        const char* label = nullptr)
    {
        uint64_t byteSize = floatCount * sizeof(float);
        if (elementType == ElementType::Float32)
            return createTensor(elementType, shape, data, byteSize, label);

        // Upload as Float32, then GPU-convert to target type.
        Tensor f32 = createTensor(ElementType::Float32, shape, data, byteSize, nullptr);
        Tensor dest = createTensor(elementType, shape, nullptr, 0, label);
        Task task = createTask();
        copyTensor(task, dest.getView(), f32.getView());
        task.execute();
        return dest;
    }

    /// Load a named tensor from a weight file as a persistent GPU tensor.
    /// Converts element type automatically if the file's type differs from targetType.
    Tensor loadWeightAsTensor(
        const WeightFile& weights,
        const char* name,
        ElementType targetType,
        const char* label = nullptr)
    {
        Slang::ComPtr<ITensor> t;
        check(m_ctx->loadWeightAsTensor(
            weights.get(), name, targetType, label, t.writeRef()),
            "loadWeightAsTensor");
        return Tensor(t, m_ctx);
    }

    /// Load a weight file and return an opaque handle.
    WeightFile loadWeightsFromFile(WeightFileType type, const char* path)
    {
        Slang::ComPtr<IWeightFile> wf;
        check(m_ctx->loadWeightsFromFile(type, path, wf.writeRef()),
              "loadWeightsFromFile");
        return WeightFile(wf, m_ctx);
    }

    /// Allocate a scratch tensor (scoped lifetime via push/popAllocScope).
    TensorView allocScratchTensor(
        ElementType elementType,
        const Shape& shape,
        const char* label = nullptr)
    {
        TensorView view;
        check(m_ctx->allocScratchTensor(elementType, &shape, label, &view),
              "allocScratchTensor");
        return view;
    }

    /// Push a scratch allocator scope.
    void pushAllocScope()
    {
        check(m_ctx->pushAllocScope(), "pushAllocScope");
    }

    /// Pop the most recent scratch allocator scope.
    void popAllocScope()
    {
        check(m_ctx->popAllocScope(), "popAllocScope");
    }

    /// RAII helper for scoped scratch allocations.
    /// All scratch tensors allocated within the scope are freed when
    /// the scope exits (goes out of scope or is explicitly destroyed).
    class ScratchScope
    {
    public:
        explicit ScratchScope(Context& ctx) : m_ctx(ctx) { m_ctx.pushAllocScope(); }
        ~ScratchScope() { m_ctx.popAllocScope(); }
        ScratchScope(const ScratchScope&) = delete;
        ScratchScope& operator=(const ScratchScope&) = delete;
    private:
        Context& m_ctx;
    };

    /// Copy tensor with optional type conversion.
    void copyTensor(const Task& task, const TensorView& dest, const TensorView& source)
    {
        check(m_ctx->copyTensor(task.get(), &dest, &source), "copyTensor");
    }

    /// Blit (subregion copy with offsets, permutation, and type conversion).
    void blit(const Task& task,
              const TensorView& dest, std::initializer_list<int32_t> destOffset,
              const TensorView& source, std::initializer_list<int32_t> sourceOffset,
              const Shape& sourceSize,
              std::initializer_list<int32_t> permutation,
              bool preserveOutOfBounds = false)
    {
        check(m_ctx->blit(
            task.get(),
            &dest, destOffset.begin(), (uint32_t)destOffset.size(),
            &source, sourceOffset.begin(), (uint32_t)sourceOffset.size(),
            &sourceSize,
            permutation.begin(), (uint32_t)permutation.size(),
            preserveOutOfBounds), "blit");
    }

    /// Fill a tensor with a constant value.
    void fill(const Task& task, const TensorView& view, float value)
    {
        check(m_ctx->fill(task.get(), &view, value), "fill");
    }

    /// Fill a tensor with random values from a normal distribution.
    void fillRandom(
        const Task& task, const TensorView& view,
        uint32_t seed, float mean = 0.0f, float stddev = 1.0f)
    {
        check(m_ctx->fillRandom(task.get(), &view, seed, mean, stddev), "fillRandom");
    }

    /// Read tensor data back as float32 values.
    /// Returns the number of floats written to outData.
    uint64_t readTensorAsFloat(
        const TensorView& view, float* outData, uint64_t maxFloats)
    {
        uint64_t count = 0;
        check(m_ctx->readTensorAsFloat(&view, outData, maxFloats, &count),
              "readTensorAsFloat");
        return count;
    }

    /// Read tensor data back as a vector of float32 values.
    std::vector<float> readTensorAsFloat(const TensorView& view)
    {
        size_t n = view.shape.getElementCount();
        std::vector<float> result(n);
        readTensorAsFloat(view, result.data(), n);
        return result;
    }

    /// CPU-side element type conversion (count elements).
    /// Converts data from srcType to destType through a float intermediate.
    void convertElementType(
        void* dest, size_t destSize, ElementType destType,
        const void* src, size_t srcSize, ElementType srcType,
        size_t count)
    {
        check(m_ctx->convertElementType(
            dest, destSize, destType, src, srcSize, srcType, count),
            "convertElementType");
    }

    /// Get the underlying RHI device.
    rhi::IDevice* getDevice() const { return m_ctx->getDevice(); }

    // -- Profiling & diagnostics --

    /// Returns true if cooperative-matrix / tensor-core path is enabled.
    bool isTensorCoreEnabled() const { return m_ctx->isTensorCoreEnabled(); }

    /// Enable or disable GPU kernel timing collection.
    void setCollectPerfMeasurements(bool enable)
    {
        check(m_ctx->setCollectPerfMeasurements(enable), "setCollectPerfMeasurements");
    }

    /// Print collected kernel timing measurements to stdout and reset.
    void printPerfMeasurements()
    {
        check(m_ctx->printPerfMeasurements(), "printPerfMeasurements");
    }

    /// Print scratch-memory / GPU-memory statistics to stdout.
    void printMemoryStats()
    {
        check(m_ctx->printMemoryStats(), "printMemoryStats");
    }

    /// Get the underlying COM pointer.
    IContext* get() const { return m_ctx; }
    IContext* operator->() const { return m_ctx; }
    explicit operator bool() const { return m_ctx != nullptr; }

private:
    Slang::ComPtr<IContext> m_ctx;

    /// Check a SlangResult and throw Error on failure.
    void check(SlangResult r, const char* method)
    {
        if (SLANG_FAILED(r))
            throw Error(r, method, m_ctx ? m_ctx->getLastError() : nullptr);
    }
};

} // namespace mlkl
