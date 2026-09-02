// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

struct Coord
{
    uint baseOffset;
    uint coords[8];
    __subscript(int index) -> uint
    {
        get { return coords[index]; }
        set { coords[index] = newValue; }
    }
    __init()
    {
        baseOffset = 0; coords = makeArrayFromElement<uint,8>(0);
    }
    __init(uint x)
    {
        baseOffset = 0; coords = {x, 0, 0, 0, 0, 0, 0, 0};
    }
    __init(uint x, uint y)
    {
        baseOffset = 0; coords = {x, y, 0, 0, 0, 0, 0, 0};
    }
    __init(uint x, uint y, uint z)
    {
        baseOffset = 0; coords = {x, y, z, 0, 0, 0, 0, 0};
    }
    __init(uint x, uint y, uint z, uint w)
    {
        baseOffset = 0; coords = {x, y, z, w, 0, 0, 0, 0};
    }
    __init(uint x, uint y, uint z, uint w, uint v)
    {
        baseOffset = 0; coords = {x, y, z, w, v, 0, 0, 0};
    }
    // Int overloads for convenience
    __init(int x)
    {
        baseOffset = 0; coords = {uint(x), 0, 0, 0, 0, 0, 0, 0};
    }
    __init(int x, int y)
    {
        baseOffset = 0; coords = {uint(x), uint(y), 0, 0, 0, 0, 0, 0};
    }
    __init(int x, int y, int z)
    {
        baseOffset = 0; coords = {uint(x), uint(y), uint(z), 0, 0, 0, 0, 0};
    }
    __init(int x, int y, int z, int w)
    {
        baseOffset = 0; coords = {uint(x), uint(y), uint(z), uint(w), 0, 0, 0, 0};
    }
    __init(int x, int y, int z, int w, int v)
    {
        baseOffset = 0; coords = {uint(x), uint(y), uint(z), uint(w), uint(v), 0, 0, 0};
    }
    __init(uint offset, uint coords[8])
    {
        baseOffset = offset;
        this.coords = coords;
    }
    
    // Create a Coord from a linear index (for backward compatibility)
    static Coord fromLinearIndex(uint linearIndex)
    {
        Coord c;
        c.baseOffset = linearIndex;
        c.coords = makeArrayFromElement<uint,8>(0);
        return c;
    }
}

interface IExpr<T : ITensorElement>
{
    static const bool isContiguousBuffer; // true if the expression is a contiguous buffer, false otherwise.
    ContiguousBufferView<T, R> getContiguousBuffer<int R>() { return {}; }

    // `kernelOut` is the scalar output produced by the kernel before applying any output
    // transformations (i.e. the value of `kernelOutput()`).
    //
    // Most expressions ignore this parameter (e.g. BufferView, unary ops) and just compute
    // from their own inputs. The KernelOutput node returns `kernelOut`.
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut);

    // ------------------------------------------------------------------------
    // Optional fast-path vector accessors
    // ------------------------------------------------------------------------
    // These are designed for high-performance kernels (Conv/GEMM/BGEMM) that
    // want to avoid constructing `Coord` and want to preserve vectorized,
    // aligned loads/stores.
    //
    // IMPORTANT CONVENTION:
    // - `vecId` is an index in units of 4 scalar elements.
    //   e.g. for NHWC, `vecId == c/4` and this loads channels [4*vecId .. 4*vecId+3].
    //
    // Default implementations fall back to 4 scalar `eval()` calls so any IExpr
    // automatically supports these methods. Performance-sensitive expression
    // nodes (BufferView / aligned Concat / Upsample2x / unary/binary ops) should
    // override these to preserve fast access through expression composition.

    // Vec4 accessors
    //
    // These are specialized forms of `eval()` for common tensor ranks where the *last dimension*
    // is treated as a vec4-packed dimension (i.e., `vecId` addresses 4 contiguous scalar elements
    // and is expected to be 4-aligned in the physical layout).
    //
    // `kernelOut` is a vec4 representing the 4 lanes of `kernelOutput()` at this vecId.
    // For most input expressions (buffer/upsample/etc), `kernelOut` is ignored. For output
    // transforms (e.g. `kernelOutput() + buffer()`), preserving lane-wise `kernelOut` is essential.
    //
    // Default implementations fall back to 4 scalar eval() calls with lane-specific `kernelOut` values.
    // Performance-sensitive nodes should override to preserve vectorized, aligned loads/stores.
    // Vector accessors (generic width: T.UnpackedVector.length)
    //
    // These are specialized forms of `eval()` for common tensor ranks where the *last dimension*
    // is treated as a packed vector dimension (i.e., `vecId` addresses contiguous scalar elements
    // and is expected to be aligned in the physical layout).
    //
    // `kernelOut` is a packed vector representing the lanes of `kernelOutput()` at this vecId.
    // For most input expressions (buffer/upsample/etc), `kernelOut` is ignored. For output
    // transforms (e.g. `kernelOutput() + buffer()`), preserving lane-wise `kernelOut` is essential.
    //
    // Default implementations fall back to scalar eval() calls with lane-specific `kernelOut` values.
    // 4D access: (i0,i1,i2,i3) where i3 is packed and addressed by `vecId`.
    vector<T.UnpackedType, 4> evalVec4(int i0, int i1, int i2, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        return vector<T.UnpackedType, 4>(
            eval(Coord(i0, i1, i2, c0 + 0), kernelOut[0]),
            eval(Coord(i0, i1, i2, c0 + 1), kernelOut[1]),
            eval(Coord(i0, i1, i2, c0 + 2), kernelOut[2]),
            eval(Coord(i0, i1, i2, c0 + 3), kernelOut[3]));
    }

    // 2D access: (i0,i1) where i1 is vec4-packed and addressed by `vecId`.
    vector<T.UnpackedType, 4> evalVec4(int i0, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        return vector<T.UnpackedType, 4>(
            eval(Coord(i0, c0 + 0), kernelOut[0]),
            eval(Coord(i0, c0 + 1), kernelOut[1]),
            eval(Coord(i0, c0 + 2), kernelOut[2]),
            eval(Coord(i0, c0 + 3), kernelOut[3]));
    }

    // 3D access: (i0,i1,i2) where i2 is vec4-packed and addressed by `vecId`.
    vector<T.UnpackedType, 4> evalVec4(int i0, int i1, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        return vector<T.UnpackedType, 4>(
            eval(Coord(i0, i1, c0 + 0), kernelOut[0]),
            eval(Coord(i0, i1, c0 + 1), kernelOut[1]),
            eval(Coord(i0, i1, c0 + 2), kernelOut[2]),
            eval(Coord(i0, i1, c0 + 3), kernelOut[3]));
    }
}

#define DEFAULT_IEXPR_IMPL \
    static const bool isContiguousBuffer = false;

interface IStmt<T : ITensorElement>
{
    // Scalar execution for a compiled statement.
    void execute(Coord coord, T.UnpackedType kernelOut);

    void executeVec4NHWCInBounds(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        execute(Coord(n, h, w, c0 + 0), kernelOut[0]);
        execute(Coord(n, h, w, c0 + 1), kernelOut[1]);
        execute(Coord(n, h, w, c0 + 2), kernelOut[2]);
        execute(Coord(n, h, w, c0 + 3), kernelOut[3]);
    }
    void executeVec4RCInBounds(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        execute(Coord(r, c0 + 0), kernelOut[0]);
        execute(Coord(r, c0 + 1), kernelOut[1]);
        execute(Coord(r, c0 + 2), kernelOut[2]);
        execute(Coord(r, c0 + 3), kernelOut[3]);
    }
    void executeVec4NRCInBounds(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        execute(Coord(n, r, c0 + 0), kernelOut[0]);
        execute(Coord(n, r, c0 + 1), kernelOut[1]);
        execute(Coord(n, r, c0 + 2), kernelOut[2]);
        execute(Coord(n, r, c0 + 3), kernelOut[3]);
    }
}

interface ISink<T : ITensorElement>
{
    void store(Coord coord, T.UnpackedType value);

    void store(int i0, int i1, T.UnpackedType value);
    void store(int i0, int i1, int i2, T.UnpackedType value);
    void store(int i0, int i1, int i2, int i3, T.UnpackedType value);

    // NHWC stores (Conv): store 4 contiguous channels at (n,h,w).
    void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, h, w, c0 + 0, value[0]);
        store(n, h, w, c0 + 1, value[1]);
        store(n, h, w, c0 + 2, value[2]);
        store(n, h, w, c0 + 3, value[3]);
    }
    // Row/Col stores (Linear/GEMM): store 4 contiguous columns at (r, c = 4*vecId).
    void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(r, c0 + 0, value[0]);
        store(r, c0 + 1, value[1]);
        store(r, c0 + 2, value[2]);
        store(r, c0 + 3, value[3]);
    }

    // Batched Row/Col stores (BGEMM): store 4 contiguous columns at (n, r, c = 4*vecId).
    void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, r, c0 + 0, value[0]);
        store(n, r, c0 + 1, value[1]);
        store(n, r, c0 + 2, value[2]);
        store(n, r, c0 + 3, value[3]);
    }
}

// Acts as both the Storage and the Expression
struct Reg<T : ITensorElement, let ID : int> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    // Thread-local static storage unique to this specialization <T, ID>
    static T.UnpackedType value;
    static vector<T.UnpackedType, 4> valueVec4;

    // IExpr implementation: Read the value
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        return value;
    }

    // Vec4 passthrough for compiled vector evaluation.
    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return valueVec4;
    }
    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return valueVec4;
    }
    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return valueVec4;
    }
}

// Assignment: %ID = Expr
struct Eval<T : ITensorElement, let ID : int, E : IExpr<T>> : IStmt<T>
{
    E expr;

    void execute(Coord coord, T.UnpackedType kernelOut)
    {
        // Write to the static storage for this ID
        Reg<T, ID>.value = expr.eval(coord, kernelOut);
    }

    // Vec4 statement execution: compute expression in vector form and store into the vec4 register.
    override void executeVec4NHWCInBounds(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        Reg<T, ID>.valueVec4 = expr.evalVec4(n, h, w, vecId, kernelOut);
    }
    override void executeVec4RCInBounds(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        Reg<T, ID>.valueVec4 = expr.evalVec4(r, vecId, kernelOut);
    }
    override void executeVec4NRCInBounds(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        Reg<T, ID>.valueVec4 = expr.evalVec4(n, r, vecId, kernelOut);
    }
}

struct Program<T : ITensorElement, int resultReg, each S : IStmt<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Tuple<expand each S> stmts;

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Execute each statement in order
        expand (each stmts).execute(coord, kernelOut);
        // Return the value of the result register
        return Reg<T, resultReg>.value;
    }

    // Vec4 evaluation executes the same statement list but via vec4 statement hooks.
    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        expand (each stmts).executeVec4NHWCInBounds(n, h, w, vecId, kernelOut);
        return Reg<T, resultReg>.valueVec4;
    }
    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        expand (each stmts).executeVec4RCInBounds(r, vecId, kernelOut);
        return Reg<T, resultReg>.valueVec4;
    }
    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        expand (each stmts).executeVec4NRCInBounds(n, r, vecId, kernelOut);
        return Reg<T, resultReg>.valueVec4;
    }
}

// ============================================================================
// StridedBufferView: general N-D strided view
// ============================================================================
// Supports arbitrary strides (including last-dim stride != 1) and includes
// branching to fall back to scalar loads when vector loads are not possible.
struct StridedBufferView<T : ITensorElement, let RANK : int> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    T* data;
    uint strides[RANK];
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // baseOffset is used for direct linear indexing (subscript operator)
        // coords are used for N-D coordinate access
        uint linearIdx = coord.baseOffset;
        [unroll]
        for (int i = 0; i < RANK; i++)
        {
            linearIdx += coord[i] * strides[i];
        }
        return data[linearIdx].unpack();
    }

    // Fast vec4 loads for common layouts (with stride checks).
    // - If the last-dim stride is 1, we can do a real aligned vector load.
    // - Otherwise fall back to 4 scalar loads with the correct stride.
    // - We use loadAligned<T.Vec4Alignment>() to allow the backend to generate real vector loads when possible.
    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        uint base = uint(n) * strides[0] + uint(h) * strides[1] + uint(w) * strides[2] + uint(c0) * strides[3];
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }

    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        uint base = uint(r) * strides[0] + uint(c0) * strides[1];
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        uint base = uint(n) * strides[0] + uint(r) * strides[1] + uint(c0) * strides[2];
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }
}

// ============================================================================
// ContiguousBufferView: N-D dense view with contiguous last dimension
// ============================================================================
// Selected by C++ as the default for `buffer()` when the backing tensor is dense.
// Assumes the last-dimension stride is 1 (so vector loads are always legal).
// This removes the stride==1 branching in the vec4 methods.
struct ContiguousBufferView<T : ITensorElement, let RANK : int> : IExpr<T>
{
    static const bool isContiguousBuffer = true;
    static const int contiguousBufferRank = RANK;

    T* data;
    uint strides[RANK - 1];

    override ContiguousBufferView<T, R> getContiguousBuffer<int R>()
    {
        if (R == RANK)
            return __slang_noop_cast<ContiguousBufferView<T, R>>(this);
        return {};
    }

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        uint linearIdx = coord.baseOffset;
        [unroll]
        for (int i = 0; i < RANK - 1; i++)
        {
            linearIdx += coord[i] * strides[i];
        }
        linearIdx += coord[RANK - 1];
        return data[linearIdx].unpack();
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        // Expect rank >= 4 in conv kernels; assume last stride is 1.
        uint base = uint(n) * strides[0] + uint(h) * strides[1] + uint(w) * strides[2] + uint(c0);
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }

    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        uint base = uint(r) * strides[0] + uint(c0);
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int c0 = vecId << 2;
        uint base = uint(n) * strides[0] + uint(r) * strides[1] + uint(c0);
        vector<T, 4> packed = loadAligned<T.Vec4Alignment>((vector<T, 4>*)(data + base));
        return unpackVec4<T>(packed);
    }
}

// NOTE: Contiguous buffer handling is now covered by `ContiguousBufferView<T>`.

struct ConstantView<T : ITensorElement> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    float value;  // Always store as float for simplicity
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return T.UnpackedType.fromFloat(value); 
    }
}

struct KernelOutput<T : ITensorElement> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) { return kernelOut; }

    // Output-transform vec4 path: kernelOutput() forwards the provided vec4.
    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return kernelOut;
    }
    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return kernelOut;
    }
    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        return kernelOut;
    }
}

struct Broadcast<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint broadcastRank;
    uint innerStrides[8];  // 0 means broadcast, >0 means take from coord

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Transform output coord to inner coord by zeroing broadcast dimensions
        Coord innerCoord;
        innerCoord.baseOffset = coord.baseOffset;
        innerCoord.coords = makeArrayFromElement<uint, 8>(0);
        
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
        {
            // If stride is 0, the dimension is broadcast (set coord to 0)
            // Otherwise, pass through the coordinate
            innerCoord[i] = (innerStrides[i] == 0) ? 0 : coord[i];
        }
        return inner.eval(innerCoord, kernelOut);
    }
}

struct Permute<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint permuteRank;
    // permMap[i] = j means output coord[i] maps to inner coord[j]
    uint permMap[8];

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Transform output coord to inner coord via permutation
        // Initialize all coords to 0 first
        Coord innerCoord;
        innerCoord.baseOffset = coord.baseOffset;
        innerCoord.coords = makeArrayFromElement<uint, 8>(0);
        
        // Apply permutation: output dimension i maps to inner dimension permMap[i]
        // Manually unrolled to avoid double-indirection issues
        if (0 < permuteRank) innerCoord[permMap[0]] = coord[0];
        if (1 < permuteRank) innerCoord[permMap[1]] = coord[1];
        if (2 < permuteRank) innerCoord[permMap[2]] = coord[2];
        if (3 < permuteRank) innerCoord[permMap[3]] = coord[3];
        if (4 < permuteRank) innerCoord[permMap[4]] = coord[4];
        if (5 < permuteRank) innerCoord[permMap[5]] = coord[5];
        if (6 < permuteRank) innerCoord[permMap[6]] = coord[6];
        if (7 < permuteRank) innerCoord[permMap[7]] = coord[7];
        
        return inner.eval(innerCoord, kernelOut);
    }
}

struct Transpose<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint dim0; // Dimension to swap
    uint dim1; // Dimension to swap

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Swap coordinates at dim0 and dim1
        Coord innerCoord = coord;
        innerCoord[dim0] = coord[dim1];
        innerCoord[dim1] = coord[dim0];
        return inner.eval(innerCoord, kernelOut);
    }
}

struct Reshape<
    T : ITensorElement,
    Inner : IExpr<T>,
    int sourceRank,
    int targetRank,
    bool areDimsPowOf2> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint sourceDims[sourceRank];
    uint sourceMp[sourceRank]; // Fastdiv multiplier for sourceDims
    uint sourceL[sourceRank];  // Fastdiv shift for sourceDims
    uint targetDims[targetRank];
    uint targetMp[targetRank]; // Fastdiv multiplier for targetDims
    uint targetL[targetRank];  // Fastdiv shift for targetDims

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        uint linear = 0;
        [ForceUnroll]
        for (int i = 0; i < targetRank; ++i)
        {
            linear = linear * targetDims[i] + coord[i];
        }

        Coord innerCoord;
        innerCoord.baseOffset = coord.baseOffset;
        innerCoord.coords = makeArrayFromElement<uint, 8>(0);
        [ForceUnroll]
        for (int i = sourceRank - 1; i >= 0; --i)
        {
            uint dim = sourceDims[i];
            // q = linear / dim via fastdiv (mp/L)
            uint q = fastdiv(linear, sourceMp[i], sourceL[i]);
            innerCoord[i] = linear - q * dim;
            linear = q;
        }

        return inner.eval(innerCoord, kernelOut);
    }
}

struct Compact<
    T : ITensorElement,
    Inner : IExpr<T>,
    int sourceRank,
    int firstDim,
    int dimCount> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint compactDims[dimCount];
    uint compactMp[dimCount];
    uint compactL[dimCount];

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        Coord innerCoord;
        innerCoord.baseOffset = coord.baseOffset;
        innerCoord.coords = makeArrayFromElement<uint, 8>(0);

        [ForceUnroll]
        for (int i = 0; i < firstDim; ++i)
        {
            innerCoord[i] = coord[i];
        }

        uint compacted = coord[firstDim];
        [ForceUnroll]
        for (int i = dimCount - 1; i >= 0; --i)
        {
            uint dim = compactDims[i];
            // q = compacted / dim via fastdiv (mp/L)
            uint q = fastdiv(compacted, compactMp[i], compactL[i]);
            innerCoord[firstDim + i] = compacted - q * dim;
            compacted = q;
        }

        [ForceUnroll]
        for (int i = firstDim + 1; i < sourceRank - dimCount + 1; ++i)
        {
            innerCoord[i + dimCount - 1] = coord[i];
        }

        return inner.eval(innerCoord, kernelOut);
    }
}

// ============================================================================
// Index: returns the coordinate value along a given axis
// ============================================================================
struct Index<T : ITensorElement> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    uint axis;

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        return (T.UnpackedType)(coord[axis]);
    }
}

struct Concat<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L left;
    R right;
    
    uint axis;
    uint splitPoint; // Size of Left dimension along axis

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        uint axisCoord = coord[axis];
        
        if (axisCoord < splitPoint)
        {
            // Left tensor - pass coord through unchanged
            return left.eval(coord, kernelOut);
        }
        else
        {
            // Right tensor - shift coordinate along axis
            Coord rightCoord = coord;
            rightCoord[axis] = axisCoord - splitPoint;
            return right.eval(rightCoord, kernelOut);
        }
    }
}

// ============================================================================
// ConcatLastDimAligned (fast vec4 concat along the last dimension)
// ============================================================================
// This is an optional specialization selected from C++ when:
// - concat axis is the last dimension (channels / columns)
// - splitPoint is 4-aligned (splitPoint % 4 == 0)
//
// In that case, vec4 loads never straddle the boundary, so we can pick the
// source tensor by vecId with a single compare.
struct ConcatLastDimAligned<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L left;
    R right;
    uint splitPoint; // scalar split along last dim (must be multiple of 4)
    uint lastDim;    // index of the last dimension (NHWC:3, RC:1, NRC:2)

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        uint c = coord[lastDim];
        if (c < splitPoint) return left.eval(coord, kernelOut);
        Coord rc = coord;
        rc[lastDim] = c - splitPoint;
        return right.eval(rc, kernelOut);
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int splitVec = int(splitPoint >> 2);
        if (vecId < splitVec)
            return left.evalVec4(n, h, w, vecId, kernelOut);
        return right.evalVec4(n, h, w, vecId - splitVec, kernelOut);
    }

    override vector<T.UnpackedType, 4> evalVec4(int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int splitVec = int(splitPoint >> 2);
        if (vecId < splitVec)
            return left.evalVec4(r, vecId, kernelOut);
        return right.evalVec4(r, vecId - splitVec, kernelOut);
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int splitVec = int(splitPoint >> 2);
        if (vecId < splitVec)
            return left.evalVec4(n, r, vecId, kernelOut);
        return right.evalVec4(n, r, vecId - splitVec, kernelOut);
    }
}

// ============================================================================
// Slice along an axis
// ============================================================================

// Slice extracts a contiguous range [start, start+size) along a specific axis
// The output shape has the sliced dimension reduced to `size`
struct Slice<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint axis;      // Which axis to slice
    uint start;     // Start index along the axis

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Offset the coordinate at the slice axis by start
        Coord innerCoord = coord;
        innerCoord[axis] = coord[axis] + start;
        return inner.eval(innerCoord, kernelOut);
    }
}

// ============================================================================
// Duplicate (tile) a dimension
// ============================================================================

// Duplicate (tile) values along a dimension
// Output dimension = input dimension * times (implicit from output shape)
// E.g., input [1, H, W, C] with dim=0 → output [2, H, W, C]
// Maps output coord to input coord via modulo on the duplicated dimension
struct Duplicate<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint dim;           // Which dimension to duplicate
    uint originalSize;  // Original size of the dimension (e.g., 1)
    uint stride;        // Stride for the dimension (elements per increment)

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Map output coord back to input coord via modulo
        Coord innerCoord = coord;
        innerCoord[dim] = coord[dim] % originalSize;
        return inner.eval(innerCoord, kernelOut);
    }
}

// ============================================================================
// Upsampling (nearest-neighbor)
// ============================================================================

// Upsample spatial dimensions using nearest-neighbor interpolation
// factor: upsampling factor (e.g., 2 for 2x upsampling)
// heightDim: Which dimension is height (default: 1)
// widthDim: Which dimension is width (default: 2)
struct Upsample<T : ITensorElement, Inner : IExpr<T>, int factor = 2, int heightDim = 1, int widthDim = 2> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // Nearest-neighbor: divide output coord by factor (floor division)
        Coord innerCoord = coord;
        innerCoord[heightDim] = coord[heightDim] / factor;
        innerCoord[widthDim] = coord[widthDim] / factor;
        return inner.eval(innerCoord, kernelOut);
    }

    override vector<T.UnpackedType, 4> evalVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> kernelOut)
    {
        int ih = (factor == 2) ? (h >> 1) : (h / int(factor));
        int iw = (factor == 2) ? (w >> 1) : (w / int(factor));
        return inner.evalVec4(n, ih, iw, vecId, kernelOut);
    }
}

// ============================================================================
// Vec4 passthrough helpers for expression composition
// ============================================================================

#define IEXPR_VEC4_T vector<T.UnpackedType, 4>
#define IEXPR_VEC4_NHWC_ARGS int batch, int y, int x, int vecId, IEXPR_VEC4_T kernelOut
#define IEXPR_VEC4_RC_ARGS int row, int vecId, IEXPR_VEC4_T kernelOut
#define IEXPR_VEC4_NRC_ARGS int batch, int row, int vecId, IEXPR_VEC4_T kernelOut

#define IEXPR_BINARY_VEC4_IMPL(OP_FN) \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NHWC_ARGS) { return OP_FN<T.UnpackedType>(l.evalVec4(batch,y,x,vecId,kernelOut), r.evalVec4(batch,y,x,vecId,kernelOut)); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_RC_ARGS) { return OP_FN<T.UnpackedType>(l.evalVec4(row,vecId,kernelOut), r.evalVec4(row,vecId,kernelOut)); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NRC_ARGS) { return OP_FN<T.UnpackedType>(l.evalVec4(batch,row,vecId,kernelOut), r.evalVec4(batch,row,vecId,kernelOut)); } \

#define IEXPR_BINARY_VEC4_OP_IMPL(OP) \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NHWC_ARGS) { return l.evalVec4(batch,y,x,vecId,kernelOut) OP r.evalVec4(batch,y,x,vecId,kernelOut); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_RC_ARGS) { return l.evalVec4(row,vecId,kernelOut) OP r.evalVec4(row,vecId,kernelOut); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NRC_ARGS) { return l.evalVec4(batch,row,vecId,kernelOut) OP r.evalVec4(batch,row,vecId,kernelOut); } \
    

#define IEXPR_UNARY_VEC4_IMPL(OP_FN) \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NHWC_ARGS) { return OP_FN<T.UnpackedType>(inner.evalVec4(batch,y,x,vecId,kernelOut)); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_RC_ARGS) { return OP_FN<T.UnpackedType>(inner.evalVec4(row,vecId,kernelOut)); } \
    override IEXPR_VEC4_T evalVec4(IEXPR_VEC4_NRC_ARGS) { return OP_FN<T.UnpackedType>(inner.evalVec4(batch,row,vecId,kernelOut)); } \
    
[ForceInline]
vector<U, 4> vec4_min<U : IUnpackedElement>(vector<U, 4> a, vector<U, 4> b) { return vector<U, 4>(U.min(a[0], b[0]), U.min(a[1], b[1]), U.min(a[2], b[2]), U.min(a[3], b[3])); }
[ForceInline]
vector<U, 4> vec4_max<U : IUnpackedElement>(vector<U, 4> a, vector<U, 4> b) { return vector<U, 4>(U.max(a[0], b[0]), U.max(a[1], b[1]), U.max(a[2], b[2]), U.max(a[3], b[3])); }
[ForceInline]
vector<U, 4> vec4_pow<U : IUnpackedElement>(vector<U, 4> a, vector<U, 4> b) { return vector<U, 4>(a[0].pow(b[0]), a[1].pow(b[1]), a[2].pow(b[2]), a[3].pow(b[3])); }

[ForceInline]
vector<U, 4> vec4_neg<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(-v[0], -v[1], -v[2], -v[3]); }
[ForceInline]
vector<U, 4> vec4_exp<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].exp(), v[1].exp(), v[2].exp(), v[3].exp()); }
[ForceInline]
vector<U, 4> vec4_log<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].log(), v[1].log(), v[2].log(), v[3].log()); }
[ForceInline]
vector<U, 4> vec4_sin<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].sin(), v[1].sin(), v[2].sin(), v[3].sin()); }
[ForceInline]
vector<U, 4> vec4_cos<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].cos(), v[1].cos(), v[2].cos(), v[3].cos()); }
[ForceInline]
vector<U, 4> vec4_abs<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].abs(), v[1].abs(), v[2].abs(), v[3].abs()); }
[ForceInline]
vector<U, 4> vec4_sqrt<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].sqrt(), v[1].sqrt(), v[2].sqrt(), v[3].sqrt()); }
[ForceInline]
vector<U, 4> vec4_floor<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].floor(), v[1].floor(), v[2].floor(), v[3].floor()); }
[ForceInline]
vector<U, 4> vec4_ceil<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].ceil(), v[1].ceil(), v[2].ceil(), v[3].ceil()); }
[ForceInline]
vector<U, 4> vec4_rsqrt<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].rsqrt(), v[1].rsqrt(), v[2].rsqrt(), v[3].rsqrt()); }
[ForceInline]
vector<U, 4> vec4_tanh<U : IUnpackedElement>(vector<U, 4> v) { return vector<U, 4>(v[0].tanh(), v[1].tanh(), v[2].tanh(), v[3].tanh()); }

[ForceInline]
vector<U, 4> vec4_relu<U : IUnpackedElement>(vector<U, 4> v)
{
    U z = U(0);
    return vector<U, 4>(U.max(z, v[0]), U.max(z, v[1]), U.max(z, v[2]), U.max(z, v[3]));
}
[ForceInline]
vector<U, 4> vec4_sigmoid<U : IUnpackedElement>(vector<U, 4> v)
{
    U one = U(1);
    return vector<U, 4>(
        one / (one + (-v[0]).exp()),
        one / (one + (-v[1]).exp()),
        one / (one + (-v[2]).exp()),
        one / (one + (-v[3]).exp()));
}
[ForceInline]
vector<U, 4> vec4_silu<U : IUnpackedElement>(vector<U, 4> v)
{
    U one = U(1);
    return vector<U, 4>(
        v[0] * (one / (one + (-v[0]).exp())),
        v[1] * (one / (one + (-v[1]).exp())),
        v[2] * (one / (one + (-v[2]).exp())),
        v[3] * (one / (one + (-v[3]).exp())));
}
[ForceInline]
vector<U, 4> vec4_gelu<U : IUnpackedElement>(vector<U, 4> v)
{
    // Same tanh approximation used by scalar Gelu
    U c1 = U.fromFloat(0.7978845608f);
    U c2 = U.fromFloat(0.044715f);
    U half = U.fromFloat(0.5f);
    U one = U(1);
    return vector<U, 4>(
        half * v[0] * (one + (c1 * (v[0] + c2 * v[0] * v[0] * v[0])).tanh()),
        half * v[1] * (one + (c1 * (v[1] + c2 * v[1] * v[1] * v[1])).tanh()),
        half * v[2] * (one + (c1 * (v[2] + c2 * v[2] * v[2] * v[2])).tanh()),
        half * v[3] * (one + (c1 * (v[3] + c2 * v[3] * v[3] * v[3])).tanh()));
}


// ============================================================================
// Im2Col - Transform input tensor for convolution via GEMM
// ============================================================================
//
// Transforms [N, H, W, IC] input into [IC*KH*KW, N*OH*OW] matrix.
// K-dimension uses IC-minor ordering for optimal NHWC memory coalescing:
//   row = kh * KW * IC + kw * IC + ic
//
// This ensures consecutive K values access consecutive memory addresses
// when reading from NHWC layout tensors.
//
struct Im2Col<T : ITensorElement, Inner : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Inner inner;
    uint kernelH, kernelW;
    uint strideH, strideW;
    uint padH, padW;
    uint inputH, inputW, inputC;
    uint outputH, outputW;
    uint batchSize;

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        // coord = [batch, row, col] in im2col matrix (batch dimension is always 0)
        // row: K dimension (0..IC*KH*KW-1)
        // col: spatial dimension (0..N*OH*OW-1)
        uint row = coord[1];
        uint col = coord[2];

        // Decode output spatial position from col
        uint spatialSize = outputH * outputW;
        uint n = col / spatialSize;
        uint spatial = col % spatialSize;
        uint oh = spatial / outputW;
        uint ow = spatial % outputW;

        // Decode kernel position from row using IC-minor ordering:
        // row = kh * KW * IC + kw * IC + ic
        // This gives optimal memory coalescing for NHWC input
        uint ic = row % inputC;
        uint spatialK = row / inputC;
        uint kh = spatialK / kernelW;
        uint kw = spatialK % kernelW;

        // Compute input position
        int ih = int(oh * strideH + kh) - int(padH);
        int iw = int(ow * strideW + kw) - int(padW);

        // Zero padding for out-of-bounds
        if (ih < 0 || ih >= int(inputH) || iw < 0 || iw >= int(inputW))
            return T.UnpackedType(0);

        // Evaluate inner at [n, ih, iw, ic] (NHWC layout)
        Coord innerCoord = Coord(n, uint(ih), uint(iw), ic);
        return inner.eval(innerCoord, kernelOut);
    }
}

// ============================================================================

struct Gather<T : ITensorElement, Table : IExpr<T>, IndexT : ITensorElement, Indices : IExpr<IndexT>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    Table table;     // The lookup table (e.g., Weights [NumClasses, Dim])
    Indices indices; // The indices to gather (e.g., Labels [Batch])
    
    // For simplicity, this implementation assumes gathering along Axis 0 
    // and that 'Table' is 2D and 'Indices' is 1D.
    // Output Shape: [Batch, Dim]
    // coord[0] = batch index, coord[1] = embedding dim

    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut)
    {
        uint b = coord[0]; // Batch index
        uint d = coord[1]; // Embedding dimension

        // 1. Evaluate Index at position 'b'
        Coord idxCoord = Coord(b);
        IndexT.UnpackedType idxVal = indices.eval(idxCoord, IndexT.UnpackedType(0));
        int row = idxVal.toInt(); // Convert to int index

        // 2. Evaluate Table at position (row, d)
        Coord tableCoord = Coord(row, d);
        
        return table.eval(tableCoord, kernelOut);
    }
}

// Binary Ops
struct Add<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return l.eval(coord, kernelOut) + r.eval(coord, kernelOut); 
    }
    IEXPR_BINARY_VEC4_OP_IMPL(+)
}

struct Sub<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return l.eval(coord, kernelOut) - r.eval(coord, kernelOut); 
    }
    IEXPR_BINARY_VEC4_OP_IMPL(-)
}

struct Mul<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return l.eval(coord, kernelOut) * r.eval(coord, kernelOut); 
    }
    IEXPR_BINARY_VEC4_OP_IMPL(*)
}

struct Div<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return l.eval(coord, kernelOut) / r.eval(coord, kernelOut); 
    }
    IEXPR_BINARY_VEC4_OP_IMPL(/)
}

struct Min<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return T.UnpackedType.min(l.eval(coord, kernelOut), r.eval(coord, kernelOut)); 
    }
    IEXPR_BINARY_VEC4_IMPL(vec4_min)
}

struct Max<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return T.UnpackedType.max(l.eval(coord, kernelOut), r.eval(coord, kernelOut)); 
    }
    IEXPR_BINARY_VEC4_IMPL(vec4_max)
}

struct Pow<T : ITensorElement, L : IExpr<T>, R : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    L l; R r;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return l.eval(coord, kernelOut).pow(r.eval(coord, kernelOut)); 
    }
    IEXPR_BINARY_VEC4_IMPL(vec4_pow)
}

// --- Unary Operations ---

struct Neg<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return -inner.eval(coord, kernelOut); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_neg)
}

struct Exp<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).exp(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_exp)
}

struct Log<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).log(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_log)
}

struct Sin<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).sin(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_sin)
}

struct Cos<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).cos(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_cos)
}

struct Abs<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).abs(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_abs)
}

struct Sqrt<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).sqrt(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_sqrt)
}

struct Floor<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).floor(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_floor)
}

struct Ceil<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).ceil(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_ceil)
}

struct Rsqrt<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).rsqrt(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_rsqrt)
}

struct Tanh<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return inner.eval(coord, kernelOut).tanh(); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_tanh)
}

// --- Activations (composed from primitives) ---

struct Relu<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        return T.UnpackedType.max(T.UnpackedType(0), inner.eval(coord, kernelOut)); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_relu)
}

struct Sigmoid<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        let v = inner.eval(coord, kernelOut);
        return T.UnpackedType(1) / (T.UnpackedType(1) + (-v).exp()); 
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_sigmoid)
}

struct Silu<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        let x = inner.eval(coord, kernelOut);
        // x * sigmoid(x)
        return x * (T.UnpackedType(1) / (T.UnpackedType(1) + (-x).exp()));
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_silu)
}

struct Gelu<T : ITensorElement, I : IExpr<T>> : IExpr<T>
{
    DEFAULT_IEXPR_IMPL

    I inner;
    T.UnpackedType eval(Coord coord, T.UnpackedType kernelOut) 
    { 
        let x = inner.eval(coord, kernelOut);
        // Tanh approximation
        let c1 = T.UnpackedType.fromFloat(0.7978845608f);
        let c2 = T.UnpackedType.fromFloat(0.044715f);
        let half = T.UnpackedType.fromFloat(0.5f);
        return half * x * (T.UnpackedType(1) + (c1 * (x + c2 * x * x * x)).tanh());
    }
    IEXPR_UNARY_VEC4_IMPL(vec4_gelu)
}


// BufferSink: The terminal node that actually writes to memory.
// ============================================================================
// StridedBufferSink: general N-D strided sink
// ============================================================================
struct StridedBufferSink<TV : ITensorElement, TS : ITensorElement, int rank> : ISink<TV>
{
    TS* data;
    int strides[8];

    void store(Coord coord, TV.UnpackedType value)
    {
        uint offset = coord.baseOffset;
        [unroll]
        for (int i = 0; i < rank; i++)
        {
            offset += coord[i] * strides[i];
        }
        data[offset] = TS.pack(value.as<TS.UnpackedType>());
    }

    override void store(int i0, int i1, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1*strides[1]] = TS.pack(value.as<TS.UnpackedType>());
    }
    override void store(int i0, int i1, int i2, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1*strides[1] + i2*strides[2]] = TS.pack(value.as<TS.UnpackedType>());
    }
    override void store(int i0, int i1, int i2, int i3, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1*strides[1] + i2*strides[2] + i3*strides[3]] = TS.pack(value.as<TS.UnpackedType>());
    }

    // Fast vec4 stores for common layouts.
    //
    // Notes:
    // - These paths assume the last dimension is contiguous (stride == 1) for vectorization.
    // - If the stride is not 1, we fall back to 4 scalar stores with the appropriate stride.
    // - We use storeAligned<T.Vec4Alignment>() to allow the backend to generate real vector stores when possible.
    override void storeVec4(int n, int h, int w, int vecId, vector<TV.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        // NHWC expects dims: [n,h,w,c] => rank >= 4.
        if (rank < 4)
        {
            store(Coord(n, h, w, c0 + 0), value[0]);
            store(Coord(n, h, w, c0 + 1), value[1]);
            store(Coord(n, h, w, c0 + 2), value[2]);
            store(Coord(n, h, w, c0 + 3), value[3]);
            return;
        }

        uint base = uint(n) * uint(strides[0]) + uint(h) * uint(strides[1]) + uint(w) * uint(strides[2]) + uint(c0) * uint(strides[3]);
        if (strides[3] == 1)
        {
            vector<TS.UnpackedType, 4> casted = vector<TS.UnpackedType, 4>(
                value[0].as<TS.UnpackedType>(),
                value[1].as<TS.UnpackedType>(),
                value[2].as<TS.UnpackedType>(),
                value[3].as<TS.UnpackedType>());
            vector<TS, 4> packed = packVec4<TS>(casted);
            storeAligned<TS.Vec4Alignment>((vector<TS, 4>*)(data + base), packed);
        }
        else
        {
            data[base + uint(0) * uint(strides[3])] = TS.pack(value[0].as<TS.UnpackedType>());
            data[base + uint(1) * uint(strides[3])] = TS.pack(value[1].as<TS.UnpackedType>());
            data[base + uint(2) * uint(strides[3])] = TS.pack(value[2].as<TS.UnpackedType>());
            data[base + uint(3) * uint(strides[3])] = TS.pack(value[3].as<TS.UnpackedType>());
        }
    }

    override void storeVec4(int r, int vecId, vector<TV.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        if (rank < 2)
        {
            store(Coord(r, c0 + 0), value[0]);
            store(Coord(r, c0 + 1), value[1]);
            store(Coord(r, c0 + 2), value[2]);
            store(Coord(r, c0 + 3), value[3]);
            return;
        }

        uint base = uint(r) * uint(strides[0]) + uint(c0) * uint(strides[1]);
        if (strides[1] == 1)
        {
            vector<TS.UnpackedType, 4> casted = vector<TS.UnpackedType, 4>(
                value[0].as<TS.UnpackedType>(),
                value[1].as<TS.UnpackedType>(),
                value[2].as<TS.UnpackedType>(),
                value[3].as<TS.UnpackedType>());
            vector<TS, 4> packed = packVec4<TS>(casted);
            storeAligned<TS.Vec4Alignment>((vector<TS, 4>*)(data + base), packed);
        }
        else
        {
            data[base + uint(0) * uint(strides[1])] = TS.pack(value[0].as<TS.UnpackedType>());
            data[base + uint(1) * uint(strides[1])] = TS.pack(value[1].as<TS.UnpackedType>());
            data[base + uint(2) * uint(strides[1])] = TS.pack(value[2].as<TS.UnpackedType>());
            data[base + uint(3) * uint(strides[1])] = TS.pack(value[3].as<TS.UnpackedType>());
        }
    }

    override void storeVec4(int n, int r, int vecId, vector<TV.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        if (rank < 3)
        {
            store(Coord(n, r, c0 + 0), value[0]);
            store(Coord(n, r, c0 + 1), value[1]);
            store(Coord(n, r, c0 + 2), value[2]);
            store(Coord(n, r, c0 + 3), value[3]);
            return;
        }

        uint base = uint(n) * uint(strides[0]) + uint(r) * uint(strides[1]) + uint(c0) * uint(strides[2]);
        if (strides[2] == 1)
        {
            vector<TS.UnpackedType, 4> casted = vector<TS.UnpackedType, 4>(
                value[0].as<TS.UnpackedType>(),
                value[1].as<TS.UnpackedType>(),
                value[2].as<TS.UnpackedType>(),
                value[3].as<TS.UnpackedType>());
            vector<TS, 4> packed = packVec4<TS>(casted);
            storeAligned<TS.Vec4Alignment>((vector<TS, 4>*)(data + base), packed);
        }
        else
        {
            data[base + uint(0) * uint(strides[2])] = TS.pack(value[0].as<TS.UnpackedType>());
            data[base + uint(1) * uint(strides[2])] = TS.pack(value[1].as<TS.UnpackedType>());
            data[base + uint(2) * uint(strides[2])] = TS.pack(value[2].as<TS.UnpackedType>());
            data[base + uint(3) * uint(strides[2])] = TS.pack(value[3].as<TS.UnpackedType>());
        }
    }
};

// OffsetSink: offsets one dimension's coordinate before forwarding to child.
// dimIndex: which dimension to offset (0-based)
// The offset value is stored as a runtime uniform, not a compile-time constant.
struct OffsetSink<T : ITensorElement, Child : ISink<T>, let dimIndex : int> : ISink<T>
{
    Child child;
    int offset;

    void store(Coord coord, T.UnpackedType value)
    {
        coord[dimIndex] += offset;
        child.store(coord, value);
    }

    override void store(int i0, int i1, T.UnpackedType value)
    {
        if (dimIndex == 0) child.store(i0 + offset, i1, value);
        else               child.store(i0, i1 + offset, value);
    }
    override void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        if (dimIndex == 0)      child.store(i0 + offset, i1, i2, value);
        else if (dimIndex == 1) child.store(i0, i1 + offset, i2, value);
        else                    child.store(i0, i1, i2 + offset, value);
    }
    override void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        if (dimIndex == 0)      child.store(i0 + offset, i1, i2, i3, value);
        else if (dimIndex == 1) child.store(i0, i1 + offset, i2, i3, value);
        else if (dimIndex == 2) child.store(i0, i1, i2 + offset, i3, value);
        else                    child.store(i0, i1, i2, i3 + offset, value);
    }
}

interface IIntConst {static const int value; }
struct IntConst<int v> : IIntConst {static const int value = v; }
void assign<T>(inout T dest, T value) { dest = value; }
// PermuteSink: permutes output dimension ordering.
struct PermuteSink<T : ITensorElement, Child : ISink<T>, int rank, each pMap> : ISink<T>
    where pMap : IIntConst
{
    Child child;

    void store(Coord coords, T.UnpackedType value)
    {
        Coord newCoords = coords;
        int id = 0;
        expand assign(newCoords.coords[id++], coords[(each pMap).value]);
        child.store(newCoords, value);
    }

    override void store(int i0, int i1, T.UnpackedType value)
    {
        int map[2];
        int id = 0;
        expand assign(map[id++], (each pMap).value);
        if (map[0] == 0)
            child.store(i0, i1, value);
        else if (map[0] == 1)
            child.store(i1, i0, value);
    }
    override void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        int map[3];
        int id = 0;
        expand assign(map[id++], (each pMap).value);
        if (map[0] == 0 && map[1] == 1 && map[2] == 2)
            child.store(i0, i1, i2, value);
        else if (map[0] == 0 && map[1] == 2 && map[2] == 1)
            child.store(i0, i2, i1, value);
        else if (map[0] == 1 && map[1] == 0 && map[2] == 2)
            child.store(i1, i0, i2, value);
        else if (map[0] == 1 && map[1] == 2 && map[2] == 0)
            child.store(i1, i2, i0, value);
        else if (map[0] == 2 && map[1] == 0 && map[2] == 1)
            child.store(i2, i0, i1, value);
        else if (map[0] == 2 && map[1] == 1 && map[2] == 0)
            child.store(i2, i1, i0, value);
    }
    override void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        int map[4];
        int id = 0;
        expand assign(map[id++], (each pMap).value);
        if (map[0] == 0 && map[1] == 1 && map[2] == 2 && map[3] == 3)
            child.store(i0, i1, i2, i3, value);
        else if (map[0] == 0 && map[1] == 1 && map[2] == 3 && map[3] == 2)
            child.store(i0, i1, i3, i2, value);
        else if (map[0] == 0 && map[1] == 2 && map[2] == 1 && map[3] == 3)
            child.store(i0, i2, i1, i3, value);
        else if (map[0] == 0 && map[1] == 2 && map[2] == 3 && map[3] == 1)
            child.store(i0, i2, i3, i1, value);
        else if (map[0] == 0 && map[1] == 3 && map[2] == 1 && map[3] == 2)
            child.store(i0, i3, i1, i2, value);
        else if (map[0] == 0 && map[1] == 3 && map[2] == 2 && map[3] == 1)
            child.store(i0, i3, i2, i1, value);
        else if (map[0] == 1 && map[1] == 0 && map[2] == 2 && map[3] == 3)
            child.store(i1, i0, i2, i3, value);
        else if (map[0] == 1 && map[1] == 0 && map[2] == 3 && map[3] == 2)
            child.store(i1, i0, i3, i2, value);
        else if (map[0] == 1 && map[1] == 2 && map[2] == 0 && map[3] == 3)
            child.store(i1, i2, i0, i3, value);
        else if (map[0] == 1 && map[1] == 2 && map[2] == 3 && map[3] == 0)
            child.store(i1, i2, i3, i0, value);
        else if (map[0] == 1 && map[1] == 3 && map[2] == 0 && map[3] == 2)
            child.store(i1, i3, i0, i2, value);
        else if (map[0] == 1 && map[1] == 3 && map[2] == 2 && map[3] == 0)
            child.store(i1, i3, i2, i0, value);
        else if (map[0] == 2 && map[1] == 0 && map[2] == 1 && map[3] == 3)
            child.store(i2, i0, i1, i3, value);
        else if (map[0] == 2 && map[1] == 0 && map[2] == 3 && map[3] == 1)
            child.store(i2, i0, i3, i1, value);
        else if (map[0] == 2 && map[1] == 1 && map[2] == 0 && map[3] == 3)
            child.store(i2, i1, i0, i3, value);
        else if (map[0] == 2 && map[1] == 1 && map[2] == 3 && map[3] == 0)
            child.store(i2, i1, i3, i0, value);
        else if (map[0] == 2 && map[1] == 3 && map[2] == 0 && map[3] == 1)
            child.store(i2, i3, i0, i1, value);
        else if (map[0] == 2 && map[1] == 3 && map[2] == 1 && map[3] == 0)
            child.store(i2, i3, i1, i0, value);
        else if (map[0] == 3 && map[1] == 0 && map[2] == 1 && map[3] == 2)
            child.store(i3, i0, i1, i2, value);
        else if (map[0] == 3 && map[1] == 0 && map[2] == 2 && map[3] == 1)
            child.store(i3, i0, i2, i1, value);
        else if (map[0] == 3 && map[1] == 1 && map[2] == 0 && map[3] == 2)
            child.store(i3, i1, i0, i2, value);
        else if (map[0] == 3 && map[1] == 1 && map[2] == 2 && map[3] == 0)
            child.store(i3, i1, i2, i0, value);
        else if (map[0] == 3 && map[1] == 2 && map[2] == 0 && map[3] == 1)
            child.store(i3, i2, i0, i1, value);
        else if (map[0] == 3 && map[1] == 2 && map[2] == 1 && map[3] == 0)
            child.store(i3, i2, i1, i0, value);
    }


    // For permuted outputs, preserve correctness by routing through `store()` so the
    // same coordinate permutation logic applies. (This is a scalar fallback unless
    // the permutation happens to preserve contiguity for downstream sinks.)
    override void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, h, w, c0 + 0, value[0]);
        store(n, h, w, c0 + 1, value[1]);
        store(n, h, w, c0 + 2, value[2]);
        store(n, h, w, c0 + 3, value[3]);
    }

    override void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(r, c0 + 0, value[0]);
        store(r, c0 + 1, value[1]);
        store(r, c0 + 2, value[2]);
        store(r, c0 + 3, value[3]);
    }

    override void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, r, c0 + 0, value[0]);
        store(n, r, c0 + 1, value[1]);
        store(n, r, c0 + 2, value[2]);
        store(n, r, c0 + 3, value[3]);
    }
}

void swap<T>(__ref T v0, __ref T v1)
{
    T tmp = v0;
    v0 = v1;
    v1 = tmp;
}

// SwapDimSink: a special case of PermuteSink where the permutation is a swap of two dimensions.
struct SwapDimSink<T : ITensorElement, Child : ISink<T>, bool preservedContiguity, int rank, int dim0, int dim1> : ISink<T>
{
    // preservedContiguity: whether the last dimension remains unswapped.
    // dim0: the first dimension to swap
    // dim1: the second dimension to swap
    Child child;

    void store(Coord coords, T.UnpackedType value)
    {
        Coord newCoords = coords;
        swap(newCoords.coords[dim0], newCoords.coords[dim1]);
        child.store(newCoords, value);
    }

    override void store(int i0, int i1, T.UnpackedType value)
    {
        child.store(i1, i0, value);
    }
    override void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        if ((dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0))
            child.store(i1, i0, i2, value);
        else if ((dim0 == 0 && dim1 == 2) || (dim0 == 2 && dim1 == 0))
            child.store(i2, i1, i0, value);
        else if ((dim0 == 1 && dim1 == 2) || (dim0 == 2 && dim1 == 1))
            child.store(i0, i2, i1, value);
        else
            child.store(i0, i1, i2, value);
    }
    override void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        if ((dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0))
            child.store(i1, i0, i2, i3, value);
        else if ((dim0 == 0 && dim1 == 2) || (dim0 == 2 && dim1 == 0))
            child.store(i2, i1, i0, i3, value);
        else if ((dim0 == 0 && dim1 == 3) || (dim0 == 3 && dim1 == 0))
            child.store(i3, i1, i2, i0, value);
        else if ((dim0 == 1 && dim1 == 2) || (dim0 == 2 && dim1 == 1))
            child.store(i0, i2, i1, i3, value);
        else if ((dim0 == 1 && dim1 == 3) || (dim0 == 3 && dim1 == 1))
            child.store(i0, i3, i2, i1, value);
        else if ((dim0 == 2 && dim1 == 3) || (dim0 == 3 && dim1 == 2))
            child.store(i0, i1, i3, i2, value);
        else
            child.store(i0, i1, i2, i3, value);
    }


    // For permuted outputs, preserve correctness by routing through `store()` so the
    // same coordinate permutation logic applies. (This is a scalar fallback unless
    // the permutation happens to preserve contiguity for downstream sinks.)
    override void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        if (preservedContiguity)
        {
            if ((dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0))
                child.storeVec4(h, n, w, vecId, value);
            else if ((dim0 == 0 && dim1 == 2) || (dim0 == 2 && dim1 == 0))
                child.storeVec4(w, h, n, vecId, value);
            else if ((dim0 == 1 && dim1 == 2) || (dim0 == 2 && dim1 == 1))
                child.storeVec4(n, w, h, vecId, value);
            else
                child.storeVec4(n, h, w, vecId, value);
        }
        else
        {
            int c0 = vecId << 2;
            store(n, h, w, c0 + 0, value[0]);
            store(n, h, w, c0 + 1, value[1]);
            store(n, h, w, c0 + 2, value[2]);
            store(n, h, w, c0 + 3, value[3]);
        }
    }

    override void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        if (preservedContiguity)
        {
            child.storeVec4(r, vecId, value);
        }
        else
        {
            int c0 = vecId << 2;
            store(r, c0 + 0, value[0]);
            store(r, c0 + 1, value[1]);
            store(r, c0 + 2, value[2]);
            store(r, c0 + 3, value[3]);
        }
    }

    override void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        if (preservedContiguity)
        {
            if ((dim0 == 0 && dim1 == 1) || (dim0 == 1 && dim1 == 0))
                child.storeVec4(r, n, vecId, value);
            else
                child.storeVec4(n, r, vecId, value);
        }
        else
        {
            int c0 = vecId << 2;
            store(n, r, c0 + 0, value[0]);
            store(n, r, c0 + 1, value[1]);
            store(n, r, c0 + 2, value[2]);
            store(n, r, c0 + 3, value[3]);
        }
    }
}

// ReshapeSink: remaps logical coords to target shape without changing layout.
struct ReshapeSink<
    T : ITensorElement,
    Child : ISink<T>,
    int logicalRank,
    int targetRank,
    bool areDimsPowOf2> : ISink<T>
{
    Child child;
    uint logicalDims[logicalRank];
    uint logicalMp[logicalRank]; // Fastdiv multiplier for logicalDims
    uint logicalL[logicalRank];  // Fastdiv shift for logicalDims
    uint targetDims[targetRank];
    uint targetMp[targetRank];   // Fastdiv multiplier for targetDims
    uint targetL[targetRank];    // Fastdiv shift for targetDims

    void store(Coord logicalCoord, T.UnpackedType value)
    {
        uint linear = 0;
        [ForceUnroll]
        for (int i = 0; i < logicalRank; ++i)
        {
            linear = linear * logicalDims[i] + logicalCoord[i];
        }

        Coord targetCoord;
        targetCoord.baseOffset = logicalCoord.baseOffset;
        [ForceUnroll]
        for (int i = targetRank - 1; i >= 0; --i)
        {
            uint dim = targetDims[i];
            // q = linear / dim via fastdiv (mp/L)
            uint q = fastdiv(linear, targetMp[i], targetL[i]);
            targetCoord[i] = linear - q * dim;
            linear = q;
        }

        child.store(targetCoord, value);
    }

    override void store(int i0, int i1, T.UnpackedType value)
    {
        store(Coord(i0, i1), value);
    }
    override void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        store(Coord(i0, i1, i2), value);
    }
    override void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        store(Coord(i0, i1, i2, i3), value);
    }

    override void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, h, w, c0 + 0, value[0]);
        store(n, h, w, c0 + 1, value[1]);
        store(n, h, w, c0 + 2, value[2]);
        store(n, h, w, c0 + 3, value[3]);
    }
    override void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(r, c0 + 0, value[0]);
        store(r, c0 + 1, value[1]);
        store(r, c0 + 2, value[2]);
        store(r, c0 + 3, value[3]);
    }
    override void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, r, c0 + 0, value[0]);
        store(n, r, c0 + 1, value[1]);
        store(n, r, c0 + 2, value[2]);
        store(n, r, c0 + 3, value[3]);
    }
}

/**
 * PartitionSink: Physically re-orders data by splitting a single logical dimension 
 * into multiple contiguous physical "piles" or "partitions".

 * Example:
 * Consider a tensor of shape: [H=2, W=6]. Partition at dimIndex = 1, and partitionSize = 3.
 * (Results in N=2 partitions).
 * Logically, this partitions the tensor as follows:
 * Row 0: [0, 1, 2] | [3, 4, 5]  (Part 0 | Part 1)
 * Row 1: [6, 7, 8] | [9, 10, 11] (Part 0 | Part 1)
 * We will store each partition contiguously in physical memory:
    * Physical Layout:
    * Part 0: [0, 1, 2, 6, 7, 8]
    * Part 1: [3, 4, 5, 9, 10, 11]
 */
struct PartitionSink<T : ITensorElement, Child : ISink<T>, int rank, int dimIndex, uint partitionSize> : ISink<T>
{
    Child child;
    
    // dimIndex: which coordinate index to split (e.g., 1 for Column)
    
    // partitionSize: the size of a single partition block (e.g., HeadDim)

    void store(Coord logicalCoord, T.UnpackedType value)
    {
        uint pIdx = logicalCoord[dimIndex] / partitionSize;
        uint localCoord = logicalCoord[dimIndex] % partitionSize;

        // Create the (N+1)-D Physical Coordinate
        Coord physicalCoord;
        physicalCoord.baseOffset = logicalCoord.baseOffset;
        
        // Dim 0 is the Partition ID
        physicalCoord[0] = pIdx;
        
        // Shift all original dimensions down by 1
        [ForceUnroll]
        for (int i = 0; i < rank; i++)
        {
            uint val = logicalCoord[i];
            if (i == (int)dimIndex) val = localCoord;
            
            physicalCoord[i + 1] = val;
        }

        child.store(physicalCoord, value);
    }

    void store(int i0, int i1, T.UnpackedType value)
    {
        if (dimIndex == 0)
        {
            int pIdx = (uint)i0 / partitionSize;
            int localCoord = (uint)i0 % partitionSize;
            child.store(pIdx, localCoord, i1, value);
        }
        else
        {
            int pIdx = (uint)i1 / partitionSize;
            int localCoord = (uint)i1 % partitionSize;
            child.store(pIdx, i0, localCoord, value);
        }
    }

    void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        if (dimIndex == 0)
        {
            int pIdx = (uint)i0 / partitionSize;
            int localCoord = (uint)i0 % partitionSize;
            child.store(pIdx, localCoord, i1, i2, value);
        }
        else if (dimIndex == 1)
        {
            int pIdx = (uint)i1 / partitionSize;
            int localCoord = (uint)i1 % partitionSize;
            child.store(pIdx, i0, localCoord, i2, value);
        }
        else if (dimIndex == 2)
        {
            int pIdx = (uint)i2 / partitionSize;
            int localCoord = (uint)i2 % partitionSize;
            child.store(pIdx, i0, i1, localCoord, value);
        }
    }

    void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        if (dimIndex == 0)
        {
            int pIdx = (uint)i0 / partitionSize;
            int localCoord = (uint)i0 % partitionSize;
            child.store(Coord(pIdx, localCoord, i1, i2, i3), value);
        }
        else if (dimIndex == 1)
        {
            int pIdx = (uint)i1 / partitionSize;
            int localCoord = (uint)i1 % partitionSize;
            child.store(Coord(pIdx, i0, localCoord, i2, i3), value);
        }
        else if (dimIndex == 2)
        {
            int pIdx = (uint)i2 / partitionSize;
            int localCoord = (uint)i2 % partitionSize;
            child.store(Coord(pIdx, i0, i1, localCoord, i3), value);
        }
        else if (dimIndex == 3)
        {
            int pIdx = (uint)i3 / partitionSize;
            int localCoord = (uint)i3 % partitionSize;
            child.store(Coord(pIdx, i0, i1, i2, localCoord), value);
        }
    }
    // Preserve correctness by routing through `store()` so the same partition mapping applies.
    override void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, h, w, c0 + 0, value[0]);
        store(n, h, w, c0 + 1, value[1]);
        store(n, h, w, c0 + 2, value[2]);
        store(n, h, w, c0 + 3, value[3]);
    }

    override void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(r, c0 + 0, value[0]);
        store(r, c0 + 1, value[1]);
        store(r, c0 + 2, value[2]);
        store(r, c0 + 3, value[3]);
    }

    override void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        store(n, r, c0 + 0, value[0]);
        store(n, r, c0 + 1, value[1]);
        store(n, r, c0 + 2, value[2]);
        store(n, r, c0 + 3, value[3]);
    }
};

// Conv2DOutputSink: Transforms GEMM output [1, OC, N*OH*OW] → [N, OH, OW, OC]
// Used for im2col-based convolution to write directly to NHWC output format.
struct Conv2DOutputSink<T : ITensorElement, Child : ISink<T>> : ISink<T>
{
    Child child;
    uint outputH;
    uint outputW;

    void store(Coord logicalCoord, T.UnpackedType value)
    {
        // Input logical coord: [1, oc, col] where col = n * OH * OW + oh * OW + ow
        // Note: logicalCoord[0] is always 0 (batch dim of GEMM is 1)
        uint oc = logicalCoord[1];
        uint col = logicalCoord[2];

        // Decompose col → (n, oh, ow)
        uint spatialSize = outputH * outputW;
        uint n = col / spatialSize;
        uint spatial = col % spatialSize;
        uint oh = spatial / outputW;
        uint ow = spatial % outputW;

        // Output physical coord: [n, oh, ow, oc]
        Coord physicalCoord;
        physicalCoord.baseOffset = logicalCoord.baseOffset;
        physicalCoord.coords = makeArrayFromElement<uint, 8>(0);
        physicalCoord[0] = n;
        physicalCoord[1] = oh;
        physicalCoord[2] = ow;
        physicalCoord[3] = oc;

        child.store(physicalCoord, value);
    }

    void store(int i0, int i1, T.UnpackedType value)
    {
        store(i0, i1, value);
    }
    void store(int i0, int i1, int i2, T.UnpackedType value)
    {
        store(i0, i1, i2, value);
    }
    void store(int i0, int i1, int i2, int i3, T.UnpackedType value)
    {
        store(i0, i1, i2, i3, value);
    }

    // This sink is specifically meant to remap GEMM-style logical coords in `store(Coord, ...)`.
    // For explicit NHWC/RC/NRC vector stores we treat this node as a transparent pass-through
    // and forward directly to the child sink.
    override void storeVec4(int n, int h, int w, int vecId, vector<T.UnpackedType, 4> value)
    {
        child.storeVec4(n, h, w, vecId, value);
    }

    override void storeVec4(int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        child.storeVec4(r, vecId, value);
    }

    override void storeVec4(int n, int r, int vecId, vector<T.UnpackedType, 4> value)
    {
        child.storeVec4(n, r, vecId, value);
    }
};

struct MaterializeParams<T : ITensorElement, P : IExpr<T>, S : ISink<T>, int rank>
{
    S sink;
    uint count;
    uint shape[rank];
    uint shapeMp[rank];
    uint shapeL[rank];
    P program;
}

// ============================================================================
// ContiguousBufferSink: N-D dense sink with contiguous last dimension
// ============================================================================
// Default sink for `bufferSink()`; assumes last-dimension stride is 1, so vec4 stores
// can always use aligned vector stores.
struct ContiguousBufferSink<TV : ITensorElement, TS : ITensorElement, int rank> : ISink<TV>
{
    TS* data;
    int strides[8];

    void store(Coord coord, TV.UnpackedType value)
    {
        uint offset = coord.baseOffset;
        [unroll]
        for (int i = 0; i < rank - 1; i++)
        {
            offset += coord[i] * uint(strides[i]);
        }
        offset += coord[rank - 1];
        data[offset] = TS.pack(value.as<TS.UnpackedType>());
    }

    override void store(int i0, int i1, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1] = TS.pack(value.as<TS.UnpackedType>());
    }
    override void store(int i0, int i1, int i2, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1*strides[1] + i2] = TS.pack(value.as<TS.UnpackedType>());
    }
    override void store(int i0, int i1, int i2, int i3, TV.UnpackedType value)
    {
        data[i0*strides[0] + i1*strides[1] + i2*strides[2] + i3] = TS.pack(value.as<TS.UnpackedType>());
    }

    override void storeVec4(int n, int h, int w, int vecId, vector<TV.UnpackedType, 4> value)
    {
        int c0 = vecId << 2;
        uint base = uint(n) * uint(strides[0]) + uint(h) * uint(strides[1]) + uint(w) * uint(strides[2]) + uint(c0);
        vector<TS.UnpackedType, 4> casted = vector<TS.UnpackedType, 4>(
            value[0].as<TS.UnpackedType>(),
            value[1].as<TS.UnpackedType>(),
            value[2].as<TS.UnpackedType>(),
            value[3].as<TS.UnpackedType>());
        vector<TS, 4> packed = packVec4<TS>(casted);
        storeAligned<TS.Vec4Alignment>((vector<TS, 4>*)(data + base), packed);
    }

    override void storeVec4(int r, int vecId, vector<TV.UnpackedType, 4> value)
    {
        int c0 = uint(vecId) << 2;
        uint base = uint(r) * uint(strides[0]) + uint(c0);
        vector<TS.UnpackedType, 4> casted = vector<TS.UnpackedType, 4>(
            value[0].as<TS.UnpackedType>(),
            value[1].as<TS.UnpackedType>(),
            value[2].as<TS.UnpackedType>(),
            value[3].as<TS.UnpackedType>());
        vector<TS, 4> packed = packVec4<TS>(casted);
        storeAligned<TS.Vec4Alignment>((vector<TS, 4>*)(data + base), packed);
    }
}

[numthreads(256, 1, 1)]
void materialize<T : ITensorElement, P : IExpr<T>, S : ISink<T>, int rank>(
    ConstantBuffer<MaterializeParams<T, P, S, rank>, CDataLayout> params,
    uint3 id : SV_DispatchThreadID)
{
    uint tid = id.x;
    if (tid >= params.count) return;

    // Decompose linear index to N-D coordinate using fastdiv (row-major order)
    Coord coord;
    coord.baseOffset = 0;
    coord.coords = makeArrayFromElement<uint, 8>(0);
    uint temp = tid;

    [ForceUnroll]
    for (int i = rank - 1; i >= 0; --i)
    {
        uint dim = params.shape[i];
        uint q = fastdiv(temp, params.shapeMp[i], params.shapeL[i]);
        coord[i] = temp - q * dim;
        temp = q;
    }

    // Execute Program with N-D coordinate
    let result = params.program.eval(coord, T.UnpackedType(0));

    // Write output via sink
    params.sink.store(coord, result);
}
