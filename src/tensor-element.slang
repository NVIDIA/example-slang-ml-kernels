// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

implementing mlkl;

// ============================================================================
// Core Interfaces for Generic Element Type Support
// ============================================================================

/// Interface for unpacked/computational element types.
/// This is the type used for arithmetic operations in shader code.
interface IUnpackedElement
{
    // Construction
    __init(int x);
    __init(float x);
    
    // Conversions (for mixed precision and constants)
    float toFloat();
    int toInt();
    
    static This fromFloat(float x);
    static This fromInt(int x);
    
    // Convert to another IUnpackedElement type.
    U as<U:IUnpackedElement>();

    // Arithmetic
    This add(This rhs);
    This sub(This rhs);
    This mul(This rhs);
    This div(This rhs);
    This neg();
    
    // Comparison (return bool)
    bool lt(This rhs);   // <
    bool le(This rhs);   // <=
    bool gt(This rhs);   // >
    bool ge(This rhs);   // >=
    bool eq(This rhs);   // ==
    bool ne(This rhs);   // !=
    
    // Math functions
    This sin();
    This cos();
    This exp();
    This log();
    This abs();
    This sqrt();
    This rsqrt();
    This floor();
    This ceil();
    This tanh();
    This pow(This e);
    
    // Static functions
    static This max(This x, This y);
    static This min(This x, This y);

    // Type limits (finite)
    // Use these instead of hard-coded float literals when writing generic code.
    static const This minValue;
    static const This maxValue;
    
    // Wave intrinsics
    This waveActiveSum();
    // Vectorized wave reduce helper.
    // Note: declared as static so generic code can call `T.waveActiveSum<N>(v)` for any `T : IUnpackedElement`.
    static vector<This, N> waveActiveSum<int N>(vector<This, N> v);
    This waveActiveMax();
    This waveReadLaneAt(int lane);
    This waveMultiSum(uint4 mask);
    This waveMultiMax(uint4 mask);

    // Vector helpers
    //
    // Declared here so generic code can call `T.dot<N>(...)` for any `T : IUnpackedElement`.
    // Implementations live in concrete `extension`s (and can use builtins like `::dot()`).
    static This dot<int N>(vector<This, N> a, vector<This, N> b);
}

/// Interface for tensor storage element types.
/// Maps a storage type to its computational (unpacked) type.
interface ITensorElement
{
    associatedtype UnpackedType : IUnpackedElement;

    // Alignment (in bytes) for a packed 4-element vector of this storage type.
    // Examples:
    // - float4  => 16
    // - half4   => 8
    static const int Vec4Alignment;

    /// Unpack from storage format to computational format.
    UnpackedType unpack();
    
    /// Pack from computational format back to storage format.
    static This pack(UnpackedType value);

    /// Largest finite value representable by this storage type (in unpacked form).
    static UnpackedType maxVal();
    /// Smallest finite value representable by this storage type (in unpacked form).
    static UnpackedType minVal();
}

// ============================================================================
// Operator Overloads (Global Scope)
// ============================================================================

// Arithmetic operators
__intrinsic_op(add)
T operator+<T : IUnpackedElement>(T a, T b);

// Vector add for unpacked-element vectors (lane-wise add).
__intrinsic_op(add)
vector<T, N> operator+<T : IUnpackedElement, int N>(vector<T, N> a, vector<T, N> b);

// Vector element-wise operators for unpacked-element vectors.
__intrinsic_op(sub)
vector<T, N> operator-<T : IUnpackedElement, int N>(vector<T, N> a, vector<T, N> b);

__intrinsic_op(mul)
vector<T, N> operator*<T : IUnpackedElement, int N>(vector<T, N> a, vector<T, N> b);

__intrinsic_op(div)
vector<T, N> operator/<T : IUnpackedElement, int N>(vector<T, N> a, vector<T, N> b);

__intrinsic_op(neg)
__prefix
vector<T, N> operator-<T : IUnpackedElement, int N>(vector<T, N> a);

// Vector-scalar convenience (used heavily by Winograd transforms).
[ForceInline]
vector<T, N> operator*<T : IUnpackedElement, int N>(vector<T, N> a, T s)
{
    return a * vector<T, N>(s);
}

[ForceInline]
vector<T, N> operator*<T : IUnpackedElement, int N>(T s, vector<T, N> a)
{
    return vector<T, N>(s) * a;
}

[ForceInline]
vector<T, N> operator/<T : IUnpackedElement, int N>(vector<T, N> a, T s)
{
    return a / vector<T, N>(s);
}

// Small helpers for packing/unpacking vec4 for storage element types.
// For float, `vector<T,4>` and `vector<T.UnpackedType,4>` are both `float4`,
// so the specialized overload returns the packed value directly.
[ForceInline]
vector<T.UnpackedType, 4> unpackVec4<T : ITensorElement>(vector<T, 4> packed)
{
    return vector<T.UnpackedType, 4>(
        packed[0].unpack(),
        packed[1].unpack(),
        packed[2].unpack(),
        packed[3].unpack());
}
[ForceInline]
float4 unpackVec4(float4 packed) { return packed; }

[ForceInline]
vector<T, 4> packVec4<T : ITensorElement>(vector<T.UnpackedType, 4> v)
{
    return vector<T, 4>(
        T.pack(v[0]),
        T.pack(v[1]),
        T.pack(v[2]),
        T.pack(v[3]));
}

[ForceInline]
vector<T, N> vecSplat<T : IUnpackedElement, int N>(T x)
{
    return vector<T, N>(x);
}

// Common helper: build a 4-lane vector from a scalar float constant.
// Useful for writing `vec4<T.UnpackedType>(0.0f)` without spelling out lanes.
[ForceInline]
vector<T, 4> vec4<T : IUnpackedElement>(float s)
{
    T v = T(s);
    return vector<T, 4>(v, v, v, v);
}

__intrinsic_op(sub)
T operator-<T : IUnpackedElement>(T a, T b);

__intrinsic_op(mul)
T operator*<T : IUnpackedElement>(T a, T b);

__intrinsic_op(div)
T operator/<T : IUnpackedElement>(T a, T b);

__intrinsic_op(neg)
__prefix
T operator-<T : IUnpackedElement>(T a);

// Comparison operators
[ForceInline]
bool operator< <T : IUnpackedElement>(T a, T b) { return a.lt(b); }

[ForceInline]
bool operator<= <T : IUnpackedElement>(T a, T b) { return a.le(b); }

[ForceInline]
bool operator> <T : IUnpackedElement>(T a, T b) { return a.gt(b); }

[ForceInline]
bool operator>= <T : IUnpackedElement>(T a, T b) { return a.ge(b); }

[ForceInline]
bool operator== <T : IUnpackedElement>(T a, T b) { return a.eq(b); }

[ForceInline]
bool operator!= <T : IUnpackedElement>(T a, T b) { return a.ne(b); }

// ============================================================================
// Extension: float
// ============================================================================

extension float : IUnpackedElement
{
    static const This minValue = -3.402823466e38f;
    static const This maxValue = 3.402823466e38f;

    [ForceInline] __init(int x) { this = float(x); }
    
    [ForceInline] float toFloat() { return this; }
    [ForceInline] int toInt() { return int(this); }
    [ForceInline] static This fromFloat(float x) { return x; }
    [ForceInline] static This fromInt(int x) { return float(x); }
    
    [ForceInline] U as<U:IUnpackedElement>()
    {
        if (U is float) return __slang_noop_cast<U>(this);
        if (U is int) return __slang_noop_cast<U>(int(this));
        if (U is half) return __slang_noop_cast<U>(half(this));
        if (U is uint) return __slang_noop_cast<U>(uint(this));
        return U(0);
    }

    [ForceInline] This add(This rhs) { return this + rhs; }
    [ForceInline] This sub(This rhs) { return this - rhs; }
    [ForceInline] This mul(This rhs) { return this * rhs; }
    [ForceInline] This div(This rhs) { return this / rhs; }
    [ForceInline] This neg() { return -this; }
    
    [ForceInline] bool lt(This rhs) { return this < rhs; }
    [ForceInline] bool le(This rhs) { return this <= rhs; }
    [ForceInline] bool gt(This rhs) { return this > rhs; }
    [ForceInline] bool ge(This rhs) { return this >= rhs; }
    [ForceInline] bool eq(This rhs) { return this == rhs; }
    [ForceInline] bool ne(This rhs) { return this != rhs; }
    
    [ForceInline] This sin() { return ::sin(this); }
    [ForceInline] This cos() { return ::cos(this); }
    [ForceInline] This exp() { return ::exp(this); }
    [ForceInline] This log() { return ::log(this); }
    [ForceInline] This abs() { return ::abs(this); }
    [ForceInline] This sqrt() { return ::sqrt(this); }
    [ForceInline] This rsqrt() { return ::rsqrt(this); }
    [ForceInline] This floor() { return ::floor(this); }
    [ForceInline] This ceil() { return ::ceil(this); }
    [ForceInline] This tanh() { return ::tanh(this); }
    [ForceInline] This pow(This e) { return ::pow(this, e); }
    
    [ForceInline] static This max(This x, This y) { return ::max(x, y); }
    [ForceInline] static This min(This x, This y) { return ::min(x, y); }
    
    [ForceInline] This waveActiveSum() { return WaveActiveSum(this); }
    [ForceInline] static vector<This, N> waveActiveSum<int N>(vector<This, N> v) { return WaveActiveSum(v); }
    [ForceInline] This waveActiveMax() { return WaveActiveMax(this); }
    [ForceInline] This waveReadLaneAt(int lane) { return WaveReadLaneAt(this, lane); }
    [ForceInline] This waveMultiSum(uint4 mask) { return WaveMultiSum(this, mask); }
    [ForceInline] This waveMultiMax(uint4 mask) { return WaveMultiMax(this, mask); }

    // Vector helpers
    [ForceInline]
    static This dot<int N>(vector<This, N> a, vector<This, N> b)
    {
        return ::dot(a, b);
    }
}
extension float : ITensorElement
{
    typealias UnpackedType = float;
    static const int Vec4Alignment = 16;
    
    [ForceInline] UnpackedType unpack() { return this; }
    [ForceInline] static This pack(UnpackedType value) { return value; }
    [ForceInline] static UnpackedType maxVal() { return 3.402823e+38f; }
    [ForceInline] static UnpackedType minVal() { return -3.402823e+38f; }
}

// ============================================================================
// Extension: half (float16)
// ============================================================================

struct Half8
{
    half4 lo;
    half4 hi;

    [ForceInline]
    __init(half value)
    {
        lo = half4(value);
        hi = half4(value);
    }
    __subscript(int index) -> half
    {
        get { return (index < 4) ? lo[index] : hi[index - 4]; }
        set
        {
            if (index < 4) lo[index] = newValue;
            else hi[index - 4] = newValue;
        }
    }
}

extension half : IUnpackedElement
{
    // Largest finite magnitude representable by IEEE FP16.
    static const This minValue = half(-65504.0f);
    static const This maxValue = half(65504.0f);

    [ForceInline] __init(int x) { this = half(x); }
    
    [ForceInline] float toFloat() { return float(this); }
    [ForceInline] int toInt() { return int(this); }
    [ForceInline] static This fromFloat(float x) { return half(x); }
    [ForceInline] static This fromInt(int x) { return half(x); }
    
    [ForceInline] U as<U:IUnpackedElement>()
    {
        if (U is float) return __slang_noop_cast<U>(float(this));
        if (U is int) return __slang_noop_cast<U>(int(this));
        if (U is half) return __slang_noop_cast<U>(this);
        if (U is uint) return __slang_noop_cast<U>(uint(this));
        return U(0);
    }

    [ForceInline] This add(This rhs) { return this + rhs; }
    [ForceInline] This sub(This rhs) { return this - rhs; }
    [ForceInline] This mul(This rhs) { return this * rhs; }
    [ForceInline] This div(This rhs) { return this / rhs; }
    [ForceInline] This neg() { return -this; }
    
    [ForceInline] bool lt(This rhs) { return this < rhs; }
    [ForceInline] bool le(This rhs) { return this <= rhs; }
    [ForceInline] bool gt(This rhs) { return this > rhs; }
    [ForceInline] bool ge(This rhs) { return this >= rhs; }
    [ForceInline] bool eq(This rhs) { return this == rhs; }
    [ForceInline] bool ne(This rhs) { return this != rhs; }
    
    // Math functions
    [ForceInline] This sin() { return ::sin(this); }
    [ForceInline] This cos() { return ::cos(this); }
    [ForceInline] This exp() { return ::exp(this); }
    [ForceInline] This log() { return ::log(this); }
    [ForceInline] This abs() { return ::abs(this); }
    [ForceInline] This sqrt() { return ::sqrt(this); }
    [ForceInline] This rsqrt() { return ::rsqrt(this); }
    [ForceInline] This floor() { return ::floor(this); }
    [ForceInline] This ceil() { return ::ceil(this); }
    [ForceInline] This tanh() { return ::tanh(this); }
    [ForceInline] This pow(This e) { return ::pow(this, e); }
    
    [ForceInline] static This max(This x, This y) { return ::max(x, y); }
    [ForceInline] static This min(This x, This y) { return ::min(x, y); }
    
    [ForceInline] This waveActiveSum() { return WaveActiveSum(this); }
    // For vectors of half, use the built-in vector overload.
    [ForceInline] static vector<This, N> waveActiveSum<int N>(vector<This, N> v) { return WaveActiveSum(v); }
    [ForceInline] This waveActiveMax() { return WaveActiveMax(this); }
    [ForceInline] This waveReadLaneAt(int lane) { return WaveReadLaneAt(this, lane); }
    [ForceInline] This waveMultiSum(uint4 mask) { return WaveMultiSum(this, mask); }
    [ForceInline] This waveMultiMax(uint4 mask) { return WaveMultiMax(this, mask); }

    // Vector helpers
    [ForceInline]
    static This dot<int N>(vector<This, N> a, vector<This, N> b)
    {
        return ::dot(a, b);
    }
}

extension half : ITensorElement
{
    typealias UnpackedType = half;
    static const int Vec4Alignment = 8;
    
    [ForceInline] UnpackedType unpack() { return this; }
    [ForceInline] static This pack(UnpackedType value) { return value; }
    [ForceInline] static UnpackedType maxVal() { return half(65504.0f); }
    [ForceInline] static UnpackedType minVal() { return half(-65504.0f); }
}

// ============================================================================
// Extension: int (int32)
// ============================================================================

extension int : IUnpackedElement
{
    static const This minValue = -2147483648;
    static const This maxValue = 2147483647;

    [ForceInline] __init(float x) { this = int(x); }
    
    [ForceInline] float toFloat() { return float(this); }
    [ForceInline] int toInt() { return this; }
    [ForceInline] static This fromFloat(float x) { return int(x); }
    [ForceInline] static This fromInt(int x) { return x; }
    
    [ForceInline] U as<U:IUnpackedElement>()
    {
        if (U is float) return __slang_noop_cast<U>(float(this));
        if (U is int) return __slang_noop_cast<U>(this);
        if (U is half) return __slang_noop_cast<U>(half(this));
        if (U is uint) return __slang_noop_cast<U>(uint(this));
        return U(0);
    }

    [ForceInline] This add(This rhs) { return this + rhs; }
    [ForceInline] This sub(This rhs) { return this - rhs; }
    [ForceInline] This mul(This rhs) { return this * rhs; }
    [ForceInline] This div(This rhs) { return this / rhs; }
    [ForceInline] This neg() { return -this; }
    
    [ForceInline] bool lt(This rhs) { return this < rhs; }
    [ForceInline] bool le(This rhs) { return this <= rhs; }
    [ForceInline] bool gt(This rhs) { return this > rhs; }
    [ForceInline] bool ge(This rhs) { return this >= rhs; }
    [ForceInline] bool eq(This rhs) { return this == rhs; }
    [ForceInline] bool ne(This rhs) { return this != rhs; }
    
    // Math functions - for int, many of these just cast or are identity
    [ForceInline] This sin() { return int(::sin(float(this))); }
    [ForceInline] This cos() { return int(::cos(float(this))); }
    [ForceInline] This exp() { return int(::exp(float(this))); }
    [ForceInline] This log() { return int(::log(float(this))); }
    [ForceInline] This abs() { return ::abs(this); }
    [ForceInline] This sqrt() { return int(::sqrt(float(this))); }
    [ForceInline] This rsqrt() { return int(::rsqrt(float(this))); }
    [ForceInline] This floor() { return this; }
    [ForceInline] This ceil() { return this; }
    [ForceInline] This tanh() { return int(::tanh(float(this))); }
    [ForceInline] This pow(This e) { return int(::pow(float(this), float(e))); }
    
    [ForceInline] static This max(This x, This y) { return ::max(x, y); }
    [ForceInline] static This min(This x, This y) { return ::min(x, y); }
    
    [ForceInline] This waveActiveSum() { return WaveActiveSum(this); }
    [ForceInline] static vector<This, N> waveActiveSum<int N>(vector<This, N> v) { return WaveActiveSum(v); }
    [ForceInline] This waveActiveMax() { return WaveActiveMax(this); }
    [ForceInline] This waveReadLaneAt(int lane) { return WaveReadLaneAt(this, lane); }
    [ForceInline] This waveMultiSum(uint4 mask) { return WaveMultiSum(this, mask); }
    [ForceInline] This waveMultiMax(uint4 mask) { return WaveMultiMax(this, mask); }

    // Vector helpers
    [ForceInline]
    static This dot<int N>(vector<This, N> a, vector<This, N> b)
    {
        // Keep exact integer semantics; don't rely on `::dot()` availability for int vectors.
        This acc = This(0);
        [unroll]
        for (int i = 0; i < N; ++i)
            acc = acc + a[i] * b[i];
        return acc;
    }
}

extension int : ITensorElement
{
    typealias UnpackedType = int;
    static const int Vec4Alignment = 16;
    
    [ForceInline] UnpackedType unpack() { return this; }
    [ForceInline] static This pack(UnpackedType value) { return value; }
    [ForceInline] static UnpackedType maxVal() { return 2147483647; }
    [ForceInline] static UnpackedType minVal() { return -2147483648; }
}

// ============================================================================
// Extension: uint (uint32)
// ============================================================================

extension uint : IUnpackedElement
{
    static const This minValue = 0u;
    static const This maxValue = 0xFFFFFFFFu;

    [ForceInline] __init(float x) { this = uint(x); }
    
    [ForceInline] float toFloat() { return float(this); }
    [ForceInline] int toInt() { return int(this); }
    [ForceInline] static This fromFloat(float x) { return uint(x); }
    [ForceInline] static This fromInt(int x) { return uint(x); }
    
    [ForceInline] U as<U:IUnpackedElement>()
    {
        if (U is float) return __slang_noop_cast<U>(float(this));
        if (U is int) return __slang_noop_cast<U>(int(this));
        if (U is half) return __slang_noop_cast<U>(half(this));
        if (U is uint) return __slang_noop_cast<U>(this);
        return U(0);
    }

    [ForceInline] This add(This rhs) { return this + rhs; }
    [ForceInline] This sub(This rhs) { return this - rhs; }
    [ForceInline] This mul(This rhs) { return this * rhs; }
    [ForceInline] This div(This rhs) { return this / rhs; }
    [ForceInline] This neg() { return uint(-int(this)); }
    
    [ForceInline] bool lt(This rhs) { return this < rhs; }
    [ForceInline] bool le(This rhs) { return this <= rhs; }
    [ForceInline] bool gt(This rhs) { return this > rhs; }
    [ForceInline] bool ge(This rhs) { return this >= rhs; }
    [ForceInline] bool eq(This rhs) { return this == rhs; }
    [ForceInline] bool ne(This rhs) { return this != rhs; }
    
    [ForceInline] This sin() { return uint(::sin(float(this))); }
    [ForceInline] This cos() { return uint(::cos(float(this))); }
    [ForceInline] This exp() { return uint(::exp(float(this))); }
    [ForceInline] This log() { return uint(::log(float(this))); }
    [ForceInline] This abs() { return this; }
    [ForceInline] This sqrt() { return uint(::sqrt(float(this))); }
    [ForceInline] This rsqrt() { return uint(::rsqrt(float(this))); }
    [ForceInline] This floor() { return this; }
    [ForceInline] This ceil() { return this; }
    [ForceInline] This tanh() { return uint(::tanh(float(this))); }
    [ForceInline] This pow(This e) { return uint(::pow(float(this), float(e))); }
    
    [ForceInline] static This max(This x, This y) { return ::max(x, y); }
    [ForceInline] static This min(This x, This y) { return ::min(x, y); }
    
    [ForceInline] This waveActiveSum() { return WaveActiveSum(this); }
    [ForceInline] static vector<This, N> waveActiveSum<int N>(vector<This, N> v) { return WaveActiveSum(v); }
    [ForceInline] This waveActiveMax() { return WaveActiveMax(this); }
    [ForceInline] This waveReadLaneAt(int lane) { return WaveReadLaneAt(this, lane); }
    [ForceInline] This waveMultiSum(uint4 mask) { return WaveMultiSum(this, mask); }
    [ForceInline] This waveMultiMax(uint4 mask) { return WaveMultiMax(this, mask); }

    // Vector helpers
    [ForceInline]
    static This dot<int N>(vector<This, N> a, vector<This, N> b)
    {
        // Keep exact integer semantics; don't rely on `::dot()` availability for uint vectors.
        This acc = This(0);
        [unroll]
        for (int i = 0; i < N; ++i)
            acc = acc + a[i] * b[i];
        return acc;
    }
}

extension uint : ITensorElement
{
    typealias UnpackedType = uint;
    static const int Vec4Alignment = 16;
    
    [ForceInline] UnpackedType unpack() { return this; }
    [ForceInline] static This pack(UnpackedType value) { return value; }
    [ForceInline] static UnpackedType maxVal() { return 0xFFFFFFFFu; }
    [ForceInline] static UnpackedType minVal() { return 0u; }
}

// ============================================================================
// Narrow integer storage types (pack/unpack to 32-bit compute types)
// ============================================================================

extension int8_t : ITensorElement
{
    typealias UnpackedType = int;
    static const int Vec4Alignment = 4; // 4x int8 = 4 bytes
    [ForceInline] UnpackedType unpack() { return int(this); }
    [ForceInline] static This pack(UnpackedType value) { return int8_t(value); }
    [ForceInline] static UnpackedType maxVal() { return 127; }
    [ForceInline] static UnpackedType minVal() { return -128; }
}

extension uint8_t : ITensorElement
{
    typealias UnpackedType = uint;
    static const int Vec4Alignment = 4; // 4x uint8 = 4 bytes
    [ForceInline] UnpackedType unpack() { return uint(this); }
    [ForceInline] static This pack(UnpackedType value) { return uint8_t(value); }
    [ForceInline] static UnpackedType maxVal() { return 255u; }
    [ForceInline] static UnpackedType minVal() { return 0u; }
}

extension int16_t : ITensorElement
{
    typealias UnpackedType = int;
    static const int Vec4Alignment = 8; // 4x int16 = 8 bytes
    [ForceInline] UnpackedType unpack() { return int(this); }
    [ForceInline] static This pack(UnpackedType value) { return int16_t(value); }
    [ForceInline] static UnpackedType maxVal() { return 32767; }
    [ForceInline] static UnpackedType minVal() { return -32768; }
}

extension uint16_t : ITensorElement
{
    typealias UnpackedType = uint;
    static const int Vec4Alignment = 8; // 4x uint16 = 8 bytes
    [ForceInline] UnpackedType unpack() { return uint(this); }
    [ForceInline] static This pack(UnpackedType value) { return uint16_t(value); }
    [ForceInline] static UnpackedType maxVal() { return 65535u; }
    [ForceInline] static UnpackedType minVal() { return 0u; }
}

extension FloatE4M3 : ITensorElement
{
    typealias UnpackedType = half;
    static const int Vec4Alignment = 4; // 4x fp8 = 4 bytes
    [ForceInline] UnpackedType unpack() { return half(this); }
    [ForceInline] static This pack(UnpackedType value) { return FloatE4M3(value); }
    [ForceInline] static UnpackedType maxVal() { return half(448.0f); }
    [ForceInline] static UnpackedType minVal() { return half(-448.0f); }
}

extension FloatE5M2 : ITensorElement
{
    typealias UnpackedType = half;
    static const int Vec4Alignment = 4; // 4x fp8 = 4 bytes
    [ForceInline] UnpackedType unpack() { return half(this); }
    [ForceInline] static This pack(UnpackedType value) { return FloatE5M2(value); }
    [ForceInline] static UnpackedType maxVal() { return half(57344.0f); }
    [ForceInline] static UnpackedType minVal() { return half(-57344.0f); }
}

extension BFloat16 : ITensorElement
{
    typealias UnpackedType = float;
    static const int Vec4Alignment = 8; // 4x bfloat16 = 8 bytes
    [ForceInline] UnpackedType unpack() { return float(this); }
    [ForceInline] static This pack(UnpackedType value) { return BFloat16(value); }
    [ForceInline] static UnpackedType maxVal() { return 3.389e+38f; }
    [ForceInline] static UnpackedType minVal() { return -3.389e+38f; }
}