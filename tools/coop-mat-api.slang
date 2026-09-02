// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/**
CoopMat API summary (interface only)

- CoopMat<T, S, M, N, R> is a cooperative matrix fragment distributed across a warp/subgroup.
- Elements are owned per-thread; subscript access is thread-local and layout is backend-defined.
- getCount() and GetLength() are equivalent: both return per-thread element count.
- Constructors support default, fill, copy, and element-type conversion.
- Core ops include elementwise arithmetic, comparisons, transpose, reductions, and map-element.
- Load/Store overloads support ByteAddressBuffer, StructuredBuffer, pointers, and groupshared arrays,
  with row/column-major layouts and optional coherent variants for Vulkan.
- coopMatMulAdd performs the hardware-accelerated MMA: D = A * B + C.
*/
namespace linalg
{

//
// Cooperative Matrix enums
//

enum CoopMatMatrixUse
{
    MatrixA = 0,
    MatrixB = 1,
    MatrixAccumulator = 2,
};

enum CoopMatMatrixLayout
{
    RowMajor = 0,
    ColumnMajor = 1,
};

enum CoopMatClampMode
{
    Undefined,
    Constant,
    ClampToEdge,
    Repeat,
    RepeatMirrored
};


//
// Cooperative Matrix type
//

//@public:
/**
Represents a cooperative matrix for efficient warp/subgroup-level matrix operations on GPU hardware.
CoopMat enables high-performance matrix multiply-accumulate operations by distributing matrix
fragments across threads within a warp or subgroup. This type leverages specialized hardware
instructions such as CUDA's WMMA (Warp Matrix Multiply-Accumulate) or Vulkan cooperative
matrix extensions.

@param T The element type of the matrix. Must be a built-in arithmetic type.
@param S The memory scope defining the cooperative group (e.g., device, workgroup, subgroup).
@param M The number of rows in the matrix fragment.
@param N The number of columns in the matrix fragment.
@param R The matrix use specifier indicating whether this is a Matrix A, Matrix B, or accumulator matrix.

@remarks
The dimensions M and N must match hardware-supported fragment shapes. For CUDA WMMA,
valid shape combinations are (where k is always 16):
- Shape m16n16k16: Matrix A (16×16), Matrix B (16×16), Accumulator (16×16)
- Shape m8n32k16:  Matrix A (8×16),  Matrix B (16×32), Accumulator (8×32)
- Shape m32n8k16:  Matrix A (32×16), Matrix B (16×8),  Accumulator (32×8)

Matrix A dimensions are (m×k), Matrix B dimensions are (k×n), and Accumulator dimensions are (m×n).
For all CUDA WMMA shapes listed above:
- Matrix A and B support: half, uint8, int8
- Accumulator (Matrix C) supports: float, half, int

All matrices involved in a multiply-accumulate operation must use the same shape combination.
The actual physical layout and distribution of elements across threads is hardware-specific.

When targeting Vulkan/SPIR-V, this type uses the SPV_KHR_cooperative_matrix extension (and optionally
SPV_NV_cooperative_matrix2 for advanced features like transpose, reductions, and per-element operations).
Valid shape combinations for Vulkan cooperative matrices (example device properties):

With float16 elements (A/B/C element types):
- Shape m16n16k16: Matrix A (16×16), Matrix B (16×16), Accumulator (16×16) - half/half/half
- Shape m16n8k16:  Matrix A (16×16), Matrix B (16×8),  Accumulator (16×8)  - half/half/half
- Shape m16n8k8:   Matrix A (16×8),  Matrix B (8×8),   Accumulator (16×8)  - half/half/half
- Shape m16n16k16: Matrix A (16×16), Matrix B (16×16), Accumulator (16×16) - half/half/float
- Shape m16n8k16:  Matrix A (16×16), Matrix B (16×8),  Accumulator (16×8)  - half/half/float
- Shape m16n8k8:   Matrix A (16×8),  Matrix B (8×8),   Accumulator (16×8)  - half/half/float

With 8-bit integer elements (A/B/C element types):
- Shape m16n16k32: Matrix A (16×32), Matrix B (32×16), Accumulator (16×16) - uint8/uint8/uint32
- Shape m16n16k32: Matrix A (16×32), Matrix B (32×16), Accumulator (16×16) - int8/int8/int32
- Shape m16n8k32:  Matrix A (16×32), Matrix B (32×8),  Accumulator (16×8)  - uint8/uint8/uint32
- Shape m16n8k32:  Matrix A (16×32), Matrix B (32×8),  Accumulator (16×8)  - int8/int8/int32

Note: Vulkan's supported shapes are device-specific and can be queried at runtime using
VkPhysicalDeviceCooperativeMatrixPropertiesKHR. The above list represents common configurations
but may vary by GPU vendor and driver. The element distribution across threads in a subgroup
may differ between CUDA and Vulkan implementations, so code using the subscript operator
should only perform uniform operations for portability.

@category matrix_types
*/
__intrinsic_type(112)
__generic<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>
struct CoopMat
    : IArray<T>
    , IArithmetic
{
    //
    // Initialization
    //

    /// Default constructor. Creates an uninitialized cooperative matrix.
    __init();

    /// Constructs a cooperative matrix and fills all elements with the specified value.
    /// @param t The value to fill the matrix with.
    __init(T t);

    /// Constructs a cooperative matrix by copying and converting from another cooperative matrix.
    /// @param U The element type of the source cooperative matrix.
    /// @param other The source cooperative matrix to copy from.
    __init<
        U : __BuiltinArithmeticType
    >(CoopMat<U, S, M, N, R> other);

    /// Copy constructor. Creates a cooperative matrix from another matrix of the same type.
    /// @param x The cooperative matrix to copy from.
    __init(This x);

    /// Constructs a cooperative matrix from an integer value. Required for `IArithmetic` conformance.
    /// @param i The integer value to convert to the element type and fill the matrix with.
    __init(int i);

    //
    // Simple setters
    //

    /// Fills the cooperative matrix with the specified value.
    /// @param t The value to fill the matrix with.
    void fill(T t);

    /// Copies the contents from another cooperative matrix into this matrix.
    /// @param U The element type of the source cooperative matrix.
    /// @param other The source cooperative matrix to copy from.
    void copyFrom<
        U : __BuiltinArithmeticType
    >(CoopMat<U, S, M, N, R> other);

    //
    // Subscript
    //

    __intrinsic_op(252)
    T __indexRead(int index);

    __intrinsic_op(253)
    Ref<T> __indexRef(int index);

    /// Returns the number of elements for accessible by the current thread.
    /// The number of components accessible by current thread is implementation-dependent.
    /// @return The number of elements accessible by the current thread.
    ///
    ///
    /// @remarks The return value is unlikely to be same to M * N.
    /// @remarks Equivalent to GetLength().
    int getCount();

    /// Subscript operator to access elements in the cooperative matrix.
    /// The components of a cooperative matrix are spread cross the threads in its scope,
    /// it's implementation-dependent manner. Therefore, Vulkan and CUDA could have different
    /// distributions. The subscript operator only provides the access to the elements that
    /// belong to the current thread, but the locations of those elements on the matrix is
    /// unspecified. It indicates that user can only use this operator to perform uniform
    /// operations.
    __subscript(int index) -> T
    ;

    //
    // CoopMat operations
    //

    /// Returns the number of elements for accessible by the current thread.
    /// The number of components accessible by current thread is implementation-dependent.
    /// @return The number of elements accessible by the current thread.
    ///
    ///
    /// @remarks The return value is unlikely to be same to M * N.
    /// @remarks Same as getCount().
    static uint GetLength();

    internal static uint __getNumElementsPerThread(__ref This coopMat);

    /// Returns the number of rows in the matrix.
    static int GetRowCount();

    /// Returns the number of columns in the matrix.
    static int GetColumnCount();

    /// Transposes the cooperative matrix. Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @return A transposed cooperative matrix with dimensions N42949672354294967191M and MatrixB usage.
    CoopMat<T, S, N, M, CoopMatMatrixUse.MatrixB> Transpose();

    /// Reduces the matrix along rows using the specified combining operation.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param RN The number of columns in the resulting reduced matrix.
    /// @param combineOp The binary function used to combine elements (e.g., addition, multiplication).
    /// @return A reduced accumulator matrix with dimensions M42949672354294967191RN.
    CoopMat<T, S, M, RN, CoopMatMatrixUse.MatrixAccumulator> ReduceRow<
        let RN : int
    >(functype(T, T) -> T combineOp);

    /// Reduces the matrix along columns using the specified combining operation.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param RM The number of rows in the resulting reduced matrix.
    /// @param combineOp The binary function used to combine elements (e.g., addition, multiplication).
    /// @return A reduced accumulator matrix with dimensions RM42949672354294967191N.
    CoopMat<T, S, RM, N, CoopMatMatrixUse.MatrixAccumulator> ReduceColumn<
        let RM : int
    >(functype(T, T) -> T combineOp);

    /// Reduces the matrix along both rows and columns using the specified combining operation.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param RM The number of rows in the resulting reduced matrix.
    /// @param RN The number of columns in the resulting reduced matrix.
    /// @param combineOp The binary function used to combine elements (e.g., addition, multiplication).
    /// @return A reduced accumulator matrix with dimensions RM42949672354294967191RN.
    CoopMat<T, S, RM, RN, CoopMatMatrixUse.MatrixAccumulator> ReduceRowAndColumn<
        let RM : int,
        let RN : int
    >(functype(T, T) -> T combineOp);

    /// Reduces the matrix in 2429496723542949671912 blocks using the specified combining operation.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param combineOp The binary function used to combine elements within each 2429496723542949671912 block.
    /// @return A reduced accumulator matrix with dimensions (M/2)42949672354294967191(N/2).
    CoopMat<T, S, M / 2, N / 2, CoopMatMatrixUse.MatrixAccumulator> Reduce2x2(functype(T, T)->T combineOp);

    /// Applies a per-element operation to the cooperative matrix.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param mapOp A function that takes (row, column, element) and returns a new element value.
    /// @return A new cooperative matrix with the operation applied to each element.
    This MapElement(functype(uint32_t, uint32_t, T)->T mapOp);

    __intrinsic_op(366)
    internal static This __MapElement<
        TOperator,
        TFunc : IFunc<T, uint32_t, uint32_t, T>
    >(
        This coopMat,
        TOperator mapOp,
        TFunc mapObj
    );

    /// Applies a per-element operation to the cooperative matrix using a functor.
    /// Requires Vulkan with SPV_NV_cooperative_matrix2 extension.
    /// @param TFunc The functor type implementing IFunc<T, uint32_t, uint32_t, T>.
    /// @param mapOp A functor object that takes (row, column, element) and returns a new element value.
    /// @return A new cooperative matrix with the operation applied to each element.
    This MapElement<
        TFunc : IFunc<T, uint32_t, uint32_t, T>
    >(TFunc mapOp);

    //
    // Store
    //

    /// Stores the cooperative matrix into a byte address buffer.
    /// @param buffer The RWByteAddressBuffer to store the matrix into.
    /// @param element The starting element index in the buffer to store the matrix into.
    /// @param stride The stride in elements between consecutive rows (for row major layout) or columns (for column major layout)
    ///        and must be a multiple of 8 for __half element type or multiple of 4 for float element type. (i.e., multiple of 16 bytes in both cases)
    void Store<
        let matrixLayout : CoopMatMatrixLayout
    >(RWByteAddressBuffer buffer, uint element, uint stride);

    /// Stores the cooperative matrix into a structured buffer.
    /// @param buffer The RWStructuredBuffer to store the matrix into.
    /// @param element The starting element index in the buffer to store the matrix into.
    /// @param stride The stride in elements between consecutive rows (for row major layout) or
    ///        columns (for column major layout) and must be a multiple of 8 for __half element type
    ///        or multiple of 4 for float element type. (i.e., multiple of 16 bytes in both cases)
    void Store<
        let matrixLayout : CoopMatMatrixLayout
    >(RWStructuredBuffer<T> buffer, uint element, uint stride);

    internal void __store<
        let matrixLayout : CoopMatMatrixLayout
    >(RWStructuredBuffer<T> buffer, uint element, uint stride);

    /// Stores the cooperative matrix into a pointer buffer.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) to use when storing.
    /// @param buffer The pointer to the buffer to store the matrix into.
    /// @param element The starting element index in the buffer.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    void Store<
        let matrixLayout : CoopMatMatrixLayout
    >(T* buffer, uint element, uint stride);

    // TODO: make this function an intrinsic and support all types via the single intrinsic
    /// Stores the cooperative matrix into a pointer buffer with coherent memory access.
    /// Ensures memory writes are made available across the specified memory scope. Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) to use when storing.
    /// @param buffer The pointer to the buffer to store the matrix into.
    /// @param element The starting element index in the buffer.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @param memoryScope The scope across which the write should be made visible (e.g., Device, Workgroup).
    void StoreCoherent<
        let matrixLayout : CoopMatMatrixLayout
    >(T* buffer, uint element, uint stride, constexpr MemoryScope memoryScope);

    /// Stores the cooperative matrix into a groupshared (workgroup) memory array.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) to use when storing.
    /// @param V The size of the groupshared array.
    /// @param data The groupshared array to store the matrix into.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    void Store<
        let matrixLayout : CoopMatMatrixLayout,
        let V : int
    >(__ref groupshared T[V] data, uint element, uint stride);

    /// Stores the cooperative matrix into a groupshared (workgroup) memory array with a different element type.
    /// Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) to use when storing.
    /// @param U The element type of the groupshared array (may differ from T).
    /// @param V The size of the groupshared array.
    /// @param data The groupshared array to store the matrix into.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    void Store<
        let matrixLayout : CoopMatMatrixLayout,
        U,
        let V : int
    >(__ref groupshared U[V] data, uint element, uint stride);

    /// Stores the cooperative matrix into a groupshared (workgroup) memory array of vectors.
    /// Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) to use when storing.
    /// @param U The element type of the vectors in the groupshared array.
    /// @param V The size of the groupshared array.
    /// @param L The length of each vector in the array.
    /// @param data The groupshared vector array to store the matrix into.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    void Store<
        let matrixLayout : CoopMatMatrixLayout,
        U,
        let V : int,
        let L : int
    >(__ref groupshared vector<U, L>[V] data, uint element, uint stride);


    //
    // Load
    //

#line 25715 "hlsl.meta.slang"

    static This Load<
        let matrixLayout : CoopMatMatrixLayout
    >(
        ByteAddressBuffer buffer,
        uint element,
        uint stride);

    static This Load<
        let matrixLayout : CoopMatMatrixLayout
    >(
        StructuredBuffer<T> buffer,
        uint element,
        uint stride);

#line 25715 "hlsl.meta.slang"

    static This Load<
        let matrixLayout : CoopMatMatrixLayout
    >(
        RWByteAddressBuffer buffer,
        uint element,
        uint stride);

    static This Load<
        let matrixLayout : CoopMatMatrixLayout
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        uint stride);

#line 25759 "hlsl.meta.slang"

    /// Loads a cooperative matrix from a pointer buffer.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
    /// @param buffer The pointer to the buffer to load from.
    /// @param element The starting element index in the buffer.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @return A cooperative matrix loaded from the buffer.
    static This Load<
        let matrixLayout : CoopMatMatrixLayout
    >(T* buffer, uint element, uint stride);

    // TODO: make this function an intrinsic and support all types via the single intrinsic
    /// Loads a cooperative matrix from a pointer buffer with coherent memory access.
    /// Ensures memory reads observe writes made visible across the specified memory scope. Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
    /// @param buffer The pointer to the buffer to load from.
    /// @param element The starting element index in the buffer.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @param memoryScope The scope from which writes should be visible (e.g., Device, Workgroup).
    /// @return A cooperative matrix loaded from the buffer.
    static This LoadCoherent<
        let matrixLayout : CoopMatMatrixLayout
    >(T* buffer, uint element, uint stride, constexpr MemoryScope memoryScope);

    /// Loads a cooperative matrix from a groupshared (workgroup) memory array.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the array.
    /// @param V The size of the groupshared array.
    /// @param data The groupshared array to load from.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @return A cooperative matrix loaded from the groupshared array.
    static This Load<
        let matrixLayout : CoopMatMatrixLayout,
        let V : int
    >(__constref groupshared T[V] data, uint element, uint stride);

    /// Loads a cooperative matrix from a groupshared (workgroup) memory array with a different element type.
    /// Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the array.
    /// @param U The element type of the groupshared array (may differ from T).
    /// @param V The size of the groupshared array.
    /// @param data The groupshared array to load from.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @return A cooperative matrix loaded from the groupshared array.
    static This Load<
        let matrixLayout : CoopMatMatrixLayout,
        U,
        let V : int
    >(__constref groupshared U[V] data, uint element, uint stride);

    /// Loads a cooperative matrix from a groupshared (workgroup) memory array of vectors.
    /// Vulkan only.
    /// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the array.
    /// @param U The element type of the vectors in the groupshared array.
    /// @param V The size of the groupshared array.
    /// @param L The length of each vector in the array.
    /// @param data The groupshared vector array to load from.
    /// @param element The starting element index in the array.
    /// @param stride The stride in elements between consecutive rows (for row major) or columns (for column major).
    /// @return A cooperative matrix loaded from the groupshared vector array.
    static This Load<
        let matrixLayout : CoopMatMatrixLayout,
        U,
        let V : int,
        let L : int
    >(__constref groupshared vector<U, L>[V] data, uint element, uint stride);

    //
    // Arithmetic
    //

    /// Performs element-wise addition of two cooperative matrices.
    /// @param other The cooperative matrix to add.
    /// @return A new cooperative matrix containing the element-wise sum.
    __intrinsic_op(311)
    This add(This other);

    /// Performs element-wise subtraction of two cooperative matrices.
    /// @param other The cooperative matrix to subtract.
    /// @return A new cooperative matrix containing the element-wise difference.
    __intrinsic_op(312)
    This sub(This other);

    /// Performs element-wise multiplication of two cooperative matrices.
    /// @param other The cooperative matrix to multiply with.
    /// @return A new cooperative matrix containing the element-wise product.
    __intrinsic_op(313)
    This mul(This other);

    /// Performs element-wise division of two cooperative matrices.
    /// @param other The cooperative matrix to divide by.
    /// @return A new cooperative matrix containing the element-wise quotient.
    __intrinsic_op(314)
    This div(This other);

    /// Negates all elements in the cooperative matrix.
    /// @return A new cooperative matrix with all elements negated.
    __intrinsic_op(330)
    This neg();

    /// Performs element-wise modulo operation of two cooperative matrices.
    /// @param other The cooperative matrix to compute modulo with.
    /// @return A new cooperative matrix containing the element-wise remainder.
    This mod(This other);

    //
    // Equality and ordering
    //

    /// Tests if two cooperative matrices are equal by comparing all elements.
    /// @param other The cooperative matrix to compare with.
    /// @return True if all corresponding elements are equal, false otherwise.
    bool equals(This other);

    /// Performs lexicographic comparison to test if this matrix is less than another.
    /// @param other The cooperative matrix to compare with.
    /// @return True if this matrix is lexicographically less than other, false otherwise.
    bool lessThan(This other);

    /// Performs lexicographic comparison to test if this matrix is less than or equal to another.
    /// @param other The cooperative matrix to compare with.
    /// @return True if this matrix is lexicographically less than or equal to other, false otherwise.
    bool lessThanOrEquals(This other);

    //
    // Load with TensorLayout and TensorView
    //

#line 26021 "hlsl.meta.slang"

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        ByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This __loadLayout<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        ByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4 > tensorView);

    static This __loadView<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4 > tensorView);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        ByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This __loadLayoutDecode<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        ByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This __loadViewDecode<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        StructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

#line 26021 "hlsl.meta.slang"

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This __loadLayout<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView);

    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4 > tensorView);

    static This __loadView<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4 > tensorView);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This __loadLayoutDecode<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This Load<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    static This __loadViewDecode<
        U,
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView,
        functype(U*, uint32_t[Dim], uint32_t[Dim]) -> T decodeFunc);

    /// Load a cooperative matrix from memory using tensor layout.
    /// 
    /// @param pointerIn Pointer to the memory location to load from. Address must be 16-byte aligned.
    /// @param clippedValue A cooperative matrix value whose value will be used for clipped elements.
    /// @param tensorLayout The tensor layout describing the memory layout.
    /// @remarks For correct results, keep tensorLayout slice extents fixed to the CoopMat
    ///          tile shape. Do not shrink slices for tail tiles; rely on clamp mode to
    ///          handle out-of-bounds. If a transpose is needed, use a TensorView
    ///          permutation rather than reversing strides. Pointer alignment must remain
    ///          16-byte aligned; prefer base pointer + layout slice over pointer shifting.
    ///
    static This Load<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        void* pointer,
        This clippedValue,
        TensorLayout<Dim, ClampMode> tensorLayout);

#line 26254 "hlsl.meta.slang"

    void Store<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        void* pointer,
        TensorLayout<Dim, ClampMode> tensorLayout);

    void Store<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    void Store<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout);

    void Store<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWByteAddressBuffer buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView);

    void Store<
        let Dim : uint32_t,
        let ClampMode : CoopMatClampMode,
        let DimView : uint32_t,
        let HasDimensions : bool
        , let p0 : uint32_t = 5, let p1 : uint32_t = 5, let p2 : uint32_t = 5, let p3 : uint32_t = 5, let p4 : uint32_t = 5
    >(
        RWStructuredBuffer<T> buffer,
        uint element,
        TensorLayout<Dim, ClampMode> tensorLayout,
        TensorView<DimView, HasDimensions , p0, p1, p2, p3, p4> tensorView);

} // struct CoopMat


//
// Convenience loading functions for cooperative matrices which infer the
// element type for structured buffers, pointers and groupshared arrays.
//

/// Loads a cooperative matrix from a ByteAddressBuffer.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The ByteAddressBuffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    ByteAddressBuffer buffer,
    uint element,
    uint stride);

/// Loads a cooperative matrix from an RWByteAddressBuffer.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The RWByteAddressBuffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    RWByteAddressBuffer buffer,
    uint element,
    uint stride);

/// Loads a cooperative matrix from a StructuredBuffer.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The StructuredBuffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    StructuredBuffer<T> buffer,
    uint element,
    uint stride);

/// Loads a cooperative matrix from an RWStructuredBuffer.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The RWStructuredBuffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    RWStructuredBuffer<T> buffer,
    uint element,
    uint stride);

/// Loads a cooperative matrix from a pointer buffer.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The pointer to the buffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    T* buffer,
    uint element,
    uint stride);

/// Loads a cooperative matrix from a pointer buffer with coherent memory access. Vulkan only.
/// Ensures memory reads observe writes made visible across the specified memory scope.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the buffer.
/// @param buffer The pointer to the buffer to load from.
/// @param element The starting element index in the buffer.
/// @param stride The stride in elements between consecutive rows or columns.
/// @param memoryScope The scope from which writes should be visible (e.g., Device, Workgroup).
/// @return A cooperative matrix loaded from the buffer.
CoopMat<T, S, M, N, R> coopMatLoadCoherent<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout
>(
    T* buffer,
    uint element,
    uint stride,
    constexpr MemoryScope memoryScope);

/// Loads a cooperative matrix from a groupshared (workgroup) memory array.
/// Convenience function that simplifies template argument resolution by inferring the element type.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param matrixLayout The memory layout (RowMajor or ColMajor) of the data in the array.
/// @param U The size of the groupshared array.
/// @param data The groupshared array to load from.
/// @param element The starting element index in the array.
/// @param stride The stride in elements between consecutive rows or columns.
/// @return A cooperative matrix loaded from the groupshared array.
CoopMat<T, S, M, N, R> coopMatLoad<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse,
    let matrixLayout : CoopMatMatrixLayout,
    let U : int
>(
    __constref groupshared T[U] data,
    uint element,
    uint stride);


//
// Cooperative Matrix casting
//

__intrinsic_op(575)
CoopMat<T,S,M,N,R> __int_cast<
    T : __BuiltinArithmeticType,
    U : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(CoopMat<U,S,M,N,R> val);

__intrinsic_op(576)
CoopMat<T,S,M,N,R> __real_cast<
    T : __BuiltinArithmeticType,
    U : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(CoopMat<U,S,M,N,R> val);

__intrinsic_op(577)
CoopMat<T,S,M,N,R> __int_to_float_cast<
    T : __BuiltinArithmeticType,
    U : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(CoopMat<U,S,M,N,R> val);

__intrinsic_op(578)
CoopMat<T,S,M,N,R> __float_to_int_cast<
    T : __BuiltinArithmeticType,
    U : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(CoopMat<U,S,M,N,R> val);

//
// Cooperative Matrix multiplication with scalar
//

/// Multiplies a cooperative matrix by a scalar value: CoopMat * scalar
/// Performs element-wise multiplication of each element in the matrix by the scalar.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param lhs The cooperative matrix to multiply.
/// @param rhs The scalar value to multiply each element by.
/// @return A new cooperative matrix with all elements multiplied by the scalar.
CoopMat<T, S, M, N, R> operator *<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(CoopMat<T, S, M, N, R> lhs, const T rhs);

/// Multiplies a scalar value by a cooperative matrix: scalar * CoopMat
/// Performs element-wise multiplication of each element in the matrix by the scalar.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the matrix fragment.
/// @param N The number of columns in the matrix fragment.
/// @param R The matrix use specifier (MatrixA, MatrixB, or MatrixAccumulator).
/// @param lhs The scalar value to multiply each element by.
/// @param rhs The cooperative matrix to multiply.
/// @return A new cooperative matrix with all elements multiplied by the scalar.
CoopMat<T, S, M, N, R> operator *<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : CoopMatMatrixUse
>(const T lhs, CoopMat<T, S, M, N, R> rhs);

//
// Cooperative Matrix Multiply-Accumulate
//

/// Performs cooperative matrix multiply-accumulate operation: D = A * B + C
/// This is the fundamental operation for hardware-accelerated matrix multiplication.
/// All threads in the warp/subgroup cooperate to compute the result.
/// @param T The element type of the result accumulator matrix.
/// @param saturatingAccumulation If true, uses saturating accumulation (clamps to representable range).
/// @param U The element type of Matrix A.
/// @param V The element type of Matrix B.
/// @param W The element type of the input accumulator Matrix C.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in Matrix A and the result (shared dimension).
/// @param K The number of columns in Matrix A and rows in Matrix B (reduction dimension).
/// @param N The number of columns in Matrix B and the result (shared dimension).
/// @param matA Matrix A with dimensions M42949672354294967191K (MatrixA use).
/// @param matB Matrix B with dimensions K42949672354294967191N (MatrixB use).
/// @param matC Accumulator matrix C with dimensions M42949672354294967191N to add to the product.
/// @return Result accumulator matrix D = A * B + C with dimensions M42949672354294967191N.
CoopMat<T, S, M, N, CoopMatMatrixUse.MatrixAccumulator> coopMatMulAdd<
    T : __BuiltinArithmeticType,
    let saturatingAccumulation : bool,
    U : __BuiltinArithmeticType,
    V : __BuiltinArithmeticType,
    W : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let K : int,
    let N : int
>(
    CoopMat<U, S, M, K, CoopMatMatrixUse.MatrixA> matA,
    CoopMat<V, S, K, N, CoopMatMatrixUse.MatrixB> matB,
    CoopMat<W, S, M, N, CoopMatMatrixUse.MatrixAccumulator> matC);

extension<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R : linalg.CoopMatMatrixUse,
    each Ts : __BuiltinArithmeticType
> Tuple<linalg.CoopMat<T, S, M, N, R>, expand linalg.CoopMat<each Ts, S, M, N, R>>
{
    __intrinsic_op(366)
    CoopMat<T, S, M, N, R> MapElement(functype(uint32_t, uint32_t, T, expand each Ts)->T mapOp);

    __intrinsic_op(366)
    internal static CoopMat<T, S, M, N, R> __MapElement<
        TOperator,
        TFunc : IFunc<T, uint32_t, uint32_t, T, expand each Ts>
    >(This tuple, TOperator mapOp, TFunc mapObj);

    CoopMat<T, S, M, N, R> MapElement<
        TFunc : IFunc<T, uint32_t, uint32_t, T, expand each Ts>
    >(TFunc mapOp);
};

/// Convert cooperative matrix accumulator to another cooperative matrix with a different use, such as
/// `CoopMatMatrixUse.MatrixA` or `CoopMatMatrixUse.MatrixB`.
/// Available when targeting SPIR-V only, uses the `SPV_NV_cooperative_matrix2` extension.
/// T must be half. If T is float, convert it to half first, then call this function to convert its use.
///
/// @param accu The accumulator `CoopMat` object to convert from.
/// @param T The element type of the cooperative matrix.
/// @param S The memory scope defining the cooperative group.
/// @param M The number of rows in the cooperative matrix.
/// @param N The number of columns in the cooperative matrix.
/// @param R1 The matrix use specifier to convert to (MatrixA or MatrixB).
[require(spvCooperativeMatrixConversionsNV)]
CoopMat<T, S, M, N, R1> coopMatConvertAccumulator<
    T : __BuiltinArithmeticType,
    let S : MemoryScope,
    let M : int,
    let N : int,
    let R1 : CoopMatMatrixUse>(CoopMat<T, S, M, N, CoopMatMatrixUse.MatrixAccumulator> accu);

} // namespace linalg
