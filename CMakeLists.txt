cmake_minimum_required(VERSION 3.20)
project(mlkl)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Static libraries (mlkl-impl, example-base, etc.) are linked into shared
# libraries (libmlkl.so and the example .so's). On ELF targets that requires
# position-independent code in the static objects, or the link fails with
# R_X86_64_TPOFF32 / "recompile with -fPIC". Harmless/no-op on Windows.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Enable parallel compilation for MSVC
if(MSVC)
    add_compile_options(/MP)
endif()

# Include necessary CMake modules
include(FetchContent)
include(ExternalProject)

# Set build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Download external dependencies
set(SLANG_RHI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/slang-rhi")
set(LZ4_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/lz4")
set(MINIZ_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/miniz")
set(UNORDERED_DENSE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/unordered_dense")
set(MLKL_SLANG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/slang")

# Check if slang-rhi submodule exists and is initialized
if(NOT EXISTS "${SLANG_RHI_DIR}/CMakeLists.txt")
    message(FATAL_ERROR 
        "slang-rhi submodule not found. Please initialize it with:\n"
        "  git submodule add https://github.com/shader-slang/slang-rhi.git external/slang-rhi\n"
        "  git submodule update --init --recursive"
    )
endif()

# Check if lz4 submodule exists and is initialized
if(NOT EXISTS "${LZ4_DIR}/build/cmake/CMakeLists.txt")
    message(FATAL_ERROR 
        "lz4 submodule not found. Please initialize it with:\n"
        "  git submodule add https://github.com/lz4/lz4.git external/lz4\n"
        "  git submodule update --init --recursive"
    )
endif()

# Check if miniz submodule exists and is initialized
if(NOT EXISTS "${MINIZ_DIR}/CMakeLists.txt")
    message(FATAL_ERROR 
        "miniz submodule not found. Please initialize it with:\n"
        "  git submodule add https://github.com/richgel999/miniz.git external/miniz\n"
        "  git submodule update --init --recursive"
    )
endif()

# Check if unordered_dense submodule exists and is initialized
if(NOT EXISTS "${UNORDERED_DENSE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR 
        "unordered_dense submodule not found. Please initialize it with:\n"
        "  git submodule add https://github.com/martinus/unordered_dense.git external/unordered_dense\n"
        "  git submodule update --init --recursive"
    )
endif()

# Check if slang submodule exists and is initialized (source for mlkl-slang-core)
if(NOT EXISTS "${MLKL_SLANG_DIR}/source/core/slang-io.cpp")
    message(FATAL_ERROR
        "external/slang submodule not populated. Please initialize it with:\n"
        "  git submodule add https://github.com/shader-slang/slang.git external/slang\n"
        "  git submodule update --init external/slang"
    )
endif()

# Add slang-rhi as subdirectory (build from source as shared library).
# A single shared RHI instance avoids duplicate DXGI/D3D12 state across the
# main executable and mlkl.dll that would cause swapchain creation failures.
set(SLANG_RHI_BUILD_SHARED ON CACHE BOOL "Build slang-rhi as shared library" FORCE)
add_subdirectory(${SLANG_RHI_DIR})

# slang-rhi's headers expose std::atomic members in DLL-exported classes, which
# triggers C4251 on MSVC. This is a benign warning (the types are header-only
# and layout-compatible across translation units), so suppress it for slang-rhi
# itself and all consumers that include its headers.
if(MSVC)
    target_compile_options(slang-rhi PUBLIC /wd4251)
endif()

# Set slang-rhi to use C++17 while everything else uses C++20.
# Place slang-rhi.dll next to our executables so it can be found at runtime.
set_target_properties(slang-rhi PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
)

# Add unordered_dense as subdirectory (from submodule)
add_subdirectory(${UNORDERED_DENSE_DIR})

# Add miniz as subdirectory (from submodule)
# Configure miniz to not build examples/fuzzers when included as subdirectory
set(BUILD_EXAMPLES OFF CACHE BOOL "Build miniz examples" FORCE)
set(BUILD_FUZZERS OFF CACHE BOOL "Build miniz fuzzers" FORCE)
add_subdirectory(${MINIZ_DIR})

# Add LZ4 as subdirectory (build from source)
# Configure LZ4 to build only the static library
set(LZ4_BUILD_CLI OFF CACHE BOOL "Build LZ4 command line tools" FORCE)
set(LZ4_BUILD_LEGACY_LZ4C OFF CACHE BOOL "Build legacy lz4c" FORCE)
add_subdirectory(${LZ4_DIR}/build/cmake)


# ---------------------------------------------------------------------------
# mlkl-slang-core: Slang core + compiler-core sources compiled from the
# external/slang submodule.
#
# Compile the core/compiler-core translation units we need; EXCLUDE the ones
# that would pull in external toolchain headers and Slang's build-time codegen:
#   * downstream compiler wrappers (dxc/fxc/nvrtc/metal/tint/llvm/glslang/...)
#   * include-system, JSON-RPC, language/test-server protocols,
#     spirv-core-grammar, doc-extractor
#   * http / offset-container / persistent-cache / relative-ptr
#
# Linked PUBLIC by example-base so consumers resolve `core/<x>.h`.
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)

# GLOB_RECURSE so the platform process TUs in source/core/{unix,windows} are
# picked up (slang-unix-process.cpp / slang-win-process.cpp); the filter below
# keeps only the one for the target platform.
file(GLOB_RECURSE MLKL_SLANG_CORE_SOURCES CONFIGURE_DEPENDS
    "${MLKL_SLANG_DIR}/source/core/*.cpp"
)
file(GLOB_RECURSE MLKL_SLANG_COMPILER_CORE_SOURCES CONFIGURE_DEPENDS
    "${MLKL_SLANG_DIR}/source/compiler-core/*.cpp"
)

# source/core units not needed by MLKL.
list(FILTER MLKL_SLANG_CORE_SOURCES EXCLUDE REGEX
    "/(slang-http|slang-offset-container|slang-persistent-cache|slang-relative-ptr)\\.cpp$"
)

# compiler-core units not needed by MLKL (downstream compilers, RPC, protocols,
# spirv grammar, include-system, doc extractor). Also drop
# windows/slang-win-visual-studio-util.cpp (part of the excluded VS compiler).
list(FILTER MLKL_SLANG_COMPILER_CORE_SOURCES EXCLUDE REGEX
    "/(slang-dxc-compiler|slang-fxc-compiler|slang-nvrtc-compiler|slang-metal-compiler|slang-tint-compiler|slang-llvm-compiler|slang-glslang-compiler|slang-gcc-compiler-util|slang-visual-studio-compiler-util|slang-win-visual-studio-util|slang-downstream-compiler|slang-downstream-compiler-set|slang-downstream-compiler-util|slang-include-system|slang-json-rpc|slang-json-rpc-connection|slang-language-server-protocol|slang-test-server-protocol|slang-spirv-core-grammar|slang-doc-extractor)\\.cpp$"
)

# The platform process TUs are mutually exclusive and NOT internally guarded
# (slang-unix-process.cpp includes <poll.h> etc.), so compile only the one for
# the target platform.
if(WIN32)
    list(FILTER MLKL_SLANG_CORE_SOURCES EXCLUDE REGEX "/unix/")
else()
    list(FILTER MLKL_SLANG_CORE_SOURCES EXCLUDE REGEX "/windows/")
endif()

add_library(mlkl-slang-core STATIC
    ${MLKL_SLANG_CORE_SOURCES}
    ${MLKL_SLANG_COMPILER_CORE_SOURCES}
)

# Public include dirs mirror Slang's own layout so both MLKL's `core/<x>.h`
# includes and Slang's internal bare includes resolve:
#   source/               -> `core/<x>.h`, `compiler-core/<x>.h`
#   source/core/          -> bare core sibling includes
#   source/compiler-core/ -> bare compiler-core sibling includes
#   include/              -> public slang.h / slang-com-helper.h / ...
target_include_directories(mlkl-slang-core PUBLIC
    ${MLKL_SLANG_DIR}/source
    ${MLKL_SLANG_DIR}/source/core
    ${MLKL_SLANG_DIR}/source/compiler-core
    ${MLKL_SLANG_DIR}/include
)

target_link_libraries(mlkl-slang-core PUBLIC
    unordered_dense::unordered_dense
)
target_link_libraries(mlkl-slang-core PRIVATE
    miniz
    lz4_static
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(WIN32)
    target_compile_definitions(mlkl-slang-core PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        UNICODE
        _UNICODE
    )
endif()
if(MSVC)
    target_compile_options(mlkl-slang-core PRIVATE /wd4251 /wd4996)
endif()

list(LENGTH MLKL_SLANG_CORE_SOURCES _mlkl_core_n)
list(LENGTH MLKL_SLANG_COMPILER_CORE_SOURCES _mlkl_ccore_n)
message(STATUS "mlkl-slang-core: ${_mlkl_core_n} core + ${_mlkl_ccore_n} compiler-core units (expect 50 + 30)")


# Set slang-rhi include directory (from submodule)
set(SLANG_RHI_INCLUDE_DIR "${SLANG_RHI_DIR}/include")

# Try to find pre-built Slang library
find_library(SLANG_LIBRARY 
    NAMES slang libslang
    PATHS 
        ${SLANG_DIR}/lib
        ${SLANG_DIR}/bin
        ${SLANG_DIR}/build/lib
        ${SLANG_DIR}/build/bin
    NO_DEFAULT_PATH
)


# Verify slang-rhi include directory exists
if(NOT EXISTS ${SLANG_RHI_INCLUDE_DIR})
    message(FATAL_ERROR "Slang-RHI include directory not found: ${SLANG_RHI_INCLUDE_DIR}")
endif()

# Add extras/*.natvis to VS solution
file(GLOB EXTRAS_NATVIS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extras/*.natvis")
if(EXTRAS_NATVIS)
    add_custom_target(extras-natvis SOURCES ${EXTRAS_NATVIS})
endif()

# Collect source files for the example-base static library, including the
# windowing / example-harness code under external/slang-example-platform/.
file(GLOB_RECURSE EXAMPLE_BASE_SOURCES CONFIGURE_DEPENDS
    example-base/*.cpp
    example-base/*.h
    external/slang-example-platform/*.cpp
    external/slang-example-platform/*.h
)

# Filter out platform-specific files we don't need
list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/apple/.*")
list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/linux/.*")
list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/placeholder/.*")

# Filter out unordered_dense files (it's built separately as a submodule)
list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/unordered_dense/.*")

# Filter out miniz files (it's built separately as a submodule)
list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/miniz/.*")

# Debug: print remaining source files
message(STATUS "Example-base source files:")
foreach(SOURCE_FILE ${EXAMPLE_BASE_SOURCES})
    message(STATUS "  ${SOURCE_FILE}")
endforeach()

# Only include Windows platform files on Windows
if(NOT WIN32)
    list(FILTER EXAMPLE_BASE_SOURCES EXCLUDE REGEX ".*/windows/.*")
endif()

# Create example-base static library
add_library(example-base STATIC ${EXAMPLE_BASE_SOURCES})

target_include_directories(example-base PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/example-base
    # example-base.h and platform/*.h resolve from these two paths.
    ${CMAKE_CURRENT_SOURCE_DIR}/external/slang-example-platform
    ${CMAKE_CURRENT_SOURCE_DIR}/external/slang-example-platform/platform
    ${SLANG_RHI_INCLUDE_DIR}
    ${SLANG_RHI_DIR}/include  # Additional fallback
)

# core/compiler-core utilities come from mlkl-slang-core. PUBLIC so consumers
# inherit its include dirs and resolve `core/<x>.h`.
target_link_libraries(example-base PUBLIC mlkl-slang-core)

# Platform-specific settings
if(WIN32)
    target_compile_definitions(example-base PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        UNICODE
        _UNICODE
    )
    target_link_libraries(example-base PUBLIC
        user32
        gdi32
        shell32
        d3d12
        dxgi
        dxguid
    )
endif()

# Link external libraries if found
if(SLANG_LIBRARY)
    target_link_libraries(example-base PUBLIC ${SLANG_LIBRARY})
endif()

# Link with slang-rhi built from submodule
target_link_libraries(example-base PUBLIC slang-rhi)

# Link with unordered_dense header-only library
target_link_libraries(example-base PUBLIC unordered_dense::unordered_dense)

# Link with miniz compression library
target_link_libraries(example-base PUBLIC miniz)

# Link with LZ4 compression library
target_link_libraries(example-base PUBLIC lz4_static)

# ImGui library
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external/imgui)
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/imgui_demo.cpp
    ${IMGUI_DIR}/misc/cpp/imgui_stdlib.cpp
)
target_include_directories(imgui PUBLIC
    ${IMGUI_DIR}
    ${IMGUI_DIR}/misc/cpp
)

# Set compiler-specific flags
if(MSVC)
    target_compile_options(example-base PRIVATE
        /W3
        /wd4996  # Disable deprecated function warnings
        /wd4267  # Disable size_t conversion warnings
        /wd4244  # Disable type conversion warnings
    )
else()
    target_compile_options(example-base PRIVATE
        -Wall
        -Wextra
        -Wno-unused-parameter
        -Wno-missing-field-initializers
        -Wno-reorder
        -Wno-unused-function
        -Wno-switch
        -Wno-parentheses
    )
endif()

function(add_library_target TARGET_NAME SOURCE_DIR)
    # Collect source files
    file(GLOB SOURCES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.cpp)
    file(GLOB SLANG_FILES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.slang)

    # Create executable
    add_library(${TARGET_NAME} STATIC ${SOURCES} ${SLANG_FILES})
    set_source_files_properties(${SLANG_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)
    
    # Link with example-base library
    target_link_libraries(${TARGET_NAME} PRIVATE example-base)
    
    # Include directories
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/example-base
        ${SLANG_RHI_INCLUDE_DIR}
    )
    
    # Copy .slang files when they change, even if C++ is unchanged.
    if(SLANG_FILES)
        set(SLANG_COPY_STAMP "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}-slang-copy-$<CONFIG>.stamp")
        add_custom_command(
            OUTPUT ${SLANG_COPY_STAMP}
            COMMAND ${CMAKE_COMMAND}
                -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_DIR}
                -DDST_DIR=$<TARGET_FILE_DIR:${TARGET_NAME}>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CopySlangFiles.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${SLANG_COPY_STAMP}
            DEPENDS ${SLANG_FILES}
            COMMENT "Copying .slang files to output directory"
            VERBATIM
        )
        add_custom_target(${TARGET_NAME}-slang-copy DEPENDS ${SLANG_COPY_STAMP})
        add_dependencies(${TARGET_NAME} ${TARGET_NAME}-slang-copy)
    endif()
    
    # Set target properties
    set_target_properties(${TARGET_NAME} PROPERTIES
        OUTPUT_NAME ${TARGET_NAME}
        DEBUG_POSTFIX ""
    )
    
    # Platform-specific settings
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            WIN32_EXECUTABLE FALSE
        )
        target_compile_definitions(${TARGET_NAME} PRIVATE
            WIN32_LEAN_AND_MEAN
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
        )
    endif()
    
    # Set runtime path for shared libraries
    if(UNIX)
        set_target_properties(${TARGET_NAME} PROPERTIES
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
    endif()
endfunction()


# Function to add executable
function(add_executable_target TARGET_NAME SOURCE_DIR)
    # Collect source files
    file(GLOB SOURCES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.cpp)
    file(GLOB SLANG_FILES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.slang)

    # Create executable
    add_executable(${TARGET_NAME} ${SOURCES} ${SLANG_FILES})
    set_source_files_properties(${SLANG_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)
    
    # Link with example-base library and mlkl-impl static library
    target_link_libraries(${TARGET_NAME} PRIVATE example-base mlkl-impl)
    
    # Include directories
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/example-base
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${SLANG_RHI_INCLUDE_DIR}
    )
    
    # Copy .slang files when they change, even if C++ is unchanged.
    if(SLANG_FILES)
        set(SLANG_COPY_STAMP "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}-slang-copy-$<CONFIG>.stamp")
        add_custom_command(
            OUTPUT ${SLANG_COPY_STAMP}
            COMMAND ${CMAKE_COMMAND}
                -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_DIR}
                -DDST_DIR=$<TARGET_FILE_DIR:${TARGET_NAME}>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CopySlangFiles.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${SLANG_COPY_STAMP}
            DEPENDS ${SLANG_FILES}
            COMMENT "Copying .slang files to output directory"
            VERBATIM
        )
        add_custom_target(${TARGET_NAME}-slang-copy DEPENDS ${SLANG_COPY_STAMP})
        add_dependencies(${TARGET_NAME} ${TARGET_NAME}-slang-copy)
    endif()
    
    # Set target properties
    set_target_properties(${TARGET_NAME} PROPERTIES
        OUTPUT_NAME ${TARGET_NAME}
        DEBUG_POSTFIX ""
    )
    
    # Platform-specific settings
    if(WIN32)
        # Build as console application, not windowed application
        set_target_properties(${TARGET_NAME} PROPERTIES
            WIN32_EXECUTABLE FALSE
        )
        target_compile_definitions(${TARGET_NAME} PRIVATE
            WIN32_LEAN_AND_MEAN
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
            SLANG_EXAMPLE_NAME=${TARGET_NAME}
        )
    endif()
    
    # Set runtime path for shared libraries
    if(UNIX)
        set_target_properties(${TARGET_NAME} PROPERTIES
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
    endif()
endfunction()

# Function to add an example that links against the public mlkl DLL
# (no access to internal src/ headers -- only public include/mlkl/)
function(add_dll_example_target TARGET_NAME SOURCE_DIR)
    # Collect source files
    file(GLOB SOURCES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.cpp)
    file(GLOB SLANG_FILES CONFIGURE_DEPENDS ${SOURCE_DIR}/*.slang)

    # Create executable
    add_executable(${TARGET_NAME} ${SOURCES} ${SLANG_FILES})
    set_source_files_properties(${SLANG_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)

    # Link against the public DLL, NOT mlkl-impl
    target_link_libraries(${TARGET_NAME} PRIVATE example-base mlkl)

    # Include directories -- public headers only, no src/
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/example-base
        ${CMAKE_CURRENT_SOURCE_DIR}/examples  # for shared/ddim-sampler.h
        ${SLANG_RHI_INCLUDE_DIR}
    )

    target_compile_definitions(${TARGET_NAME} PRIVATE MLKL_DYNAMIC)

    # Copy .slang files when they change, even if C++ is unchanged.
    if(SLANG_FILES)
        set(SLANG_COPY_STAMP "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}-slang-copy-$<CONFIG>.stamp")
        add_custom_command(
            OUTPUT ${SLANG_COPY_STAMP}
            COMMAND ${CMAKE_COMMAND}
                -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_DIR}
                -DDST_DIR=$<TARGET_FILE_DIR:${TARGET_NAME}>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CopySlangFiles.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${SLANG_COPY_STAMP}
            DEPENDS ${SLANG_FILES}
            COMMENT "Copying .slang files to output directory"
            VERBATIM
        )
        add_custom_target(${TARGET_NAME}-slang-copy DEPENDS ${SLANG_COPY_STAMP})
        add_dependencies(${TARGET_NAME} ${TARGET_NAME}-slang-copy)
    endif()

    # Set target properties
    set_target_properties(${TARGET_NAME} PROPERTIES
        OUTPUT_NAME ${TARGET_NAME}
        DEBUG_POSTFIX ""
    )

    # Platform-specific settings
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            WIN32_EXECUTABLE FALSE
        )
        target_compile_definitions(${TARGET_NAME} PRIVATE
            WIN32_LEAN_AND_MEAN
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
            SLANG_EXAMPLE_NAME=${TARGET_NAME}
        )
    endif()

    # Set runtime path for shared libraries
    if(UNIX)
        set_target_properties(${TARGET_NAME} PROPERTIES
            INSTALL_RPATH_USE_LINK_PATH TRUE
        )
    endif()
endfunction()

# Add the mlkl-impl static library (internal implementation)
add_library_target(mlkl-impl src)

# ===========================================================================
# mlkl shared library (COM DLL interface)
# ===========================================================================
# This is the public DLL that external consumers link against.
# It wraps the mlkl-impl static library and exports the COM API via
# mlklCreateContext(). Internal consumers (examples, tests) link
# mlkl-impl directly.
file(GLOB MLKL_DLL_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/mlkl-dll/*.cpp)
add_library(mlkl SHARED ${MLKL_DLL_SOURCES})
target_link_libraries(mlkl PRIVATE mlkl-impl example-base)
target_include_directories(mlkl
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/example-base
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${SLANG_RHI_INCLUDE_DIR}
)
target_compile_definitions(mlkl PRIVATE MLKL_DYNAMIC MLKL_EXPORT)
if(WIN32)
    target_compile_definitions(mlkl PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
endif()
set_target_properties(mlkl PROPERTIES
    OUTPUT_NAME mlkl
    DEBUG_POSTFIX ""
)

# Shared VAE library (used by both stable-diffusion and flux-2)
add_library(vae STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/vae/vae-decoder.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/vae/vae-encoder.cpp
)
target_link_libraries(vae PRIVATE example-base mlkl)
target_include_directories(vae PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/example-base
    ${SLANG_RHI_INCLUDE_DIR}
)
target_compile_definitions(vae PRIVATE MLKL_DYNAMIC)
set_target_properties(vae PROPERTIES OUTPUT_NAME vae DEBUG_POSTFIX "")
if(WIN32)
    target_compile_definitions(vae PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
endif()

# Stable Diffusion shared library
set(STABLE_DIFFUSION_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples/stable-diffusion)
file(GLOB STABLE_DIFFUSION_SOURCES CONFIGURE_DEPENDS ${STABLE_DIFFUSION_DIR}/*.cpp)
file(GLOB STABLE_DIFFUSION_SLANG CONFIGURE_DEPENDS ${STABLE_DIFFUSION_DIR}/*.slang)
add_library(stable-diffusion SHARED ${STABLE_DIFFUSION_SOURCES} ${STABLE_DIFFUSION_SLANG})
set_source_files_properties(${STABLE_DIFFUSION_SLANG} PROPERTIES HEADER_FILE_ONLY TRUE)
target_link_libraries(stable-diffusion PRIVATE example-base mlkl vae)
target_include_directories(stable-diffusion PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/example-base
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/vae
    ${SLANG_RHI_INCLUDE_DIR}
)
target_compile_definitions(stable-diffusion PRIVATE DIFFUSION_MODEL_EXPORTS MLKL_DYNAMIC)

# Flux 2 shared library (stub for now)
set(FLUX2_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples/flux-2)
file(GLOB FLUX2_SOURCES CONFIGURE_DEPENDS ${FLUX2_DIR}/*.cpp)
file(GLOB FLUX2_SLANG CONFIGURE_DEPENDS ${FLUX2_DIR}/*.slang)
add_library(flux-2 SHARED ${FLUX2_SOURCES} ${FLUX2_SLANG})
set_source_files_properties(${FLUX2_SLANG} PROPERTIES HEADER_FILE_ONLY TRUE)
target_link_libraries(flux-2 PRIVATE example-base mlkl vae)
target_include_directories(flux-2 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/example-base
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/vae
    ${SLANG_RHI_INCLUDE_DIR}
)
target_compile_definitions(flux-2 PRIVATE DIFFUSION_MODEL_EXPORTS MLKL_DYNAMIC)

# Add the executables
add_executable_target(unit-test unit-test)
add_dll_example_target(simple-unet examples/simple-unet)
add_dll_example_target(diffusion examples/diffusion-cli)
# The diffusion CLI needs the project root for shared/diffusion_model_api.h
target_include_directories(diffusion PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# diffusion-studio (GUI) needs a windowing backend, and only the Windows backend is compiled
# (the linux/apple/placeholder platform sources are filtered out of example-base above), so the
# GUI target is Windows-only.
if(WIN32)
    add_dll_example_target(diffusion-studio examples/diffusion-studio)
    target_include_directories(diffusion-studio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # tinyfiledialogs needs full Windows headers (commdlg.h etc) which WIN32_LEAN_AND_MEAN
    # excludes. Undefine it for this file only via /UWIN32_LEAN_AND_MEAN (MSVC-only flag).
    if(MSVC)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/external/tinyfiledialogs/tinyfiledialogs.c
            PROPERTIES COMPILE_OPTIONS "/UWIN32_LEAN_AND_MEAN")
    endif()
    target_sources(diffusion-studio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/tinyfiledialogs/tinyfiledialogs.c)
    target_include_directories(diffusion-studio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/tinyfiledialogs)
    target_link_libraries(diffusion-studio PRIVATE imgui Comdlg32 Ole32)
endif()
add_dependencies(diffusion stable-diffusion)
add_dependencies(diffusion flux-2)

# Install targets
install(TARGETS unit-test example-base mlkl mlkl-impl
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

# Install public headers
install(DIRECTORY include/mlkl/
    DESTINATION include/mlkl
    FILES_MATCHING PATTERN "*.h"
)

# Install shader files
install(DIRECTORY src/ 
    DESTINATION bin
    FILES_MATCHING PATTERN "*.slang"
)


# Print configuration info
message(STATUS "Build configuration:")
message(STATUS "  CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Slang-RHI include dir: ${SLANG_RHI_INCLUDE_DIR}")
if(SLANG_LIBRARY)
    message(STATUS "  Slang library: ${SLANG_LIBRARY}")
endif()
message(STATUS "  Slang-RHI: Building from submodule")
message(STATUS "  unordered_dense: Building from submodule")
message(STATUS "  miniz: Building from submodule")
message(STATUS "  LZ4: Building from submodule")
