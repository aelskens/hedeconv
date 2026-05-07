cmake_minimum_required(VERSION 3.18)
project(hedeconv VERSION 0.0.0 LANGUAGES CXX)

# ── Options ────────────────────────────────────────────────────────────────
option(USE_CUDA   "Build with CUDA GPU support"       ON)
option(USE_OPENMP "Build with OpenMP CPU parallelism" ON)

# ── C++ standard ───────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── Source layout roots ────────────────────────────────────────────────────
set(CPP_ROOT  ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp)

set(CPU_SOURCES
    ${CPP_ROOT}/hedeconv.cpp
    ${CPP_ROOT}/math_utils.cpp
    ${CPP_ROOT}/cpu/hedeconv_cpu.cpp
)

# ── CUDA detection ──────────────────────────────────────────────────────────
set(HAS_CUDA OFF)
if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(HAS_CUDA ON)
        message(STATUS "CUDA found: ${CMAKE_CUDA_COMPILER}")
    else()
        message(STATUS "CUDA not found, building CPU-only library")
    endif()
endif()

# ── Shared library target ───────────────────────────────────────────────────
if(HAS_CUDA)
    add_library(hedeconv SHARED
        ${CPU_SOURCES}
        ${CPP_ROOT}/gpu/hedeconv_gpu.cu
    )
    target_compile_definitions(hedeconv PRIVATE HEDECONV_HAS_CUDA)
    set_target_properties(hedeconv PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "60;70;75;80;86;89;90"
    )
    target_compile_options(hedeconv PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --use_fast_math
            -O3
            --generate-line-info
            --extended-lambda
        >
    )
else()
    add_library(hedeconv SHARED ${CPU_SOURCES})
endif()

# ── Include directories ─────────────────────────────────────────────────────
# hedeconv.cpp and math_utils live in src/cpp, that's the root include dir.
# cpu/ and gpu/ subdirs include with relative paths (../math_utils.h etc.)
target_include_directories(hedeconv
    PUBLIC  ${CPP_ROOT}
    PRIVATE ${CPP_ROOT}/cpu
    PRIVATE ${CPP_ROOT}/gpu
)

# ── OpenMP ──────────────────────────────────────────────────────────────────
if(USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(hedeconv PRIVATE OpenMP::OpenMP_CXX)
        message(STATUS "OpenMP enabled")
    else()
        message(STATUS "OpenMP not found, single-threaded CPU path")
    endif()
endif()

# ── Compiler optimisations ──────────────────────────────────────────────────
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(hedeconv PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:
            -O3
            -march=native
            -ffast-math
            -funroll-loops
        >
    )
elseif(MSVC)
    target_compile_options(hedeconv PRIVATE /O2 /arch:AVX2 /fp:fast)
endif()

# ── Math library (POSIX) ────────────────────────────────────────────────────
if(UNIX)
    target_link_libraries(hedeconv PRIVATE m)
endif()

# ── Install ─────────────────────────────────────────────────────────────────
install(TARGETS hedeconv
    LIBRARY  DESTINATION lib
    RUNTIME  DESTINATION bin
)
install(FILES ${CPP_ROOT}/hedeconv.h DESTINATION include)

# ── Summary ─────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "hedeconv build summary")
message(STATUS "  CUDA support : ${HAS_CUDA}")
message(STATUS "  OpenMP       : ${USE_OPENMP}")
message(STATUS "  Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "")
