# Madrona FetchContent (toolchain/deps) uses DOWNLOAD_EXTRACT_TIMESTAMP; CMake 3.22 misparses it.
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
cmake_policy(VERSION 3.24)

# Help find CUDA before Madrona runs find_package(CUDAToolkit) so MWGPU builds when the toolkit is installed.
if(DEFINED ENV{CUDA_HOME})
    list(PREPEND CMAKE_PREFIX_PATH "$ENV{CUDA_HOME}")
elseif(DEFINED ENV{CUDA_PATH})
    list(PREPEND CMAKE_PREFIX_PATH "$ENV{CUDA_PATH}")
endif()

# Initialise Madrona paths (MADRONA_DIR, module path). On Linux, madrona_init
# pulls in the bundled libc++ toolchain via FetchContent (see madrona-toolchain).
set(_madrona_init "${CMAKE_CURRENT_SOURCE_DIR}/external/madrona/cmake/madrona_init.cmake")
if(NOT EXISTS "${_madrona_init}")
    message(FATAL_ERROR
        "Madrona submodule not found at external/madrona.\n"
        "Run:\n"
        "  git submodule update --init --recursive\n"
        "Then re-run configure.")
endif()
include("${_madrona_init}")

project(fsae-gputracks LANGUAGES C CXX)

# Optional: make missing CUDA a configure error (default OFF so CPU-only machines still configure).
option(FSAE_REQUIRE_CUDA "Fail CMake if CUDA Toolkit is not found" OFF)
if(FSAE_REQUIRE_CUDA)
    set(MADRONA_REQUIRE_CUDA ON CACHE BOOL "" FORCE)
endif()

if(NOT DEFINED MADRONA_DIR OR MADRONA_DIR STREQUAL "")
    message(FATAL_ERROR "MADRONA_DIR was not set by madrona_init.cmake; Madrona init failed.")
endif()

include("${MADRONA_DIR}/cmake/setup.cmake")
include("${MADRONA_DIR}/cmake/dependencies.cmake")

# Madrona's find_library(nvJitLink) only searches ${CUDAToolkit_LIBRARY_DIR}, which
# FindCUDAToolkit no longer sets on CUDA 12+ (libs live under targets/.../lib).
# Ubuntu may also install CUDA 11 compat packages under /usr/lib that shadow the
# toolkit; MWGPU needs CUDA 12+ nvrtc (e.g. nvrtcGetLTOIRSize).
if(CUDAToolkit_FOUND)
    set(_fsae_cuda_lib_hints
        "${CUDAToolkit_BIN_DIR}/../targets/x86_64-linux/lib"
        "${CUDAToolkit_BIN_DIR}/../lib64"
        "${CUDAToolkit_BIN_DIR}/../lib"
    )

    macro(_fsae_pin_cuda_lib _cache_var _lib_name)
        unset(${_cache_var} CACHE)
        find_library(_fsae_found_${_lib_name}
            NAMES ${_lib_name}
            HINTS ${_fsae_cuda_lib_hints}
            NO_DEFAULT_PATH
        )
        if(_fsae_found_${_lib_name})
            set(${_cache_var} "${_fsae_found_${_lib_name}}" CACHE FILEPATH "" FORCE)
            message(STATUS "fsae-gputracks: ${_cache_var}=${${_cache_var}}")
        endif()
        unset(_fsae_found_${_lib_name})
    endmacro()

    if(NOT CUDA_NVJITLINK_LIBRARY OR CUDA_NVJITLINK_LIBRARY STREQUAL "CUDA_NVJITLINK_LIBRARY-NOTFOUND")
        _fsae_pin_cuda_lib(CUDA_NVJITLINK_LIBRARY nvJitLink)
    endif()

    if(CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 12)
        _fsae_pin_cuda_lib(CUDA_nvrtc_LIBRARY nvrtc)
        _fsae_pin_cuda_lib(CUDA_cudart_LIBRARY cudart)
    endif()

    unset(_fsae_cuda_lib_hints)
endif()

# Engine + deps (same order as upstream Madrona top-level CMakeLists.txt)
add_subdirectory(${MADRONA_DIR}/external external)
add_subdirectory(${MADRONA_DIR}/src madrona_src)

# This repository's simulator and Python bindings
add_subdirectory(src)

if(TARGET madrona_mw_gpu)
    message(STATUS "fsae-gputracks: GPU simulator (Madrona MWGPU) will be built — CUDA execution available in Python")
else()
    message(STATUS "fsae-gputracks: GPU simulator not built (CUDA 12+ toolkit not found). CPU simulation only; set CUDA_HOME or -DFSAE_REQUIRE_CUDA=ON to diagnose")
endif()
