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
