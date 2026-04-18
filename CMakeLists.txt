cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
cmake_policy(VERSION 3.18)

# Initialise Madrona paths (MADRONA_DIR, module path). On Linux, madrona_init
# pulls in the bundled libc++ toolchain via FetchContent (see madrona-toolchain).
include(${CMAKE_CURRENT_SOURCE_DIR}/external/madrona/cmake/madrona_init.cmake)

project(fsae-gputracks LANGUAGES C CXX)

include(${MADRONA_DIR}/cmake/setup.cmake)
include(${MADRONA_DIR}/cmake/dependencies.cmake)

# Engine + deps (same order as upstream Madrona top-level CMakeLists.txt)
add_subdirectory(${MADRONA_DIR}/external external)
add_subdirectory(${MADRONA_DIR}/src madrona_src)

# This repository's simulator and Python bindings
add_subdirectory(src)
