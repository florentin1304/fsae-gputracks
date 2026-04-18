# fsae-gputracks

FSAE GPU track simulation (Madrona ECS).

## Building the simulator

The simulator (C++ ECS, manager, and Python bindings) lives under [`src/sim/`](src/sim/). The top-level [`CMakeLists.txt`](CMakeLists.txt) pulls in Madrona from [`external/madrona`](external/madrona) and adds that subtree via [`src/CMakeLists.txt`](src/CMakeLists.txt).

### Prerequisites

- **CMake 3.18+** and a generator (**Make** or **Ninja**).
- **Python 3.9+** with development headers (`python3-dev` or equivalent), used for the nanobind extension.
- **Git** and network access on the first configure step (Madrona downloads a prebuilt Clang/libc++ toolchain and a dependency bundle).

If `cmake ..` fails while fetching Madrona’s toolchain with a message about `URL_HASH` / `DOWNLOAD_EXTRACT_TIMESTAMP`, use a newer CMake (for example **3.24+**, or `pip install cmake` and put `~/.local/bin` on your `PATH`). Older CMake 3.22 can mis-parse some `FetchContent` options used upstream.

### Steps

1. **Initialize submodules** (required once):

   ```bash
   git submodule update --init --recursive -- external/madrona
   ```

   Alternatively, from `external/madrona`:

   ```bash
   cd external/madrona && git submodule update --init --recursive
   ```

2. **Configure and build** from the repository root (out-of-source build):

   ```bash
   mkdir -p build
   cd build
   cmake ..
   cmake --build . -j"$(nproc)"
   ```

   The main artifacts are the shared manager library, the CPU (and optionally GPU) simulator objects, and the Python module `_madrona_simple_example_cpp` in the build directory (exact name includes the Python ABI tag, for example `_madrona_simple_example_cpp.cpython-312-x86_64-linux-gnu.so`).

3. **Use the Python env module** (optional): put the build directory on `PYTHONPATH` (for `_madrona_simple_example_cpp`) and `src` (for [`env.py`](src/env.py)):

   ```bash
   cd /path/to/fsae-gputracks
   export PYTHONPATH="${PWD}/build:${PWD}/src"
   python -c "from env import RacingEnv; print(RacingEnv)"
   ```

   Track JSON files are read from `data/tracks/` by default (see [`src/env.py`](src/env.py)).

### Notes

- Configuration uses Madrona’s **bundled Clang + libc++** by default, not the system `g++`.
- Reconfiguring after pulling changes: run `cmake ..` again inside `build/`, then rebuild.
