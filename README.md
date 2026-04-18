# fsae-gputracks

FSAE GPU track simulation (Madrona ECS).

## Build

1. **Fetch Madrona submodules** (required once):

   ```bash
   git submodule update --init --recursive -- external/madrona
   ```

   Or from `external/madrona`:

   ```bash
   cd external/madrona && git submodule update --init --recursive
   ```

2. **Configure and compile** from the repository root:

   ```bash
   mkdir -p build
   cd build
   cmake ..
   make -j"$(nproc)"
   ```

The top-level [`CMakeLists.txt`](CMakeLists.txt) wires Madrona (`external/madrona`) and this project’s [`src/`](src/) together. The first `cmake` run may download the Madrona prebuilt toolchain and dependency tarball (network required).

### Notes

- **CMake 3.18+** is required. On **CMake 3.22**, upstream `FetchContent` + `DOWNLOAD_EXTRACT_TIMESTAMP` can break hash parsing; this repo patches that in `external/madrona` so configuration succeeds. Newer CMake (3.24+) also avoids that class of issue.
- The build uses Madrona’s **bundled Clang + libc++** by default (not the system `g++`).
