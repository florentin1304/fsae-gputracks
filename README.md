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

4. **Live rendering** (optional): install dependencies, then call `RacingEnv.start_render()` after constructing the env. Only **one** parallel world is shown at a time (`world=` picks it; other worlds still simulate but are not drawn or sampled for the view). Rendering runs on a **background thread** at a capped framerate so the simulation loop stays fast; only that thread copies the displayed world’s state from the GPU (if used), at display rate.

   ```bash
   pip install -r requirements-render.txt
   export PYTHONPATH="${PWD}/build:${PWD}/src"
   python -c "
   from env import RacingEnv
   env = RacingEnv(num_worlds=1)
   env.start_render(world=0, backend='pygame', fps=30)  # or backend='matplotlib'
   for _ in range(500):
       env.step()
   env.stop_render()
   "
   ```

   The default **pygame** backend matches the dark theme and cone colors from [`external/random-track-generator/random_track_generator/track.py`](external/random-track-generator/random_track_generator/track.py) (TRACK jpeg export). **matplotlib** draws a dashed centerline like that preview but is usually slower. A display server (`DISPLAY` on Linux) is required for either backend.

   For a minimal straight-line rollout with optional live view: `python scripts/run_straight_demo.py --render` (after building; prepends `build/` and `src/` automatically). With `--render`, the script **paces** simulation (~one step per frame at `--fps`) so motion is visible; `--turbo` runs physics as fast as possible (the window then shows only the end state). The window stays open after the loop until you close it; use `--no-wait` to exit immediately when the loop finishes.

### Notes

- Configuration uses Madrona’s **bundled Clang + libc++** by default, not the system `g++`.
- Reconfiguring after pulling changes: run `cmake ..` again inside `build/`, then rebuild.
