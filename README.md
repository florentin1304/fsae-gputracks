# fsae-gputracks

FSAE GPU track simulation (Madrona ECS).

## Building the simulator

The simulator (C++ ECS, manager, and Python bindings) lives under [`src/sim/`](src/sim/). The top-level [`CMakeLists.txt`](CMakeLists.txt) pulls in Madrona from [`external/madrona`](external/madrona) and adds that subtree via [`src/CMakeLists.txt`](src/CMakeLists.txt).

### Prerequisites

- **CMake 3.24+** and a generator (**Make** or **Ninja**). The repo enforces this (Madrona’s toolchain `FetchContent` uses options CMake 3.22 cannot parse). If your distro ships an older `cmake`, use `pip install --user 'cmake>=3.24'` and ensure `~/.local/bin` comes before `/usr/bin` on `PATH`, or use `CMAKE=/path/to/cmake ./scripts/rebuild.sh`.
- **Python 3.9+** with development headers (`python3-dev` or equivalent), used for the nanobind extension.
- **Git** and network access on the first configure step (Madrona downloads a prebuilt Clang/libc++ toolchain and a dependency bundle).
- **CUDA Toolkit 12+** (recommended for GPU simulation): install the toolkit and ensure CMake can find it (often automatic under `/usr/local/cuda`). You can set **`CUDA_HOME`** or **`CUDA_PATH`** to the toolkit root before configuring so `find_package(CUDAToolkit)` succeeds and the **Madrona MWGPU** stack builds. Configure prints whether the GPU simulator is enabled. If CUDA is missing, the build is still **CPU-only**; `from env import cuda_sim_supported` is `False`. To **fail configure** when CUDA is absent, pass **`-DFSAE_REQUIRE_CUDA=ON`**.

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

   Or a full clean: `./scripts/rebuild.sh` (requires **CMake 3.24+**). The script searches `CMAKE`, then `~/.local/bin/cmake`, then `/usr/local/bin/cmake`, then `PATH`—so **`sudo ./scripts/rebuild.sh`** still finds a user-installed CMake via **`SUDO_USER`**. If it does not, run `CMAKE=$HOME/.local/bin/cmake sudo -E ./scripts/rebuild.sh` or fix `PATH`. Prefer **not** using `sudo`; if toolchain dirs are root-owned, use `chown` as below.

   To **require** CUDA at configure time: add `-DFSAE_REQUIRE_CUDA=ON` to the `cmake` line.

   The main artifacts are the shared manager library, the CPU (and optionally GPU) simulator objects, and the Python module `_madrona_fsae_tracks_cpp` in the build directory (exact name includes the Python ABI tag, for example `_madrona_fsae_tracks_cpp.cpython-312-x86_64-linux-gnu.so`).

3. **Use the Python env module** (optional): put the build directory on `PYTHONPATH` (for `_madrona_fsae_tracks_cpp`) and `src` (for [`env.py`](src/env.py)):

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

### Reinforcement learning (SKRL)

After building the extension, install RL dependencies and run PPO training. The pipeline uses [`RacingSkrlTorchWrapper`](src/rl/racing_skrl_env.py) so observations, rewards, and dones stay as **PyTorch tensors on the simulator device** (CPU or CUDA)—no NumPy round-trip on the hot path. Parallel worlds are a single batched `RacingEnv(num_worlds=...)`.

```bash
pip install -r requirements-rl.txt
export PYTHONPATH="${PWD}/build:${PWD}/src"
python scripts/train_skrl_ppo.py --timesteps 10000 --num-envs 4
```

Add `--gpu-sim` to run Madrona on CUDA (policy/value networks use the same device as the sim tensors).

### Generating random tracks

The random track generator lives in the `external/random-track-generator` submodule. Make it importable like a normal library once (installs a `.pth` file into your user site-packages), then generate a dataset:

```bash
pip install -r requirements-tracks.txt
python3 scripts/install_random_track_generator.py
python3 scripts/generate_tracks.py --n-tracks 1000
```

### Notes

- Configuration uses Madrona’s **bundled Clang + libc++** by default, not the system `g++`.
- Reconfiguring after pulling changes: run `cmake ..` again inside `build/`, then rebuild.
