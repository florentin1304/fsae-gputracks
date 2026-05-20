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

   For a **GPU build**, do not pass `-DMADRONA_DISABLE_CUDA=ON`. Set `CUDA_HOME` if needed, then configure:

   ```bash
   export CUDA_HOME=/usr/local/cuda   # optional; helps CMake find the toolkit
   ./scripts/rebuild.sh
   ```

   Configure should print: `GPU simulator (Madrona MWGPU) will be built — CUDA execution available in Python`.

   If Python fails to import `_madrona_fsae_tracks_cpp` with `undefined symbol: nvrtcGetLTOIRSize`, the build linked distro **CUDA 11** `libnvrtc` from `/usr/lib` instead of your **CUDA 12** toolkit. Reconfigure with `CUDA_HOME=/usr/local/cuda` and rebuild (see `./scripts/rebuild.sh`; root [`CMakeLists.txt`](CMakeLists.txt) pins `nvrtc`/`cudart` to the toolkit).

   If configure fails with `CUDA_NVJITLINK_LIBRARY-NOTFOUND`, Madrona’s stock `find_library` does not search CUDA 12’s `targets/x86_64-linux/lib` layout. This repo’s root [`CMakeLists.txt`](CMakeLists.txt) works around that automatically; you can also pass:

   ```bash
   cmake -S . -B build \
     -DCUDA_NVJITLINK_LIBRARY=/usr/local/cuda/targets/x86_64-linux/lib/libnvJitLink.so
   ```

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
   env = RacingEnv(num_worlds=1, gpu_sim=True, gpu_id=0)  # omit gpu_sim for CPU
   env.start_render(world=0, backend='pygame', fps=30)  # or backend='matplotlib'
   for _ in range(500):
       env.step()
   env.stop_render()
   "
   ```

   The default **pygame** backend matches the dark theme and cone colors from [`external/random-track-generator/random_track_generator/track.py`](external/random-track-generator/random_track_generator/track.py) (TRACK jpeg export). **matplotlib** draws a dashed centerline like that preview but is usually slower. A display server (`DISPLAY` on Linux) is required for either backend.

   For a minimal straight-line rollout with optional live view: `python scripts/run_straight_demo.py --render` (after building; prepends `build/` and `src/` automatically). With `--render`, the script **paces** simulation (~one step per frame at `--fps`) so motion is visible; `--turbo` runs physics as fast as possible (the window then shows only the end state). The window stays open after the loop until you close it; use `--no-wait` to exit immediately when the loop finishes.

### Running on GPU

Physics can run on the GPU via Madrona’s MWGPU backend. You need a CUDA-enabled build (see above) and `gpu_sim=True` when creating the environment.

1. **Verify the extension was built with CUDA:**

   ```bash
   export PYTHONPATH="${PWD}/build:${PWD}/src"
   python -c "from env import cuda_sim_supported; print(cuda_sim_supported)"
   ```

   This must print `True`. If it prints `False`, rebuild without `-DMADRONA_DISABLE_CUDA=ON` and with CUDA Toolkit 12+ installed.

2. **Create the environment on GPU:**

   ```python
   from env import RacingEnv

   env = RacingEnv(
       num_worlds=4,           # parallel worlds in one batched GPU sim
       gpu_sim=True,
       gpu_id=0,               # CUDA device index
       target_laps=2,          # episode ends after this many laps
       max_episode_length=600, # step-limit safety timeout (0 = unlimited)
   )

   print(env.actions.device)  # typically cuda:0
   env.actions[:, 1] = 0.35   # throttle
   env.step()
   ```

   `RacingEnv(..., gpu_sim=True)` with `cuda_sim_supported=False` raises a clear error — rebuild first.

3. **Training (SKRL)** — Hydra structured configs in [`src/config/`](src/config/): [`sim`](src/config/sim_config.py) (Madrona), [`rl`](src/config/rl_config.py) (SKRL), [`train`](src/config/train_config.py) (root):

   ```bash
   pip install -r requirements-rl.txt
   export PYTHONPATH="${PWD}/build:${PWD}/src"
   python scripts/train_skrl_ppo.py sim=gpu rl.trainer.timesteps=10000 sim.num_envs=4
   ```

### Reinforcement learning (SKRL)

After building the extension, install RL dependencies and run PPO training. The pipeline uses [`RacingSkrlTorchWrapper`](src/rl/racing_skrl_env.py) so observations, rewards, and dones stay as **PyTorch tensors on the simulator device** (CPU or CUDA)—no NumPy round-trip on the hot path. Parallel worlds are a single batched `RacingEnv(num_worlds=...)`.

```bash
pip install -r requirements-rl.txt
export PYTHONPATH="${PWD}/build:${PWD}/src"
python scripts/train_skrl_ppo.py
python scripts/train_skrl_ppo.py sim=gpu rl.trainer.timesteps=10000 sim.num_envs=4
python scripts/train_skrl_ppo.py sim.target_laps=3 rl/video=enabled rl.ppo.learning_rate=3e-5
python scripts/train_skrl_ppo.py rl.reward.progress=2.0 rl.reward.boundary=0.5
python scripts/train_skrl_ppo.py rl.done.out_of_bounds=false
```

**Sim** ([`src/config/sim_config.py`](src/config/sim_config.py)): worlds, tracks, laps, GPU. Preset `sim=gpu`. **RL** ([`src/config/rl_config.py`](src/config/rl_config.py)): PPO, networks, trainer, video, [`reward` weights](src/config/reward_config.py), [`done` enables](src/config/done_config.py).

Each run writes Hydra config snapshots under [`data/logs/<timestamp>/`](data/logs/) (`.hydra/`). SKRL TensorBoard scalars and checkpoints go in that same folder (`events.out.tfevents.*`, `checkpoints/`). With `rl/video=enabled`, videos land there too. View metrics with `tensorboard --logdir data/logs/<timestamp>`. The trainer prints paths at startup.

Each env step runs five Madrona phases from Python: `step_state` → `compute_rewards` → `evaluate_dones` → (mask done terms, write `reset_tensor`) → `apply_reset` → `compute_observations`. Reward/done terms are exported after phases 2 and 3; [`src/rl/reward.py`](src/rl/reward.py) and [`src/rl/done.py`](src/rl/done.py) apply weights / enables. `truncated` = step limit; `terminated` = laps or OOB (when enabled). Presets `rl/ppo=kl_adaptive`, `rl/video=enabled`. See **Running on GPU** above.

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
