#!/usr/bin/env bash
# Clean rebuild: delete the CMake build tree and configure + compile from scratch.
#
#   ./scripts/rebuild.sh
#   JOBS=8 ./scripts/rebuild.sh
#   ./scripts/rebuild.sh -DCMAKE_BUILD_TYPE=Release
#
# From repo root; BUILD_DIR defaults to <repo>/build.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: BUILD_DIR=path JOBS=n CMAKE=/path/to/cmake $0 [cmake configure args...]"
  echo "  Removes BUILD_DIR (default: $REPO_ROOT/build), then cmake -S -B and cmake --build."
  echo "  Requires CMake 3.24+. With sudo, PATH may lack ~/.local/bin; set CMAKE or use /home/\$USER/.local/bin/cmake."
  exit 0
fi

# Root CMakeLists requires 3.24+. With `sudo`, PATH is often /usr/bin only (CMake 3.22); prefer the
# invoking user's pip install: /home/$SUDO_USER/.local/bin/cmake.
_cmake_meets_324() {
  local exe="$1"
  local ver
  ver="$("$exe" --version 2>/dev/null | head -1 | awk '{print $3}')" || return 1
  IFS=. read -r _maj _min _ <<< "${ver}"
  [[ "${_maj:-0}" -gt 3 ]] && return 0
  [[ "${_maj:-0}" -eq 3 && "${_min:-0}" -ge 24 ]] && return 0
  return 1
}

_find_cmake() {
  local candidates=()
  [[ -n "${CMAKE:-}" ]] && candidates+=("${CMAKE}")
  if [[ -n "${SUDO_USER:-}" ]]; then
    candidates+=("/home/${SUDO_USER}/.local/bin/cmake")
  fi
  candidates+=("${HOME}/.local/bin/cmake")
  candidates+=("/usr/local/bin/cmake")
  command -v cmake &>/dev/null && candidates+=("$(command -v cmake)")

  local c path
  for c in "${candidates[@]}"; do
    [[ -z "$c" ]] && continue
    if [[ -x "$c" ]]; then
      path="$c"
    elif command -v "$c" &>/dev/null; then
      path=$(command -v "$c")
    else
      continue
    fi
    [[ -x "$path" ]] || continue
    if _cmake_meets_324 "$path"; then
      echo "$path"
      return 0
    fi
  done
  return 1
}

if ! CMAKE="$(_find_cmake)"; then
  echo "ERROR: Need CMake 3.24+ on PATH (Madrona FetchContent)." >&2
  echo "  Install: pip install --user 'cmake>=3.24'" >&2
  echo "  If you use sudo, set:  CMAKE=/home/YOU/.local/bin/cmake sudo ./scripts/rebuild.sh" >&2
  echo "  Or run without sudo:  ./scripts/rebuild.sh" >&2
  exit 1
fi

_cmake_ver="$("$CMAKE" --version | head -1 | awk '{print $3}')"
echo "Using CMake ${_cmake_ver} ($CMAKE)"

echo "Removing $BUILD_DIR"
rm -rf "$BUILD_DIR"

# Madrona FetchContent uses dirs under the submodule; stale state can cause "Directory not empty".
# cmake-tmp is always safe to delete. bundled-toolchain is re-downloaded on next configure.
TOOLCHAIN_ROOT="$REPO_ROOT/external/madrona/external/madrona-toolchain"
if [[ -d "$TOOLCHAIN_ROOT/cmake-tmp" ]]; then
  echo "Removing $TOOLCHAIN_ROOT/cmake-tmp"
  rm -rf "$TOOLCHAIN_ROOT/cmake-tmp"
fi
if [[ -d "$TOOLCHAIN_ROOT/bundled-toolchain" ]]; then
  echo "Removing $TOOLCHAIN_ROOT/bundled-toolchain"
  if ! rm -rf "$TOOLCHAIN_ROOT/bundled-toolchain" 2>/dev/null; then
    echo "WARNING: could not remove bundled-toolchain (often root-owned after a sudo build)." >&2
    echo "  Fix: sudo chown -R \"\$(id -un):\$(id -gn)\" \"$TOOLCHAIN_ROOT/bundled-toolchain\"" >&2
    echo "  Then re-run this script." >&2
    exit 1
  fi
fi

# Prefer the CUDA 12 toolkit over distro compat libs in /usr/lib (see root CMakeLists.txt).
if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then
  export CUDA_HOME=/usr/local/cuda
fi

echo "Configuring CMake (${_cmake_ver})..."
"$CMAKE" -S "$REPO_ROOT" -B "$BUILD_DIR" "$@"

echo "Building (-j$JOBS)..."
"$CMAKE" --build "$BUILD_DIR" -j"$JOBS"

echo "Done: $BUILD_DIR"
