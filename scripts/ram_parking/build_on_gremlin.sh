#!/usr/bin/env bash
# Build the CUDA engine for the RAM-parking work on gremlin-1 (RTX 4070 Ti SUPER) and run the HOST ctest suites there.
# CPU only: no CUDA binary is started, the GPU is not touched, so this is allowed at any time (nice -n 19, ninja -j4).
#
#   scripts/ram_parking/build_on_gremlin.sh           from the worktree: rsync -> /root/ram-parking-src, then run --remote over ssh
#   scripts/ram_parking/build_on_gremlin.sh --remote  on gremlin-1: build into /root/ram-parking-src/build, host ctest only
#
# Toolchain: cmake / ninja / gcc-wrapper / merged CUDA 12.9 from the Nix store, located by name (as scripts/kv8-gremlin-remote.sh).
# Environment: RAMPARK_HOST (default root@10.1.1.12), RAMPARK_SRC (default /root/ram-parking-src).
# Host ctest is every test except the *_device ones (kernels_device, verify_gemv_device, kv_park_device), which need the GPU and
# run only inside a window (window.sh exec).
set -euo pipefail
HOST="${RAMPARK_HOST:-root@10.1.1.12}"
SRC="${RAMPARK_SRC:-/root/ram-parking-src}"
if [ "${1:-}" != "--remote" ]; then
  REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  echo "[ram-parking] syncing $REPO -> $HOST:$SRC"
  ssh "$HOST" "mkdir -p '$SRC'"
  rsync -az --delete \
    --exclude '.git' --exclude '.worktrees' --exclude 'build' --exclude 'build-*' --exclude '.venv' \
    --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' --exclude '.agents' \
    "$REPO/" "$HOST:$SRC/"
  echo "[ram-parking] building on $HOST (CPU only)"
  exec ssh "$HOST" "RAMPARK_SRC='$SRC' bash '$SRC/scripts/ram_parking/build_on_gremlin.sh' --remote"
fi
cd "$SRC"
pick() { # store root of NAME/bin/TOOL, skipping python / triton wrappers
  local want="$1" out
  out=$(for p in $(ls -d /nix/store/*/bin/"$want" 2>/dev/null); do
          case "$p" in *python3*|*triton*) continue ;; esac; echo "$p"; done | head -1)
  [ -n "$out" ] || { echo "ERROR: no $want in the Nix store" >&2; exit 1; }
  dirname "$(dirname "$out")"
}
pick_gcc() { # CUDA 12.9 rejects gcc > 14: only the 14.x wrappers; prefer the one on glibc 2.44 (the glibc the live engine is built with)
  local w best=""
  for w in $(ls -d /nix/store/*gcc-wrapper-14*/bin/g++ 2>/dev/null); do
    [ -z "$best" ] && best="$w"
    if grep -q 'glibc-2\.44' "$(dirname "$(dirname "$w")")/nix-support/orig-libc" 2>/dev/null; then best="$w"; break; fi
  done
  [ -n "$best" ] || best=$(ls -d /nix/store/*gcc-wrapper*/bin/g++ 2>/dev/null | head -1)
  [ -n "$best" ] || { echo "ERROR: no gcc-wrapper in the Nix store" >&2; exit 1; }
  dirname "$(dirname "$best")"
}
CM=$(pick cmake); NJ=$(pick ninja); GC=$(pick_gcc); CXXBIN="$GC/bin/g++"
# CMake's find_library may pick a librt.so from a different glibc than the wrapper links against (link error
# __pointer_chk_guard@GLIBC_PRIVATE): pin it to the wrapper's own libc.
LIBC=$(cat "$GC/nix-support/orig-libc" 2>/dev/null || true)
RT_ARGS=(); [ -e "$LIBC/lib/librt.so" ] && RT_ARGS=(-DCUDAToolkit_rt_LIBRARY="$LIBC/lib/librt.so")
# A changed compiler needs a fresh build tree.
if [ -f build/CMakeCache.txt ] && ! grep -q "CMAKE_CXX_COMPILER:[A-Z]*=$CXXBIN\$" build/CMakeCache.txt; then rm -rf build; fi
CU=""
for d in /nix/store/*cuda-merged-12.9 /nix/store/*cuda-merged-*; do
  if [ -e "$d/bin/nvcc" ] && [ -e "$d/include/cuda_runtime.h" ]; then CU="$d"; break; fi
done
[ -n "$CU" ] || { echo "ERROR: no merged CUDA toolkit in the Nix store" >&2; exit 1; }
echo "[remote] cmake=$CM ninja=$NJ g++=$CXXBIN cuda=$CU libc=$LIBC"
export PATH="$CM/bin:$NJ/bin:$GC/bin:$CU/bin:$PATH"
export CPATH="$CU/include" CPLUS_INCLUDE_PATH="$CU/include" C_INCLUDE_PATH="$CU/include"
export LD_LIBRARY_PATH="$CU/lib64:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDAHOSTCXX="$CXXBIN"
nice -n 19 cmake -B build -S . -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$CXXBIN" \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CUDA_STANDARD=20 \
  -DCUDAToolkit_ROOT="$CU" "${RT_ARGS[@]}" \
  -DGRANITE_ENABLE_CUDA=ON
# Every target: granite4, granite4-infer, granite4-kv-park-device-test, granite4-kv-park-bench and the existing tests/benches.
nice -n 19 ninja -C build -j4 2>&1 | tee build/build.log
echo "=== warnings in build.log ==="
grep -ci 'warning' build/build.log || true
echo "=== host ctest (device tests excluded; they need a GPU window) ==="
nice -n 19 ctest --test-dir build --output-on-failure -E '_device$'
echo "=== built device binaries (NOT run) ==="
ls -l build/engine/granite4-infer build/engine/granite4-kv-park-device-test build/engine/granite4-kv-park-bench
