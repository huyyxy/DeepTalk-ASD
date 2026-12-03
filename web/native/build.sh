#!/usr/bin/env bash
# Rebuild the checked-in browser runtime from a pinned InspireFace source checkout.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?Pass the InspireFace checkout containing its 3rdparty dependencies}
build=${2:?Pass an out-of-tree build directory}
emcmake cmake -S "$here" -B "$build" -G Ninja \
  -DINSPIREFACE_SOURCE="$src" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DISF_BUILD_SHARED_LIBS=OFF -DISF_BUILD_WITH_TEST=OFF -DISF_BUILD_WITH_SAMPLE=OFF \
  -DMNN_BUILD_TOOLS=OFF -DMNN_FORBID_MULTI_THREAD=ON -DMNN_USE_THREAD_POOL=OFF \
  -DMNN_USE_SSE=OFF -DMNN_ARM82=OFF -DINSPIRECV_TASK_ENABLE_ARM_NEON=OFF \
  -DCMAKE_C_FLAGS="-msimd128 -DSQLITE_DISABLE_LFS -DSQLITE_OMIT_LOAD_EXTENSION -include sys/types.h" \
  -DCMAKE_CXX_FLAGS="-msimd128 -fexceptions"
cmake --build "$build" --target inspireface --parallel "${BUILD_JOBS:-8}"
mkdir -p "$here/runtime"
cp "$build/inspireface.mjs" "$build/inspireface.wasm" "$here/runtime/"
