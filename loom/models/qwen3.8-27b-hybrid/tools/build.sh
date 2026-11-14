#!/bin/sh
set -eu
BASE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ROOT=$(CDPATH= cd -- "$BASE/../../.." && pwd)
BUILD=${BUILD:-$ROOT/build-hybrid}
export TMPDIR=${TMPDIR:-$BASE/.local/tmp}
mkdir -p "$TMPDIR" "$BASE/.local/bin"
cmake -S "$ROOT" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DPython3_EXECUTABLE="${PYTHON:-python3}" -DLIBHRX_BUILD=OFF \
  -DIREE_HAL_DRIVER_AMD_GPU=ON -DIREE_HAL_DRIVER_AMD_XDNA=ON
cmake --build "$BUILD" --parallel "${JOBS:-16}" --target \
  loom_tools_loom-serve_loom-serve loom_tools_loom-compile_loom-compile
for tool in loom-serve loom-compile; do
  cp "$BUILD/loom/src/loom/tools/$tool/$tool" "$BASE/.local/bin/$tool.new"
  mv "$BASE/.local/bin/$tool.new" "$BASE/.local/bin/$tool"
done
