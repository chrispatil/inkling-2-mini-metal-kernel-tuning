#!/bin/bash
# Configure (first time) and build strata-inkling for Metal, with the CMake settings of Strata's tools/release_grid/build/metal_inner.sh.
# Usage: build_engine.sh <strata_source_dir> <build_dir>          (needs cmake and ninja on PATH, and Xcode's command line tools)
set -euo pipefail
SRC="$(cd "$1" && pwd)"; BUILD="$2"
if [ ! -f "$BUILD/build.ninja" ]; then
  EV=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' "$SRC/engine/CMakeLists.txt" | head -1)
  mkdir -p "$BUILD"
  cmake -S "$SRC/engine/src/inkling2" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DCMAKE_CXX_FLAGS="-DINKLING_VERSION=\"\\\"$EV\\\"\" -DINK_VERSION=\"\\\"$EV\\\"\"" \
    -DCMAKE_OBJCXX_FLAGS="-DINKLING_VERSION=\"\\\"$EV\\\"\" -DINK_VERSION=\"\\\"$EV\\\"\""
fi
cmake --build "$BUILD" --target strata-inkling
"$BUILD/strata-inkling" --version
