#!/bin/bash
# Apply the Inkling Metal kernel patch series to Strata v0.2.29 and build the Inkling engine (strata-inkling).
# Usage: apply.sh [STRATA_CHECKOUT_DIR] [BUILD_DIR]
#   STRATA_CHECKOUT_DIR  an existing Strata git checkout, or a path to clone into (default: ./Strata)
#   BUILD_DIR            where CMake builds (default: <checkout>/build-inkling)
# Needs: macOS on Apple Silicon, Xcode command line tools (clang, Metal), git, cmake; ninja is used if installed.
# The checkout is switched to a new branch "inkling-tuned-0.2.29" at tag v0.2.29 and must be clean.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-./Strata}"
BASE_TAG=v0.2.29
BRANCH=inkling-tuned-0.2.29

if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/Niko1221/Strata.git "$SRC"
fi
SRC="$(cd "$SRC" && pwd)"
BUILD="${2:-$SRC/build-inkling}"

cd "$SRC"
[ -z "$(git status --porcelain)" ] || { echo "$SRC has uncommitted changes; use a clean checkout" >&2; exit 1; }
git rev-parse --verify -q "$BASE_TAG^{commit}" >/dev/null || git fetch --tags origin
git checkout -q -b "$BRANCH" "$BASE_TAG"
# git am needs a committer identity; the patches keep their own authors
git config user.name  >/dev/null || export GIT_COMMITTER_NAME="${GIT_COMMITTER_NAME:-Strata patch applier}"
git config user.email >/dev/null || export GIT_COMMITTER_EMAIL="${GIT_COMMITTER_EMAIL:-applier@localhost}"
git am "$HERE"/0*.patch
echo "applied $(git rev-list --count "$BASE_TAG..HEAD") patches on $BASE_TAG; head $(git rev-parse --short HEAD)"

# Build the Inkling engine the way tools/release_grid/build/metal_inner.sh does (Release, macOS 15 deployment target).
EV=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' engine/CMakeLists.txt | head -1)
GEN=(); command -v ninja >/dev/null && GEN=(-G Ninja)
cmake -S engine/src/inkling2 -B "$BUILD" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DCMAKE_CXX_FLAGS="-DINKLING_VERSION=\"\\\"$EV\\\"\" -DINK_VERSION=\"\\\"$EV\\\"\"" \
  -DCMAKE_OBJCXX_FLAGS="-DINKLING_VERSION=\"\\\"$EV\\\"\" -DINK_VERSION=\"\\\"$EV\\\"\""
cmake --build "$BUILD" --target strata-inkling
"$BUILD/strata-inkling" --version
echo "built $BUILD/strata-inkling"
