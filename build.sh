#!/usr/bin/env bash
# Build the native Strata reader and HIP engine in a new, isolated directory.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
pin=1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2
arch=${GPU_ARCH:-gfx1100}
case "$arch" in
    gfx1030|gfx1100|gfx1151|gfx1200) ;;
    *) echo 'Choose one target with GPU_ARCH.' >&2; exit 2;;
esac
mkdir -p build
src=build/Strata-$pin
if [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/abliter8-ai/Strata.git
fi
git -C "$src" cat-file -e "$pin^{commit}" 2>/dev/null || git -C "$src" fetch --no-tags --depth=1 origin "$pin"
if [[ ${1:-} == --fetch-only ]]; then exit 0; fi
# Use a clean export so updating the test never resets the user's Strata checkout.
stamp=$(cat engine/fitq2.patch src/strata_fitq2_kernels.cuh src/fitq2_swar.h | sha256sum | cut -c1-16)
work=build/engine-$arch-$stamp
if [[ ! -f "$work/.patched" ]]; then
    mkdir -p "$work"
    git -C "$src" archive "$pin" engine | tar -xf - -C "$work"
    git init -q "$work"
    (cd "$work" && git apply --whitespace=nowarn "$root/engine/fitq2.patch")
    test -s "$work/engine/src/nemochonk/ncx/ip609/routed_fitq2.cu"
    cp src/fitq2_swar.h src/strata_fitq2_kernels.cuh "$work/engine/src/nemochonk/ncx/ip609/"
    touch "$work/.patched"
fi
rocm=${ROCM_PATH:-/opt/rocm}
export PATH="$rocm/bin:$PATH"
export CMAKE_PREFIX_PATH="$rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
if [[ -x "$rocm/llvm/bin/clang++" ]]; then
    export CXX="$rocm/llvm/bin/clang++" CC="$rocm/llvm/bin/clang" HIPCXX="$rocm/llvm/bin/clang++"
fi
cmake -S "$work/engine/src/nemochonk/hip" -B "$work/bin" -G Ninja \
    -DNC_HIP_ARCH="$arch" -DNEMOCHONK_VERSION="fitq2-hip-$stamp" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/bin" --target ncx -j "${BUILD_JOBS:-4}"
"$work/bin/strata-nemochonk" --version
cp "$work/bin/strata-nemochonk" build/strata-nemochonk.tmp
mv build/strata-nemochonk.tmp build/strata-nemochonk
printf '%s\n' "$arch" > build/target
