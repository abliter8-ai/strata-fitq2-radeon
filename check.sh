#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build results
if [[ ! -r /dev/kfd || ! -w /dev/kfd ]]; then
    echo 'The AMD KFD device is unavailable. Check your Linux AMD driver and render group access.' >&2
    exit 2
fi
command -v hipcc >/dev/null || export PATH="/opt/rocm/bin:$PATH"
command -v hipcc >/dev/null || { echo 'Install the ROCm HIP development tools (hipcc) or run ./container.sh.' >&2; exit 2; }
archs=()
for arch in ${GPU_ARCH:-gfx1030 gfx1100 gfx1151 gfx1200}; do
    case "$arch" in
      gfx1030|gfx1100|gfx1151|gfx1200) archs+=("--offload-arch=$arch");;
      *) echo "Unexpected architecture $arch" >&2; exit 2;;
    esac
done
mkdir -p results
run=$(mktemp -d results/run.XXXXXXXX)
echo "Results go to $run"
echo "Building HIP test for ${archs[*]}"
hipcc -std=c++20 -O2 -x hip "${archs[@]}" -DSTRATA_USE_HIP=1 -DNOMINMAX \
    -Ihip_compat -include hip_compat/cuda_runtime.h -Isrc -ffp-contract=fast \
    -ffile-prefix-map="$PWD"=. -g0 src/parity_fitq2.cu -o build/fitq2-test
python3 fixture.py build/fixture.bin
python3 select_gpu.py build/fitq2-test build/fixture.bin "$run/result.json" 2>&1 | tee "$run/summary.txt"
python3 - "$run/result.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
if d.get('pass') is not True or len(d['experts']) != 3: raise SystemExit(1)
PY
echo "PASS. Share $run/result.json and $run/summary.txt if requested."
