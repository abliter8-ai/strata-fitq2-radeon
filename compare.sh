#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-} in -h|--help) exec python3 compare.py --help;; esac
export GPU_ARCH=${GPU_ARCH:-gfx1100}
./check.sh
./build.sh
exec python3 compare.py "$@"
