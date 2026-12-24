#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=ghcr.io/cheblan/fastasfuck-ci-runner@sha256:4a4f8c23e17312c207524bf753807ad2544b8796c18a5b4733376d9ae508a812
command -v podman >/dev/null || { echo 'Install rootless Podman first.' >&2; exit 2; }
devices=(--device /dev/kfd)
for p in /sys/class/drm/renderD*/device/vendor; do
    [[ -f "$p" && $(<"$p") == 0x1002 ]] || continue
    node=${p%/device/vendor}
    devices+=(--device "/dev/dri/${node##*/}")
done
(( ${#devices[@]} > 2 )) || { echo 'No AMD render node found.' >&2; exit 2; }
podman image exists "$image" || podman pull "$image"
podman run --rm --network none --user 0:0 --group-add keep-groups \
    "${devices[@]}" --env ROCR_VISIBLE_DEVICES --env GPU_ARCH --env TEST_IDLE_SECONDS --entrypoint bash \
    -v "$PWD:/src:Z" -w /src "$image" ./check.sh
