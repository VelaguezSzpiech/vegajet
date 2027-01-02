#!/bin/bash
set -euo pipefail
source env.sh
for m in "$@"; do
  [[ $m =~ ^([2-9]|1[0-2])$ ]]
  for mode in sim cold; do
    args=(); if [[ $mode == sim ]]; then args=(-DPROBE_ONLY); fi
    hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -std=c++17 -I. "${flags[@]}" "${args[@]}" -DONCE_M="$m" probe.hip -o "obj/$mode$m"
  done
done
