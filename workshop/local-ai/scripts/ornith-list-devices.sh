#!/usr/bin/env bash
# Record llama.cpp device enumeration for the built HIP+Vulkan binary. No model load, no GPU compute.
# Usage: ornith-list-devices.sh [/path/to/llama-build/bin]
set -u
BIN=${1:-$HOME/src/llama-build/bin}
IMG=${IMG:-xxdoman/llama-mi50-rocm7.2:v5}
OUT=$HOME/local-ai/results/ornith-libdevices-$(date +%Y%m%d-%H%M).txt
sudo -n docker run --rm --device=/dev/kfd --device=/dev/dri \
  --user 1000:1000 --group-add 992 --group-add 44 \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  -v "$BIN":/bin-llama:ro --entrypoint /bin-llama/llama-server "$IMG" \
  --list-devices 2>&1 | tee "$OUT"
echo "[devices] saved $OUT"
