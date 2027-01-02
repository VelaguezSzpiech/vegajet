#!/usr/bin/env bash
# Bottleneck-table (d476e7): run the Strata engine ON THE HOST under rocprofv3, because the
# container's rocprofv3 cannot capture dispatches (it produced a 0-byte trace) and the image ships
# no libdw. The host route uses the extracted ROCm 7.2.1 v5 libraries, which do carry gfx906 rocBLAS
# (G-HW-08), and the host rocprofv3 traced a test kernel successfully.
# Used as the config's "exe": serve.server appends --serve <engine args>.
set -u
PROF=${STRATA_PROF_DIR:-/tmp/btnlk-prof-host}
mkdir -p "$PROF"
export LD_LIBRARY_PATH="$HOME/rocm-7.2.1-v5/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec rocprofv3 --kernel-trace --output-format csv -o "$PROF/trace" -- \
  $HOME/src/strata-0.2.12/build-gfx906/strata "$@"
