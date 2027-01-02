#!/bin/bash
# compile kernels, the probe, and run the emulator proof (one heavy lock)
export OUT=/srv/dev-bulk/builds/hy41/flow; cd /srv/dev/projects/hy41-flash/flow/src
tools/hy41_build.sh gates kernels probe 2>&1 | grep -v "^/\|Wsugg" | cut -c1-200 && $OUT/hy41_flow_probe --mod x --dry
