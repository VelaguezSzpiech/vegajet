#!/bin/bash
# b.sh OUT [flags]: build and print registers
cd "$(dirname $0)"; export TMPDIR=$PWD/../tmp ROCM_PATH=/opt/rocm-6.4.1; o=$1; shift; src=${SRC:-lut.hip}; mkdir -p t_$o
nice hipcc -O3 --offload-arch=gfx906 -std=c++17 "$@" -I../../src -w -o $o $src 2>&1 | grep -A4 error:
nice hipcc -O3 --offload-arch=gfx906 -std=c++17 "$@" -I../../src --offload-device-only -S -o t_$o/k.s $src 2>/dev/null
grep -E "^ +\.(vgpr_count|sgpr_count|group_segment_fixed_size|vgpr_spill_count|name): +[^ ]*$" t_$o/k.s | grep -vE "name: +(a|hidden.*)$" | paste - - - - - 
