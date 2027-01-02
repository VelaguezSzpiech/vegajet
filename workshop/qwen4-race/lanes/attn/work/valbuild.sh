#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -x hip"
if [ -z "${FINAL:-}" ]; then
 nice -n 19 python3 work/sweep3.py
 nice -n 19 $R/bin/hipcc $F --genco work/sweep3.hip -o $O/sweep.hsaco
 $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/sweep.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/sweep.co
 VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/sweep.co >work/sweep.gate || true
 grep fixed work/sweep.gate
else
 F="$F -DFINAL"
fi
nice -n 19 $R/bin/hipcc $F work/valprobe.cpp -o $O/valprobe -Wl,-rpath,$R/lib
nice -n 19 g++ ${FINAL:+-DFINAL} -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/valprobe.cpp -o $O/val_cpu
