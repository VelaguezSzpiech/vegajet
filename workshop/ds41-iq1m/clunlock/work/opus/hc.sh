#!/bin/bash
# hc.sh SRC OUT flags...  : build one kernel object like the module pack does
set -e; cd /srv/dev/projects/ds41-iq1m/clunlock/work; export TMPDIR=$PWD/tmp ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/lib/llvm/bin:$PATH
s=$1; o=$2; shift 2
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../src -I../src/include "$@" -o $o.b $s
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$o.b --output=$o.hsaco --unbundle
llvm-objdump -d --mcpu=gfx906 $o.hsaco > $o.isa
echo "$o $(llvm-readelf --notes $o.hsaco | grep -E 'vgpr_count|vgpr_spill|sgpr_count|private_segment_fixed|group_segment' | tr -d ' ' | tr '\n' ' ') lines $(wc -l < $o.isa)"
