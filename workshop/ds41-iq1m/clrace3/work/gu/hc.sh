#!/bin/bash
# hc.sh SRC OUTDIR NAME flags: one kernel object like the module pack, strict gate
set -e; cd "$(dirname "$0")"; export TMPDIR=$PWD/../tmp ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/lib/llvm/bin:$PATH
s=$1; o=$2/$3; shift 3; mkdir -p $(dirname $o)
taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../../src -I../../src/include "$@" -o $o.b $s
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$o.b --output=$o.hsaco --unbundle; rm $o.b
llvm-objdump -d --mcpu=gfx906 $o.hsaco > $o.isa
echo "$o $(llvm-readelf --notes $o.hsaco | grep -E 'vgpr_count|vgpr_spill|sgpr_count|private_segment_fixed|group_segment' | tr -d ' ' | tr '\n' ' ')"
python3 ../../src/tools/vj_strict_gate.py $o.hsaco | tail -1
