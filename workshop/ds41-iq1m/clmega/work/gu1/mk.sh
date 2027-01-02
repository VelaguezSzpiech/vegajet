#!/bin/bash
# mk.sh NAME [flags]  dr1.hip -> NAME.hsaco
cd "$(dirname "$0")"; n=$1; f=${SRC:-gu1}; shift; S=../../src
taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I $S -I $S/include -I . "$@" -o $n.b $f.hip 2>$n.err || { grep -m5 error $n.err; exit 1; }
B=/opt/rocm-6.4.1/lib/llvm/bin; $B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle
$B/llvm-readelf --notes $n.hsaco | grep -E "vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; echo; $B/llvm-objdump -d $n.hsaco > $n.s; awk '{print $1}' $n.s | sort | uniq -c | sort -rn | head -${TOP:-14} | tr -s ' \n' ' '; echo
