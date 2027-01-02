#!/bin/bash
# mk.sh NAME [flags]   SRC=d6 -> NAME.hsaco
cd "$(dirname "$0")"; n=$1; f=${SRC:-d6}; shift; S=../../src
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I $S -I $S/include -I . "$@" -o $n.b $f.hip 2>$n.err || { grep -m8 -A3 error $n.err; exit 1; }
B=/opt/rocm-6.4.1/lib/llvm/bin; $B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle; rm -f $n.b
$B/llvm-readelf --notes $n.hsaco | grep -E "vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; $B/llvm-objdump -d $n.hsaco > $n.s; awk '/^\t/{print $1}' $n.s | sort | uniq -c | sort -rn | head -${TOP:-12} | tr -s ' \n' ' '; $B/llvm-readelf -s $n.hsaco | grep FUNC
