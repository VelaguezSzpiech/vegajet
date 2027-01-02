#!/bin/bash
cd "$(dirname "$0")"; n=$1; f=$2; shift 2; S=../../src; B=/opt/rocm-6.4.1/lib/llvm/bin
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I $S -I $S/include -I ../r64 "$@" -o $n.b $f 2>$n.err || { rm -f $n.hsaco; grep -m8 error $n.err; exit 1; }
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle
$B/llvm-readelf --notes $n.hsaco | grep -E "vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f|\.name: +[a-z_0-9]*$" | tr -s ' \n' ' '; echo; $B/llvm-objdump -d $n.hsaco > $n.s
