#!/bin/bash
# mk.sh NAME [flags]: ../../src/ops/kernels/${SRC:-vj_ds41_iq1m_csa_quad}.hip -> NAME.hsaco
cd "$(dirname "$0")"; n=$1; shift; S=../../src; B=/opt/rocm-6.4.1/lib/llvm/bin
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I $S -I $S/include "$@" -o $n.b $S/ops/kernels/${SRC:-vj_ds41_iq1m_csa_quad}.hip 2>$n.err || { grep -m9 -A3 error $n.err; exit 1; }
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle; rm $n.b
$B/llvm-readelf --notes $n.hsaco | grep -E "vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; echo $(( 0x$($B/llvm-readelf -S $n.hsaco | awk '/ .text/{print $6; exit}') )) text
$B/llvm-objdump -d $n.hsaco > $n.s; awk '{print $1}' $n.s | sort | uniq -c | sort -rn | head -${TOP:-14} | tr -s ' \n' ' '; echo
