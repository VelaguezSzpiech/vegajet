#!/bin/bash
# mk.sh NAME : tidy/ops/kernels/${K:-vj_ds41_iq1m_idx_scan}.hip -> csa/NAME.hsaco, sizes, wait states
cd "$(dirname "$0")"; n=$1; S=../tidy; B=/opt/rocm-6.4.1/lib/llvm/bin; export TMPDIR=$PWD/../tmp
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -ffp-contract=off -I $S -I $S/include -o $n.b $S/ops/kernels/${K:-vj_ds41_iq1m_idx_scan}.hip 2>$n.err || { grep -m9 -A4 error $n.err; exit 1; }
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle; rm $n.b
$B/llvm-readelf --notes $n.hsaco | grep -E "\.name: +vj|vgpr_count|vgpr_spill|group_segment_f|private_segment_f" | grep -v "name:.*\.kd" | tr -s ' \n' ' '; echo
$B/llvm-objdump -d --mcpu=gfx906 $n.hsaco > $n.s; python3 -I ../csa/hazard.py $n.s
python3 ../tidy/tests/address_halves_check.py $n.s && python3 inflight.py $n.s | tail -1
