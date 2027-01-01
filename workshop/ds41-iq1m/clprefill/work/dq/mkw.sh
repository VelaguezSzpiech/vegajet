#!/bin/bash
# mk.sh NAME FILE FLAGS...
cd "$(dirname "$0")"; n=$1; f=$2; shift 2; B=/opt/rocm-6.4.1/lib/llvm/bin
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I . -I wt -I wt/include "$@" -o o/$n.b $f 2>o/$n.err || { rm -f o/$n.hsaco; grep -m8 error o/$n.err; exit 1; }
$B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=o/$n.b --output=o/$n.hsaco --unbundle
$B/llvm-readelf --notes o/$n.hsaco | grep -E "vgpr_count|sgpr_count|spill|private_segment_f|\.name: +[a-z_0-9]*$" | tr -s ' \n' ' ' | sed 's/\.name/\n.name/g'; echo; $B/llvm-objdump -d o/$n.hsaco > o/$n.s
