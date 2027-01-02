#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
D=$PWD/block4; S=$PWD/../src; C=/opt/rocm-6.4.1
mkdir -p $D/{obj,mod}
./gen.sh
nice -n19 g++ -std=c++17 -O3 -DNDEBUG -Igen -I$S -I$S/include -c $S/core/hsaco_gate.cpp -o $D/obj/hsaco_gate.cpp.o
for k in 16 8; do
 n=vj_ds41_tile_gu_q1_0_split4_k$k
 nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -DVJ_TG_TYPE=41 -DVJ_TG_OP=0 -DVJ_TG_K=$k -Dsplit_gu=$n $D/split.hip -o $D/$n.b
 $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/mod/$n.hsaco --unbundle
 python3 $S/tools/vj_strict_gate.py --max-vgpr 64 --src $D/split.hip $D/mod/$n.hsaco | tail -1
done
python3 $D/objects.py
