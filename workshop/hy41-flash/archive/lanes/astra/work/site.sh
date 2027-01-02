#!/bin/bash
set -eu
W=$PWD; D=/srv/dev-bulk/builds/hy41/astra; R=$(realpath ../..); export TMPDIR=$D OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1 SIMT=1
T=/srv/dev/opt/therock-7.12; export ROCM_PATH=$T PATH=$T/bin:$T/lib/llvm/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
B=$D/../draft2/eng17/mod/site4_send64_mix.hsaco
cd ../src
mods=;names=
for spec;do
 n=${spec%%:*}; FLAGS=${spec#*:}
 "$R/light.sh" "$T/bin/hipcc" --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_DUO_MIX -DVJ_HY_FRONT $FLAGS -x hip ops/kernels/vj_hy41_site_duo.hip -o $D/$n.b
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco
 echo "$n"; llvm-readelf --notes $D/$n.hsaco | grep -E 'vgpr_count|spill|private_seg'; llvm-objdump -d $D/$n.hsaco >$D/$n.isa
 mods=${mods:+$mods,}$D/$n.hsaco; names="$names $n"
done
"$R/sim.sh" timeout 480 python3 -B tools/hy41_site_mix_sim.py $B "$mods" ${QUICK-quick}
cd "$W"
"$R/sim.sh" timeout 480 python3 -B site_time.py $names
