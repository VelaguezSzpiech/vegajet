set -eu
src=$(realpath ../../../src)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" OMP_NUM_THREADS=1
for mod in ${*:-stage1 stage1_m stage1_quick stage2 overlap_m multi attn attn_down}; do
out=long20_vj_m5n_$mod
"$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" -DM5N_LONG_SWARM -DM5N_PACKED -I"$src/ops/kernels/m5n" -x hip "$src/ops/kernels/m5n/vj_m5n_$mod.hip" -o "$out.hsaco"
"$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out.co"
echo "$out"; size -A "$out.co" | grep .text
MIN=0 python3 -B ../../vgpr.py llvm-readelf-18 "$out.co"
done
