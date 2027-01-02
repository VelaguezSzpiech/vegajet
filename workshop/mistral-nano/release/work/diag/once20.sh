set -eu
src=$(realpath ../../src)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" OMP_NUM_THREADS=1
out=long20_vj_m5n_once20
"$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE20 -I"$src/ops/kernels/m5n" -x hip "$src/ops/kernels/m5n/vj_m5n_once20.hip" -o "$out.hsaco"
"$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out.co"
size -A "$out.co" | grep .text
llvm-readelf-18 --notes --wide "$out.co" | grep -E 'spill_count|vgpr_count|sgpr_count|private_segment|group_segment|kernarg_segment_size'
