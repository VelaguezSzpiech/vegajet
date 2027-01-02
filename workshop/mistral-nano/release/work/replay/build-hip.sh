set -eu
cd /srv/dev-bulk/builds/m5n/release/src
R=/srv/dev/opt/therock-7.12
L=$R/lib/llvm/bin
O=$PWD/../work/replay
export TMPDIR=$O
n=vj_m5n_gdp_replay
nice -n 15 "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I. -Iops/kernels/m5n -x hip "ops/kernels/m5n/$n.hip" -o "$O/$n.hsaco"
"$L/clang-offload-bundler" --type=o --unbundle --input="$O/$n.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$O/$n.co"
llvm-readelf-18 --notes --wide "$O/$n.co" |grep -E 'spill|vgpr_count|private_seg|group_seg|sgpr_count'
llvm-size-18 "$O/$n.co"
"$L/llvm-objdump" -d "$O/$n.co" > "$O/asm"
