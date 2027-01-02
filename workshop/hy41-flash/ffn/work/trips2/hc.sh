# hc.sh NAME SRC FLAGS...  (needs cwd = worktree)
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
n=$1 s=$2; shift 2; D=/srv/dev-bulk/builds/hy41/ffn/trips2; cd ${TREE:-/srv/dev/projects/hy41-flash/ffn/trips}
hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "$@" -x hip $s -o $D/$n.b && clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco && rm $D/$n.b
echo "$n $(llvm-readelf --notes $D/$n.hsaco | grep -E 'vgpr_count|spill|private_seg' | tr -s ' ' | tr '\n' ' ')"
