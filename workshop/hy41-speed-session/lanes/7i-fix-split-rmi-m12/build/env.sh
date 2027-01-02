export LANE=$PWD OUT=$PWD/build TMPDIR=$PWD/build TMP=$PWD/build TEMP=$PWD/build HOME=$PWD/build XDG_CACHE_HOME=$PWD/build GIT_CONFIG_NOSYSTEM=1 PYTHONDONTWRITEBYTECODE=1 HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906 AMDGPU_TARGETS=gfx906
cd source
compile() {
 local name=vj_hy41_$1 f=$OUT/$2/vj_hy41_$1 src=vj_hy41_$1; shift 2
 if [[ $name == vj_hy41_split_first2_walk4 ]]; then src=vj_hy41_split_first_walk; set -- -DVJ_HY_WALK_N=4u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=84 -DVJ_HY_NAME=$name "$@"; fi
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++17 -I. "$@" -x hip ops/kernels/$src.hip -o $f.bundle || return 1
 /opt/rocm/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$f.bundle --output=$f.hsaco || return 1
 llvm-objdump-18 --mcpu=gfx906 -d $f.hsaco > $f.isa && llvm-readelf-18 -n -S -s $f.hsaco > $f.meta
}
