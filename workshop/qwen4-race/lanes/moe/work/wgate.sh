set -e
export TMPDIR=$PWD/tmp
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12; m=$1; shift
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I../src -Wno-unused-value -x hip "$@" --genco $m.hip -o $O/$m.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$m.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$m.co
(cd ../src; VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/$m.co) > $m.gate
