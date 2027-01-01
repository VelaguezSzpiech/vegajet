#!/bin/bash
# hy41_krow_build.sh OUT   modules of @ktrips and @in16 (rocm 6.4.1), @gate1 and @rmq (therock 7.12: 6.4.1 spills scalars there) into OUT. Call through light.sh.
set -e; O=$1; mkdir -p $O; cd "$(dirname "$0")/.."; export TMPDIR=$O
one() { # NAME ROCM FLAGS...
  local n=$1 r=$2; shift 2
  ROCM_PATH=$r PATH=$r/bin:$r/llvm/bin:$PATH hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off "$@" -x hip ops/kernels/$n.hip -o $O/last.bundle
  $r/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/$n.hsaco; }
S="-mllvm -structurizecfg-skip-uniform-regions"
one vj_hy41_rkt /opt/rocm-6.4.1 $S; one vj_hy41_rmi /opt/rocm-6.4.1 $S; one vj_hy41_engram_gate1 /opt/rocm-6.4.1; one vj_hy41_rmq /srv/dev/opt/therock-7.12 -mllvm -disable-machine-licm $S
sha256sum $O/*.hsaco
python3 -B tools/hy41_hazard_check.py $O/vj_hy41_{rkt,rmi,engram_gate1,rmq}.hsaco | tail -1     # rules the compiler does not keep around assembler; the simulator cannot see them
