#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/early10 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/early10 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p $O/ops/kernels
for f in vj_hy41_q8_row1.hip vj_hy41_q8_abi.hpp; do git show 3f659226:ops/kernels/$f >$O/ops/kernels/$f; done
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
F="-O3 -I$O -I. -DVJ_HY_VGPR=48"
E='-DVJ_HY_NAME=vj_hy41_ffn_early -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1'
hipcc --genco --offload-arch=gfx906 -fuse-cuid=none -std=c++17 $F $E -x hip ops/kernels/vj_hy41_ffn_in.hip -o $O/early.bundle
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/early.bundle --output=$O/early.hsaco
llvm-objdump -d $O/early.hsaco >$O/early.isa
python3 -IB tools/vj_strict_gate.py $O/early.hsaco
python3 -IB proofs/hy41_ffn_pick_shared/rounding.py $O/early.isa
F="$F -O2 -std=c++20 -w -DHY41_EMU"
g++ $F -x c++ -c ops/kernels/vj_hy41_ffn_in.hip -o $O/in.o
g++ $F $E -x c++ -c ops/kernels/vj_hy41_ffn_in.hip -o $O/early.o
g++ $F -DHY41_TEST_EARLY -DVJ_HY_RANK8 tests/test_hy41_ffn_direct.cpp $O/in.o $O/early.o -o $O/test
nice -n 19 ionice -c3 python3 -IB - <<'PY' | $O/test
import sys
sys.path.insert(0,'../../math/work')
import gg
for name in ('ffn_gate_inp.weight','exp_probs_b.bias','ffn_routed_down.weight','ffn_gate_shexp.weight','ffn_up_shexp.weight'):
 n='blk.30.'+name
 dims,fmt,off,sz=gg.T[n]
 assert fmt==('F32' if name in ('ffn_gate_inp.weight','exp_probs_b.bias') else 'Q8_0')
 sys.stdout.buffer.write(gg.read(off,sz))
PY
