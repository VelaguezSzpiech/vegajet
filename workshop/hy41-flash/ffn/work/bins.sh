#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/next/bins
mkdir -p $O
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
F='-I. -DVJ_HY_VGPR=48 -DVJ_HY_RANK8 -DVJ_HY_ROUTER_FIRST=1'
E='-DVJ_HY_BINS -DVJ_HY_NAME=vj_hy41_ffn_bins'
s=ops/kernels/vj_hy41_ffn_in.hip
hipcc --genco --offload-arch=gfx906 -fuse-cuid=none -std=c++17 -O3 $F $E -x hip $s -o $O/b.bundle
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/b.bundle --output=$O/b.hsaco
llvm-objdump -d $O/b.hsaco >$O/b.isa
python3 -IB tools/vj_strict_gate.py $O/b.hsaco
python3 -IB proofs/hy41_ffn_pick_shared/rounding.py $O/b.isa
F="$F -O2 -std=c++20 -w -DHY41_EMU"
g++ $F $E -x c++ -c $s -o $O/b.o
g++ $F -x c++ -c $s -o $O/control.o
g++ $F -DHY41_TEST_EARLY -Dvj_hy41_ffn_early=vj_hy41_ffn_bins tests/test_hy41_ffn_direct.cpp $O/control.o $O/b.o -o $O/test
nice -n 19 ionice -c3 python3 -IB - <<'PY' | $O/test
import sys
sys.path.insert(0,'../../math/work')
import gg
for name in ('ffn_gate_inp.weight','exp_probs_b.bias','ffn_routed_down.weight','ffn_gate_shexp.weight','ffn_up_shexp.weight'):
 dims,fmt,off,sz=gg.T['blk.30.'+name]
 assert fmt==('F32' if name in ('ffn_gate_inp.weight','exp_probs_b.bias') else 'Q8_0')
 sys.stdout.buffer.write(gg.read(off,sz))
PY
