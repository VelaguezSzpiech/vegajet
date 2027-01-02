#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/direct7 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/direct7
mkdir -p "$O"
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
if [[ ${1:-} == hip ]]; then
 hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_RANK8 -x hip ops/kernels/vj_hy41_ffn_direct.hip -o $O/direct.bundle
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/direct.bundle --output=$O/direct.hsaco
 llvm-objdump -d $O/direct.hsaco >$O/direct.isa
 python3 -IB tools/vj_strict_gate.py $O/direct.hsaco
else
 g++ -std=c++20 -O2 -I. -w -DHY41_EMU -DVJ_HY_VGPR=48 -x c++ -c ops/kernels/vj_hy41_ffn_in.hip -o $O/in.o
 g++ -std=c++20 -O2 -I. -w -DHY41_EMU -DVJ_HY_RANK8 tests/test_hy41_ffn_direct.cpp $O/in.o -o $O/test
 export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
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
fi
