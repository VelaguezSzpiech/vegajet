#!/bin/bash
set -eu
cd src
n=vj_ds41_verify_wob_ar_v6
k=ops/kernels
f=../hsaco/$n.hsaco
python3 tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --no-atomics --gate-bin-dir ../build --kernarg-map $k/$n.kernargs --src $k/$n.hpp --src $k/vj_ds41_verify_ar_post_v5.hip --src $k/vj_ds41_verify_ar_post_v5.hpp --src $k/$n.hip $f
python3 tools/vj_strict_gate.py --audit $f
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx906 $f > ../isa
if grep 's_bfe_i64' ../isa; then exit 1; fi
