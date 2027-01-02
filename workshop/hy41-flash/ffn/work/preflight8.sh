#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/ffn/tp8
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1
[[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt && $O/hy41_ffn_tp -nt $O/cmake/generated/hsaco_gates.inc && $O/hy41_ffn_tp -nt tools/hy41_ffn_tp.cpp ]]
[[ $(tail -1 $O/host9.log) == 0 ]]
(cd $O/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
for name in kfd_memcpy_u32 vj_kfd_stamp_realtime; do grep -q "<$name>:" $O/mod/base.isa; done
cmp $O/mod/direct.hsaco $O/../direct7/direct.hsaco
cmp $O/mod/ffn_in.hsaco $O/../next/mod/ffn_in.hsaco
cmp $O/mod/pick_shared.hsaco $O/../next/join/mod/pick_shared.hsaco
python3 -IB ../work/loader_gate.py $O/mod
python3 -IB tools/vj_strict_gate.py $O/mod/{ffn_in,pick_shared,direct}.hsaco
python3 -IB proofs/hy41_ffn_pick_shared/rounding.py $O/mod/{direct,pick_shared}.isa
[[ $(grep -c 'whole bitwise equal' ../work/direct7-fixed.log) == 12 ]]
grep -E 'whole bitwise equal|real shared|^PASS' ../work/direct7-fixed.log
$O/hy41_ffn_tp $O/mod --dry
echo 'PASS TP3 alternating preflight'
