#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
run=(python3 snap/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir snap/build-gpu --kernarg-map host.map --abi-header snap/ops/kernels/vj_ds41_verify_attn_abi.hpp)
"${run[@]}" $(grep -v 'vj_vm_batch_ops.hsaco' gate.list)
"${run[@]}" --allow-flat snap/build-gpu/hsaco/vj_vm_batch_ops.hsaco
