#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp
bash build.sh > logs/build
gate=/srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py
for f in tmp/*.elf; do
  cp "$f" hsaco/$(basename "$f" .elf).hsaco
done
python3 "$gate" --max-vgpr 40 hsaco/*.hsaco | tee logs/gate
python3 "$gate" --max-vgpr 40 --max-lds 12288 --kernarg-map work/ops/kernels/vj_ds41_verify_sol_v2.abi --src work/ops/kernels/vj_ds41_verify_dense_pair.hip hsaco/*.hsaco >logs/abi
python3 "$gate" --max-vgpr 40 --audit hsaco/*.hsaco >logs/audit
for f in hsaco/*.hsaco; do ../repo/build-gpu/vj_isa_scan "$f"; done >logs/scan
python3 -B distance.py | tee logs/distance
python3 banks.py | tee logs/banks
nice -n15 clang++ -Iwork -O3 -std=c++20 -ffp-contract=off work/tests/test_ds41_verify_dense_pair_cpu.cpp -o tmp/oracle
nice -n15 tmp/oracle | tee logs/oracle
nice -n15 clang++ -std=c++17 -DVEGAJET_VULKAN=0 -I../repo/build-gpu/generated -Iwork -Iwork/include -fsyntax-only work/core/{ds41_dispatch_hot,vm_engine}.cpp >logs/host 2>&1
git -C work diff --cached --check
git -C work diff --cached > lane.patch
git -C ../repo apply --check "$PWD/lane.patch"
(cd work && bash tools/privacy_audit.sh) >logs/privacy 2>&1
(cd hsaco && sha256sum *.hsaco > SHA256SUMS && sha256sum -c SHA256SUMS)
echo PASS
