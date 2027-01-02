#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD
git -C src show HEAD:ops/kernels/vj_ds41_verify_csa_attn_m.hiph > reference.hiph
for t in attn_pipeline macro_chain6 macro_fuse; do
 nice -n 15 clang++ -O2 -ffp-contract=off -std=c++17 -pthread -I. -Isrc -Isrc/include -Isrc/ops/kernels src/tests/test_ds41_verify_${t}_cpu.cpp -o "cpu_$t"
 nice -n 15 "./cpu_$t"
done
(cd src && bash tools/privacy_audit.sh)
git -C src diff --check
git -C src diff > lane.patch
git -C ../repo apply --check "$PWD/lane.patch"
echo "patch check passed $(git -C ../repo rev-parse HEAD)"
