#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
[[ $(git -C ../repo rev-parse HEAD) == ead8ab7570b8cf3bab8444f1b542f80d1b1a4b79 ]]
git -C work diff --check
git -C work diff | cmp - lane.patch
git -C ../repo apply --check "$PWD/lane.patch"
echo 'patch clean against ead8ab7'
python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --gate-bin-dir ../repo/build-gpu --src work/ops/kernels/vj_ds41_verify_pmc_gu.hiph --src work/ops/kernels/vj_ds41_verify_pmc_down.hiph --kernarg-map work/ops/kernels/vj_ds41_verify_pmc.abi hsaco/*.hsaco
python3 ../repo/tools/vj_strict_gate.py --audit --require-audit-pass hsaco/*.hsaco
for f in hsaco/*.hsaco; do
 echo "$f"; /opt/rocm/llvm/bin/llvm-readelf -n "$f" | grep -B2 -E 'hidden_block_count_x|spill_count'; /opt/rocm/llvm/bin/llvm-readelf -SW "$f" | grep ' .text '
done
nice -n 15 clang++ -O2 -std=c++20 -ffp-contract=off -Iwork oracle.cpp -o oracle
./oracle
nice -n 15 clang++ -O2 -std=c++20 -ffp-contract=off -Iwork -DCORRUPT oracle.cpp -o corrupt
if ./corrupt; then exit 1; else [[ $? == 1 ]]; echo 'negative control detected'; fi
nice -n 15 clang++ -O2 -std=c++20 -Iwork work/tests/test_ds41_verify_pmc_kill_cpu.cpp ../repo/build-gpu/libvegajet_core.a -Wl,--gc-sections -o killcpu
./killcpu
(cd work && bash tools/privacy_audit.sh)
sha256sum lane.patch hsaco/*.hsaco > SHA256SUMS
sha256sum -c SHA256SUMS
