#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD
bash build.sh pmc_gu12 pmc_down12 macro_router
for k in pmc_gu12 pmc_down12 macro_router; do
 f=hsaco/vj_ds41_verify_$k.hsaco
 abi=pmc; if [[ $k == macro_router ]]; then abi=macro; fi
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16099 --kernarg-map ops/kernels/vj_ds41_verify_$abi.abi "$f"
 /opt/rocm/llvm/bin/llvm-readelf -n "$f" > "$k.notes"
 grep -A3 '\.args:' "$k.notes"
 grep -E '\.(name|[vs]gpr_spill_count|private_segment_fixed_size):' "$k.notes"
 if grep -E 'flat_|bfe_[iu]64|scratch_' "$k.isa"; then exit 1; fi
 size -A "$f" | awk '$1==".text"{if ($2<=16384) ok=1} END{exit !ok}'
done
sha256sum hsaco/*.hsaco > SHA256SUMS
clang++ -std=c++20 -O2 -ffp-contract=off -ffunction-sections -Wl,--gc-sections -I. -Iinclude oracle.cpp -o oracle
./oracle
git diff --check
git diff -- ops/kernels >lane.patch
git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"
TMPDIR=$PWD/.git bash tools/privacy_audit.sh
