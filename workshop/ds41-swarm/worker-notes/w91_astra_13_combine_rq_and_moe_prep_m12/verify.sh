#!/bin/bash
set -eu
export TMPDIR=$PWD
cd src
for t in verify_combine_rq verify_moe_prep verify_mega_fuse flat_fuse; do
  clang++ -std=c++17 -O2 -ffp-contract=off -I. -Iinclude tests/test_ds41_${t}_cpu.cpp -o ../$t
  ../$t
done
clang++ -std=c++17 -I. -Iinclude -fsyntax-only core/ds41_dispatch_hot.cpp core/vm_engine.cpp
echo 'host syntax PASS'
bash tools/privacy_audit.sh
git diff --check
git apply --check --cached ../lane.patch
echo "patch PASS on $(git rev-parse HEAD)"
