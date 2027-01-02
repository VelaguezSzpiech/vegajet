#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
R=$PWD/../repo
export PATH=/srv/dev/opt/therock-7.12/llvm/bin:$PATH
mkdir -p tmp
exec 9<../locks/compile_1.lock
flock 9
CXX=(nice -n15 g++ -std=c++17 -Iwork -Iwork/include -I$R/build-gpu/generated -I$R)
"${CXX[@]}" -DVEGAJET_VULKAN=0 -fopenmp -fsyntax-only work/core/{fast_prefill_engine,vm_engine,kfd_runtime}.cpp
echo 'host syntax PASS'
"${CXX[@]}" -O2 -ffp-contract=off -I$R/tests work/tests/test_w78_moe_turbo.cpp -o tmp/oracle
"${CXX[@]}" -O2 -ffp-contract=off $R/tests/test_ds41_prefill_m256_oracle.cpp -o tmp/legacy
flock -u 9
unset VJ_DS41_PREFILL_TURBO VJ_DS41_TURBO_MOE
tmp/oracle 0
VJ_DS41_PREFILL_TURBO=1 tmp/oracle 1
VJ_DS41_PREFILL_TURBO=1 VJ_DS41_TURBO_MOE=0 tmp/oracle 0
echo 'env switches PASS'
nice -n15 tmp/legacy
nice -n15 stdbuf -oL tmp/oracle
git -C work diff --check
git -C work diff --binary >prefill_moe_turbo.patch
git -C "$R" apply --check "$PWD/prefill_moe_turbo.patch"
echo 'git apply --check PASS'
(cd work && bash "$R/tools/privacy_audit.sh")
