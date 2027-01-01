#!/bin/bash
set -eu
cd "$(dirname "$0")/src"
export TMPDIR="$PWD/../tmp"
cxx=(nice -n 15 clang++ -std=c++17 -I. -Iinclude -O2 -pthread -ffunction-sections -fdata-sections)
"${cxx[@]}" -fsyntax-only core/vm_engine.cpp
objs=()
for file in vm_ds41_dispatch vm_ds41_engram_host vj_engram_iouring vj_engram_t0_prefetch vj_engram_prefill_cache engram_hash; do
  "${cxx[@]}" -c core/$file.cpp -o ../tmp/$file.o
  objs+=(../tmp/$file.o)
done
for test in test_vj_ds41_engram test_ds41_engram_async_split; do
  "${cxx[@]}" -Wl,--gc-sections tests/$test.cpp "${objs[@]}" -o ../$test
  timeout 30 ../$test
done
"${cxx[@]}" -Wl,--gc-sections ../bench.cpp "${objs[@]}" -o ../bench
timeout 30 ../bench > ../bench.log
head -20 ../bench.log
bash tools/privacy_audit.sh
git diff --check
git diff > ../lane.patch
git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/../lane.patch"
sha256sum ../lane.patch
