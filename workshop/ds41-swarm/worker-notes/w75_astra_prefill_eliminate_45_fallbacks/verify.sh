#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp OMP_NUM_THREADS=2
mkdir -p tmp
pack=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
# Only host C++; the copied archives provide unchanged dependencies.
bash build.sh capture.cpp -o before
bash run.sh before >before.hist
bash build.sh -c snap/core/vm_engine.cpp snap/core/vm_lower_ds41.cpp
bash build.sh -O2 -c snap/models/ds41_pack_binder.cpp
objs=(vm_engine.o vm_lower_ds41.o ds41_pack_binder.o)
bash build.sh capture.cpp "${objs[@]}" -o final
CHECK_WIDE=1 bash run.sh final >final.hist
cp final.tsv after.tsv
python3 tag.py
for phase in before after; do
  extra=()
  if [[ $phase == after ]]; then extra=(vm_lower_ds41.o ds41_pack_binder.o); fi
  bash build.sh "${phase}_trace.cpp" capture.cpp "${extra[@]}" -o tagged_$phase
  bash run.sh tagged_$phase >tagged_$phase.hist
  cmp $phase.tsv tagged_$phase.tsv
done
paste after.tsv <(grep '^owner ' tagged_after.log) |awk '{print $2"="$14}' |sort -u >host.map
bash gate.sh >strict.log 2>&1
python3 -B audit.py
for test in test_ds41_prefill_trunk test_ds41_pack_binder test_ds41_prefill_safety; do
  bash build.sh -O3 snap/tests/$test.cpp "${objs[@]}" -o $test
  args=(); if [[ $test != test_ds41_prefill_trunk ]]; then args=("$pack"); fi
  nice -n 15 ./$test "${args[@]}" >$test.log 2>&1
  echo "$test PASS"
done
(cd snap && bash tools/privacy_audit.sh) >privacy.log
