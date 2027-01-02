#!/bin/bash
set -euo pipefail
D=/srv/dev-bulk/builds/hy41/astra/down
M=$D/../../draft2/eng19/mod
export TMPDIR=$D
python3 -B down_map.py
cd ../src
cmake -S . -B $D/cmake -DVEGAJET_CPU_ONLY=ON
cmake --build $D/cmake --target vj_hsaco_gate -j1
files=($D/dp768_[rjf]*.hsaco)
[[ ${#files[@]} == 9 ]]
$D/cmake/vj_hsaco_gate "${files[@]}"
for check in hazard barrier sim_isa; do python3 -B tools/hy41_${check}_check.py "${files[@]}";done
for f in "${files[@]}"; do n=${f##*/};n=${n%.hsaco};k=vj_hy41_down_sl_${n##*_};python3 -B tools/hy41_fp_check.py $f:vj_hy41_$n $M/$k.hsaco:$k;done
echo 'PASS 9'
