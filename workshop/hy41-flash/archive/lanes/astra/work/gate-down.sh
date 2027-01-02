#!/bin/bash
set -eu
D=/srv/dev-bulk/builds/hy41/astra/down
M=$D/../../draft2/eng18/mod
export TMPDIR=$D
cd ../src
cmake -S . -B $D/cmake -DVEGAJET_CPU_ONLY=ON
cmake --build $D/cmake --target vj_hsaco_gate -j1
$D/cmake/vj_hsaco_gate $D/dp*.hsaco
python3 -B tools/hy41_hazard_check.py $D/dp*.hsaco
python3 -B tools/hy41_sim_isa_check.py $D/dp*.hsaco
for f in $D/dp*.hsaco; do n=${f##*/}; n=${n%.hsaco}; k=vj_hy41_down_sl_${n##*_}; python3 -B tools/hy41_fp_check.py $f:vj_hy41_$n $M/$k.hsaco:$k;done
