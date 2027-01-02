#!/bin/bash
# rm-probe.sh   build the probe of w3 (kernel table must know the new names), then simulate: window layer 30, sparse layer 1. Logs work/rmk/sim-LAYER-POS.log
set -eu; W=/srv/dev-bulk/builds/hy41/draft2; O=$W/rmk; G=$O/cmake/generated; D=/srv/dev/projects/hy41-flash; cd $W/w2; mkdir -p $O/obj $O/cmake $O/tmp $D/draft2/work/rmk; export TMPDIR=$O/tmp
I="-I. -I$G -Iinclude -I/usr/include/libdrm"; P="--param ggc-min-expand=5 --param ggc-min-heapsize=16384"; F="gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner"
$D/light.sh timeout 110 cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON > $O/cmake.log 2>&1; touch $G/hsaco_gates.inc
for f in $F; do $D/light.sh timeout 400 g++ $P -std=c++20 -O1 -w $I -c core/$f.cpp -o $O/obj/$f.o; done
$D/light.sh timeout 400 g++ $P -std=c++20 -O1 -w -ffp-contract=off $I tools/hy41_rm_probe.cpp $(for f in $F; do echo $O/obj/$f.o; done) -lpthread -ldl -o $O/hy41_rm_probe
cp $W/eng/mod/{vj_kfd_base,vj_hy41_beside,vj_hy41_lin,vj_hy41_q8s_attn}.hsaco $O/mod/; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
cd $D/draft2/work/rmk; export RMK=1 HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4
for c in "30 14" "1 14" "30 1200" "1 1200" "1 1021"; do set -- $c
  LAYER=$1 POS=$2 SUMMARY=$PWD/sim-$1-$2.json $D/sim.sh timeout 1500 /srv/dev/projects/irongate/sim/forecast $O/hy41_rm_probe $O/mod > sim-$1-$2.log 2>&1 && r=0 || r=$?; echo "layer $1 pos $2 rc=$r $(grep -c 'BITS EQUAL' sim-$1-$2.log) of 4 equal, $(grep -c DIFFERENT sim-$1-$2.log) different"
done
