#!/bin/bash
# merged_release.sh build | replay N LOG   the release engine of this tree (way 26, or WAY=30) against its stand-in, to hold the merged program's prefill launches against it. CPU only.
set -eu; R=/srv/dev/projects/hy41-flash; S=$R/prefill/src-draft; M=/srv/dev-bulk/builds/hy41/prefill/merged; V=/srv/dev-bulk/builds/hy41/prefill/order; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; export TMPDIR=$M/tmp
case $1 in
build) cd $S; $R/heavy.sh cmake -S . -B $M/cmake -DVEGAJET_CPU_ONLY=ON | tail -1; I="-I. -I$M/cmake/generated -Iinclude -I/usr/include/libdrm"; F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w $I"
  $R/heavy.sh $F "-DVJ_DECODE_CODE=\"$(python3 -B $R/prefill/work/decode_stamp.py $S)\"" -c tools/hy41_prefill_engine.cpp -o $M/release.o; $R/heavy.sh $F -c tests/hy41_prefill_replay_kfd.cpp -o $M/release_kfd.o; $R/heavy.sh $F -c tests/hy41_replay_kfd.cpp -o $V/kfd.o
  for f in hsaco_gate hsaco_bundle gpu_select host_preflight vram_planner; do $R/heavy.sh $F -c core/$f.cpp -o $M/$f.o; done
  g++ $M/{release,release_kfd,hsaco_gate,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o $V/grid_planner.o /srv/dev-bulk/builds/hy41/prefill/lists/after/gguf.o -lpthread -ldl -o $M/release_replay; sed -i 's|\$L/kfd.o|$O/kfd.o|' $V/link.sh; bash $V/link.sh;;
replay) export CWSR=20930560 MODINDEX=$M/index_rel.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1 SLIDE_K=66 LAUNCH_RAW=$M/tmp/rel
  $R/heavy.sh timeout 1500 $M/release_replay --model $W-00001-of-00002.gguf --table $W-00002-of-00002.gguf --mod $M/rmod --context 2048 --batch 64 --allow-large-batch $([ "${WAY:-26}" = 30 ] && echo --attsmall || echo --bundle) --cache-hash --decode-after 1 --case t:$M/long$2.i32 > $3 2>&1; echo "rc=$?" >> $3;;
esac
