#!/bin/bash
# build.sh [mod] [engine] [dry] [replay]   prefill engine with the relay exchange (branch hy41/decode3-relay) into /srv/dev-bulk/builds/hy41/decode3/relay. CPU only.
# mod: modules of engine_v16 byte for byte + vj_hy41_prefill_relay
set -euo pipefail
R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-relay; O=/srv/dev-bulk/builds/hy41/decode3/relay; V=/srv/dev-bulk/builds/hy41/prefill/engine_v16; mkdir -p $O/mod $O/obj $O/dump-dry
eng() { local n=$1; shift; A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod $O/mod --context 2048 --batch $n --decode-after 1); [ $n -le 32 ] || A+=(--allow-large-batch); A+=("$@"); }
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; G=$R/ref/work/golden; T1=$O/one.i32; T3=$O/three.i32; T7=$O/t127.i32
head -c 4 $G/code.i32 > $T1; head -c 12 $G/code.i32 > $T3; head -c 508 $R/prefill/work/tool130.i32 > $T7
LONG=$R/prefill/work/long768.i32
for step in "$@"; do case $step in
mod) (cd $V/mod && sha256sum -c --quiet <(awk '{print $1"  "$NF}' SHA256SUMS)); rm -f $O/mod/*; cp $V/mod/*.hsaco $V/mod/SOURCES.tsv $O/mod/; python3 -B $R/prefill/work/modcheck.py check $S $O/mod
  S=$S O=$O/mod $R/prefill/work/build.sh ops/kernels/vj_hy41_prefill_relay.hip; (cd $S && python3 -B tools/vj_strict_gate.py --max-vgpr 64 $O/mod/vj_hy41_prefill_relay.hsaco); python3 -B $R/split/work/prefill128/dppcheck.py $O/mod/vj_hy41_prefill_relay.s
  mkdir -p $O/isa; mv $O/mod/vj_hy41_prefill_relay.{s,notes,bundle} $O/isa/; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); python3 -B $R/pq2/work/tools/modindex.py $O/mod > $O/index.txt;;
engine) $R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; rm -f $O/hy41_prefill_engine $O/replay
  $R/heavy.sh g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -c $S/tools/hy41_prefill_engine.cpp -o $O/obj/hy41_prefill_engine.o
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $R/light.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
  $R/light.sh g++ -o $O/hy41_prefill_engine $O/obj/*.o -lpthread -ldl; $R/light.sh g++ -std=c++20 -O1 -w $I -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o
  g++ $O/obj/hy41_prefill_engine.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay
  (cd $O && sha256sum hy41_prefill_engine obj/hy41_prefill_engine.o mod/*.hsaco > SHA256SUMS.engine); git -C $S rev-parse HEAD > $O/COMMIT;;
dry) . $R/decode3/work/relay/args.sh; relay_args $O/mod; echo "== dry the run itself"; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}" | tail -n 2
  for n in 32 64 128; do for a in --with-relay --relay "--arm-list whole,relay"; do for f in $T1 $T7 $LONG; do [ $n != 32 ] || [ $f != $LONG ] || continue; echo "== dry $n $a $(basename $f)"; eng $n $a --repeat 2 --case t:$f; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}" | tail -n 1; done; done; done;;
replay) export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1 VJ_REPLAY_KERNELS=1; k=9; . $R/decode3/work/relay/args.sh
  play() { echo "== replay $1 slide $k"; rc=0; SLIDE_K=$k $R/sim.sh timeout 1500 $O/replay "${A[@]}" || rc=$?; echo "rc=$rc"; k=$((k + 42)); }
  relay_args $O/mod; play "the run itself"
  for x in "64 --relay $LONG" "64 --relay $T1" "64 --relay $T3" "64 --relay $T7" "32 --relay $T1" "128 --relay $T7" "32 --with-relay $T3" "128 --with-relay $T7"; do set -- $x; eng $1 $2 --repeat 2 --case long:$3; play "$1 $2 $(basename $3)"; done
  eng 64 --arm-list whole,relay --repeat 2 --case long:$T7; play "64 --arm-list whole,relay"
  eng 64 --relay --repeat 1 --case long:$T1; export VJ_REPLAY_WRONG_BOX=1; play "CONTROL wrong box, must end with rc=3"; unset VJ_REPLAY_WRONG_BOX;;
esac; done; echo "DONE $*"
