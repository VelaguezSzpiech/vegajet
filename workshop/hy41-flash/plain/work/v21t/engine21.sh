#!/bin/bash
# engine26.sh mod|engine|dry|replay ...   engine of branch hy41/split-bundle30 (way 26 on way 30, 3c52a8ff) in plain/engine_v21t. CPU only. Recipe of prefill/work/build_engine20.sh.
set -euo pipefail; W=/srv/dev/projects/hy41-flash/plain/work/v21t; P=/srv/dev/projects/hy41-flash/prefill/work; S=/srv/dev-bulk/builds/hy41/plain/v21t; R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; O=$B/plain/engine_v21t
STATE=$O/${RS:-replay-state} DEC=$O/${RS:-replay-state}/dec BUDGET=100000; . $W/engine_args21.sh; mkdir -p $O/mod $O/obj $O/dump-dry $O/modcache; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1
for step in "$@"; do case $step in
mod)  $R/light.sh python3 -B $W/modcheck21.py build $S $O/mod $O/modcache; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); python3 -B $R/pq2/work/tools/modindex.py $O/mod > $O/index.txt;;
engine) python3 -B $W/modcheck21.py check $S $O/mod; $R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; rm -f $O/hy41_prefill_engine $O/replay
  $R/heavy.sh timeout 900 g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -DVJ_DECODE_CODE=\"$(python3 -B $P/decode_stamp.py $S)\" -c $S/tools/hy41_prefill_engine.cpp -o $O/obj/hy41_prefill_engine.o
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do [ $O/obj/$f.o -nt $S/core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
  $R/light.sh g++ -o $O/hy41_prefill_engine $O/obj/*.o -lpthread -ldl; $R/light.sh g++ -std=c++20 -O1 -w $I -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o
  g++ $O/obj/hy41_prefill_engine.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay
  (cd $O && sha256sum hy41_prefill_engine obj/hy41_prefill_engine.o mod/*.hsaco mod/SOURCES.tsv > SHA256SUMS.engine); git -C $S rev-parse HEAD > $O/COMMIT;;
dry) while read -r n m a; do echo "== dry $n $m $a"; engine_args $n $m $O/dump-dry $a; rc=0; $R/light.sh timeout 300 ${ENG:-$O/hy41_prefill_engine} --dry "${A[@]}" || rc=$?; echo "rc=$rc"; done <<< "$DRY";;
replay) rm -rf $O/${RS:-replay-state}; export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1; k=${SLIDE0:-1}
  while read -r n m a; do echo "== replay $n $m $a slide $k"; engine_args $n $m $O/dump-dry $a; rc=0; SLIDE_K=$k $R/sim.sh timeout 1700 ${RP:-$O/replay} "${A[@]}" || rc=$?; echo "rc=$rc"; k=$((k + 42)); done <<< "$REPLAYS";;
esac; done; echo "DONE $*"
