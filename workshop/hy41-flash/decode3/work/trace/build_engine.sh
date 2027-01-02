#!/bin/bash
# build_engine18.sh [mod] [engine] [dry] [replay]   merged prefill engine (whole, --split, --even) into /srv/dev-bulk/builds/hy41/prefill/engine_v18. CPU only.
# mod: all modules from source (modcheck.py), attention module 43c7bce1 with the new sites, sites_v1 = the old ones. Engine: --arm-list, --values, limits bound to their sources.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/decode3/w-wen; R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; O=$B/decode3/engine_trace1; V=$B/prefill/engine_v7
STATE=$O/replay-state DEC=$O/replay-state/dec BUDGET=100000; . $W/engine_args.sh; mkdir -p $O/mod $O/obj $O/dump-dry; [ $# -gt 0 ] || set -- mod engine dry replay
for step in "$@"; do case $step in
mod) $R/heavy.sh python3 -B $W/modcheck.py build $S $O/mod $B/decode3/modcache      # every module from the source of today, SOURCES.tsv says from which
  (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
  python3 -B $R/pq2/work/tools/modindex.py $O/mod > $O/index.txt;;
engine) python3 -B $W/modcheck.py check $S $O/mod      # no engine folder with a module that does not match its source
  $R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; rm -f $O/hy41_prefill_engine $O/replay
  $R/heavy.sh g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -DVJ_DECODE_CODE=\"$(python3 -B /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)\" -c $S/tools/hy41_prefill_engine.cpp -o $O/obj/hy41_prefill_engine.o
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do
    [ $O/obj/$f.o -nt $S/core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
  $R/light.sh g++ -o $O/hy41_prefill_engine $O/obj/*.o -lpthread -ldl; [ "$(grep -ca VJ_VA_SLIDE $O/hy41_prefill_engine)" -ge 1 ]
  $R/light.sh g++ -std=c++20 -O1 -w $I -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o
  g++ $O/obj/hy41_prefill_engine.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay
  (cd $O && sha256sum hy41_prefill_engine obj/hy41_prefill_engine.o mod/*.hsaco mod/SOURCES.tsv > SHA256SUMS.engine); git -C $S rev-parse HEAD > $O/COMMIT;;
dryarms) while read -r n m a; do echo "== dry $n $m $a"; engine_args $n $m $O/dump-dry $a; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}"; done <<< "${DRY:-$'64 arms --arm-list whole,sites_v1,savings,dense,latents,math64,all64\n64 arms --arm-list whole,sites_v1,tiles16,savings,values,dense\n128 arms --arm-list whole,sites_v1,tiles16,savings,values,dense\n64 code --all64\n64 de --all64\n64 tool --all64\n64 tool --dense\n64 tool --latents\n128 tool --dense'}";;
dry) for n in ${SIZES:-64 128}; do for m in code de tool arms speed; do for a in "" --split --arms --arms-without-split; do case $m$a in arms|arms--split|code--arms*|de--arms*|tool--arms*) continue;; esac; echo "== dry $n $m ${a:-whole}"; engine_args $n $m $O/dump-dry $a; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}"; done; done; done;;
replay) rm -rf $O/replay-state; export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1; k=1
  while read -r n m a; do echo "== replay $n $m ${a:-whole} slide $k"; engine_args $n $m $O/dump-dry $a; rc=0; SLIDE_K=$k $R/${LANE:-sim}.sh timeout 1500 $O/replay "${A[@]}" || rc=$?; echo "rc=$rc"; k=$((k + 42)); done <<< "${REPLAYS:-$'64 code\n64 de\n64 tool\n128 tool\n128 tool --split'}";;
second) I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O2 -w -DVJ_REPLAY_SECOND $I -DVJ_DECODE_CODE=\"$(python3 -B /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)\" -c $S/tools/hy41_prefill_engine.cpp -o $O/second.o      # test program: takes the way of the second set although the stand-in returns zeros
  g++ $O/second.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay2; rm $O/second.o
  export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1
  for m in de tool "tool --split"; do set -- $m; echo "== second 64 $m"; rm -rf $O/replay-state; engine_args 64 $1 $O/dump-dry ${2:-} --second-set; [ -n "${2:-}" ] || engine_args 64 $1 $O/dump-dry --second-set; rc=0; SLIDE_K=5 $R/${LANE:-sim}.sh timeout 1500 $O/replay2 "${A[@]}" || rc=$?; echo "rc=$rc"; done; break;;
esac; done; rm -rf $O/replay-state; echo "DONE $*"
