#!/bin/bash
# dengine.sh [build] [dry] [replay]   engine of the worktree with the joined products, recipe of prefill/work/build_engine15.sh, own folder. No card.
set -euo pipefail; S=/srv/dev-bulk/builds/hy41/split9/pw; R=/srv/dev/projects/hy41-flash; P=$R/prefill/work; V=/srv/dev-bulk/builds/hy41/prefill/engine_v15; O=/srv/dev-bulk/builds/hy41/split9/p128/eng; mkdir -p $O/mod $O/obj $O/dump-dry; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1
STATE=$O/replay-state BUDGET=100000; . $P/engine_args15.sh; args() { engine_args "$@"; for i in "${!A[@]}"; do [ "${A[$i]}" != $V/mod ] || A[$i]=$O/mod; done; }
(cd $O/mod 2>/dev/null && echo "commit $(git -C $S rev-parse --short HEAD)" && sha256sum vj_hy41_prefill_{vals,dense,gemm,attn}.hsaco | cut -c1-16,65-) || true
for step in "$@"; do case $step in
build) cp -f $V/mod/* $O/mod/; cp -f $O/../dense/vj_hy41_prefill_vals.hsaco $O/mod/; printf 'vj_hy41_prefill_vals\t%s\t%s\n' $(python3 $O/../dense/vmod.py $O/tmp.hsaco | tail -1) $(sha256sum $O/mod/vj_hy41_prefill_vals.hsaco | cut -d' ' -f1) >> $O/mod/SOURCES.tsv; cmp $O/tmp.hsaco $O/mod/vj_hy41_prefill_vals.hsaco && echo 'module repeats byte by byte'
  (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); python3 $R/pq2/work/tools/modindex.py $O/mod > $O/index.txt
  $R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"
  $R/heavy.sh timeout 900 g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -c $S/tools/hy41_prefill_engine.cpp -o $O/obj/hy41_prefill_engine.o
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $R/light.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
  $R/light.sh g++ -o $O/hy41_prefill_engine $O/obj/*.o -lpthread -ldl; $R/light.sh g++ -std=c++20 -O1 -w $I -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o
  g++ $O/obj/hy41_prefill_engine.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay; echo built;;
dry) for n in 64 128 256; do for a in "arms --arm-list whole,sites_v1,savings,tiles16,values,dense,latents" "tool --latents" "de --latents" "tool --dense"; do set -- $a; echo "== dry $n $a"; args $n $1 $O/dump-dry ${@:2}; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}" 2>&1 | grep -E "DRY PASS|FATAL|REFUSED|LIMITS|arena|scratch" | cut -c1-420 || true; done; done;;
replay) export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1; k=1; while read -r n m a; do echo "== replay $n $m $a slide $k"; rm -rf $O/replay-state; args $n $m $O/dump-dry $a; rc=0; SLIDE_K=$k $R/heavy.sh timeout 1500 $O/replay "${A[@]}" || rc=$?; echo "rc=$rc"; k=$((k+42)); done <<< ${RUNS:-$'64 arms --arm-list whole,dense\n128 arms --arm-list whole,dense\n64 de --dense\n128 tool --dense'};;
esac; done
