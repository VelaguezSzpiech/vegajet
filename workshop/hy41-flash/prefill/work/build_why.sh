#!/bin/bash
# build_why.sh [engine] [dry] [replay]   engine with --explain into engine_why; modules byte for byte those of engine_v8. CPU only.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src); R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/prefill; V=$B/engine_v8; O=$B/engine_why; . $W/engine_args8.sh
mkdir -p $O/mod $O/dump-dry; cp $V/mod/* $O/mod/; cp $V/index.txt $O/; I="-I$S -I$V/cmake/generated -I$S/include -I/usr/include/libdrm"; OB="$V/obj/gguf_reader.o $V/obj/hsaco_bundle.o $V/obj/hsaco_gate.o $V/obj/gpu_select.o $V/obj/host_preflight.o $V/obj/grid_planner.o $V/obj/vram_planner.o"
args() { engine_args $1 exact $O/dump-dry; A=("${A[@]//engine_v8/engine_why}" --explain); if [ $1 = 32 ]; then local i; for i in "${!A[@]}"; do case ${A[i]} in en:*) A[i]=de:/srv/dev/projects/hy41-flash/ref/work/golden/de.i32:0,1,16,37,38;; --one-step) unset "A[i]";; esac; done; A=("${A[@]}"); fi; }
[ "${1:-}" != lib ] || return 0
for step in "$@"; do case $step in
engine) $R/heavy.sh g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -c $S/tools/hy41_prefill_engine.cpp -o $O/engine.o; $R/light.sh g++ -o $O/hy41_prefill_engine $O/engine.o $V/obj/kfd_runtime.o $OB -lpthread -ldl
  $R/light.sh g++ -std=c++20 -O1 -w $I -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o; g++ $O/engine.o $OB $O/replay_kfd.o -lpthread -ldl -o $O/replay; (cd $O && sha256sum hy41_prefill_engine engine.o mod/*.hsaco > SHA256SUMS.engine; cmp <(cd mod && sha256sum *.hsaco) <(cd $V/mod && sha256sum *.hsaco));;
dry) for n in 64 32; do args $n; $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}"; done;;
replay) export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_REAL_READS=1; for n in 64 32; do echo "== replay $n"; args $n; rc=0; SLIDE_K=$((n + 3)) $R/sim.sh timeout 1500 $O/replay "${A[@]}" || rc=$?; echo "rc=$rc"; done;;
esac; done; echo "DONE $*"
