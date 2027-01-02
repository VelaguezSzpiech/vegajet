#!/bin/bash
# replay.sh [K]: whole runs of the engine object on the CPU with a stand-in for the queues (slots, submits, addresses), start address slide K
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/pq2/engine; S=$(realpath $W/../src); G=$R/ref/work/golden; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; K=${1:-34}
python3 -B $W/tools/modindex.py $O/mod > $O/index.txt; echo "kernels in the index: $(wc -l < $O/index.txt)"
$R/light.sh g++ -std=c++20 -O1 -w -I$S -I$S/include -I$O/cmake/generated -I/usr/include/libdrm -c $S/tests/hy41_prefill_replay_kfd.cpp -o $O/replay_kfd.o
g++ $O/obj/hy41_prefill_engine.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay
export SLIDE_K=$K CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1
. $W/engine_args.sh; mkdir -p $O/dump-dry
for n in 96 128; do for m in both; do echo "== $n $m"; rc=0; engine_args $n $m $O/dump-dry; $R/sim.sh timeout 1500 $O/replay "${A[@]}" || rc=$?; echo "rc=$rc"; done; done; echo REPLAY DONE
