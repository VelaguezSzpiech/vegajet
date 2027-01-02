#!/bin/bash
# aud_build.sh SRC OUT : engine objects and both tools of a worktree, own build, nothing taken from others
S=$1; D=$2; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; export TMPDIR=$B/tmp; mkdir -p $D/obj; set -e
cmake -S $S -B $D/g -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1; cmake --build $D/g -j2 --target vj_hsaco_gate >> $D/cmake.log 2>&1
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
I="-I$D/g/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
{ for f in $F; do echo core/$f; done; echo tools/iq_prefill_decode; echo tools/iq_tile_prefill; } | xargs -P2 -I{} sh -c 'g++ -std=c++17 -O1 -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; exit 255; }'
g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl; g++ -o $D/tile $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl; echo BUILT $S
