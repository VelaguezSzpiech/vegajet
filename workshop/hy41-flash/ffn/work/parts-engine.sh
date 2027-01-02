#!/bin/bash
# parts-engine.sh   engine and modules with +parts, for synth. Through ../../heavy.sh.
set -e; cd /srv/dev/projects/hy41-flash/ffn/parts; O=/srv/dev-bulk/builds/hy41/ffn/parts; mkdir -p $O/obj $O/cmake $O/mod; export TMPDIR=$O OUT=$O
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
bash tools/hy41_build.sh gates; for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $G -O2 -c core/$f.cpp -o $O/obj/$f.o; done
$G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; /usr/bin/grep -ac VJ_VA_SLIDE $O/hy41_engine
$G -O2 tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits; echo ENGINE BUILT
