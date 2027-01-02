#!/bin/bash
# flow.sh build | flow.sh run ARGS: synth's 42-layer list test (tests/test_hy41_synth_flow.cpp) with the attention kernels   (through ../../light.sh or heavy.sh)
set -e; O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O; cd /srv/dev/projects/hy41-flash/attn/src
if [ $1 = build ]; then
  clang++ -std=c++20 -O2 -march=haswell -ffp-contract=off -fno-stack-protector -w -DHY41_EMU -DHY41_EMU_ONE_THREAD -Itests/hy41_hip_emu -I. -c tests/hy41_attn_emu_run.cpp -o $O/attn_run.o
  g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -w -DHY41_EMU -I. tests/test_hy41_synth_flow.cpp core/gguf_reader.cpp $O/flowemu/*.o $O/attn_run.o -pthread -o $O/${BIN:-attn_flow}
else shift; exec $O/${BIN:-attn_flow} "$@"; fi
