#!/bin/bash
# merged_build.sh   merged program against the stand-in (CPU). Real build: later, own script
cd /srv/dev/projects/hy41-flash/prefill/src-draft || exit 1; O=/srv/dev-bulk/builds/hy41/prefill/order; I="-I. -I/srv/dev-bulk/builds/hy41/decode3/climb8/cmake/generated -Iinclude -I/usr/include/libdrm"
G="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w $I"
for x in ${*:-prompt merged}; do case $x in prompt) S="tools/hy41_prompt.cpp";; merged) S="-DHY41_WITH_PROMPT tools/hy41_engine.cpp";; prompt_p) S="-DHY41_PROMPT_PLANTS tools/hy41_prompt.cpp";; merged_p) S="-DHY41_WITH_PROMPT -DHY41_PROMPT_PLANTS tools/hy41_engine.cpp";; esac; ../../heavy.sh $G -c $S -o $O/$x.o.new && mv $O/$x.o.new $O/$x.o || exit 1; done; bash $O/link.sh
g++ $O/merged_p.o $O/prompt_p.o $O/hsaco_gate.o $O/grid_planner.o /srv/dev-bulk/builds/hy41/prefill/lists/after/gguf.o $O/kfd.o -lpthread -ldl -o $O/merged_plants 2>/dev/null || true
