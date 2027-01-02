#!/bin/bash
# junk/build.sh   the shared junk stand-in of lane prefill (commit b152617e, unchanged) under the UNCHANGED engine objects of v21t and of the release engine_v21. Headers: those of v21; only what v21 does not have comes from that commit.
set -euo pipefail; cd "$(dirname "$0")"; S=/srv/dev-bulk/builds/hy41/plain/v21t; O=/srv/dev-bulk/builds/hy41/plain/engine_v21t; J=$O/junk; R=/srv/dev/projects/hy41-flash; C=${JC:-b152617e}; rm -rf $J; mkdir -p $J/src; export TMPDIR=$J
git -C $R/prefill/src-draft archive $C core ops/kernels tests/hy41_junk.hpp tests/hy41_launch_raw.hpp tests/hy41_prefill_replay_kfd.cpp | tar -x -C $J/src
I="-I$S -I$J/src -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"
$R/light.sh g++ -std=c++20 -O1 -w $I -H -c $J/src/tests/hy41_prefill_replay_kfd.cpp -o $J/kfd.o 2> $J/headers.txt; grep -oE "$J/src/(core|tests|ops)/\S+" $J/headers.txt | sort -u | sed "s#$J/src/##" > from_$C.txt
o="$O/obj/gguf_reader.o $O/obj/hsaco_gate.o $O/obj/hsaco_bundle.o $O/obj/vram_planner.o $O/obj/grid_planner.o $O/obj/gpu_select.o $O/obj/host_preflight.o"
g++ $O/obj/hy41_prefill_engine.o $o $J/kfd.o -lpthread -ldl -o $J/replay_t; [ -z "${1:-}" ] || g++ $1 $o $J/kfd.o -lpthread -ldl -o $J/replay_v21; echo "BUILT, taken from $C: $(tr '\n' ' ' < from_$C.txt)"
