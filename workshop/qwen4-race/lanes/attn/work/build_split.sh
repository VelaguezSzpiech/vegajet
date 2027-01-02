#!/bin/bash
# Offline host linkage check using coordinator headers, with two local overlay headers.
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -Iwork/overlay -I../../swarm-attn -Isrc -I$R/include -MMD -MF $O/split.d ../../swarm/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $O/split_swarm
for h in work/overlay/tools/q4/q4_runtime.hpp work/overlay/tools/q4/q4_cache.hpp src/tools/q4/q4_attn.hpp ../../swarm-attn/tools/q4/q4_scan.hpp; do grep -Fq "$h" $O/split.d; done
echo 'PASS split runtime+cache overlay and coordinator scan header linked'
