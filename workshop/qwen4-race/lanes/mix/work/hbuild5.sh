#!/bin/bash
# hbuild.sh LANE [NAME]: builds the benchmark program with the lane's headers (host side only; proves that the engine still compiles).
R=/srv/dev/opt/therock-7.12; cd /srv/dev/projects/qwen4-race/lanes/$1/src || exit 1
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I/srv/dev-bulk/builds/qwen4-swarm/lanes/mix/base5 -I. -I$R/include ${BENCH:-/srv/dev/projects/qwen4-race/swarm/vj_q4_swarm.cpp} /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o /srv/dev-bulk/builds/qwen4-swarm/lanes/$1/${2:-vj_q4_swarm}
