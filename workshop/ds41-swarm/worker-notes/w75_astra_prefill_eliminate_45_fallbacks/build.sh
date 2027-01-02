#!/bin/bash
set -eu
export TMPDIR=$PWD
nice -n 15 g++ -O0 -std=c++17 -DNDEBUG -fopenmp -Isnap -Isnap/include -Isnap/build-gpu/generated "$@" -Lsnap/build-gpu -Wl,--start-group -lvegajet_models -lvegajet_core -lvj_planner -Wl,--end-group -ldl
