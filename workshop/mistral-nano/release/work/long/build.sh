#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
src=$(realpath ../src)
g++ -DM5N_LONG_SWARM -std=c++20 -O2 -I"$src" "$src/tests/test_m5n_lanes.cpp" -o long/tests
long/tests
M5N_LONG_SWARM=1 JOBS=4 bash "$src/tools/m5n/build_engine.sh" "$PWD/long"
python3 -B irgate.py long >long/iron.log
tail -1 long/iron.log
