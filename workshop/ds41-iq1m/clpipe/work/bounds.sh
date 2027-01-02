#!/bin/bash
# bounds.sh NN: address, gate and signal test of the tile step without cards
cd "$(dirname "$0")"; . ./env.sh; B=$W/b$1
g++ -std=c++17 -O2 -fopenmp -I $B/build/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm -o test_bounds $S/tests/test_iq_tile_bounds.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl && lim ./test_bounds
