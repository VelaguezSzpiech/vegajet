#!/bin/bash
cd "$(dirname "$0")"; B=../b${1:-01}; g++ -std=c++17 -O2 -I $B/build/generated -I ../../src -I ../../src/include -I/usr/include/libdrm -o probe probe.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -fopenmp -lpthread -ldl
