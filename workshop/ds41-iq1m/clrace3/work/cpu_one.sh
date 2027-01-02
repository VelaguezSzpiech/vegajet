#!/bin/bash
# cpu_one.sh TEST   build and run one CPU test against work/obj
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work; O=$(ls $W/obj/*.o | grep -v iq_prefill_decode)
g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$1.cpp $O -o $W/tmp/$1 -lpthread -ldl 2>&1 | grep -m6 -E "error|undefined"; timeout 170 $W/tmp/$1 2>&1 | tail -${2:-15}
