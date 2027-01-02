#!/bin/bash
# gate.sh   gate table and module check of prod/mod and prod/pmod with this tree's list
cd /srv/dev/projects/hy41-flash/spa/src; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/s1227b/spa; export TMPDIR=$O/tmp
mkdir -p $O/obj
$R/heavy.sh cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON > $O/tmp/cmake.log 2>&1 || { tail -5 $O/tmp/cmake.log; exit 1; }
F="-std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
$R/heavy.sh g++ $F -c core/hsaco_gate.cpp -o $O/obj/hsaco_gate.o || exit 1
$R/heavy.sh g++ $F tests/test_hy41_module_gate.cpp $O/obj/hsaco_gate.o /srv/dev-bulk/builds/hy41/prod/obj/grid_planner.o -o $O/t_gate && $O/t_gate $O/${BUILD:-k}/*.hsaco
