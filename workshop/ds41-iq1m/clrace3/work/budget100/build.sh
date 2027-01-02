#!/bin/bash
# CPU only
g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I/srv/dev-bulk/builds/ds41-iq1m-clctx/gbuild-ship/generated -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots/include -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots/tools -I/usr/include/libdrm sim.cpp -o /srv/dev-bulk/builds/ds41-iq1m-clrace3/sim100
