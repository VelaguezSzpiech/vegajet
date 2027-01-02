#!/bin/bash
# rule_stack: CPU only
g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I/srv/dev-bulk/builds/ds41-iq1m-clctx/gbuild-ship/generated -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots/include -I/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-slots/tools -I/usr/include/libdrm rule_stack.cpp -o /srv/dev-bulk/builds/ds41-iq1m-clprefill/rule_stack
