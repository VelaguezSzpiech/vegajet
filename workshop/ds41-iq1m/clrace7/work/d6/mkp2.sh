#!/bin/bash
cd "$(dirname "$0")"; S=../../src; C=../../../clunlock/work
taskset -c 0-8,12-20 nice -n19 g++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I. -I$S -I$S/include down_probe2.cpp $C/step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -L/opt/rocm/lib -lamdhip64 -o down_probe2 2>&1 | grep -A3 error
