#!/bin/bash
cd "$(dirname "$0")"; S=../../src
g++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I$S -I$S/include card_probe.cpp obj/hsaco_gate.o ../step/joint/obj/grid_planner.cpp.o ../step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -L/opt/rocm/lib -lamdhip64 -o card_probe
