#!/bin/bash
cd "$(dirname "$0")"; g++ -std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -I../../src -I/opt/rocm-6.4.1/include probe.cpp -L/opt/rocm-6.4.1/lib -Wl,-rpath,/opt/rocm-6.4.1/lib -lamdhip64 -o probe
