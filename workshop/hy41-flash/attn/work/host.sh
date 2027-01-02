#!/bin/bash
# host.sh TOOL: tools/hy41_TOOL.cpp -> /srv/dev-bulk/builds/hy41/attn/hy41_TOOL   (through ../../heavy.sh)
set -eu; R=/opt/rocm-6.4.1; O=/srv/dev-bulk/builds/hy41/attn; cd /srv/dev/projects/hy41-flash/attn/src
g++ -std=c++20 -O3 -march=native -D__HIP_PLATFORM_AMD__ -I. -isystem $R/include -o $O/hy41_$1 tools/hy41_$1.cpp -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib -pthread
