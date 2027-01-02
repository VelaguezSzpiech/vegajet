cd /srv/dev/projects/ds41-iq1m/clload/src; export TMPDIR=$PWD/../work/tmp; O=../work/bench
I="-std=c++17 -O3 -I. -Iinclude -I/usr/include/libdrm -DVEGAJET_CPU_ONLY=1"
g++ $I -Wall -Wextra -o $O/check tools/ram_load_check.cpp core/ds41_iq1m_loader.cpp core/gguf_reader.cpp core/quant_repacker.cpp -pthread -fopenmp ${X} 2>&1 | grep -E "error|warning|undefined" | grep -v quant_repack | head -30
