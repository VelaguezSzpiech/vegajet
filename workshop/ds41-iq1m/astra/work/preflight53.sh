#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" != cpu ]; then
 rg -q '^vj_ds41_iq1m_prefill_q5x4 tiled$' ../src/ops/kernels/hsaco_gates.txt
 rg -q '^vj_ds41_iq1m_prefill_hc8 tiled$' ../src/ops/kernels/hsaco_gates.txt
 nice -n19 cmake -S ../src -B build -DVEGAJET_CPU_ONLY=ON
 nice -n19 cmake --build build -j4 --target vj_hsaco_gate vj_isa_scan
 cp build/vj_{hsaco_gate,isa_scan} bin/
 bash build53.sh
 bash build53.sh 54
 mkdir -p q5set53
 cp ../../main/work/hs50/*.hsaco q5set53/
 cp trials/{53,54}/*.hsaco q5set53/
 (cd q5set53; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
 nice -n19 python3 -B ../src/tools/ram_t1_preflight.py q5set53
fi
REBUILD=yes bash whole46.sh ../src whole53
export VJ_IQ_QUERY=1 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1 VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1 VJ_IQ_PREFILL_Q5X4=1 VJ_IQ_PREFILL_HC8=1
nice -n19 g++ -O2 -Wall -Wextra -Wno-unknown-pragmas -std=c++17 -pthread -ffunction-sections -fdata-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_prefill_probe.cpp $(find whole53 -name '*.o' ! -name 'iq_prefill_decode*') -Wl,--gc-sections -o whole53/probe
nice -n19 timeout 40 ./whole53/probe --cpu
if [ "${1:-}" != cpu ]; then
 for n in 129 2000; do
  nice -n19 timeout 40 ./whole53/iq_prefill_decode --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place q5set53 ../../main/work/t26/in26/fit-code.in $n
 done
fi
bash mock46.sh ../src whole53
