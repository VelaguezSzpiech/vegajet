#!/usr/bin/env bash
# Offline only, after shared gate table lands and all binaries rebuilt.
set -euo pipefail
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
rg -q '^vj_ds41_iq1m_prefill_pair tiled$' ../src/ops/kernels/hsaco_gates.txt
rg -q 'bool defer_query' ../src/core/ds41_iq1m_runtime.hpp
nice -n19 cmake -S ../src -B build -DVEGAJET_CPU_ONLY=ON
nice -n19 cmake --build build -j4 --target vj_hsaco_gate vj_isa_scan
cp build/vj_{hsaco_gate,isa_scan} bin/
bash build49.sh
mkdir -p pairset49
cp ../../main/work/hs49/*.hsaco pairset49/
cp trials/49/*.hsaco pairset49/
(cd pairset49; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py pairset49
REBUILD=yes bash whole46.sh ../src whole49
export VJ_IQ_QUERY=1 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1
for n in 129 2000; do
 nice -n19 timeout 40 ./whole49/iq_prefill_decode --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place pairset49 ../../main/work/t26/in26/fit-code.in $n
done
bash mock46.sh ../src whole49
