#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export TMPDIR=$PWD/tmp
for t in "$@"; do
  extra=()
  [[ $t == test_iq_prefill* ]] && extra=(step/joint/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o)
  nice -n15 g++ -std=c++17 -O1 -I../src -I../src/include ../src/tests/$t.cpp "${extra[@]}" -o joint/$t
  nice -n15 joint/$t
  if [[ $t == test_iq_p2p_chain_m6 ]]; then nice -n15 joint/$t --planar-q1-guard; fi
done
