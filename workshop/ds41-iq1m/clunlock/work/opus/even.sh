#!/bin/bash
set -e; cd "$(dirname "$0")"; C="nice -n19 /opt/rocm-6.4.1/lib/llvm/bin/clang++"; F="-O2 -std=c++17 -mfma -mf16c -ffp-contract=off -w -Ishim -I../../src -I../../src/include"
for e in 0 1; do $C $F -x c++ -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=1 -DVJ_DOWN_EVEN=$e -c ../../src/ops/kernels/vj_ds41_iq1m_down6_iq1s.hip -o cpu/ev$e.o; done
$C $F -no-pie even.cpp cpu/ev0.o cpu/ev1.o ../step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -o cpu/even
nice -n19 ./cpu/even fix/L4.bin; nice -n19 ./cpu/even fix/L7.bin
