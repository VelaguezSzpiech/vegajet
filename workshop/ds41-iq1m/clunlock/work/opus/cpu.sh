#!/bin/bash
set -e; cd "$(dirname "$0")"; C="nice -n19 clang++-18"; command -v clang++-18 >/dev/null || C="nice -n19 /opt/rocm-6.4.1/lib/llvm/bin/clang++"
K=../../src/ops/kernels; F="-O2 -std=c++17 -mfma -mf16c -ffp-contract=off -w -Ishim -I../../src -I../../src/include"; mkdir -p cpu
$C $F -c $K/vj_ds41_iq1m_q1_rowz.hip -x c++ -o cpu/a.o 2>/dev/null || $C $F -x c++ -c $K/vj_ds41_iq1m_q1_rowz.hip -o cpu/a.o
$C $F -x c++ -DVJ_IQ_M6=0 -DVJ_IQ_OP=1 -c $K/vj_ds41_iq1m_q1_table.hip -o cpu/b.o
$C $F -x c++ -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=1 -c $K/vj_ds41_iq1m_m1_f32.hip -o cpu/c.o
$C $F -x c++ -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=1 -DVJ_IQ_FLAT=1 -c $K/vj_ds41_iq1m_m1_f32.hip -o cpu/d.o
$C $F -x c++ -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=0 -c $K/vj_ds41_iq1m_m1_f32.hip -o cpu/e.o
$C $F -x c++ -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=0 -DVJ_IQ_FLAT=1 -c $K/vj_ds41_iq1m_m1_f32.hip -o cpu/f.o
for f in 1; do $C $F -x c++ -DVJ_IQ_OP=0 -c $K/vj_ds41_iq1m_q1_flow.hip -o cpu/g$f.o; $C $F -x c++ -DVJ_IQ_OP=1 -c $K/vj_ds41_iq1m_q1_flow.hip -o cpu/n$f.o
$C $F -no-pie cpu.cpp -x none cpu/{a,b,c,d,e,f,g$f,n$f}.o ../step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -o cpu/run$f; nice -n19 ./cpu/run$f fix/L0.bin fix/L4.bin fix/L9.bin; done
