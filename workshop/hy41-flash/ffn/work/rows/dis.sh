#!/bin/bash
# dis.sh K KERNEL FROM TO   object code without the products
/opt/rocm-6.4.1/llvm/bin/llvm-objdump -d --no-show-raw-insn /srv/dev-bulk/builds/hy41/ffn/rows/mod/rows_k$1.hsaco --disassemble-symbols=vj_hy41_rows_$2_k$1 | sed 's#//.*##' | awk '/v_fmac|v_cvt_f32_i32/{n++;next}{if(n)print "   ["n" products/conversions]";n=0;print}' | sed -n "$3,$4p"
