#!/bin/bash
# same values: kernel source old (committed) and new, CPU, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; S=../src; C=/opt/rocm-6.4.1/lib/llvm/bin/clang++
git -C $S show 86b5f6be:ops/kernels/vj_ds41_iq1m_tile_gemm.hip > pf1/old.hip
cp $S/ops/kernels/vj_ds41_iq1m_tile_gemm.hip pf1/new.hip
# x86 only: the 2-byte aligned load as memcpy, in both sources alike (a template argument loses the typedef's alignment); my hold uses a GPU register constraint
sed -i 's/FI T ld(uint64_t p) { return .*; }/FI T ld(uint64_t p) { T v; __builtin_memcpy(\&v,(const void*)p,sizeof v); return v; }/; s/asm volatile(""::"v"(got))/asm volatile(""::"r"(got))/' pf1/old.hip pf1/new.hip
sed -i 's/"+v"/"+r"/g' pf1/old.hip pf1/new.hip
grep -c __builtin_memcpy pf1/old.hip pf1/new.hip
one(){ n=$1; src=$2; shift 2; nice -n19 $C -x c++ -std=c++17 -O1 -mf16c -mfma -mavx2 -ffp-contract=fast-honor-pragmas -w -Ipf1/shim -I$S -I$S/include -DVJ_SRC="\"$src\"" -DVJ_TG_NAME=k "$@" -o pf1/$n pf1/cpu.cpp || exit 1; }
ok=1
while read op ty t o; do for k in 16 8; do F="-DVJ_TG_TYPE=$ty -DVJ_TG_OP=$o -DVJ_TG_K=$k"
 rm -f pf1/a.out; one cpu_old $PWD/pf1/old.hip $F; ./pf1/cpu_old pf1/real_${op}_$ty.bin pf1/a.out >/dev/null || ok=0
 [ -s pf1/a.out ] || ok=0
 for d in 64; do rm -f pf1/b.out; one cpu_new $PWD/pf1/new.hip $F -DVJ_TG_PF=$d; v=$(./pf1/cpu_new pf1/real_${op}_$ty.bin pf1/b.out) || ok=0
  [ -s pf1/b.out ] && cmp pf1/a.out pf1/b.out && echo "$op type $ty K$k distance $d: $v, real=1 bitEq=1" || ok=0; done; done; done <<< "gate 41 q1 0
gate 19 q 0
gate 17 q 0
down 41 q 1
down 19 q 1
down 29 q 1
down 17 q 1
down 16 q 1
gate 1005 q 0"
[ $ok = 1 ] && echo "PASS real=1 bitEq=1, all formats and row counts the switch uses; no read behind the last input of the bank"
