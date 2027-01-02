#!/bin/bash
set -e
cd /srv/dev/projects/ds41-iq1m/prefill2/work
S=/srv/dev/projects/ds41-iq1m/prefill2/src
C=/opt/rocm-6.4.1/lib/llvm/bin/clang++
SHIM=/srv/dev/projects/ds41-iq1m/clprefill/work/pf1/shim
REAL=/srv/dev/projects/ds41-iq1m/clprefill/work/pf1
mkdir -p sv
git -C "$S" show c11fde74:ops/kernels/vj_ds41_iq1m_tile_gemm.hip > sv/old.hip
cp "$S/ops/kernels/vj_ds41_iq1m_tile_gemm.hip" sv/new.hip
# x86 unaligned 2-byte load helper (identical in both sources)
sed -i 's/FI T ld(uint64_t p) { return .*; }/FI T ld(uint64_t p) { T v; __builtin_memcpy(\&v,(const void*)p,sizeof v); return v; }/' sv/old.hip sv/new.hip
sed -i 's/"+v"/"+r"/g' sv/old.hip sv/new.hip
one() {
    n=$1; src=$2; shift 2
    nice -n19 "$C" -x c++ -std=c++17 -O1 -mf16c -mfma -mavx2 -ffp-contract=fast-honor-pragmas -w \
        -I"$SHIM" -I"$S" -I"$S/include" -DVJ_SRC="\"$src\"" -DVJ_TG_NAME=k "$@" -o "sv/$n" sv/cpu.cpp
}
ok=1
while read op ty o; do
    for k in 16 8; do
        F="-DVJ_TG_TYPE=$ty -DVJ_TG_OP=$o -DVJ_TG_K=$k"
        rm -f sv/a.out sv/b.out
        one cpu_old "$PWD/sv/old.hip" $F
        ./sv/cpu_old "$REAL/real_${op}_$ty.bin" sv/a.out >/dev/null || ok=0
        one cpu_new "$PWD/sv/new.hip" $F -DVJ_IS_NEW=1
        v=$(./sv/cpu_new "$REAL/real_${op}_$ty.bin" sv/b.out) || ok=0
        if [ -s sv/a.out ] && [ -s sv/b.out ] && cmp -s sv/a.out sv/b.out; then
            echo "$op type $ty K$k: $v, real=1 bitEq=1"
        else
            echo "FAIL $op type $ty K$k"
            ok=0
        fi
    done
done <<< "gate 41 0
gate 19 0
gate 17 0
down 41 1
down 19 1
down 29 1
down 17 1
down 16 1
gate 1005 0"
[ "$ok" = 1 ] && echo "PASS real=1 bitEq=1 all tile_gemm formats K16/K8 (c11fde74 old vs HEAD new on real GGUF weights)" || exit 1
