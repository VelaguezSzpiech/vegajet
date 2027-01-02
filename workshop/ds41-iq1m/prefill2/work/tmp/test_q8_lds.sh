#!/bin/bash
set -e
SRC=/srv/dev/projects/ds41-iq1m/prefill2/src
TMP=/srv/dev/projects/ds41-iq1m/prefill2/work/tmp
C=/opt/rocm-6.4.1
cp "$SRC/ops/kernels/vj_ds41_iq1m_tile_gemm.hip" "$TMP/tg_q8_lds.hip"
python3 - << 'PY'
p = "/srv/dev/projects/ds41-iq1m/prefill2/work/tmp/tg_q8_lds.hip"
s = open(p).read()
# Replace Q and H, and add LDS sum spill for K=16
s = s.replace("constexpr unsigned K=VJ_TG_K,Q=K>8?4:8;", "constexpr unsigned K=VJ_TG_K,Q=VJ_TG_Q;")
s = s.replace("#define VJ_TG_DB_HALF (K>=16?8:(K>=8?4:(K>=4?2:1)))", "#define VJ_TG_DB_HALF VJ_TG_H")
old_prod = """template<class X> FI void product(uint64_t w,unsigned blocks,const X& x,const Lut& lut,float (&sum)[K]) {
    #pragma unroll
    for (unsigned k=0;k<K;++k) sum[k]=0;"""
new_prod = """#ifndef VJ_TG_SUM_LDS
#define VJ_TG_SUM_LDS 0
#endif
template<class X> FI void product(uint64_t w,unsigned blocks,const X& x,const Lut& lut,float* lds_sum,unsigned tid,float (&sum)[K]) {
    #pragma unroll
    for (unsigned k=0;k<K-VJ_TG_SUM_LDS;++k) sum[k]=0;
    #pragma unroll
    for (unsigned k=0;k<VJ_TG_SUM_LDS;++k) lds_sum[k*VJ_TG_THREADS+tid]=0;"""
assert old_prod in s
s = s.replace(old_prod, new_prod)
old_add = """        #pragma unroll
        for (unsigned k=0;k<K;++k) sum[k]+=acc[k];
    }
}"""
new_add = """        #pragma unroll
        for (unsigned k=0;k<K-VJ_TG_SUM_LDS;++k) sum[k]+=acc[k];
        #pragma unroll
        for (unsigned k=0;k<VJ_TG_SUM_LDS;++k) lds_sum[k*VJ_TG_THREADS+tid]+=acc[K-VJ_TG_SUM_LDS+k];
    }
    #pragma unroll
    for (unsigned k=0;k<VJ_TG_SUM_LDS;++k) sum[K-VJ_TG_SUM_LDS+k]=lds_sum[k*VJ_TG_THREADS+tid];
}"""
assert old_add in s
s = s.replace(old_add, new_add)
s = s.replace("__launch_bounds__(256)", "__launch_bounds__(VJ_TG_THREADS)")
s = s.replace("product(e->w+(live?at:0),blocks,x,lut,s);", "__shared__ float lds_sum[(VJ_TG_SUM_LDS?VJ_TG_SUM_LDS:1)*VJ_TG_THREADS]; product(e->w+(live?at:0),blocks,x,lut,lds_sum,t,s);")
s = s.replace("product(w,a.cols>>8,x,lut,s);", "__shared__ float lds_sum[(VJ_TG_SUM_LDS?VJ_TG_SUM_LDS:1)*VJ_TG_THREADS]; product(w,a.cols>>8,x,lut,lds_sum,t,s);")
open(p, "w").write(s)
PY
for spec in \
  "gu_q1_0_k16_t64_q8_h2_l8   41 0 16 8 2 64 8" \
  "gu_q1_0_k16_t64_q8_h4_l8   41 0 16 8 4 64 8" \
  "gu_q1_0_k16_t64_q4_h4_l8   41 0 16 4 4 64 8" \
  "gu_iq1s_k16_t256_q8_h2_l8  19 0 16 8 2 256 8" \
  "dn_iq1m_k16_t256_q8_h2_l12 29 1 16 8 2 256 12" \
  "q5k_3072_t64_q8_h2_l12    1005 2 16 8 2 64 12" \
  "q5k_3072_t64_q4_h4_l12    1005 2 16 4 4 64 12" \
  "q8_5120_t64_q8_h2_l8        8 2 16 8 2 64 8"; do
  set -- $spec
  name=$1; typ=$2; op=$3; k=$4; q=$5; h=$6; th=$7; lds=$8
  extra=""
  [ "$op" = "2" ] && extra="-DVJ_TG_XS=3088"
  [[ "$name" == q8_5120* ]] && extra="-DVJ_TG_XS=5136"
  nice -n 19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I"$SRC" -I"$SRC/include" \
    -DVJ_TG_TYPE=$typ -DVJ_TG_OP=$op -DVJ_TG_K=$k -DVJ_TG_Q=$q -DVJ_TG_H=$h -DVJ_TG_THREADS=$th -DVJ_TG_SUM_LDS=$lds $extra -DVJ_TG_NAME=vj_ds41_tile_$name \
    "$TMP/tg_q8_lds.hip" -o "$TMP/tg_${name}.b"
  $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$TMP/tg_${name}.b" --output="$TMP/tg_${name}.hsaco" --unbundle
  python3 "$SRC/tools/vj_strict_gate.py" --max-vgpr 64 "$TMP/tg_${name}.hsaco" | grep -E "vj_ds41_tile_|FAIL|SPILL" || true
done
