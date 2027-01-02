#!/bin/bash
set -e
SRC=/srv/dev/projects/ds41-iq1m/prefill2/src
TMP=/srv/dev/projects/ds41-iq1m/prefill2/work/tmp
C=/opt/rocm-6.4.1
cp "$SRC/ops/kernels/vj_ds41_iq1m_tile_gemm.hip" "$TMP/tg_all.hip"
python3 - << 'PY'
p = "/srv/dev/projects/ds41-iq1m/prefill2/work/tmp/tg_all.hip"
s = open(p).read()
s = s.replace("for (unsigned i=0;i<2048;i+=256)", "for (unsigned i=0;i<2048;i+=VJ_TG_THREADS)")
s = s.replace("const uint64_t v=iqt::iq2xxs_grid[t]; l.g[t]=U2{unsigned(v),unsigned(v>>32)};",
              "#pragma unroll\n    for (unsigned i=0;i<256;i+=VJ_TG_THREADS) { const uint64_t v=iqt::iq2xxs_grid[i+t]; l.g[i+t]=U2{unsigned(v),unsigned(v>>32)}; }")
s = s.replace("for (unsigned i=0;i<512;i+=256)", "for (unsigned i=0;i<512;i+=VJ_TG_THREADS)")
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
s = s.replace("bx*256", "bx*VJ_TG_THREADS").replace("blockIdx.x*256", "blockIdx.x*VJ_TG_THREADS")
s = s.replace("product(e->w+(live?at:0),blocks,x,lut,s);", "__shared__ float lds_sum[(VJ_TG_SUM_LDS?VJ_TG_SUM_LDS:1)*VJ_TG_THREADS]; product(e->w+(live?at:0),blocks,x,lut,lds_sum,t,s);")
s = s.replace("product(w,a.cols>>8,x,lut,s);", "__shared__ float lds_sum[(VJ_TG_SUM_LDS?VJ_TG_SUM_LDS:1)*VJ_TG_THREADS]; product(w,a.cols>>8,x,lut,lds_sum,t,s);")
open(p, "w").write(s)
PY
for spec in \
  "bf16_5120_t64   30 2 16 8 2 64 8" \
  "dn_iq1m_t128_l8 29 1 16 8 2 128 8" \
  "gu_iq2xs_t128_l8 17 0 16 8 2 128 8" \
  "dn_iq2xs_t128_l8 17 1 16 8 2 128 8" \
  "dn_iq2xxs_t128_l8 16 1 16 8 2 128 8" \
  "gu_iq1s_t128_l8 19 0 16 8 2 128 8" \
  "gu_q1_0_k8_t64  41 0 8 8 4 64 0" \
  "gu_iq1s_k8_t128 19 0 8 8 4 128 0"; do
  set -- $spec
  name=$1; typ=$2; op=$3; k=$4; q=$5; h=$6; th=$7; lds=$8
  extra=""
  [ "$op" = "2" ] && extra="-DVJ_TG_XS=5136"
  nice -n 19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I"$SRC" -I"$SRC/include" \
    -DVJ_TG_TYPE=$typ -DVJ_TG_OP=$op -DVJ_TG_K=$k -DVJ_TG_Q=$q -DVJ_TG_H=$h -DVJ_TG_THREADS=$th -DVJ_TG_SUM_LDS=$lds $extra -DVJ_TG_NAME=vj_ds41_tile_$name \
    "$TMP/tg_all.hip" -o "$TMP/tga_${name}.b"
  $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$TMP/tga_${name}.b" --output="$TMP/tga_${name}.hsaco" --unbundle
  python3 "$SRC/tools/vj_strict_gate.py" --max-vgpr 64 "$TMP/tga_${name}.hsaco" | grep -E "vj_ds41_tile_|FAIL|SPILL" || true
done
