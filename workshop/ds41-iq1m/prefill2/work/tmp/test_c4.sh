#!/bin/bash
set -e
SRC=/srv/dev/projects/ds41-iq1m/prefill2/src
TMP=/srv/dev/projects/ds41-iq1m/prefill2/work/tmp
C=/opt/rocm-6.4.1

# 1. Test Q5_K with SUM_LDS=12 and recomputing s/m from Head+hb (only 1 s,m pair live at a time instead of s0,m0,s1,m1)
cp "$SRC/ops/kernels/vj_ds41_iq1m_tile_gemm.hip" "$TMP/tg_q5_48v.hip"
python3 - << 'PY'
p = "/srv/dev/projects/ds41-iq1m/prefill2/work/tmp/tg_q5_48v.hip"
s = open(p).read()
old = """struct Step {
    unsigned lo[4],hi[4]; float s0,m0,s1,m1;
    FI void load(const Head& hd,uint64_t p,unsigned i,const Lut&) {
        const unsigned hb=i>>1,jj=i&1;
        U4 qs=ld<U4>(p+32*hb+16*jj),qh=ld<U4>(p+128+16*jj);
        const unsigned a[4]={qs.x,qs.y,qs.z,qs.w},b[4]={qh.x,qh.y,qh.z,qh.w};
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            const unsigned t=b[j]>>(2*hb);
            lo[j]=(a[j]&0x0f0f0f0fu)|((t&0x01010101u)<<4);
            hi[j]=((a[j]>>4)&0x0f0f0f0fu)|((t&0x02020202u)<<3);
        }
        const float d=half(hd.halves&0xffffu),dmin=half(hd.halves>>16);
        const unsigned b0=(hb>=2)?hd.h1:hd.h0, b1=(hb>=2)?hd.h2:hd.h1;
        const unsigned wlo=(hb==3)?hd.h2:b0, whi=(hb==3)?0u:b1;
        const unsigned sh=((hb*3u)&3u)<<3;
        const unsigned g=__builtin_amdgcn_alignbit(whi,wlo,sh);
        s0=d*float(g&63u); m0=-(dmin*float((g>>12)&63u));
        s1=d*float((g>>6)&63u); m1=-(dmin*float((g>>18)&63u));
    }
    FI void quad(unsigned j,float (&w)[4]) const {
        const unsigned v=j<4?lo[j&3]:hi[j&3]; const float s=j<4?s0:s1,m=j<4?m0:m1;
        #pragma unroll
        for (unsigned i=0;i<4;++i) w[i]=fmaf(s,ub(v,i),m);
    }
};"""
# Split Q5_K into 16 parts (each 16 inputs = 4 quads = 2 Q=8 steps!), so ONLY 4 uints + s + m (6 VGPRs instead of 12!) are live!
new = """#define VJ_TG_PARTS 16
struct Part {
    U4 qs, qh; float d, dmin; unsigned g;
    FI void load(uint64_t p,unsigned part_id) {
        const unsigned hb=part_id>>2, jj=(part_id>>1)&1, hi_half=part_id&1;
        qs=ld<U4>(p+32*hb+16*jj); qh=ld<U4>(p+128+16*jj);
        U4 hd=ld<U4>(p+160);
        d=half(hd.w&0xffffu); dmin=half(hd.w>>16);
        const unsigned b0=(hb>=2)?hd.y:hd.x, b1=(hb>=2)?hd.z:hd.y;
        const unsigned wlo=(hb==3)?hd.z:b0, whi=(hb==3)?0u:b1;
        const unsigned sh=((hb*3u)&3u)<<3;
        const unsigned gx=__builtin_amdgcn_alignbit(whi,wlo,sh);
        g=hi_half?(gx>>6):gx;
    }
};
struct Step {
    unsigned q[4]; float s,m;
    FI void load(const Head&,const Part& pt,unsigned part_id,const Lut&) {
        const unsigned hb=part_id>>2, hi_half=part_id&1;
        const unsigned a[4]={pt.qs.x,pt.qs.y,pt.qs.z,pt.qs.w},b[4]={pt.qh.x,pt.qh.y,pt.qh.z,pt.qh.w};
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            const unsigned t=b[j]>>(2*hb);
            q[j]=hi_half?(((a[j]>>4)&0x0f0f0f0fu)|((t&0x02020202u)<<3)):((a[j]&0x0f0f0f0fu)|((t&0x01010101u)<<4));
        }
        s=pt.d*float(pt.g&63u); m=-(pt.dmin*float((pt.g>>12)&63u));
    }
    FI void quad(unsigned j,float (&w)[4]) const {
        const unsigned v=q[j];
        #pragma unroll
        for (unsigned i=0;i<4;++i) w[i]=fmaf(s,ub(v,i),m);
    }
};"""
# Actually keep VJ_TG_PARTS=8 and just test SUM_LDS=12 + dropping lo/hi duplication via Part holding Head!
# Simpler test: SUM_LDS=12 with Q=8 H=2 and computing s1,m1 lazily in quad!
new2 = """struct Step {
    unsigned lo[4],hi[4]; unsigned g; float d,dmin;
    FI void load(const Head& hd,uint64_t p,unsigned i,const Lut&) {
        const unsigned hb=i>>1,jj=i&1;
        U4 qs=ld<U4>(p+32*hb+16*jj),qh=ld<U4>(p+128+16*jj);
        const unsigned a[4]={qs.x,qs.y,qs.z,qs.w},b[4]={qh.x,qh.y,qh.z,qh.w};
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            const unsigned t=b[j]>>(2*hb);
            lo[j]=(a[j]&0x0f0f0f0fu)|((t&0x01010101u)<<4);
            hi[j]=((a[j]>>4)&0x0f0f0f0fu)|((t&0x02020202u)<<3);
        }
        d=half(hd.halves&0xffffu); dmin=half(hd.halves>>16);
        const unsigned b0=(hb>=2)?hd.h1:hd.h0, b1=(hb>=2)?hd.h2:hd.h1;
        const unsigned wlo=(hb==3)?hd.h2:b0, whi=(hb==3)?0u:b1;
        const unsigned sh=((hb*3u)&3u)<<3;
        g=__builtin_amdgcn_alignbit(whi,wlo,sh);
    }
    FI void quad(unsigned j,float (&w)[4]) const {
        const unsigned v=j<4?lo[j&3]:hi[j&3];
        const unsigned gg=j<4?g:(g>>6);
        const float s=d*float(gg&63u), m=-(dmin*float((gg>>12)&63u));
        #pragma unroll
        for (unsigned i=0;i<4;++i) w[i]=fmaf(s,ub(v,i),m);
    }
};"""
assert old in s
s = s.replace(old, new2)
open(p, "w").write(s)
PY
nice -n 19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I"$SRC" -I"$SRC/include" \
  -DVJ_TG_TYPE=1005 -DVJ_TG_OP=2 -DVJ_TG_K=16 -DVJ_TG_XS=3088 -DVJ_TG_SUM_LDS=12 -DVJ_TG_NAME=vj_ds41_tile_q5k_3072 \
  "$TMP/tg_q5_48v.hip" -o "$TMP/tg_q5_48v.b"
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="$TMP/tg_q5_48v.b" --output="$TMP/tg_q5_48v.hsaco" --unbundle
python3 "$SRC/tools/vj_strict_gate.py" --max-vgpr 64 "$TMP/tg_q5_48v.hsaco" | grep -E "vj_ds41_tile_|FAIL|SPILL"
