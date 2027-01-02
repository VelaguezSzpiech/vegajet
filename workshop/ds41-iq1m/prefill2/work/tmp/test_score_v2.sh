#!/bin/bash
set -e
SRC=/srv/dev/projects/ds41-iq1m/prefill2/src
TMP=/srv/dev/projects/ds41-iq1m/prefill2/work/tmp
C=/opt/rocm-6.4.1

cp "$SRC/ops/kernels/vj_ds41_iq1m_tile_ops.hip" "$TMP/ops_score2.hip"
python3 - << 'PY'
p = "/srv/dev/projects/ds41-iq1m/prefill2/work/tmp/ops_score2.hip"
s = open(p).read()
i0 = s.index("TILE(score,640)")
i1 = s.index("#elif VJ_TILE_PART==2")
new_score = """FI float wave64_max(float x) { UNROLL for (unsigned d=32;d;d>>=1) x=fmaxf(x,__shfl_xor(x,d,64)); return x; }
FI unsigned wave64_sum(unsigned x) { UNROLL for (unsigned d=32;d;d>>=1) x+=__shfl_xor(x,d,64); return x; }
TILE(score,640) {
    const unsigned t=threadIdx.x,g=blockIdx.x,k=blockIdx.y; if (a.abi!=kMagic || k>=a.u[0] || g*8>=a.u[1]) return;
    __shared__ float top[8], tops[8][10]; __shared__ unsigned hi[8], lo[8], his[8][10], los[8][10];
    const unsigned wid=t>>6, lane=t&63u;
    const unsigned pos=a.u[2]+k,nw=pos<127?pos+1:128,nc=a.u[3]?min((pos+1)/a.u[3],512u):0;
    const bool win=t<128; const unsigned j=win?t:t-128; bool live=win?j<nw:j<nc;
    const uint64_t q=a.p[0]+(uint64_t(k)*a.u[1]+8*g)*2048; const auto sink=cp<float>(a.p[4])+8*g;
    float s[8]; UNROLL for (unsigned h=0;h<8;h++) s[h]=0;
    if (win) {
        const auto row=gp<const uint8_t>(a.p[1])+uint64_t(129+k-nw+(live?j:0))*528;
        U4 w4_n=*reinterpret_cast<const U4 GL*>(row), w5_n=*reinterpret_cast<const U4 GL*>(row+16);
        unsigned sb_n=row[512];
        _Pragma("nounroll") for (unsigned b=0;b<16;b++) {
            const U4 w4=w4_n, w5=w5_n; const unsigned sb=sb_n;
            if (b+1<16) {
                w4_n=*reinterpret_cast<const U4 GL*>(row+32*(b+1));
                w5_n=*reinterpret_cast<const U4 GL*>(row+32*(b+1)+16);
                sb_n=row[512+b+1];
            }
            const float sc=bits(sb<<23)*0x1p120f;
            const unsigned w[8]={w4.x,w4.y,w4.z,w4.w,w5.x,w5.y,w5.z,w5.w};
            F8 bufA[2],bufB[2];
            UNROLL for (unsigned h=0;h<2;h++) bufA[h]=*cp<F8>(q+2048*h+128*b);
            UNROLL for (unsigned c=0;c<4;c++) {
                float xw[8]; UNROLL for (unsigned i=0;i<8;i++) xw[i]=e4(w[2*c+(i>>2)],i&3)*sc;
                UNROLL for (unsigned grp=0;grp<4;grp++) {
                    F8* cur=(grp&1)?bufB:bufA; F8* nxt=(grp&1)?bufA:bufB;
                    s[grp*2+0]=fmaf(cur[0][0],xw[0],s[grp*2+0]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (grp<3) { UNROLL for (unsigned h=0;h<2;h++) nxt[h]=*cp<F8>(q+2048*((grp+1)*2+h)+128*b+32*c); }
                    else if (c<3) { UNROLL for (unsigned h=0;h<2;h++) nxt[h]=*cp<F8>(q+2048*h+128*b+32*(c+1)); }
                    __builtin_amdgcn_sched_barrier(0);
                    s[grp*2+1]=fmaf(cur[1][0],xw[0],s[grp*2+1]);
                    UNROLL for (unsigned i=1;i<8;i++) UNROLL for (unsigned h=0;h<2;h++) s[grp*2+h]=fmaf(cur[h][i],xw[i],s[grp*2+h]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    } else if (nc) {
        const unsigned id=live?(a.p[3]?gp<const unsigned>(a.p[3])[512*k+j]:j):0;
        const auto row=gp<const uint8_t>(a.p[2])+uint64_t(id)*288;
        U4 w4_n=*reinterpret_cast<const U4 GL*>(row);
        unsigned se_n=*reinterpret_cast<const uint16_t GL*>(row+256);
        _Pragma("nounroll") for (unsigned b=0;b<16;b++) {
            const U4 w4=w4_n; const unsigned se=se_n;
            if (b+1<16) {
                w4_n=*reinterpret_cast<const U4 GL*>(row+16*(b+1));
                se_n=*reinterpret_cast<const uint16_t GL*>(row+256+2*(b+1));
            }
            const unsigned w[4]={w4.x,w4.y,w4.z,w4.w};
            const float sc[2]={e4(se,0)*0x1p120f*0x1p114f,e4(se,1)*0x1p120f*0x1p114f};
            F8 bufA[2],bufB[2];
            UNROLL for (unsigned h=0;h<2;h++) bufA[h]=*cp<F8>(q+2048*h+128*b);
            UNROLL for (unsigned c=0;c<4;c++) {
                float xw[8]; UNROLL for (unsigned i=0;i<8;i++) xw[i]=e2(w[c],i)*sc[c>>1];
                UNROLL for (unsigned grp=0;grp<4;grp++) {
                    F8* cur=(grp&1)?bufB:bufA; F8* nxt=(grp&1)?bufA:bufB;
                    s[grp*2+0]=fmaf(cur[0][0],xw[0],s[grp*2+0]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (grp<3) { UNROLL for (unsigned h=0;h<2;h++) nxt[h]=*cp<F8>(q+2048*((grp+1)*2+h)+128*b+32*c); }
                    else if (c<3) { UNROLL for (unsigned h=0;h<2;h++) nxt[h]=*cp<F8>(q+2048*h+128*b+32*(c+1)); }
                    __builtin_amdgcn_sched_barrier(0);
                    s[grp*2+1]=fmaf(cur[1][0],xw[0],s[grp*2+1]);
                    UNROLL for (unsigned i=1;i<8;i++) UNROLL for (unsigned h=0;h<2;h++) s[grp*2+h]=fmaf(cur[h][i],xw[i],s[grp*2+h]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        UNROLL for (unsigned h=0;h<8;h++) s[h]*=4096.f;
    }
    UNROLL for (unsigned h=0;h<8;h++) {
        s[h]*=1.f/22.62741699796952f;
        const float wm=wave64_max(live?s[h]:sink[h]);
        if (!lane) tops[h][wid]=wm;
    }
    __syncthreads();
    if (t<8) { float m=sink[t]; UNROLL for (unsigned i=0;i<10;i++) m=fmaxf(m,tops[t][i]); top[t]=m; }
    __syncthreads();
    UNROLL for (unsigned h=0;h<8;h++) {
        s[h]=live?__expf(s[h]-top[h]):0.f;
        const float f=s[h]*0x1p21f,n=floorf(f);
        const unsigned wh=wave64_sum(live?unsigned(n):0u);
        const unsigned wl=wave64_sum(live?unsigned((f-n)*0x1p21f):0u);
        if (!lane) { his[h][wid]=wh; los[h][wid]=wl; }
    }
    __syncthreads();
    if (t<8) { unsigned x=0,y=0; UNROLL for (unsigned i=0;i<10;i++) { x+=his[t][i]; y+=los[t][i]; } hi[t]=x; lo[t]=y; }
    __syncthreads();
    if (!live) return;
    F8 o; UNROLL for (unsigned h=0;h<8;h++) o[h]=s[h]/(__expf(sink[h]-top[h])+(float(hi[h])*0x1p-21f+float(lo[h])*0x1p-42f));
    *reinterpret_cast<F8 GL*>(a.p[5]+(uint64_t(k)*(a.u[1]/8)+g)*kKeyStride+32*t)=o;
}
"""
s = s[:i0] + new_score + s[i1:]
open(p, "w").write(s)
PY
nice -n 19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I"$SRC" -I"$SRC/include" \
  -DVJ_TILE_PART=1 "$TMP/ops_score2.hip" -o "$TMP/score2.b"
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="$TMP/score2.b" --output="$TMP/score2.hsaco" --unbundle
python3 "$SRC/tools/vj_strict_gate.py" --max-vgpr 64 "$TMP/score2.hsaco" | grep -E "vj_ds41_tile_|FAIL|SPILL"
$C/lib/llvm/bin/llvm-objdump --arch-name=amdgcn --mcpu=gfx906 -d "$TMP/score2.hsaco" | awk '
  /v_fmac_f32/ {fmac++} /s_load_dwordx8/ {sl8++} /s_waitcnt/ {wc++} /global_load/ {gl++} /ds_add|ds_max/ {dsa++} /s_barrier/ {bar++}
  END {printf "score2 ISA: fmac=%d sl8=%d wc=%d gl=%d dsa=%d bar=%d\n", fmac, sl8, wc, gl, dsa, bar}'
