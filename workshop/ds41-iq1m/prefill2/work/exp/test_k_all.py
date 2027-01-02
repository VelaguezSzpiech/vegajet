import subprocess

src = open('/srv/dev/projects/ds41-iq1m/prefill2/work/exp/test_db_pair.hip').read()
# Generalize product() to handle K=16 (Q=4, H=8 or 4), K=8 (Q=8, H=4), K=4 (Q=8, H=2), K=2 (Q=8, H=1), K=1 (Q=8, j-DB)
old_prod = src[src.index('constexpr unsigned K=VJ_TG_K'):src.index('template<unsigned STRIDE> struct Even')]
new_prod = """constexpr unsigned K=VJ_TG_K,Q=K>8?4:8;
typedef float FQ __attribute__((ext_vector_type(Q),aligned(4)));
#ifndef VJ_TG_DB_HALF
#define VJ_TG_DB_HALF (K>=16?8:(K>=8?4:(K>=4?2:1)))
#endif

template<class X> FI void product(uint64_t w,unsigned blocks,const X& x,const Lut& lut,float (&sum)[K]) {
    #pragma unroll
    for (unsigned k=0;k<K;++k) sum[k]=0;
    #pragma nounroll
    for (unsigned b=0;b<blocks;++b) {
        Head h; h.load(w+b*kBlock);
        float acc[K];
        #pragma unroll
        for (unsigned k=0;k<K;++k) acc[k]=0;
        #pragma nounroll
        for (unsigned g=0;g<VJ_TG_PARTS;++g) {
            Part part; part.load(w+b*kBlock,g);
#if VJ_TG_PARTS==2 && VJ_TG_NOUNROLL_I
            #pragma nounroll
#else
            #pragma unroll
#endif
            for (unsigned i=0;i<8/VJ_TG_PARTS;++i) {
                const unsigned c_base=256*b+(VJ_TG_PARTS==8?col(g,0):128*g+col(i,0));
                constexpr unsigned JSTEP=Q/4;
                constexpr unsigned JCNT=8/JSTEP;
#if VJ_TG_K==1
                FQ bufA,bufB;
                bufA=x(0,c_base);
                Step s; VJ_TG_LOAD(s,h,part,g,i,lut);
                #pragma unroll
                for (unsigned ji=0;ji<JCNT;++ji) {
                    const unsigned j=ji*JSTEP;
                    FQ& cur=(ji&1)?bufB:bufA;
                    FQ& nxt=(ji&1)?bufA:bufB;
                    float dw0[4]; s.quad(j,dw0);
                    acc[0]=fmaf(cur[0],dw0[0],acc[0]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (ji+1<JCNT) {
                        const unsigned nc=256*b+(VJ_TG_PARTS==8?col(g,(ji+1)*JSTEP):128*g+col(i,(ji+1)*JSTEP));
                        nxt=x(0,nc);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (unsigned e=1;e<4;++e) acc[0]=fmaf(cur[e],dw0[e],acc[0]);
                    #pragma unroll
                    for (unsigned q=4;q<Q;q+=4) {
                        float dw[4]; s.quad(j+q/4,dw);
                        #pragma unroll
                        for (unsigned e=0;e<4;++e) acc[0]=fmaf(cur[q+e],dw[e],acc[0]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#else
                constexpr unsigned H=VJ_TG_DB_HALF;
                constexpr unsigned G=K/H;
                FQ bufA[H],bufB[H];
                #pragma unroll
                for (unsigned k=0;k<H;++k) bufA[k]=x(k,c_base);
                Step s; VJ_TG_LOAD(s,h,part,g,i,lut);
                #pragma unroll
                for (unsigned ji=0;ji<JCNT;++ji) {
                    const unsigned j=ji*JSTEP;
                    const unsigned c=256*b+(VJ_TG_PARTS==8?col(g,j):128*g+col(i,j));
                    float dw[Q];
                    #pragma unroll
                    for (unsigned q=0;q<Q;q+=4) {
                        float t4[4]; s.quad(j+q/4,t4);
                        #pragma unroll
                        for (unsigned e=0;e<4;++e) dw[q+e]=t4[e];
                    }
                    #pragma unroll
                    for (unsigned grp=0;grp<G;++grp) {
                        FQ* cur=(grp&1)?bufB:bufA;
                        FQ* nxt=(grp&1)?bufA:bufB;
                        acc[grp*H+0]=fmaf(cur[0][0],dw[0],acc[grp*H+0]);
                        __builtin_amdgcn_sched_barrier(0);
                        if (grp+1<G) {
                            #pragma unroll
                            for (unsigned k=0;k<H;++k) nxt[k]=x((grp+1)*H+k,c);
                        } else if (ji+1<JCNT) {
                            const unsigned nc=256*b+(VJ_TG_PARTS==8?col(g,(ji+1)*JSTEP):128*g+col(i,(ji+1)*JSTEP));
                            #pragma unroll
                            for (unsigned k=0;k<H;++k) nxt[k]=x(k,nc);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        #pragma unroll
                        for (unsigned k=1;k<H;++k) acc[grp*H+k]=fmaf(cur[k][0],dw[0],acc[grp*H+k]);
                        #pragma unroll
                        for (unsigned e=1;e<Q;++e)
                            #pragma unroll
                            for (unsigned k=0;k<H;++k) acc[grp*H+k]=fmaf(cur[k][e],dw[e],acc[grp*H+k]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
#endif
            }
        }
        #pragma unroll
        for (unsigned k=0;k<K;++k) sum[k]+=acc[k];
    }
}

"""
src2 = src[:src.index('constexpr unsigned K=VJ_TG_K')] + new_prod + src[src.index('template<unsigned STRIDE> struct Even'):]
src2 = src2.replace('FI F4 operator()', 'FI FQ operator()').replace('const F4 CG*', 'const FQ CG*')
path = '/srv/dev/projects/ds41-iq1m/prefill2/work/exp/test_k_all.hip'
open(path, 'w').write(src2)
inc = '/srv/dev/projects/ds41-iq1m/prefill2/src'
cases = [
    ('gu_q1_0_k8',  41, 0, 8, 1, 1),
    ('gu_q1_0_k4',  41, 0, 4, 1, 1),
    ('gu_q1_0_k2',  41, 0, 2, 1, 1),
    ('gu_q1_0_k1',  41, 0, 1, 1, 1),
    ('gu_iq1s_k8',  19, 0, 8, 1, 1),
    ('gu_iq1s_k4',  19, 0, 4, 1, 1),
    ('gu_iq1s_k1',  19, 0, 1, 1, 1),
    ('dn_iq1s_k8',  19, 1, 8, 1, 0),
    ('dn_iq1m_k8',  29, 1, 8, 1, 0),
    ('dn_iq2xs_k8', 17, 1, 8, 1, 0),
]
for name, tp, op, k, nui, pair in cases:
    out = f'/srv/dev/projects/ds41-iq1m/prefill2/work/exp/{name}.b'
    elf = f'/srv/dev/projects/ds41-iq1m/prefill2/work/exp/{name}.elf.hsaco'
    c = subprocess.run([
        '/opt/rocm/bin/hipcc', '--genco', '--offload-arch=gfx906', '-O3',
        f'-I{inc}', f'-DVJ_TG_TYPE={tp}', f'-DVJ_TG_OP={op}', f'-DVJ_TG_K={k}',
        '-DVJ_TG_XS=0', f'-DVJ_TG_NAME=vj_ds41_tile_{name}',
        f'-DVJ_TG_NOUNROLL_I={nui}', f'-DVJ_TG_PAIR={pair}',
        path, '-o', out
    ], capture_output=True, text=True)
    if c.returncode != 0:
        print(f'{name:16s} COMPILE ERR: {c.stderr[:200]}')
        continue
    subprocess.run([
        '/opt/rocm/llvm/bin/clang-offload-bundler', '-type=o',
        '-targets=hipv4-amdgcn-amd-amdhsa--gfx906',
        f'-input={out}', f'-output={elf}', '-unbundle'
    ], check=True)
    g = subprocess.run(['python3', f'{inc}/tools/vj_strict_gate.py', '--max-vgpr', '64', elf], capture_output=True, text=True)
    lines = [l for l in (g.stdout + g.stderr).splitlines() if 'PASS' in l or 'FAIL' in l]
    print(f'{name:16s} rc={g.returncode} | {" ; ".join(lines[:2])}')
