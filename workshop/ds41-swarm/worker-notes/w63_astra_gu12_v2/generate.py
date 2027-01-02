from pathlib import Path
D=Path('../repo/ops/kernels')
a=(D/'vj_ds41_verify_gu_m12_compact.hip').read_text()
b=(D/'vj_ds41_verify_pmc_gu12.hiph').read_text()
head=a[:a.index('struct Tile')].replace('[xb / blocks][xb % blocks]', '[(blockIdx.x-1)/20][((blockIdx.x-1)%20)*8+tid/32]')
head+='''
VJ_V_DEV unsigned mul24(unsigned a, unsigned b) {
    unsigned c;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
struct Tile {
    float y[2][width][32];
'''
common='''};
static_assert(sizeof(Tile)<=16384 && blocks==160 && sizeof(v3::Q8Block)==48);
'''+a[a.index('VJ_V_DEV unsigned tid_now'):a.index('#ifdef VJ_VERIFY_PMC\n#include "vj_ds41_verify_pmc_gu12')]+b[b.index('VJ_V_DEV uint4 expand'):b.index('VJ_V_DEV void project')]
end=a[a.index('VJ_V_DEV void run'):].replace('(m * 7 + slot) * kVerifyOutBlocks','mul24(mul24(m,7) + slot,kVerifyOutBlocks)').replace('amdgpu_num_vgpr(48)','amdgpu_num_vgpr(40)')
single=b[b.index('VJ_V_DEV void sparse'):].replace('l * sizeof(v3::Q8Block)','mul24(l,48)').replace('(ob * 32 + row) * blocks * 14','mul24(ob * 32 + row, blocks * 14)').replace('off + b * 12','off + mul24(lane,12) + k*384')
p=b[b.index('VJ_V_DEV void project'):b.index('// Singletons')].replace('((base + j) * blocks + k + l) * sizeof(v3::Q8Block)','mul24(base+j,7680)+mul24(k+l,48)').replace('(ob * 32 + r + t / 32) * (bytes + 2) * blocks','mul24(ob*32+r+t/32,(bytes+2)*blocks)').replace('off + b * bytes','off + mul24(b,bytes)')
p=p[:p.index('        // Keep')]+p[p.index('        float ga'):]
# Four simultaneous activation vectors; alias the singleton workspace.
tile='''    union {
        struct { uint4 lo[4][32], hi[4][32]; uint2 ss[4][32]; float tail[8][256]; } bank;
        struct { uint4 lo[5][32], hi[5][32]; uint2 ss[5][32]; } one;
    };
'''
def sub(x,s):
    for key in ['lo','hi','ss','tail']: x=x.replace('x.'+key,'x.'+s+'.'+key)
    return x
q=p.replace('[10]','[8]').replace('< 10','< 8').replace('- 8]', '- 4]').replace('- 10]', '- 8]').replace('base += 6) {','base += 4) {').replace('j < 6','j < 4').replace('m < 6','m < 4')
q=q.replace('                __syncthreads();\n                const unsigned lane','                if (!(own & (15u << base))) continue;\n                __syncthreads();\n                const unsigned lane')
# Undo nibble bias once, not once per owner. Bound nibble temporary lifetime.
fast='''
VJ_V_DEV uint4 unbias(uint4 w) {
    constexpr unsigned z=0x88888888u;
    return {w.x^z,w.y^z,w.z^z,w.w^z};
}
VJ_V_DEV int two(unsigned w,unsigned x,unsigned y,int d) {
    asm volatile("" : "+v"(w), "+v"(d));
    d=sdot4(w&0x0f0f0f0fu,x,d);
    d=sdot4((w>>4)&0x0f0f0f0fu,y,d);
    asm volatile("" : "+v"(d));
    return d;
}
VJ_V_DEV int first(uint4 w,uint4 a) {return two(w.y,a.z,a.w,two(w.x,a.x,a.y,0));}
VJ_V_DEV int last(uint4 w,uint4 a,int d) {return two(w.w,a.z,a.w,two(w.z,a.x,a.y,d));}
'''
def opt(q):
    for w in ['gw','uw','q']:
        q=q.replace('expand('+w+', shared)', 'unbias(expand('+w+', shared))')
    return q.replace('dot_q4_bias_lo','first').replace('dot_q4_bias_hi','last').replace('const auto ss = x.ss[m][lane];','asm volatile("" : "+v"(dg), "+v"(du)::"memory");\n                        const auto ss = x.ss[m][lane];')
q=q[:q.index('                const unsigned t = tid_now(), j')] + '''                const unsigned t=tid_now(), j=t/32%4, l=t%32;
                if (own & (1u<<(base+j))) {
                    unsigned i=mul24(base+j,7680)+mul24(k+l,48);
                    if(t<128) {
                        auto lo=ld_b128<0>(src,i), ss=ld_b128<0>(src,i+32);
                        x.lo[j][l]=shared?lo:uint4{lo.x,lo.z,lo.y,lo.w};
                        x.ss[j][l]={ss.x,ss.y};
                    } else {
                        auto hi=ld_b128<0>(src,i+16);
                        x.hi[j][l]=shared?hi:uint4{hi.x,hi.z,hi.y,hi.w};
                    }
                }
''' + q[q.index('                if (!base)'):]
Path('paired.hip').write_text(head+tile+common+fast+sub(opt(q),'bank')+sub(single,'one')+end)
# Route compaction: pack six original token IDs into one uniform word.
tile='''    uint4 lo[6][32], hi[6][32]; uint2 ss[6][32];
'''
q=p.replace('void project','void compact').replace('    const unsigned bytes = shared ? 16 : 12;', '''    constexpr bool shared=false;
    constexpr unsigned bytes=12;
    unsigned map=0, mask=own, n=__popc(own);
#pragma nounroll
    for(unsigned j=0;j<n;++j,mask&=mask-1) map|=unsigned(__builtin_ctz(mask))<<(4*j);''').replace('bool shared, Tile','Tile').replace('[10]','[6]').replace('base < width','base < 6').replace('j < 6 && (own & (1u << (base + j)))','j < n').replace('mul24(base+j,7680)','mul24((map>>(j*4))&15,7680)').replace('if (own & (1u << (base + m)))','if (m<n)')
q=q[:q.index('                        } else {')].replace('if (idx < 10)', '')+'''                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                __syncthreads();
            }
        }
#pragma unroll
        for(unsigned j=0;j<6;++j) if(j<n) {
            float gv=sum32(ga[j]), uv=sum32(ua[j]);
            unsigned t=tid_now(), m=(map>>(4*j))&15;
            if(!(t%32)) {x.y[0][m][r+t/32]=gv; x.y[1][m][r+t/32]=uv;}
        }
    }
}
'''
# Dense: wave pairs handle gate/up concurrently, sharing one 6-owner bank.
dense=Path('dense.inc').read_text()
dispatch=end.replace('else project(a,','else if(i && __popc(own)<=6) compact(a,e,own,ob,x);\n        else project(a,')
Path('rank6.hip').write_text(head+tile+common+q+dense+single+dispatch)
dispatch=dispatch.replace('else if(i && __popc(own)<=6)', 'else if(i && __popc(own)==2) duo(a,e,own,ob,x);\n        else if(i && __popc(own)<=6)')
Path('duo.hip').write_text(head+tile.replace('[6]','[10]')+common+fast+opt(q)+opt(dense.replace('expand(q,shared)','expand(q, shared)'))+single+Path('duo.inc').read_text()+dispatch)
