from pathlib import Path
s=Path('src/ops/kernels/vj_ds41_iq1m_gu_row1_f32.hip').read_text()
s='// EXPERIMENT: native block bytes, one packed-trit lookup, FP32 products. Not dispatched.\n'+s
start=s.index('struct alignas(16) Row1Lds {',s.index('alignas(16) inline constexpr Mode1Tables'))
end=s.index('#endif // VJ_ROW1_MODE',start)
s=s[:start]+'''struct alignas(16) Row1Lds {
    uint16_t trits[2048];
    float part[kTileRows][2][kMaxBlks];
};
__device__ __forceinline__ void init_lds(Row1Lds& lds, unsigned tid) {
    for (unsigned i=tid;i<2048u;i+=kThreads) lds.trits[i]=iqt::iq1s_grid_u16[i];
}
''' + s[end:]
start=s.index('__device__ __forceinline__ float eval_one16(')
end=s.index('#else // ============================== IQ2_XS',start)
s=s[:start]+'''__device__ __forceinline__ float eval_one16(
    const Row1Lds& lds, const Raw16& r, unsigned shift0,
    const uint32_t (&xh)[8], const uint32_t (&xl)[8], float sx8) {
    const unsigned h6=r.h>>shift0;
    const unsigned indices[2]={(r.q01&255u)|((h6&7u)<<8),(r.q01>>8)|(((h6>>3)&7u)<<8)};
    float dh=init_delta_sx(r.h,sx8),dl=0.0f;
    #pragma unroll
    for(unsigned o=0;o<2;o++) {
        const unsigned codes=lds.trits[indices[o]];
        #pragma unroll
        for(unsigned j=0;j<4;j++) {
            float h0,h1,l0,l1;
            unpack_f16x2(xh[o*4+j],h0,h1);
            unpack_f16x2(xl[o*4+j],l0,l1);
            const float w0=float((codes>>(4*j))&3u)-1.0f;
            const float w1=float((codes>>(4*j+2))&3u)-1.0f;
            dh=fmaf(w0,h0,dh);dh=fmaf(w1,h1,dh);
            dl=fmaf(w0,l0,dl);dl=fmaf(w1,l1,dl);
        }
    }
    return finish_dot16(r.d,r.h,dh,dl);
}

''' + s[end:]
s=s.replace('asm("v_cvt_f32_f16', 'asm volatile("v_cvt_f32_f16')
s=s.replace('#if VJ_IQ_TYPE != 19 && VJ_IQ_TYPE != 17', '#if VJ_IQ_TYPE != 19 || VJ_IQ_M6 != 1 || VJ_ROW1_MODE != 1\n#error Native-trit experiment supports only IQ1_S M6 ABI mode 1\n#endif\n#if VJ_IQ_TYPE != 19 && VJ_IQ_TYPE != 17')
s=s.replace('vj_ds41_iq1m_gu_row1_m6_f32_iq1s','vj_ds41_iq1m_gu_native_trits_m6_f32_iq1s')
Path('work/native_trits.hip').write_text(s)
b=Path('work/radix81_bridge.cpp').read_text()
b=b[:b.index('#ifndef BASELINE\nextern "C" void pack81')]
b=b.replace('#include "radix81.hip"','#include "native_trits.hip"')
b=b.replace('Raw16 r=ws.load(0,6+((28*lane)>>3),2+(lane>>2),0);\n    return eval_one16(lds,r,lane,xh,xl,.125f*(a+b));','Raw16 r=ws.load(0,2+2*lane,34+2*(lane>>1),0);\n    return eval_one16(lds,r,6*(lane&1),xh,xl,.125f*(a+b));')
Path('work/native_trits_bridge.cpp').write_text(b)
c=Path('work/radix81_check.cpp').read_text()
c=c.replace('extern "C" void pack81(const uint8_t*,uint8_t*);','').replace('extern "C" int exhaustive81();','')
c=c.replace('argc!=3||exhaustive81()','argc!=3').replace('p(blocks*64)','p(blocks*50)').replace('for(unsigned b=0;b<blocks;b++)pack81(w.data()+b*50,p.data()+b*64);','p=w;')
c=c.replace('ib*64','ib*50').replace('p.data()+64*b','p.data()+50*b').replace('exhaustive_grid=2048 ','').replace('radix81 source','native-trit source')
Path('work/native_trits_check.cpp').write_text(c)

with Path('work/native_trits_bridge.cpp').open('a') as f:
 f.write('\n#ifndef BASELINE\nextern "C" int exhaustive_native() {\n for(unsigned i=0;i<2048;i++)for(unsigned j=0;j<8;j++) {\n  unsigned code=(iqt::iq1s_grid_u16[i]>>(2*j))&3;\n  if(code>2)return 1;\n  unsigned off=kMode1.goff[i], half=j/4;\n  auto w=kMode1.h4[((off>>(16*half))&65535u)>>3];\n  uint32_t pair=(j&2)?w.p1:w.p0;\n  float old=float(__builtin_bit_cast(HalfPair,pair).x);\n  if(j&1)old=float(__builtin_bit_cast(HalfPair,pair).y);\n  if(old!=float(code)-1)return 2;\n }\n return 0;\n}\n#endif\n')
