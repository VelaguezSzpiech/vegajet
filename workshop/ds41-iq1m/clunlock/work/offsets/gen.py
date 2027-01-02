from pathlib import Path
src=Path('../src/ops/kernels/vj_ds41_iq1m_down6_iq1s.hip').read_text()
def splice(a,b,new):
 global src
 start=src.index(a);end=src.index(b,start)
 src=src[:start]+new+src[end:]
splice('struct Lut {','struct alignas(8) Half4', '''struct alignas(16) Lut { unsigned grid[2048]; };
constexpr unsigned radix(unsigned g) {
    unsigned n=0;
    for(int i=6;i>=0;i-=2) n=3*n+((g>>i)&3u);
    return n;
}
constexpr Lut offsets() {
    Lut l{};
    for(unsigned i=0;i<2048;++i) {
        unsigned g=iqt::iq1s_grid_u16[i];
        l.grid[i]=(radix(g)<<3)|(radix(g>>8)<<19);
    }
    return l;
}
inline constexpr Lut dict=offsets();
__device__ __forceinline__ void init(Lut& s,unsigned tid) {
    for(unsigned i=tid*4;i<2048;i+=1024) __builtin_memcpy(s.grid+i,dict.grid+i,16);
}
struct Iq1Fields { unsigned h, lo; _Float16 d; };
__device__ __forceinline__ Iq1Fields iq1_fields(Bytes p, unsigned t, unsigned offset) {
    return {read_bytes<uint16_t>(p + offset + 34 + 2 * (t >> 2)),
            p[offset + 2 + t], read_bytes<_Float16>(p + offset)};
}
''')
splice('    using Lds = const unsigned long','__device__ __forceinline__ void eval8_pair', '''#ifdef VJ_IQ_CPU_CHECK
    if ((idx&7) || idx>=162*8) __builtin_trap();
    return base[idx/8];
#else
    using Lds = const unsigned long __attribute__((address_space(3)));
    return __builtin_bit_cast(Half4,*reinterpret_cast<Lds*>(unsigned(reinterpret_cast<uintptr_t>(base))+idx));
#endif
}
__device__ __forceinline__ Half4 entry(unsigned z) {
    unsigned v=z%81;
    Half4 h{};
    #pragma unroll
    for(unsigned k=0;k<4;++k){ h.v[k]=_Float16(float(int(v%3)-1)+(z>=81?-.125f:.125f)); v/=3; }
    return h;
}
''')
# Only eval8_pair, decode_w and eval_both_one used in production.
splice('__device__ __forceinline__ void eval8_one','struct WDec8','')
splice('__device__ __forceinline__ void eval_both_pair','template <unsigned M>','')
for suffix in ('','F','S'):
 key='sign' if not suffix else 's'+suffix
 g='g'+suffix
 src=src.replace(f'({g} & 0xFFu) | ({key} << 8)',f'({g} & 0xffffu) + ({key} ? 648u : 0u)').replace(f'({g} >> 8) | ({key} << 8)',f'({g} >> 16) + ({key} ? 648u : 0u)')
splice('    __shared__ Half4 tab[512];','    for (unsigned z = tid; z < kM6MaxRows', '''    __shared__ Half4 tab[162];
    __shared__ float tacc[kM6MaxRows * 16u];
    init(lut, tid);
    if (tid<162) tab[tid]=entry(tid);
''')
src=src.replace('    __shared__ Lut lut;\n    __shared__ Half4 tab[162];','    __shared__ Half4 tab[162];\n    __shared__ Lut lut;')
src=src.replace('__device__ __forceinline__ Half4 entry', '''__device__ __forceinline__ unsigned delta_base(unsigned h) {
#ifdef VJ_IQ_CPU_CHECK
    return h>>15 ? 648u : 0u;
#else
    unsigned off;
    asm("v_bfe_i32 %0, %1, 15, 1\\n\\tv_and_b32 %0, %2, %0" : "=&v"(off) : "v"(h), "s"(648u));
    return off;
#endif
}
__device__ __forceinline__ Half4 entry''')
for k,h in [('sign','f.h'),('sF','fF.h'),('sS','fS.h')]:
 src=src.replace(f'({k} ? 648u : 0u)',f'delta_base({h})')
assert '<< 8));' not in src and 'lane_xor_f<' in src
Path('offsets/down.hip').write_text(src.replace('vj_ds41_iq1m_down_m6_f32_iq1s','vj_ds41_iq1m_down_offsets_iq1s'))
