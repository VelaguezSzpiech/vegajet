from pathlib import Path
K=Path('../repo/ops/kernels')
def src(n): return (K/('vj_ds41_'+n+'.hip')).read_text()
def cut(t,a,b,c):
 i=t.index(a); return t[:i]+c+t[t.index(b,i):]
# Specialize the included translation units to the fused 40-tile path.
def specialize(t):
 import re
 on={'VJ_SOL_MEGA','VJ_RAW_MEGA','VJ_WOB_RECV','VJ_WOB_MEGA_FUSED','VJ_HC_BOUNDARY_MEGA','VJ_HC_BOUNDARY_V3'}
 out=[]; stack=[]; active=True
 for l in t.splitlines(True):
  if l.startswith(('#if','#elif')):
   test=l.split(' ',1)[1].strip().replace('&&',' and ').replace('!',' not ')
   test=re.sub(r'(?:defined\()?VJ_\w+\)?',lambda m:str(m[0].removeprefix('defined(').rstrip(')') in on),test)
   cond=bool(eval(test)) ^ l.startswith('#ifndef')
   if l.startswith('#if'): stack.append([active,False])
   active=stack[-1][0] and not stack[-1][1] and cond; stack[-1][1]|=cond
  elif l.startswith('#else'): active=stack[-1][0] and not stack[-1][1]
  elif l.startswith('#endif'): active=stack.pop()[0]
  elif active: out.append(l)
 assert not stack
 return ''.join(out)
bar=specialize(src('raw_wob_bar0'))
bar=cut(bar,'        // Keep only','    }\n    __syncthreads();','''        float u, v;
        paired(w, s, row, lane, q, scale, nb, u, v);
        u = tb_half_sum(u); v = tb_half_sum(v);
        if (!lane) wire[(row % rows) / 2] = unsigned(vmar::ar_f32_to_f16(u)) |
                                             (unsigned(vmar::ar_f32_to_f16(v)) << 16);
''')
recv=specialize(src('raw_mega_recv'))
hc=specialize(src('hc_boundary_fused'))
hc=hc[hc.index('#include <hip'):].replace('ld_f4<true>(staged','ld_f4<false>(staged').replace('#pragma unroll 2','#pragma nounroll')
hc=hc.replace('ld_f4<true>(xp + off)','ld_f4<false>(xp + off)')
hc=hc.replace('        for (uint32_t idx = tid;', '        #pragma nounroll\n        for (uint32_t idx = tid;')
hc=cut(hc,'    for (uint32_t s = 16u;', '    return x;', '    x = vjraw::tb_half_sum(x);\n')
hc=cut(hc,'        // Split by logical thread','        // All writers drain','''        // Two adjacent lanes own xy and zw of one original logical thread.
        // Even lanes carry its exact (x+y)+(z+w); XOR distances double.
        const auto reduce = [&](float p) {
            p = add_peer<1>(p);
            p += __uint_as_float(xor32(__float_as_uint(p), tid & 63));
            p = add_peer<16>(p); p = add_peer<8>(p);
            p = add_peer<4>(p); return add_peer<2>(p);
        };
        constexpr unsigned n = mg::kDim * mg::kHc / 2;
        const auto xp = vjgc<float2>(a.hc) + tid;
        const auto wp = vjgc<float2>(a.hc_fn) + wg * n + tid;
        float dot0=0, dot1=0, q0=0, q1=0;
        #pragma nounroll
        for (unsigned j=0; j<n; j+=512) {
            const float2 x=xp[j], w=wp[j];
            dot0=fmaf(x.x,w.x,dot0); dot1=fmaf(x.y,w.y,dot1);
            if (!wg) { q0=fmaf(x.x,x.x,q0); q1=fmaf(x.y,x.y,q1); }
        }
        const float dot = reduce(dot0+dot1);
        auto parts = vjg<float>(a.scratch);
        if (!(tid & 63)) __builtin_nontemporal_store(dot, parts + mg::dot_word(wg,tid/64));
        if (!wg) {
            const float x2=reduce(q0+q1);
            if (!(tid & 63)) __builtin_nontemporal_store(x2, parts + mg::kX2Word + tid/64);
        }
''')
hc=hc.replace('Mix and RMS must use','RMS must use')
recv=recv.replace('row * (dim / 8)', 'mul24_exact(row, dim / 8)').replace('#include "vj_ds41_hc_boundary_fused.hip"',hc).replace('float4 v = ld_f4_nt(staged, i);','float4 v = ld_f4<false>(staged + 4*i);')
recv=recv.replace('using Route =','template<bool G> __device__ __forceinline__ float4 ld_f4(VJGC<float>);\nusing Route =')
recv=cut(recv,'    __shared__ float4 x[strip];','    if (active && lane < 32) parts','''    __shared__ float parts[rows_per_wg * 64];
    float acc = 0;
    U4 pending = __builtin_nontemporal_load(w);
    #pragma nounroll
    for (unsigned base = 0; base < dim / 4; base += strip) {
        const U4 v = pending;
        if (base + strip < dim / 4)
            pending = __builtin_nontemporal_load(w + (base + strip) / 2);
        U4 hi{xor32(v.x, lane), xor32(v.y, lane), xor32(v.z, lane), xor32(v.w, lane)};
        asm volatile("" : "+v"(hi)); // keep the exchange under full EXEC
        if (lane < 32) {
            #pragma nounroll
            for (unsigned band = 0; band < 2; ++band) {
                const unsigned j = base + 2 * logical + band * 128;
                const float4 x = normalize4(staged, gamma, inv, j);
                const float4 y = normalize4(staged, gamma, inv, j + 1);
                if (!group && !local_row) {
                    vjg<float4>(a.x)[j] = x;
                    vjg<float4>(a.x)[j + 1] = y;
                }
                acc = dot8(band ? hi : v, x, y, acc);
            }
        }
    }
''')
main=src('raw_wob_mega')
for name in ['lean','pipe','batch']:
 pair='''// Row <= 5119, nb in [64,128]. Share each activation across a row pair.
#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
__device__ __forceinline__ unsigned mul24_exact(unsigned x, unsigned y) {
    unsigned z;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(z) : "v"(x), "s"(y));
    return z;
}
#endif
namespace vjraw {
#ifdef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
inline
#else
__device__ __forceinline__
#endif
void paired(TrunkSrd w, TrunkSrd s, unsigned row, unsigned lane, const uint4* q,
            const float* scale, unsigned nb, float& u, float& v) {
#ifdef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
    const unsigned b = row * nb + lane;
#else
    const unsigned b = mul24_exact(row, nb) + lane;
#endif
    const auto fetch = [&](unsigned k) { return tb_fetch<kW4A4>(w,s,k*16,k*2,0); };
    const auto acc = [&](TrunkBlock t, unsigned j, float r) {
        return tb_accumulate<kW4A4>(t,q,nullptr,scale,nullptr,j,r);
    };
'''
 if name=='lean': pair+='''    auto a = fetch(b), c = fetch(b+nb);
    u = v = 0.f;
    unsigned j = lane;
    #pragma nounroll
    for (; j+32 < nb; j+=32) {
        const auto na = fetch(b+j-lane+32), nc = fetch(b+j-lane+32+nb);
        u = acc(a,j,u); v = acc(c,j,v);
        a = na; c = nc;
    }
    u = acc(a,j,u); v = acc(c,j,v);
'''
 else: pair+='''    auto a = fetch(b), c = fetch(b+nb), d = fetch(b+32), e = fetch(b+nb+32);
    u = acc(d,lane+32,acc(a,lane,0.f));
    v = acc(e,lane+32,acc(c,lane,0.f));
    #pragma nounroll
    for (unsigned j = 64; lane+j < nb; j+=32) {
        a = fetch(b+j); c = fetch(b+j+nb);
        u = acc(a,lane+j,u); v = acc(c,lane+j,v);
    }
'''
 pair+='}\n} // namespace vjraw\n'
 text=main.replace('#include "vj_ds41_raw_wob_bar0.hip"',bar.replace('namespace vjwob {',pair+'\nnamespace vjwob {')).replace('#include "vj_ds41_raw_mega_recv.hip"',recv)
 if name=='batch':
  text=text.replace('    u = acc(d,','''#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
    using R = unsigned __attribute__((ext_vector_type(4)));
    asm volatile("" :: "v"(__builtin_bit_cast(R,a.lo)), "v"(__builtin_bit_cast(R,c.lo)),
                      "v"(__builtin_bit_cast(R,d.lo)), "v"(__builtin_bit_cast(R,e.lo)),
                      "v"(a.scale), "v"(c.scale), "v"(d.scale), "v"(e.scale));
#endif
    u = acc(d,''').replace('        #pragma nounroll\n        for (unsigned j=0;', '        #pragma unroll 4\n        for (unsigned j=0;')
 Path('wob40_'+name+'.hip').write_text(text)
