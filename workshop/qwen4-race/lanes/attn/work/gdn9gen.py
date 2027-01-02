from pathlib import Path
w=Path('work')
s=(w/'base9.hip').read_text() # vj_q4_attn.hip as of 7b4950f9
s=s[s.index('extern "C" __global__ __launch_bounds__(1024) void vj_q4_gdn_defer'):s.index('// Materialize before falling back')]
def sub(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
sub('extern "C" __global__ __launch_bounds__(1024) void vj_q4_gdn_defer(const GdnReplayKA ka) {','''template<uint32_t T,bool Gate,bool First,bool Prefetch,bool Order>
__device__ __forceinline__ void scheduled_gdn(const GdnReplayKA& ka) {
    constexpr uint32_t rows=T/16u, reps=128u/rows, step=rows*32u;
    __shared__ float factor[2];''')
sub('const uint32_t tid = threadIdx.x, hv = blockIdx.x, m = blockIdx.y, hk = hv >> 1;', 'const uint32_t tid = threadIdx.x, m = Order ? blockIdx.x : blockIdx.y;')
sub('    const uint64_t head =', '''    uint32_t hv=blockIdx.x;
    if constexpr(Order){
        const uint32_t h=blockIdx.y,g=a.v_heads==12?3u:2u;
        hv=h<4*g? (h%g)*4+((3u-h/g-pos)&3u) : h;
    }
    const uint32_t hk=hv>>1;
    const uint64_t head =''')
sub('    if (tid < kGdnLength) previous[tid] = record[tid];','''    if (tid < kGdnLength) previous[tid] = record[tid];
    if constexpr(T==512) if(tid+512<kGdnLength)previous[tid+512]=record[tid+512];''')
start=s.index('    const uint32_t r = tid >> 4'); end=s.index('    __syncthreads();',start)
meta=s[start:s.index('    const float bias',start)]
calc=s[s.index('    const float bias',start):s.index('    float4* base',start)]
base=s[s.index('    float4* base',start):s.index('    const float4 a0',start)]
s=s[:start]+'''    if constexpr(!First){a0=base[0];a1=base[16];Q4_SCHED_BARRIER();}
    float4 b0{},b1{};
'''+s[end:]
sub('    const uint32_t k_off =',meta+base+'''    float4 a0{},a1{};
    if constexpr(First){a0=base[0];a1=base[16];Q4_SCHED_BARRIER();}
    const uint32_t k_off =''')
sub('    __syncthreads();\n    if (tid < 256u) {','''    if constexpr(Gate) if(tid==(T==512?384u:512u)){
'''+calc+'''        factor[0]=beta; factor[1]=decay;
    }
    __syncthreads();
    float gateB,gateD;
    if constexpr(Gate){gateB=factor[0];gateD=factor[1];}
    else {
'''+calc+'''        gateB=beta;gateD=decay;
    }
    const float beta=gateB,decay=gateD;
    if (tid < 256u) {''')
sub('    for (uint32_t vt = 0; vt < 2; ++vt) {\n        const uint32_t vi = (vt << 6) + r;\n        float4 s0 = vt ? b0 : a0, s1 = vt ? b1 : a1;','''    for (uint32_t vt = 0; vt < reps; ++vt) {
        const uint32_t vi = vt*rows + r;
        float4 s0 = vt ? (Prefetch?b0:base[vt*step]) : a0;
        float4 s1 = vt ? (Prefetch?b1:base[vt*step+16]) : a1;''')
sub('        if (!vt) {','        if (Prefetch && vt+1<reps) {')
sub('b0 = base[2048]; b1 = base[2064];','b0 = base[(vt+1)*step]; b1 = base[(vt+1)*step+16];')
sub('base[vt * 2048] = s0; base[vt * 2048 + 16] = s1;', 'base[vt*step] = s0; base[vt*step+16] = s1;')
sub('    const float4 k0 = reinterpret_cast<const float4*>(k)[c], k1 = reinterpret_cast<const float4*>(k)[16 + c];','')
sub('        s0.x *= decay;', '''        uint32_t col=c;
#ifndef Q4_EMU
        asm("" : "+v"(col));
#endif
        const float4 k0=reinterpret_cast<const float4*>(k)[col],k1=reinterpret_cast<const float4*>(k)[16+col];
        s0.x *= decay;''')
sub('const float4 q0 = reinterpret_cast<const float4*>(q)[c], q1 = reinterpret_cast<const float4*>(q)[16 + c];','const float4 q0 = reinterpret_cast<const float4*>(q)[col], q1 = reinterpret_cast<const float4*>(q)[16 + col];')
with (w/'gdn9.inc').open('w') as f,(w/'gdn9.run').open('w') as r:
 f.write(s)
 f.write('#ifdef HOST\n#define FASTOCC(n)\n#else\n#define FASTOCC(n) __attribute__((amdgpu_waves_per_eu(n)))\n#endif\n')
 for T in (512,1024):
  for gate,first,prefetch in ((0,0,1),(1,0,1),(1,1,1),(1,1,0),(0,1,0)):
   for order in (0,1):
    occ=6 if prefetch else 8
    name=f'vj_q4_sched_{T}_{gate}_{first}_{prefetch}_{order}'
    f.write(f'extern "C" __global__ __launch_bounds__({T}) FASTOCC({occ}) void {name}(GdnReplayKA ka) {{scheduled_gdn<{T},{gate},{first},{prefetch},{order}>(ka);}}\n')
    r.write(f'RUN({name},{T},{order})\n')
