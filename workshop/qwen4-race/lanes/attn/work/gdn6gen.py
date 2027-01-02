from pathlib import Path
w=Path('work')
s=Path('src/ops/kernels/q4/vj_q4_lin_attn.hip').read_text()
s=s[s.index('template<bool Early, bool StageGate'):s.index('extern "C" __global__ __launch_bounds__(1024) void vj_q4_lin_conv_gdn_m1')]
def sub(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
sub('template<bool Early, bool StageGate = false>\n__device__ __forceinline__ void conv_gdn_one(const LinAttnStepKA& a) {','''// Exact postponed state writeback. No change to convolution, the two dot products or normalization.
struct ReplayKA { LinAttnStepKA a; uint64_t saved; };
static constexpr uint32_t record_stride=260u;
template<uint32_t D, bool Stage, bool Early>
__device__ __forceinline__ void replay_body(const ReplayKA& ka) {
    constexpr bool StageGate=true;
    const auto& a=ka.a;
    __shared__ float previous[Stage ? (D-1)*record_stride : 1], deferred_delta[128];''')
sub('    const uint32_t hk = hv >> 1;', '''    const uint32_t hk = hv >> 1;
    constexpr uint32_t length=(D-1)*record_stride;
    float* record=VJ_GLOBAL_PTR(float,ka.saved)+(uint64_t(sid)*a.v_heads+hv)*length;
    uint32_t* tag=reinterpret_cast<uint32_t*>(record+257u);
    const uint32_t token=*tag;
    const uint32_t n=pos && (token>>2)==pos ? token&3u:0u;
    const bool commit=((pos+hv)&(D-1))==D-1 || n>=D-1;
    if constexpr(Stage){if(tid<length) previous[tid]=record[tid];}''')
sub('        s0.x *= decay;', '''#pragma unroll 1
        for(uint32_t p=0;p<n;++p){
            const float* prior=(Stage?previous:record)+p*record_stride;
            const float4 pk0=reinterpret_cast<const float4*>(prior)[c_sub];
            const float4 pk1=reinterpret_cast<const float4*>(prior)[16+c_sub];
            const float d=prior[128+vi], g=prior[256];
            s0.x=fmaf(d,pk0.x,s0.x*g); s0.y=fmaf(d,pk0.y,s0.y*g);
            s0.z=fmaf(d,pk0.z,s0.z*g); s0.w=fmaf(d,pk0.w,s0.w*g);
            s1.x=fmaf(d,pk1.x,s1.x*g); s1.y=fmaf(d,pk1.y,s1.y*g);
            s1.z=fmaf(d,pk1.z,s1.z*g); s1.w=fmaf(d,pk1.w,s1.w*g);
        }
        Q4_SCHED_BARRIER();
        s0.x *= decay;''')
sub('        Srow[c_sub] = s0;\n        Srow[16u + c_sub] = s1;', '''        if(commit){Srow[c_sub] = s0; Srow[16u + c_sub] = s1;}
        else if(!c_sub)deferred_delta[vi]=delta;''')
sub('    // Stage 2: RMSNorm', '''    if(!commit){
        float* dst=record+n*record_stride;
        if(tid<128)dst[tid]=s_k[tid];
        else if(tid<256)dst[tid]=deferred_delta[tid-128];
        else if(tid==256)dst[256]=decay;
    }
    if(!tid)*tag=commit?0u:((pos+1u)<<2)|(n+1u);
    // Stage 2: RMSNorm''')
with (w/'gdn6.inc').open('w') as f,(w/'gdn6.run').open('w') as r:
 f.write(s)
 for D in (2,4):
  for stage in (0,1):
   for early in (0,1):
    n=f'vj_q4_replay_{D}_{stage}_{early}'
    f.write(f'extern "C" __global__ __launch_bounds__(1024) void {n}(ReplayKA a) {{replay_body<{D},{stage},{early}>(a);}}\n')
    r.write(f'RUN({n},{D})\n')
