import re,sys
S='/srv/dev/projects/ds41-iq1m/clkern/src/ops/kernels/vj_ds41_iq1m_dense_m6_f32.hip'
t=open(S).read()
def sub(a,b,n=1):
    global t
    c=t.count(a); assert c==n,(a[:70],c,n); t=t.replace(a,b)
# --- width
sub('using namespace vegajet::ds41_iq1m_dense_inplace;\n','''using namespace vegajet::ds41_iq1m_dense_inplace;

// Lanes per work group: 512 shares one activation staging over twice the rows of the 256-lane group.
#ifndef VJ_DM6_LANES
#define VJ_DM6_LANES 512
#endif
static_assert(VJ_DM6_LANES == 256 || VJ_DM6_LANES == 512, "VJ_DM6_LANES");
''')
sub('namespace {\n\ntemplate <typename T>','namespace {\n\nconstexpr uint32_t kWaves = VJ_DM6_LANES / 64u;\nconstexpr bool kWide = kWaves == 8u; // waves 0-3 stage the lower tokens, waves 4-7 the upper ones\n\ntemplate <typename T>')
# --- q5k staging
i=t.index('// Issue L2 x loads FIRST'); j=t.index('// Branch-free, bank-conflict-free')
t=t[:i]+'''// First token staged by a wave: narrow groups 0; wide groups split the tokens over the two halves of the group.
template <bool SmallM>
__device__ __forceinline__ uint32_t stage_tok0(uint32_t part) { return (kWide && part) ? (SmallM ? 2u : 4u) : 0u; }

// Issue L2 x loads first (front of the VMEM queue).
template <bool SmallM>
__device__ __forceinline__ XHalf3 load_x_half_w64(
    uint64_t x_addr, uint32_t blk_off, uint32_t x_stride,
    uint32_t lane, uint32_t M, uint32_t part) {
    const uint32_t ln      = keep_vgpr(lane);
    const uint32_t tok_odd = ln >> 5;
    const uint32_t f4      = ln & 31u;
    const uint32_t l_seg   = f4 >> 1;
    const uint32_t l_hi    = f4 & 1u;
    const uint32_t xs_s    = keep_sgpr(x_stride);
    const uint32_t x_boff  = ((tok_odd ? xs_s : 0u) +
                              ((l_seg >> 2) << 6) + ((l_seg & 3u) << 3) + (l_hi << 2)) << 2;
    const uint32_t blk_s   = __builtin_amdgcn_readfirstlane(blk_off);
    const uint64_t x_step2 = static_cast<uint64_t>(xs_s) << 3;
    const uint32_t t0      = __builtin_amdgcn_readfirstlane(stage_tok0<SmallM>(part));
    const uint64_t xp0     = keep_sgpr(x_addr) + (static_cast<uint64_t>(blk_s) << 2) + (static_cast<uint64_t>(t0 >> 1) * x_step2);
    const float4 z{0.f, 0.f, 0.f, 0.f};
    XHalf3 out;
    out.v0 = (tok_odd + t0 < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0)), x_boff) : z;
    out.v1 = z;
    out.v2 = z;
    if constexpr (!kWide) {
        out.v1 = (tok_odd + 2u < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0 + x_step2)), x_boff) : z;
        if constexpr (!SmallM)
            out.v2 = (tok_odd + 4u < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0 + (x_step2 << 1))), x_boff) : z;
    } else if constexpr (!SmallM) {
        if (!part) out.v1 = (tok_odd + 2u < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0 + x_step2)), x_boff) : z;
    }
    return out;
}

template <bool SmallM>
__device__ __forceinline__ void store_x_half_w64(
    const XHalf3& xh, uint32_t lane, uint32_t part,
    float4 (&x_lds)[6][2][16]) {
    const uint32_t ln       = keep_vgpr(lane);
    const uint32_t tok_odd  = ln >> 5;
    const uint32_t f4       = ln & 31u;
    const uint32_t l_seg    = f4 >> 1;
    const uint32_t l_hi     = f4 & 1u;
    const uint32_t lds_slot = l_seg ^ (l_hi << 2);
    x_lds[tok_odd + stage_tok0<SmallM>(part)][l_hi][lds_slot] = xh.v0;
    if constexpr (!kWide) {
        x_lds[tok_odd + 2u][l_hi][lds_slot] = xh.v1;
        x_lds[tok_odd + 4u][l_hi][lds_slot] = xh.v2;
    } else if constexpr (!SmallM) {
        if (!part) x_lds[tok_odd + 2u][l_hi][lds_slot] = xh.v1;
    }
}

'''+t[j:]
# calls: wave_id in the loops becomes seg (0..3) + part
t=re.sub(r'(load_x_half_w64<SmallM>\([^;]*?), ln, M\)',r'\1, ln, M, part)',t)
t=re.sub(r'store_x_half_w64\((xh\d?), ln, x_lds\[wave_id\]\)',r'store_x_half_w64<SmallM>(\1, ln, part, x_lds[seg])',t)
sub('if (wave_id < 2u) xh = ','if (seg < 2u) xh = ',2); sub('if (wave_id < 2u) store','if (seg < 2u) store',2)
t=t.replace('keep_sgpr(x_u), wave_id ? 32u : 0u,','keep_sgpr(x_u), seg ? 32u : 0u,')
sub('    constexpr unsigned C = SmallM ? 3u : 6u;\n    const uint32_t ln         = keep_vgpr(lane);\n','    constexpr unsigned C = SmallM ? 3u : 6u;\n    const uint32_t seg = __builtin_amdgcn_readfirstlane(wave_id & 3u), part = __builtin_amdgcn_readfirstlane(wave_id >> 2);\n    const uint32_t ln         = keep_vgpr(lane);\n',2)
sub('stage_n0   = wave_id << 8;','stage_n0   = seg << 8;')
sub('(((wave_id >> 1) << 8) + ((wave_id & 1u) ? 32u : 0u));\n        const XHalf3','(((seg >> 1) << 8) + ((seg & 1u) ? 32u : 0u));\n        const XHalf3')
sub('__builtin_amdgcn_readfirstlane(((wave_id >> 1) << 8) + ((wave_id & 1u) ? 32u : 0u));\n\n','__builtin_amdgcn_readfirstlane((((wave_id & 3u) >> 1) << 8) + ((wave_id & 1u) ? 32u : 0u));\n\n')
# rows per group
sub('const uint32_t row_base = blockIdx.x << 4;','const uint32_t row_base = blockIdx.x * (4u * kWaves);')
sub('const uint32_t row_base = blockIdx.x << 2;','const uint32_t row_base = blockIdx.x * kWaves;')
sub('const uint32_t row_base = blockIdx.x << 3;','const uint32_t row_base = blockIdx.x * (2u * kWaves);')
sub('__launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(64)))','__launch_bounds__(VJ_DM6_LANES) __attribute__((amdgpu_num_vgpr(64)))',2)
sub('__launch_bounds__(256, 5)','__launch_bounds__(VJ_DM6_LANES)')
# --- q8 staging: tid -> stid (0..255) + part
sub('const uint32_t ltid     = keep_vgpr(tid) & 127u;','const uint32_t ltid     = keep_vgpr(tid) & 127u;\n        const uint32_t t0       = __builtin_amdgcn_readfirstlane(stage_tok0<SmallM>(part));',2)
a=t.index('__device__ __forceinline__ void run_q8_loops('); b=t.index('struct XBufClassTiled'); q=t[a:b]
q=q.replace('uint32_t tid, uint32_t lane, uint32_t lb, uint32_t M,','uint32_t tid, uint32_t lane, uint32_t lb, uint32_t part, uint32_t M,')
q=q.replace('const uint64_t xp0      = keep_sgpr(x_u) + (static_cast<uint64_t>(lb) << 10);','const uint64_t xp0      = keep_sgpr(x_u) + (static_cast<uint64_t>(lb) << 10) + (static_cast<uint64_t>(t0 >> 1) * x_step2);')
q=q.replace('const float4 xv0 = (tok_odd      < M)','const float4 xv0 = (tok_odd + t0 < M)')
q=q.replace('''        const float4 xv1 = (tok_odd + 2u < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0 + x_step2)), x_boff) : z;
        float4 xv2 = z;
        if constexpr (!SmallM) {''','''        float4 xv1 = z, xv2 = z;
        if (!kWide || (!SmallM && !part))
            xv1 = (tok_odd + 2u < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(xp0 + x_step2)), x_boff) : z;
        if constexpr (!SmallM && !kWide) {''')
q=q.replace('''x_lds[lb][tok_odd     ][l_hi][lds_slot] = xv0;
        x_lds[lb][tok_odd + 2u][l_hi][lds_slot] = xv1;
        if constexpr (!SmallM) ''','''x_lds[lb][tok_odd + t0][l_hi][lds_slot] = xv0;
        if (!kWide || (!SmallM && !part)) x_lds[lb][tok_odd + 2u][l_hi][lds_slot] = xv1;
        if constexpr (!SmallM && !kWide) ''')
q=q.replace('const uint64_t xp0 = keep_sgpr(x_u);','const uint64_t xp0 = keep_sgpr(x_u) + (static_cast<uint64_t>(t0 >> 1) * x_step2);')
q=q.replace('            xv0 = (tok_odd      < M)','            xv0 = (tok_odd + t0 < M)')
q=q.replace('            xv1 = (tok_odd + 2u < M)','            if (!kWide || (!SmallM && !part)) xv1 = (tok_odd + 2u < M)')
q=q.replace('            if constexpr (!SmallM) {\n                xv2','            if constexpr (!SmallM && !kWide) {\n                xv2')
q=q.replace('''            x_lds[0][tok_odd     ][l_hi][lds_slot] = xv0;
            x_lds[0][tok_odd + 2u][l_hi][lds_slot] = xv1;
            if constexpr (!SmallM) ''','''            x_lds[0][tok_odd + t0][l_hi][lds_slot] = xv0;
            if (!kWide || (!SmallM && !part)) x_lds[0][tok_odd + 2u][l_hi][lds_slot] = xv1;
            if constexpr (!SmallM && !kWide) ''')
t=t[:a]+q+t[b:]
sub('const uint32_t lb = __builtin_amdgcn_readfirstlane(tid >> 7);','const uint32_t lb = __builtin_amdgcn_readfirstlane((tid >> 7) & 1u);\n    const uint32_t part = __builtin_amdgcn_readfirstlane(tid >> 8);')
t=t.replace('a.x_stride, tid, lane, lb, M, r1_delta,','a.x_stride, tid, lane, lb, part, M, r1_delta,')
sub('    uint32_t pad[256]; // 1 KiB: LDS 13,312 B selects 4-wave/SIMD class (<=64 VGPR free)\n','#if VJ_DM6_LANES == 256\n    uint32_t pad[256]; // 1 KiB: LDS 13,312 B selects 4-wave/SIMD class (<=64 VGPR free)\n#endif\n')
open('dense_wide.hip','w').write(t)
