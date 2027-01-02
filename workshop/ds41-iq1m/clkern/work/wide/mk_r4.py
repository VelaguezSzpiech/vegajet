t=open('../../src/ops/kernels/vj_ds41_iq1m_dense_m6_f32.hip').read()
t+='''
// ==== four rows per activation read ====
#ifndef R4_VGPR
#define R4_VGPR 120
#endif
namespace {
constexpr unsigned kR = 4u;
template <unsigned Count, int Nib>
__device__ __forceinline__ void accum_r4(const Q5IP (&r)[kR], uint32_t nib, uint32_t t, const float4 (&x_lds)[6][2][16], float (&acc)[kR][6]) {
    float sc[kR], nm[kR];
    #pragma unroll
    for (unsigned i = 0; i < kR; ++i) {
        const float d = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(r[i].halves)));
        const float dm = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(r[i].halves >> 16)));
        const uint32_t so = nib ? 6u : 0u;
        const uint32_t s = Nib < 0 ? bfe6_dyn(r[i].g24, so) : Nib == 0 ? (r[i].g24 & 63u) : bfe6_imm<6u>(r[i].g24);
        const uint32_t n = Nib < 0 ? bfe6_dyn(r[i].g24, so + 12u) : Nib == 0 ? bfe6_imm<12u>(r[i].g24) : r[i].g24 >> 18;
        sc[i] = d * static_cast<float>(s);
        nm[i] = -(dm * static_cast<float>(n));
    }
    #pragma unroll
    for (unsigned h = 0; h < 2u; ++h) {
        float w[kR][4];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i) {
            const uint32_t q = h ? r[i].q_hi : r[i].q_lo, hr = h ? r[i].h1_rot : r[i].h0_rot;
            const uint32_t u = Nib < 0 ? and_or_10(nib ? hr >> 1 : hr, (nib ? q >> 4 : q) & 0x0F0F0F0Fu)
                             : Nib == 0 ? and_or_10(hr, q & 0x0F0F0F0Fu) : and_or_10(hr >> 1, (q >> 4) & 0x0F0F0F0Fu);
            w[i][0] = fmaf(u8_byte<0>(u), sc[i], nm[i]); w[i][1] = fmaf(u8_byte<1>(u), sc[i], nm[i]);
            w[i][2] = fmaf(u8_byte<2>(u), sc[i], nm[i]); w[i][3] = fmaf(u8_byte<3>(u), sc[i], nm[i]);
        }
        sched_bar();
        const uint32_t slot = h ? (t ^ 4u) : t;
        float4 xb[2];
        xb[0] = x_lds[0][h][slot];
        #pragma unroll
        for (uint32_t k = 0u; k < Count; ++k) {
            if (k + 1u < Count) xb[(k + 1u) & 1u] = x_lds[k + 1u][h][slot];
            sched_bar();
            const float4& x = xb[k & 1u];
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][0], x.x, acc[i][k]);
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][1], x.y, acc[i][k]);
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][2], x.z, acc[i][k]);
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][3], x.w, acc[i][k]);
            sched_bar();
        }
        sched_bar();
    }
}
struct R4Lane { uint32_t t, ib_rot, sel; bool g_lt2; };
__device__ __forceinline__ R4Lane r4_lane(uint32_t t) {
    const uint32_t g = t >> 2;
    return {t, ((g << 1) + 28u) & 31u, q5_perm_sel_for_g(g), g < 2u};
}
} // namespace

// Group = 4 waves x 8 rows; rows must be a multiple of 8. Units of 8 rows.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(R4_VGPR)))
void vj_ds41_iq1m_dense_q5k_m6r4_f32(DenseF32Args a) {
    __shared__ XBufClassTiled xb;
    float4 (&x_lds)[4][6][2][16] = xb.v;
    const uint32_t grp = blockIdx.y, M = a.m_tokens, tid = threadIdx.x;
    const uint32_t groups = (a.add_to_out & 2u) ? a.add_to_out >> 8 : 0u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = keep_vgpr(tid & 63u);
    const uint32_t raw_row = __builtin_amdgcn_readfirstlane(unit_of_wave(a.rows, 8u, groups, blockIdx.x, wave) << 3);
    const bool idle = raw_row >= a.rows;
    const uint32_t row_w = __builtin_amdgcn_readfirstlane(idle ? 0u : raw_row);
    const uint32_t nblk = a.cols >> 8, row_bytes = nblk * kQ5BlockBytes;
    uint64_t w_u = a.w_ptr + (static_cast<uint64_t>(grp) * a.rows + row_w) * row_bytes;
    uint64_t x_u = a.x_f32 + (static_cast<uint64_t>(grp) * a.cols << 2);
    const uint32_t stage_off = __builtin_amdgcn_readfirstlane(((wave >> 1) << 8) + ((wave & 1u) ? 32u : 0u));
    const uint32_t half_w = lane >> 5, sub_k = (lane >> 4) & 1u, t = lane & 15u;
    const uint32_t hdr0 = (half_w ? 4u * row_bytes : 0u) + (sub_k ? kQ5BlockBytes : 0u);
    const R4Lane L = r4_lane(t);
    float acc[kR][6] = {};
    const uint32_t n_even = nblk & ~1u;
    #pragma nounroll
    for (uint32_t b = 0u; b < n_even; b += 2u, w_u += 2u * kQ5BlockBytes, x_u += 2048u) {
        if (b > 0u) __syncthreads();
        const XHalf3 xh = load_x_half_w64<true>(keep_sgpr(x_u), keep_sgpr(stage_off), keep_sgpr(a.x_stride), lane, M);
        Q5RawIP raw[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i) raw[i] = load_q5_inplace16(w_u + static_cast<uint64_t>(i * row_bytes), hdr0, t);
        sched_bar();
        store_x_half_w64(xh, lane, x_lds[wave]);
        lds_barrier();
        if (idle) continue;
        Q5IP r[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i) r[i] = collapse_q5_inplace(raw[i], L.g_lt2, L.ib_rot, L.sel);
        accum_r4<6u, 0>(r, 0u, t, sub_k ? x_lds[2] : x_lds[0], acc);
        accum_r4<6u, 1>(r, 1u, t, sub_k ? x_lds[3] : x_lds[1], acc);
    }
    if (nblk & 1u) { // last block: the two lane sets take its two nibbles, waves 0 and 1 stage it
        if (n_even) __syncthreads();
        XHalf3 xh{};
        if (wave < 2u) xh = load_x_half_w64<true>(keep_sgpr(x_u), wave ? 32u : 0u, keep_sgpr(a.x_stride), lane, M);
        Q5RawIP raw[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i)
            raw[i] = load_q5_inplace16(w_u + static_cast<uint64_t>(i * row_bytes), half_w ? 4u * row_bytes : 0u, t);
        sched_bar();
        if (wave < 2u) store_x_half_w64(xh, lane, x_lds[wave]);
        lds_barrier();
        if (!idle) {
            Q5IP r[kR];
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) r[i] = collapse_q5_inplace(raw[i], L.g_lt2, L.ib_rot, L.sel);
            accum_r4<6u, -1>(r, sub_k, t, sub_k ? x_lds[1] : x_lds[0], acc);
        }
    }
    const uint32_t t32 = lane & 31u;
    #pragma unroll
    for (unsigned i = 0; i < kR; ++i) {
        const uint32_t row = raw_row + half_w * 4u + i;
        if (row >= a.rows) continue;
        auto* __restrict__ out = as_global<float>(a.y_out) + static_cast<uint64_t>(grp) * a.rows + row;
        #pragma unroll
        for (uint32_t m = 0u; m < 6u; ++m) if (m < M) {
            const float v = sum32_dpp(acc[i][m]);
            if (t32 == 0u) out[static_cast<uint64_t>(m) * a.y_stride] = v;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// Shared gate and up: a wave takes four blocks of two rows (gate r, up r, gate r+1, up r+1). Units of 2 rows, blocks a multiple of 4.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(R4_VGPR)))
void vj_ds41_iq1m_dense_q5k_gu_m6r4_f32(DenseQ5kGuF32Args a) {
    __shared__ XBufClassTiled xb;
    float4 (&x_lds)[4][6][2][16] = xb.v;
    const uint32_t M = a.m_tokens, tid = threadIdx.x, groups = (a.pad0 & 0x80000000u) ? a.pad0 & 0xffffu : 0u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = keep_vgpr(tid & 63u);
    const uint32_t raw_row = __builtin_amdgcn_readfirstlane(unit_of_wave(a.rows, 2u, groups, blockIdx.x, wave) << 1);
    const bool idle = raw_row >= a.rows;
    const uint32_t row_w = __builtin_amdgcn_readfirstlane(idle ? 0u : raw_row);
    const uint32_t nblk = a.cols >> 8, row_bytes = nblk * kQ5BlockBytes;
    uint64_t off_u = static_cast<uint64_t>(row_w) * row_bytes, x_u = a.x_f32;
    const uint32_t qw = (lane >> 4) & 3u, t = lane & 15u, hdr0 = qw * kQ5BlockBytes;
    const uint32_t st0 = wave << 8;
    const R4Lane L = r4_lane(t);
    float acc[kR][6] = {};
    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; b += 4u, off_u += 4u * kQ5BlockBytes, x_u += 4096u) {
        if (b > 0u) __syncthreads();
        const XHalf3 x0 = load_x_half_w64<true>(keep_sgpr(x_u), keep_sgpr(st0), keep_sgpr(a.x_stride), lane, M);
        Q5RawIP raw[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i)
            raw[i] = load_q5_inplace16(((i & 1u) ? a.up_ptr : a.gate_ptr) + off_u + ((i & 2u) ? row_bytes : 0u), hdr0, t);
        sched_bar();
        store_x_half_w64(x0, lane, x_lds[wave]);
        lds_barrier();
        Q5IP r[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i) r[i] = collapse_q5_inplace(raw[i], L.g_lt2, L.ib_rot, L.sel);
        if (!idle) accum_r4<6u, 0>(r, 0u, t, x_lds[qw], acc);
        const XHalf3 x1 = load_x_half_w64<true>(keep_sgpr(x_u), keep_sgpr(st0 + 32u), keep_sgpr(a.x_stride), lane, M);
        __syncthreads();
        store_x_half_w64(x1, lane, x_lds[wave]);
        __syncthreads();
        if (!idle) accum_r4<6u, 1>(r, 1u, t, x_lds[qw], acc);
    }
    #pragma unroll
    for (unsigned p = 0; p < 2u; ++p) {
        if (raw_row + p >= a.rows) continue;
        #pragma unroll
        for (uint32_t m = 0u; m < 6u; ++m) if (m < M) {
            float g = sum32_dpp(acc[2u * p][m]), u = sum32_dpp(acc[2u * p + 1u][m]);
            g += __shfl_xor(g, 32); u += __shfl_xor(u, 32);
            if (lane == 0u) as_global<float>(a.y_out)[static_cast<uint64_t>(m) * a.y_stride + raw_row + p] = clamped_swiglu(g, u, a.clamp);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// Q8_0: a wave takes two blocks of four rows, 8 weights per lane and row. Units of 4 rows, even block counts, up to 6 tokens.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(R4_VGPR)))
void vj_ds41_iq1m_dense_q8_0_m6r4_f32(DenseF32Args a) {
    __shared__ float4 x_lds[2][6][2][32];
    const uint32_t M = a.m_tokens, tid = threadIdx.x, groups = (a.add_to_out & 2u) ? a.add_to_out >> 8 : 0u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = keep_vgpr(tid & 63u);
    const uint32_t raw_row = __builtin_amdgcn_readfirstlane(unit_of_wave(a.rows, 4u, groups, blockIdx.x, wave) << 2);
    const bool idle = raw_row >= a.rows;
    const uint32_t row_w = __builtin_amdgcn_readfirstlane(idle ? 0u : raw_row);
    const uint32_t nblk = a.cols >> 8, row_bytes = nblk * kQ8BlockBytes;
    uint64_t w_u = a.w_ptr + static_cast<uint64_t>(row_w) * row_bytes, x_u = a.x_f32;
    const uint32_t lb = wave >> 1, ltid = keep_vgpr(tid) & 127u, tok_odd = ltid >> 6, f4 = ltid & 63u;
    const uint32_t l_seg = f4 >> 1, l_hi = f4 & 1u, lds_slot = l_seg ^ (l_hi << 2);
    const uint32_t half_w = lane >> 5, t = lane & 31u, ib = t >> 2, blkoff = half_w ? kQ8BlockBytes : 0u;
    const uint32_t off = blkoff + (ib << 5) + ((t & 3u) << 3), offs = blkoff + 256u + (ib << 1);
    const float4 z{0.f, 0.f, 0.f, 0.f};
    float acc[kR][6] = {};
    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; b += 2u, w_u += 2u * kQ8BlockBytes, x_u += 2048u) {
        if (b > 0u) __syncthreads();
        float4 xv[3];
        #pragma unroll
        for (unsigned p = 0; p < 3u; ++p)
            xv[p] = (tok_odd + 2u * p < M) ? load_f4_bytes(as_global<const uint8_t>(keep_sgpr(x_u + (static_cast<uint64_t>(lb) << 10) + (static_cast<uint64_t>(a.x_stride) << 3) * p)),
                                                           ((tok_odd ? a.x_stride : 0u) + (f4 << 2)) << 2) : z;
        uint32_t lo[kR], hi[kR]; uint16_t hs[kR];
        #pragma unroll
        for (unsigned i = 0; i < kR; ++i) {
            GBytePtr wp = as_global<const uint8_t>(keep_sgpr(w_u + static_cast<uint64_t>(i * row_bytes)));
            ld_u64_split(wp + off, lo[i], hi[i]);
            hs[i] = ld_u16(wp + offs);
        }
        sched_bar();
        #pragma unroll
        for (unsigned p = 0; p < 3u; ++p) x_lds[lb][tok_odd + 2u * p][l_hi][lds_slot] = xv[p];
        lds_barrier();
        if (idle) continue;
        const auto& xs = half_w ? x_lds[1] : x_lds[0];
        #pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            float w[kR][4];
            #pragma unroll
            for (unsigned i = 0; i < kR; ++i) {
                const float s = static_cast<float>(__builtin_bit_cast(_Float16, hs[i]));
                const uint32_t q = h ? hi[i] : lo[i];
                w[i][0] = s * q8_byte<0>(q); w[i][1] = s * q8_byte<1>(q); w[i][2] = s * q8_byte<2>(q); w[i][3] = s * q8_byte<3>(q);
            }
            sched_bar();
            const uint32_t slot = h ? (t ^ 4u) : t;
            float4 xb[2];
            xb[0] = xs[0][h][slot];
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (k + 1u < 6u) xb[(k + 1u) & 1u] = xs[k + 1u][h][slot];
                sched_bar();
                const float4& x = xb[k & 1u];
                #pragma unroll
                for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][0], x.x, acc[i][k]);
                #pragma unroll
                for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][1], x.y, acc[i][k]);
                #pragma unroll
                for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][2], x.z, acc[i][k]);
                #pragma unroll
                for (unsigned i = 0; i < kR; ++i) acc[i][k] = fmaf(w[i][3], x.w, acc[i][k]);
                sched_bar();
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < kR; ++i) {
        if (raw_row + i >= a.rows) continue;
        #pragma unroll
        for (uint32_t m = 0u; m < 6u; ++m) if (m < M) {
            float v = sum32_dpp(acc[i][m]);
            v += __shfl_xor(v, 32);
            if (lane == 0u) as_global<float>(a.y_out)[static_cast<uint64_t>(m) * a.y_stride + raw_row + i] = v;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
'''
open('r4.hip','w').write(t)
