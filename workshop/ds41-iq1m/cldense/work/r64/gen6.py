s=open('final1.hip').read()
a=s.index('AI float block('); head=s[:a]
body='''
template <int F> AI void chain6(const uint32_t* d, const K<float>* xs, uint32_t col, float* a) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float x[6][4];
        #pragma unroll
        for (int k = 0; k < 6; ++k)
            #pragma unroll
            for (int j = 0; j < 4; ++j) x[k][j] = xs[k][int64_t(col + 4 * h + j)];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t p = field<F>(d[2 * h + j]);
            #pragma unroll
            for (int k = 0; k < 6; ++k) a[k] = (h | j) ? mixlo(p, x[k][2 * j], a[k]) : mix0(p, x[k][0]);
            #pragma unroll
            for (int k = 0; k < 6; ++k) a[k] = mixhi(p, x[k][2 * j + 1], a[k]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}
extern "C" __global__ __launch_bounds__(64, WAVES6) __attribute__((amdgpu_num_vgpr(VG6)))
void q5k_r64_m6(R64M6Args a) {
    const uint32_t tid = threadIdx.x, blk = blockIdx.x, rs = blockIdx.y;
    const uint32_t nblk = a.nblk, grp = rs / a.sets, xst = a.xstride;
    const auto w = (G<const uint8_t>)(a.w + (uint64_t)(rs * nblk + blk) * 11264u);
    const uint64_t xb = a.x + (uint64_t)((grp * nblk + blk) << 10);
    K<float> xs[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) xs[k] = (K<float>)xb + (uint64_t)k * xst;
    const auto xv = (G<const float>)xb;
    float q[3][8]; uint32_t d[44];
    #pragma unroll
    for (int k = 0; k < 3; ++k) __builtin_memcpy(q[k], xv + (2 * k + (tid >> 5)) * xst + ((tid & 31u) << 3), 32);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int c = 0; c < 11; ++c) {
        __builtin_memcpy(d + (c ? 4 * (c - 1) : 40), w + 1024 * c + (tid << 4), 16);
        __builtin_amdgcn_sched_barrier(0);
    }
    float s[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) s[k] = ((q[k][0] + q[k][1]) + (q[k][2] + q[k][3])) + ((q[k][4] + q[k][5]) + (q[k][6] + q[k][7]));
    __builtin_amdgcn_sched_barrier(0);
    const uint32_t h0 = d[40], h1 = d[41], h2 = d[42], h3 = d[43];
    const float ds = (float)__builtin_bit_cast(_Float16, (uint16_t)h3), dm = (float)__builtin_bit_cast(_Float16, (uint16_t)(h3 >> 16));
    const float dsA = __builtin_ldexpf(ds, 24), dsB = __builtin_ldexpf(ds, 19);
    Tree tr[6]; float out[6]; uint32_t gat[8];
    float sc0 = 0, sc1 = 0, mn0 = 0, mn1 = 0;
    #pragma unroll
    for (uint32_t t = 0; t < 16; ++t) {
        const uint32_t g = t >> 2, o = t / 3u, f = t % 3u, i0 = (g << 6) + ((t & 3u) << 3);
        if ((t & 3u) == 0u) {
            const uint32_t v = g == 0 ? h0 : g == 1 ? __builtin_amdgcn_alignbit(h1, h0, 24) : g == 2 ? __builtin_amdgcn_alignbit(h2, h1, 16) : (h2 >> 8);
            sc0 = cvt6(v, 0); sc1 = cvt6(v, 6); mn0 = cvt6(v, 12); mn1 = cvt6(v, 18);
        }
        float d0[6], d1[6];
        if (t < 15u) {
            const uint32_t* p = d + 8 * o;
            if (f == 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) gat[k] = o == 0 ? (p[k] & 0x04000400u) : ((gat[k] << 1) | (p[k] & 0x04000400u));
            }
            if (f == 0) { chain6<0>(p, xs, i0, d0); chain6<0>(p + 4, xs, i0 + 32, d1); }
            if (f == 1) { chain6<1>(p, xs, i0, d0); chain6<1>(p + 4, xs, i0 + 32, d1); }
            if (f == 2) { chain6<2>(p, xs, i0, d0); chain6<2>(p + 4, xs, i0 + 32, d1); }
        } else {
            uint32_t e[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) e[k] = gat[k] << 1;
            chain6<2>(e, xs, i0, d0); chain6<2>(e + 4, xs, i0 + 32, d1);
        }
        #pragma unroll
        for (uint32_t k = 0; k < 6; ++k) {
            const float A = fmaf(sc0, d0[k], sc1 * d1[k]);
            const uint32_t hl = (k & 1u) << 5;
            const float l0 = lane(s[k >> 1], hl + (g << 3) + (t & 3u)), l1 = lane(s[k >> 1], hl + (g << 3) + 4u + (t & 3u));
            const float B = fmaf(mn0, l0, mn1 * l1);
            push(tr[k], t, fmaf((f == 1u && t < 15u) ? dsB : dsA, A, -(dm * B)), out[k]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    const auto part = (G<float>)(a.part + (uint64_t)(rs * nblk) * 1536u);
    #pragma unroll
    for (uint32_t k = 0; k < 6; ++k) part[(blk * 6u + k) * 64u + tid] = out[k];
    uint32_t old = 0;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_waitcnt vmcnt(0)");
    if (tid == 0u) old = __atomic_fetch_add((G<uint32_t>)(a.cnt + rs * 64ull), 1u, __ATOMIC_RELAXED);
    if (__builtin_amdgcn_readfirstlane(old) != nblk - 1u) return;
    if (tid == 0u) *(G<uint32_t>)(a.cnt + rs * 64ull) = 0u;
    float r[6] = {};
    #pragma unroll 1
    for (uint32_t b = 0; b < nblk; b += 4u) {
        uint32_t p[4][6];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            #pragma unroll
            for (uint32_t k = 0; k < 6; ++k) p[i][k] = __atomic_load_n((G<uint32_t>)part + ((b + i < nblk ? b + i : b) * 6u + k) * 64u + tid, __ATOMIC_RELAXED);
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            #pragma unroll
            for (uint32_t k = 0; k < 6; ++k) if (b + i < nblk) r[k] += __builtin_bit_cast(float, p[i][k]);
    }
    #pragma unroll
    for (uint32_t k = 0; k < 6; ++k) ((G<float>)a.y)[k * a.ystride + rs * 64u + tid] = r[k];
}
'''
open('r64_m6.hip','w').write('#ifndef WAVES6\n#define WAVES6 3\n#define VG6 84\n#endif\n'+head+body)
