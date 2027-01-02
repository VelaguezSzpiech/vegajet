t=open('row3.hip').read()
def cut(a,b,new):
    global t
    i=t.index(a); j=t.index(b,i); t=t[:i]+new+t[j:]
def sub(a,b,n=1):
    global t
    assert t.count(a)==n,(t.count(a),a[:70]); t=t.replace(a,b)
cut('// Shared part of a block pair','constexpr uint32_t kPart','''// What one lane needs of a block: 16 nibble pairs' worth of weights, their fifth bits, its two scales and mins, the halves.
struct Q5Lane { uint2 lo, hi; uint32_t g24, halves; };
struct Q5Off { uint32_t lo, hi, g, h; };
__device__ __forceinline__ Q5Off q5_off(uint32_t off, uint32_t t) {
    return {off + (t << 3), off + 128u + ((t & 3u) << 3), off + 160u + (t >> 2) * 3u, off + 172u};
}
__device__ __forceinline__ Q5Lane fetch_lane(uint64_t base, const Q5Off& o) {
    const auto b = as_global<const uint8_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(base)) |
                                            (static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(base >> 32))) << 32));
    Q5Lane r;
    __builtin_memcpy(&r.lo, b + o.lo, 8);
    __builtin_memcpy(&r.hi, b + o.hi, 8);
    __builtin_memcpy(&r.g24, b + o.g, 4); // 24 scale bits of this lane's two sub-blocks, not dword aligned
    __builtin_memcpy(&r.halves, b + o.h, 4);
    return r;
}

// One block, 16 weights per lane, T tokens whose activations stay in registers. The reduction of the previous block's
// partial sums runs in between (four DPP steps, one behind each group of four weights).
template <unsigned T>
__device__ __forceinline__ void eval_q5_t(const Q5Lane& c, const float (&x0)[T][8], const float (&x1)[T][8], uint32_t ib,
                                          float (&prev)[T], float (&acc)[T]) {
    const uint32_t h0 = c.hi.x >> ib, h1 = c.hi.y >> ib;
    const float ds = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(c.halves)));
    const float dm = -static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(c.halves >> 16)));
    auto four = [&](uint32_t w, float sc, float mn, const float (&x)[T][8], unsigned j, bool first) {
        const float w0 = fmaf(ubyte_f32<0>(w), sc, mn), w1 = fmaf(ubyte_f32<1>(w), sc, mn);
        const float w2 = fmaf(ubyte_f32<2>(w), sc, mn), w3 = fmaf(ubyte_f32<3>(w), sc, mn);
        #pragma unroll
        for (unsigned k = 0; k < T; ++k) {
            float v = first ? w0 * x[k][j] : fmaf(w0, x[k][j], acc[k]);
            v = fmaf(w1, x[k][j + 1], v);
            v = fmaf(w2, x[k][j + 2], v);
            acc[k] = fmaf(w3, x[k][j + 3], v);
        }
    };
    {
        const float sc = ds * static_cast<float>(c.g24 & 63u), mn = dm * static_cast<float>((c.g24 >> 12) & 63u);
        four((c.lo.x & 0x0f0f0f0fu) | ((h0 << 4) & 0x10101010u), sc, mn, x0, 0, true);
        #pragma unroll
        for (unsigned k = 0; k < T; ++k) prev[k] = dpp_add_xor1_nonop(prev[k], acc[T - 1]);
        __builtin_amdgcn_sched_barrier(0);
        four((c.lo.y & 0x0f0f0f0fu) | ((h1 << 4) & 0x10101010u), sc, mn, x0, 4, false);
        #pragma unroll
        for (unsigned k = 0; k < T; ++k) prev[k] = dpp_add_xor2_nonop(prev[k], acc[T - 1]);
    }
    __builtin_amdgcn_sched_barrier(0);
    {
        const float sc = ds * static_cast<float>((c.g24 >> 6) & 63u), mn = dm * static_cast<float>((c.g24 >> 18) & 63u);
        four(((c.lo.x >> 4) & 0x0f0f0f0fu) | ((h0 << 3) & 0x10101010u), sc, mn, x1, 0, false);
        #pragma unroll
        for (unsigned k = 0; k < T; ++k) prev[k] = dpp_add_shr4_nonop(prev[k], acc[T - 1]);
        __builtin_amdgcn_sched_barrier(0);
        four(((c.lo.y >> 4) & 0x0f0f0f0fu) | ((h1 << 3) & 0x10101010u), sc, mn, x1, 4, false);
        #pragma unroll
        for (unsigned k = 0; k < T; ++k) prev[k] = dpp_add_shr8_nonop(prev[k], acc[T - 1]);
    }
    __builtin_amdgcn_sched_barrier(0);
}

''')
sub('struct XRegs { float x0[T][8], x1[T][8], s0[T], s1[T]; };','struct XRegs { float x0[T][8], x1[T][8]; };')
cut('        const float* a = r.x0[k]; const','    }\n}','')
# q5k
cut('    const uint32_t g = t >> 2, ib = g << 1;\n    const bool g_lt2 = g < 2u;\n    const uint32_t sel = (g == 0u) ? 0x0c020100u : (g == 1u) ? 0x0c050403u : (g == 2u) ? 0x0c040302u : 0x0c070605u;\n    const uint32_t t8 = t << 3, step','    __syncthreads();','''    const uint32_t ib = (t >> 2) << 1, step = side * row_bytes, dslot = side * nblk;
    const Q5Off off = q5_off(__mul24(rs, row_bytes) + __mul24(blk, 176u), t);
    uint32_t slot = __mul24(rs, nblk) + blk;
    // rows is a multiple of side for every shape in use (the caller checks), so no tail loop exists here
    float prev[T] = {}, cur[T];
    uint64_t p = reinterpret_cast<uint64_t>(w);
    Q5Lane t0 = fetch_lane(p, off), t1;
    const bool last = t == 15u;
    uint32_t left = n / side;
    #pragma nounroll
    for (bool first = true;; first = false) {
        if (left > 1u) { p += step; t1 = fetch_lane(p, off); }
        __builtin_amdgcn_sched_barrier(0);
        eval_q5_t<T>(t0, x.x0, x.x1, ib, prev, cur);
        if (!first) { if (last) put<T>(part, slot, prev); slot += dslot; }
        if (left == 1u) break;
        if (left > 2u) { p += step; t0 = fetch_lane(p, off); }
        __builtin_amdgcn_sched_barrier(0);
        eval_q5_t<T>(t1, x.x0, x.x1, ib, cur, prev);
        if (last) put<T>(part, slot, cur);
        slot += dslot;
        left -= 2u;
        if (!left) { 
            #pragma unroll
            for (unsigned k = 0; k < T; ++k) cur[k] = prev[k];
            break;
        }
    }
    reduce_put<T>(part, slot, t, cur);
''')
i=t.index('__forceinline__ void q5k_gu_stationary')
h,t=t[:i],t[i:]
cut('    const uint32_t g = t >> 2, ib','    __syncthreads();','''    const uint32_t ib = (t >> 2) << 1;
    const Q5Off off = q5_off(__mul24(blk, 176u), t);
    uint32_t slot = blk;
    float prev[T] = {}, cur[T];
    uint64_t pg = reinterpret_cast<uint64_t>(wg), pu = reinterpret_cast<uint64_t>(wu);
    const bool last = t == 15u;
    Q5Lane cg = fetch_lane(pg, off);
    #pragma nounroll
    for (uint32_t i = 0u;;) {
        const Q5Lane cu = fetch_lane(pu, off);
        __builtin_amdgcn_sched_barrier(0);
        eval_q5_t<T>(cg, x.x0, x.x1, ib, prev, cur);
        if (i > 0u) { if (last) put<T>(part, slot, prev); slot += nblk; }
        ++i;
        if (i < n) { pg += row_bytes; pu += row_bytes; cg = fetch_lane(pg, off); }
        __builtin_amdgcn_sched_barrier(0);
        eval_q5_t<T>(cu, x.x0, x.x1, ib, cur, prev);
        if (last) put<T>(part, slot, cur);
        slot += nblk;
        if (i >= n) break;
    }
    reduce_put<T>(part, slot, t, prev);
''')
t=h+t
open('row3b.hip','w').write(t)
