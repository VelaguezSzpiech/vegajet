// Hy4.1 batched prefill, lane pq: dense Q8_0 products as ONE EVEN STREAM of tiles, with 24-bit fixed-point activations (v_dot4) or FP32.
// The work of a launch is a line of tiles (64 rows x 64 columns x 32 tokens). Group i of W takes tiles [i T / W, (i + 1) T / W): every
// group has the same work whatever the shape, so no last round of a few groups. Bits do not depend on timing: the partials of a
// (32 tokens, 64 rows) block are added in the order of the groups by the one that arrives last. Nobody waits for another group.
//   x fixed point: per 32 columns and token X = rint(x * S) in 24 bits, split in signed bytes d0 d1 d2 (exact), xs = 256 / S
//   planes u32[grp][cols / 4][3: d2 d1 d0][32 tokens], xs f32[grp][cols / 32][32]
//   sum over 32 columns: ((sum w d2 + 128) >> 8) + sum w d1 + (sum w d0 << 8), exact but for the last shift (half a unit of about 6e6)
#include "vj_hy41_prefill_common.hiph"
#define VJ_FI __device__ __forceinline__
typedef uint32_t VjU16 __attribute__((ext_vector_type(16)));
typedef float VjF16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) VjU16* VjUS;
typedef const __attribute__((address_space(4))) VjF16* VjFS;
enum { kTokenMajor = 1u };
struct VjHy41PqQuantArgs { uint64_t x, planes, xs; uint32_t cols, groups; };
// rb_end[i]: end of matrix i in blocks of 64 rows, counted over all matrices of the launch (unused ones repeat the last)
// mats > 1: one matrix per head, all of rb_end[0] blocks, group g takes matrix g % mats of w[0]; groups counts them all. x_cols, y_rows: distance of the
// groups in x and y (0 = cols, rows of the matrix)
struct VjHy41PqArgs { uint64_t x, xs, scratch, count; uint64_t w[4], y[4]; uint32_t rb_end[4], flags[4]; uint32_t cols, groups, stride, workers, parts_max, mats, x_cols, y_rows; };
enum { kD4 = 0, kQ8 = 1, kF32 = 2, kQ8R2 = 3 };      // kQ8R2: two rows per lane, 16 tokens
#ifdef VJ_EMU
#define VJ_FENCE()
VJ_FI int32_t vj_sdot4(uint32_t a, uint32_t b, int32_t c) { for (int i = 0; i < 4; ++i) c += int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i))); return c; }
#else
#define VJ_FENCE() __builtin_amdgcn_sched_barrier(0)
VJ_FI int32_t vj_sdot4(uint32_t a, uint32_t b, int32_t c) { return __builtin_amdgcn_sdot4((int32_t)a, (int32_t)b, c, false); }
#endif

// lanes 0..31: tokens of block 2 * bx, 32..63: of block 2 * bx + 1. grid x = cols / 64, y = groups
VJ_FI void vj_pq_quant(const VjHy41PqQuantArgs& a) {
    const uint32_t t = threadIdx.x & 31u, blk = blockIdx.x * 2u + (threadIdx.x >> 5), grp = blockIdx.y;
    const uint64_t xb = a.x + (((uint64_t)grp * a.cols + blk * 32u) * 32u + t) * 4u;
    float v[32], mx = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { v[i] = vj_ld<float>(xb + i * 128u); mx = fmaxf(mx, fabsf(v[i])); }
    constexpr float kMax = 8355711.f;                       // 127 * 65536 + 127 * 256 + 127
    const bool some = mx > 1e-30f; const float S = some ? kMax / mx : 0.f;
    vj_st<float>(a.xs + (((uint64_t)grp * (a.cols >> 5) + blk) * 32u + t) * 4u, some ? mx * (256.f / kMax) : 0.f);
    const uint64_t pb = a.planes + (((uint64_t)grp * (a.cols >> 2) + blk * 8u) * 96u + t) * 4u;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint32_t p0 = 0, p1 = 0, p2 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t X = (int32_t)rintf(v[4 * q + j] * S); X = X > 8355711 ? 8355711 : X < -8355711 ? -8355711 : X;
            const int32_t d2 = (int32_t)(int8_t)X; X = (X - d2) >> 8; const int32_t d1 = (int32_t)(int8_t)X, d0 = (X - d1) >> 8;
            p2 |= (uint32_t(d2) & 255u) << (8 * j); p1 |= (uint32_t(d1) & 255u) << (8 * j); p0 |= (uint32_t(d0) & 255u) << (8 * j);
        }
        vj_st<uint32_t>(pb + q * 384u, p2); vj_st<uint32_t>(pb + q * 384u + 128u, p1); vj_st<uint32_t>(pb + q * 384u + 256u, p0);
    }
}
// one block of 32 columns, 32 tokens. px: planes of this block, sx: its 32 scales
VJ_FI void vj_pq_block_d4(float* acc, uint64_t w, uint64_t ws_at, uint64_t px, uint64_t sx) {
    const float ws = vj_h2f(vj_ld<uint16_t>(ws_at));
    const VjU4 w0 = vj_ld<VjU4>(w), w1 = vj_ld<VjU4>(w + 16u); const uint32_t wq[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto S = [&](int k) { return *(VjUS)(px + (uint64_t)((k & 7) * 384 + (k >> 3) * 128 + h * 64)); };
        int32_t d[16], e[16];
        const auto use = [&](int k, const VjU16& x) {
            const uint32_t q = wq[k & 7];
            if (k < 16) {
#pragma unroll
                for (int t = 0; t < 16; ++t) d[t] = vj_sdot4(q, x[t], k == 0 ? 128 : d[t]);
                if (k == 7) {
#pragma unroll
                    for (int t = 0; t < 16; ++t) d[t] >>= 8; }
            } else {
#pragma unroll
                for (int t = 0; t < 16; ++t) e[t] = vj_sdot4(q, x[t], k == 16 ? 0 : e[t]);
            }
        };
        VjU16 a0 = S(0), a1 = S(1);
#pragma unroll
        for (int s = 0; s < 12; ++s) {
            VJ_FENCE();
            VjU16 b0, b1; if (s < 11) { b0 = S(2 * s + 2); b1 = S(2 * s + 3); }
            VJ_FENCE();
            use(2 * s, a0); use(2 * s + 1, a1);
            if (s < 11) { a0 = b0; a1 = b1; }
        }
        VJ_FENCE();
        const VjF16 xs = *(VjFS)(sx + h * 64u);
#pragma unroll
        for (int t = 0; t < 16; ++t) acc[16 * h + t] += (float)(int32_t)(((uint32_t)e[t] << 8) + (uint32_t)d[t]) * ws * xs[t];
        VJ_FENCE();
    }
}
// FP32 products of a run of n blocks (Q8: 32 columns each, F32: 16). Two scalar buffers of 32 tokens take turns: while one is multiplied, the other
// loads, and a wait never meets a load that was only just asked for (scalar loads return in any order, so every wait is for all of them).
// Weights are asked for 16 (F32: 4) columns ahead in the same way. The last step reads its own first words again instead of going past the end.
template <bool W32> VJ_FI void vj_pq_run_f32(float* acc, uint64_t w, uint64_t sk, uint64_t x, uint32_t n, uint32_t lane) {
    constexpr int C = W32 ? 16 : 32, Q = W32 ? 4 : 16;                  // columns per block, columns per 16 bytes of weights
    const auto S = [](uint64_t p) { return *(VjFS)p; };
    VjF16 a = S(x), e = S(x + 64u); VjU4 qn = vj_ld<VjU4>(w); uint32_t sn = 0; if constexpr (!W32) sn = vj_ld<uint16_t>(sk);
#pragma nounroll
    for (; n; --n) {
        const bool more = n > 1; const uint64_t wn = more ? w + (W32 ? 64u : 32u) : w, xn = more ? x + C * 128u : x;
#if !defined(VJ_EMU) && !defined(VJ_NO_AHEAD)
        // The waves of a unit reach a column together and would all wait for card memory: 64 lanes read one word of each line of the next 32 columns,
        // so the scalar reads find them in the L2. The words themselves are not used.
        VJ_FENCE(); if constexpr (!W32) { const uint32_t ahead = *(const volatile __attribute__((address_space(1))) uint32_t*)(xn + lane * 64u); __asm__ volatile("" : : "v"(ahead)); } VJ_FENCE();
#endif
        VjU4 q = qn; const float s = W32 ? 1.f : vj_h2f(sn);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (c % Q == 0) {
                VJ_FENCE();
                if (c) q = qn;
                qn = vj_ld<VjU4>(c + Q < C ? w + (c / Q + 1) * 16u : wn);
                if constexpr (!W32) if (c + Q >= C) { sk = more ? sk + 2u : sk; sn = vj_ld<uint16_t>(sk); }
            }
            float v;
            if constexpr (W32) { const uint32_t u = q[c & 3]; __builtin_memcpy(&v, &u, 4); }
            else { const uint32_t u = q[(c >> 2) & 3]; v = ((c & 3) == 0 ? vj_i8<0>(u) : (c & 3) == 1 ? vj_i8<1>(u) : (c & 3) == 2 ? vj_i8<2>(u) : vj_i8<3>(u)) * s; }
            const uint64_t nx = c + 1 < C ? x + (c + 1) * 128u : xn;
            VJ_FENCE();
            acc[0] += v * a[0]; acc[16] += v * e[0];                         // waits for this column, before the next one is asked for
            VJ_FENCE();
            const VjF16 b = S(nx), d = S(nx + 64u);
            VJ_FENCE();
#pragma unroll
            for (int t = 1; t < 16; ++t) acc[t] += v * a[t];
#pragma unroll
            for (int t = 1; t < 16; ++t) acc[16 + t] += v * e[t];
            a = b; e = d;
        }
        w = wn; x = xn;
    }
    VJ_FENCE();
}
// Two rows per lane, 16 tokens: every line of x read by a scalar load serves 32 products of a wave instead of 16. The scalar caches (one of 16 KB for
// up to three units) deliver at most about 2.4 lines per cycle for the whole card (MEASURED, lane pq2); one row per lane would need 3.75 at full speed.
// acc[0..15]: row 0, acc[16..31]: row 1. down: bytes to 64 rows further, sk: from the first weight to its scale. One step = two columns, touched before the next two are asked for.
VJ_FI void vj_pq_run_r2(float* acc, uint64_t w, uint32_t down, uint32_t sk, uint64_t x, uint32_t n, uint32_t lane) {
    const auto S = [](uint64_t p) { return *(VjFS)p; };
    VjU4 n0 = vj_ld<VjU4>(w), n1 = vj_ld<VjU4>(w + down); uint32_t h0 = vj_ld<uint16_t>(w + sk), h1 = vj_ld<uint16_t>(w + down + sk);
#pragma nounroll
    for (; n; --n) {
        const uint64_t xn = n > 1 ? x + 4096u : x;
#if !defined(VJ_EMU) && !defined(VJ_NO_AHEAD)
        VJ_FENCE(); { const uint32_t ahead = *(const volatile __attribute__((address_space(1))) uint32_t*)(xn + (lane & 31u) * 128u); __asm__ volatile("" : : "v"(ahead)); } VJ_FENCE();
#endif
        VjF16 a = S(x), e = S(x + 128u);                                     // not carried over from the last block: the compiler would spill it
        VjU4 q0 = n0, q1 = n1; const float s0 = vj_h2f(h0), s1 = vj_h2f(h1);
#pragma unroll
        for (int c = 0; c < 32; c += 2) {
            if ((c & 15) == 0) {
                VJ_FENCE();
                if (c) { q0 = n0; q1 = n1; if (n > 1) { w += 32u; sk -= 30u; } n0 = vj_ld<VjU4>(w); n1 = vj_ld<VjU4>(w + down); h0 = vj_ld<uint16_t>(w + sk); h1 = vj_ld<uint16_t>(w + down + sk); }
                else { n0 = vj_ld<VjU4>(w + 16u); n1 = vj_ld<VjU4>(w + down + 16u); }
            }
            const auto code = [&](const VjU4& q, int i) { const uint32_t u = q[(i >> 2) & 3]; return (i & 3) == 0 ? vj_i8<0>(u) : (i & 3) == 1 ? vj_i8<1>(u) : (i & 3) == 2 ? vj_i8<2>(u) : vj_i8<3>(u); };
            const float u0 = code(q0, c) * s0;
            VJ_FENCE();
            acc[0] += u0 * a[0];                                             // waits for both columns, before the next ones are asked for
            VJ_FENCE();
            VjF16 b, d; if (c < 30) { b = S(x + (c + 2) * 128u); d = S(x + (c + 3) * 128u); }
            VJ_FENCE();
#pragma unroll
            for (int t = 1; t < 16; ++t) acc[t] += u0 * a[t];
            VJ_FENCE();
            const float u1 = code(q1, c) * s1;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[16 + t] += u1 * a[t];
            VJ_FENCE();
            const float v0 = code(q0, c + 1) * s0;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[t] += v0 * e[t];
            VJ_FENCE();
            const float v1 = code(q1, c + 1) * s1;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[16 + t] += v1 * e[t];
            if (c < 30) { a = b; e = d; }
        }
        x = xn;
    }
    VJ_FENCE();
}
VJ_FI void vj_pq_out(uint64_t y, uint32_t token_major, uint32_t rows, uint32_t grp, uint32_t row, const float* s) {
    if (token_major) {
#pragma unroll
        for (int t = 0; t < 32; ++t) vj_st<float>(y + (uint64_t)grp * rows * 128u + (t * rows + row) * 4u, s[t]);
    } else {
#pragma unroll
        for (int t = 0; t < 32; t += 4) vj_st<VjF4>(y + (((uint64_t)grp * rows + row) << 7) + 4 * t, VjF4{s[t], s[t + 1], s[t + 2], s[t + 3]});
    }
}
// lane, id: of this group. args(): the arguments, read again at every use, so they do not occupy scalar registers inside the product loop.
// arrive(p, n): 1 + number of groups that were there before, seen by all lanes
struct VjPqPlace { uint32_t r, grp, b, m, first, rows, row; };
VJ_FI VjPqPlace vj_pq_place(const VjHy41PqArgs& a, uint32_t r, uint32_t lane) {
    const uint32_t RB = a.rb_end[3], grp = r / RB, b = r - grp * RB, m = b >= a.rb_end[1] ? (b >= a.rb_end[2] ? 3 : 2) : (b >= a.rb_end[0] ? 1 : 0), first = m ? a.rb_end[m - 1] : 0u;
    return {r, grp, b, m, first, (a.rb_end[m] - first) << 6, ((b - first) << 6) + lane};
}
template <int KIND, class Args, class Arrive> VJ_FI void vj_pq_stream(Args args, uint32_t lane, uint32_t id, uint32_t half, Arrive arrive) {
    // kQ8R2: a line of 128 rows x 32 tokens; the two waves of a group take the two halves of the tokens together, so each weight comes from card memory once
    constexpr uint32_t P = KIND == kQ8R2 ? 1u : 0u;
    uint32_t t, t1;
    { const auto& a = args(); const uint32_t T = (a.groups * a.rb_end[3] >> P) * (a.cols >> 6); t = id * T / a.workers; t1 = (id + 1) * T / a.workers; }
    while (t < t1) {
        uint64_t w, sk, x, xs = 0; uint32_t n, r;
        {
            const auto& a = args(); const uint32_t ct = a.cols >> 6; r = t / ct; const uint32_t o = t - r * ct; n = ct - o < t1 - t ? ct - o : t1 - t;
            const VjPqPlace p = vj_pq_place(a, (r << P) + half, lane); const uint32_t xc = a.x_cols ? a.x_cols : a.cols;
            w = a.w[p.m] + (uint64_t)((a.mats > 1 ? p.grp % a.mats * p.rows : 0u) + p.row) * a.stride; sk = w + a.cols + o * 4u;
            if constexpr (KIND == kD4) { x = a.x + ((uint64_t)p.grp * (xc >> 5) + 2 * o) * 3072u; xs = a.xs + ((uint64_t)p.grp * (xc >> 5) + 2 * o) * 128u; } else x = a.x + ((uint64_t)p.grp * xc + o * 64u) * 128u;
            w += (uint64_t)o * (KIND == kF32 ? 256u : 64u);
        }
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.f;
        t += n;
        if constexpr (KIND == kQ8R2) {
            // block b of a matrix (64 rows, 32 tokens of the line of tiles) stands for rows 128 (b / 2) .. + 127 and tokens 16 (b % 2) .. + 15
            const auto& a = args(); const uint32_t ct = a.cols >> 6, o = (t - n) - r * ct; const VjPqPlace p = vj_pq_place(a, (r << P) + half, lane); const uint32_t b = p.b - p.first, row = (b >> 1) * 128u + lane;
            const uint64_t base = a.w[p.m] + (uint64_t)((a.mats > 1 ? p.grp % a.mats * p.rows : 0u) + row) * a.stride + o * 64u;
            vj_pq_run_r2(acc, base, 64u * a.stride, a.cols - 60u * o, x + (b & 1u) * 64u, 2 * n, lane);
        } else
        if constexpr (KIND == kD4) {
#pragma nounroll
            for (uint32_t k = 2 * n; k; --k) { vj_pq_block_d4(acc, w, sk, x, xs); w += 32u; sk += 2u; x += 3072u; xs += 128u; }
        } else vj_pq_run_f32<KIND == kF32>(acc, w, sk, x, (KIND == kF32 ? 4 : 2) * n, lane);
        const auto& a = args(); const uint32_t ct = a.cols >> 6, W = a.workers, T = (a.groups * a.rb_end[3] >> P) * ct, rr = (r << P) + half, f = ((r * ct + 1) * W - 1) / T, parts = ((r + 1) * ct * W - 1) / T - f + 1;
        if (parts > 1) {
            uint64_t s = a.scratch + ((uint64_t)(rr * a.parts_max) * 64u + lane) * 128u;       // parts of a block 8 KB apart
            const uint64_t mine = s + (uint64_t)(id - f) * 8192u;
#pragma unroll
            for (int i = 0; i < 32; i += 4) vj_st<VjF4>(mine + 4 * i, VjF4{acc[i], acc[i + 1], acc[i + 2], acc[i + 3]});
            if (arrive(a.count + rr * 4u, parts) != parts) continue;
            VjF4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = vj_ld<VjF4>(s + 16 * i);
            for (uint32_t p = 1; p < parts; ++p) { s += 8192u;
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] += vj_ld<VjF4>(s + 16 * i); }
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[i] = v[i >> 2][i & 3];
        }
        const VjPqPlace p = vj_pq_place(a, rr, lane);
        if constexpr (KIND == kQ8R2) {
            const uint32_t b = p.b - p.first, yr = a.y_rows ? a.y_rows : p.rows;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t row = (b >> 1) * 128u + q * 64u + lane;
                if (a.flags[p.m] & kTokenMajor) {
#pragma unroll
                    for (int t = 0; t < 16; ++t) vj_st<float>(a.y[p.m] + (uint64_t)p.grp * yr * 128u + (((b & 1u) * 16u + t) * yr + row) * 4u, acc[16 * q + t]);
                } else {
#pragma unroll
                    for (int t = 0; t < 16; t += 4) vj_st<VjF4>(a.y[p.m] + (((uint64_t)p.grp * yr + row) << 7) + (b & 1u) * 64u + 4 * t, VjF4{acc[16 * q + t], acc[16 * q + t + 1], acc[16 * q + t + 2], acc[16 * q + t + 3]});
                }
            }
        } else vj_pq_out(a.y[p.m], a.flags[p.m] & kTokenMajor, a.y_rows ? a.y_rows : p.rows, p.grp, p.row, acc);
    }
}
#ifndef VJ_EMU
#define VJ_WAVE __attribute__((amdgpu_flat_work_group_size(64, 64)))
template <int KIND> VJ_FI void vj_pq_run() {
    typedef const __attribute__((address_space(4))) VjHy41PqArgs* P; const P ka = (P)__builtin_amdgcn_kernarg_segment_ptr();
    vj_pq_stream<KIND>([ka]() -> const VjHy41PqArgs& { P p = ka; __asm__ volatile("" : "+s"(p)); return *(const VjHy41PqArgs*)p; }, threadIdx.x & 63u, blockIdx.x, KIND == kQ8R2 ? (uint32_t)__builtin_amdgcn_readfirstlane(threadIdx.x >> 6) : 0u, [](uint64_t p, uint32_t parts) {
        auto* c = (__attribute__((address_space(1))) uint32_t*)p; uint32_t n = 0;
        if constexpr (KIND != kQ8R2) __syncthreads();                       // one wave: its own stores are finished by the release
        if ((threadIdx.x & 63u) == 0) { n = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u; if (n == parts) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        return __builtin_amdgcn_readfirstlane(n);
    });
}
#ifdef VJ_PQ_DOT4      // 24-bit fixed-point form, 82 registers: measured in the simulator only
extern "C" __global__ VJ_WAVE void vj_hy41_pq_quant(VjHy41PqQuantArgs a) { vj_pq_quant(a); }
extern "C" __global__ VJ_WAVE void vj_hy41_pq_stream_d4(VjHy41PqArgs) { vj_pq_run<kD4>(); }
#endif
extern "C" __global__ VJ_WAVE void vj_hy41_pq_stream_f32(VjHy41PqArgs) { vj_pq_run<kQ8>(); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void vj_hy41_pq_stream_r2(VjHy41PqArgs) { vj_pq_run<kQ8R2>(); }
extern "C" __global__ VJ_WAVE void vj_hy41_pq_stream_w32(VjHy41PqArgs) { vj_pq_run<kF32>(); }
#endif
