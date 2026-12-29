// SPDX-License-Identifier: AGPL-3.0-only
// One wave per router row. Sort the 512 expert counts into up to 300 groups.
// The low half of each prefix counts groups, the high half counts token slots.
#if M5N_GROUP != 4 && M5N_GROUP != 8
#error Expected groups of four or eight
#endif
#ifdef M5N_ROUTE_PLAN
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#include "ops/kernels/m5n/vj_m5n_router_fast.hiph"
extern "C" __global__ __launch_bounds__(64) void vj_m5n_pick(const RouterArgs a) {
    router_topk_quick_wg<false>(a, blockIdx.x);
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_group(const PlanArgs a) {
    __shared__ unsigned cnt[kExperts], base[kExperts], sums[4];
    unsigned t = threadIdx.x, n = a.M * kTopK, l = t % 64, w = t / 64;
    unsigned e = 2 * t;
    cnt[e] = cnt[e + 1] = 0;
    __syncthreads();
    unsigned idx[2], pos[2];
#pragma unroll
    for (unsigned j = 0; j < 2; j++)
        if (t + 256 * j < n) {
            idx[j] = a.ids[t + 256 * j];
            pos[j] = atomicAdd(&cnt[idx[j]], 1u);
        }
    __syncthreads();
    unsigned c = cnt[e], d = cnt[e + 1];
    unsigned x = (c << 16) + ((c + M5N_GROUP - 1) / M5N_GROUP);
    unsigned y = (d << 16) + ((d + M5N_GROUP - 1) / M5N_GROUP);
    unsigned p = x + y;
#pragma unroll
    for (unsigned k = 1; k < 64; k *= 2) {
        unsigned v = __shfl_up(p, k, 64);
        if (l >= k) p += v;
    }
    if (l == 63) sums[w] = p;
    __syncthreads();
    p += (w > 0 ? sums[0] : 0) + (w > 1 ? sums[1] : 0) + (w > 2 ? sums[2] : 0);
    base[e] = p - x - y;
    base[e + 1] = p - y;
    if (t == 255) *a.nitems = p & 65535;
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 2; j++)
        if (t + 256 * j < n) {
            unsigned expert = idx[j], i = pos[j], u = base[expert], h = i % M5N_GROUP;
            Item& it = a.items[(u & 65535) + i / M5N_GROUP];
            if (!h) {
                it.ntok = min(unsigned(M5N_GROUP), cnt[expert] - i);
                it.expert = expert;
                it.pad[0] = (u >> 16) + i;
            }
            // Each token writes its own byte. The high two bytes are always ignored.
            ((unsigned char*)it.tok)[4 * (h / 2) + (h & 1)] = (t + 256 * j) / kTopK;
            a.tokref[t + 256 * j] = (u >> 16) + i;
        }
}
#else
#ifdef M5N_ROUTE_UP
#define UP 1
#define STRIP (M5N_GROUP == 8 ? 1 : 2)
#define BLOCK 256
#include "ops/kernels/m5n/vj_m5n_moe_m_body.hiph"
#else
#define UP 0
#define STRIP 2
#define BLOCK 1024
#define VJ_GEMV_ROWS 2
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#ifdef M5N_FUSED_ROWS
#ifdef M5N_INT8_ROWS
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
#else
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
#endif
__device__ static __forceinline__ void compact_rows(const DownMixFastKA* k) {
    const unsigned t = blockIdx.x;
    float* x = k->ar.x + t * 3072 + threadIdx.x;
    float u[3];
#pragma unroll
    for (unsigned e = 0; e < 3; e++)
        u[e] = x[1024 * e];
#ifdef M5N_INT8_ROWS
    if (!row8::Exchange<1024>::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;
#else
    if (!row_fp16::fetch(*(const AllreduceKA*)&k->ar, t, u)) return;
#endif
#pragma unroll
    for (unsigned e = 0; e < 3; e++)
        x[1024 * e] = u[e];
    write_mix_wg<true>(*(const WriteMixKA*)&k->mix, t, u);
}
#endif
#endif
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
using namespace m5n;
// Four adjacent lanes share one expert output. Each weight fragment is reused for every assigned token.
struct Acts {
#if M5N_GROUP == 8
    uint4 q[M5N_GROUP][UP ? 48 : 88];
#else
    uint2 q[M5N_GROUP][UP ? 96 : 176];
#endif
    float s[M5N_GROUP][UP ? 24 : 44];
};
template <unsigned T> __device__ __forceinline__ void dp(const uint4& w, float d, unsigned k, const Acts& x, float* a) {
    unsigned u[4] = {w.x, w.y, w.z, w.w};
    uint2 dec[4];
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        dec[j] = make_uint2(e2m1_twice(u[j]), e2m1_twice(u[j] >> 4));
        VJ_SCHED_BARRIER();
    }
    VJ_SCHED_BARRIER();
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        int p = 0;
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
#if M5N_GROUP == 8
            auto p4 = x.q[t][2 * k + j / 2];
            const uint2 v = j % 2 ? uint2{p4.z, p4.w} : uint2{p4.x, p4.y};
#else
            const auto v = x.q[t][4 * k + j];
#endif
            p = sdot4(dec[j].y, v.y, sdot4(dec[j].x, v.x, p));
        }
        a[t] = fmaf(float(p >> 1), d * x.s[t][k], a[t]);
        VJ_SCHED_BARRIER();
    }
}
template <unsigned T, unsigned P>
__device__ __forceinline__ void dotrow(const uint8_t* rec, unsigned rad, unsigned row, unsigned cols, const Acts& x,
                                       float* a) {
    auto w = make_srd(rec, __umul24(rad, cols) * 16);
    auto d = make_srd(rec + __umul24(rad, cols) * 16, __umul24(rad, cols));
    unsigned s = threadIdx.x & 3u;
    unsigned off0;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off0) : "v"(row), "s"(cols));
    unsigned first = off0 + s;
    unsigned n = (cols + 3 - s) >> 2;
    unsigned i = 0;
#pragma unroll 1
    for (; i + P <= n; i += P) {
        uint4 tmp[P];
        unsigned sc[P];
#pragma unroll
        for (unsigned j = 0; j < P; j++) {
            unsigned off = first + 4 * (i + j);
            tmp[j] = buf<uint4, 0>(w, off * 16);
            sc[j] = buf<uint8_t, 0>(d, off);
        }
        VJ_SCHED_BARRIER();
#pragma unroll
        for (unsigned j = 0; j < P; j++)
            dp<T>(tmp[j], expert_scale(sc[j]), s + 4 * (i + j), x, a);
    }
    if (P > 1) {
#pragma unroll 1
        for (; i < n; i++) {
            unsigned off = first + 4 * i;
            dp<T>(buf<uint4, 0>(w, off * 16), expert_scale(buf<uint8_t, 0>(d, off)), s + 4 * i, x, a);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        a[t] += vjred::lane_xor<1>(a[t]);
        a[t] += vjred::lane_xor<2>(a[t]);
        if (T >= 4 && (t % 2) == 1) VJ_SCHED_BARRIER();
    }
}
#if UP
extern "C" __global__ __launch_bounds__(BLOCK)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_compact_up(const UpArgs arg) {
    const unsigned work = blockIdx.x;
#else
extern "C" __global__ __launch_bounds__(BLOCK)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_compact_down(const DownMixFastKA) {
    const auto* ka = VJ_KERNARG(DownMixFastKA);
#ifdef M5N_FUSED_ROWS
    if (blockIdx.x < ka->m) return compact_rows(ka);
#else
    if (blockIdx.x < ka->m) return mix_row(*(const AllreduceKA*)&ka->ar, *(const WriteMixKA*)&ka->mix, blockIdx.x);
#endif
    const auto& arg = *(const DownArgs*)&ka->down;
    const unsigned work = blockIdx.x - ka->m;

#endif
    const unsigned tiles = UP ? (arg.hs + BLOCK / 4 - 1) / (BLOCK / 4) : (768 / (BLOCK / 4));
    const unsigned item = work / tiles, tile = work % tiles;
    if (item >= arg.nitems[0]) return;
    const auto& it = arg.items[item];
    const unsigned nt = it.ntok, base = it.pad[0], tid = threadIdx.x, l = tid & 63u, w = tid >> 6;
    constexpr unsigned R = BLOCK / 4;
    const unsigned r = tid >> 2, row = tile * R + r;
#if UP
    const auto rec = arg.w1 + uint64_t(it.expert) * arg.w1_stride;
    const unsigned cols = 24, rows = arg.hs;
#else
    const auto rec = arg.w2 + uint64_t(it.expert) * arg.w2_stride;
    const unsigned cols = arg.hs / 32, rows = 768;
#endif
    __shared__ union {
        Acts x;
        float v[M5N_GROUP][R];
    } L;
    unsigned capacity = nt <= 2 ? nt : (nt <= 4 ? 4 : 8);
    for (unsigned t = w; t < capacity; t += BLOCK / 64) {
        unsigned t0 = t < nt ? t : 0;
#if UP
        const unsigned which = (it.tok[t0 >> 1] >> (8 * (t0 & 1))) & 255u;
        const auto* src = (const uint4*)(arg.z + which * 768);
        const auto* sc = arg.zs + which * 24;
#else
        const auto* src = (const uint4*)(arg.h + __umul24(base + t0, arg.hs));
        const auto* sc = arg.hsc + __umul24(base + t0, cols);
#endif
        for (unsigned i = l; i < 2 * cols; i += 64) {
            ((uint4*)L.x.q[t])[i] = src[i];
        }
        if (l < cols) L.x.s[t][l] = sc[l];
    }
    __syncthreads();
    float acc[M5N_GROUP] = {};
    if (row < rows) {
        if (nt == 1)
            dotrow<1, STRIP>(rec, rows, row, cols, L.x, acc);
        else if (nt <= 2)
            dotrow<2, STRIP>(rec, rows, row, cols, L.x, acc);
        else if (nt <= 4)
            dotrow<4, STRIP>(rec, rows, row, cols, L.x, acc);
#if M5N_GROUP == 8
        else if (nt <= 6)
            dotrow<6, STRIP>(rec, rows, row, cols, L.x, acc);
        else
            dotrow<8, STRIP>(rec, rows, row, cols, L.x, acc);
#endif
    }
#if UP
    __syncthreads();
#pragma unroll
    for (unsigned t = 0; t < M5N_GROUP; t++)
        if (!(tid & 3) && t < nt) L.v[t][r] = acc[t];
    __syncthreads();
    constexpr unsigned waves = BLOCK / 64;
    unsigned cnt = min(rows - tile * R, R);
    for (unsigned group = w; group < nt * (R / 64); group += waves) {
        unsigned t = group / (R / 64), u = group % (R / 64) * 64;
        if (u >= cnt) continue;
        float v = crelu2(L.v[t][u + split_src(l)]);
        const unsigned off = __umul24(base + t, rows) + tile * R + u;
        quant_store64(v, arg.h + off, arg.hsc + (off >> 5), min(64u, cnt - u));
    }
#else
#pragma unroll
    for (unsigned t = 0; t < M5N_GROUP; t++)
        if (!(tid & 3) && t < nt) arg.part[(base + t) * 768 + row] = acc[t];
#endif
}
#endif
