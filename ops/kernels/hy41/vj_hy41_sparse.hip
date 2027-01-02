// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash sparse attention over up to 512 selected pools (2048 positions), one card's own heads, one launch.
// Same idea as vj_hy41_window: lanes are pools while scoring (four rows in one load) and dimensions while summing values.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
typedef _Float16 h4 __attribute__((ext_vector_type(4), aligned(8)));
typedef _Float16 h8a __attribute__((ext_vector_type(8), aligned(8)));

DI void append(const Args<SparseKA> a, uint32_t lane) {
    const uint32_t d = lane * 8;
    const f8 x = ld<f8>(a->kv + d * 4), gm = ld<f8>(a->kv_norm + d * 4);
    float ss = 0;
    UN for (int i = 0; i < 8; i++) ss = __builtin_fmaf(x[i], x[i], ss);
    const float inv = 1.f / __builtin_sqrtf(wave_sum(ss) * (1.f / kKvRank) + kRmsEps);
    const G<_Float16> t = gp<_Float16>(a->cache) + sparse_at(a->pos, 0);
    UN for (int i = 0; i < 8; i++) t[(d + i) * 4] = _Float16(x[i] * inv * gm[i]);
    const G<const float> k = gp<const float>(a->kv) + kKvRank;
    t[(kKvRank + lane) * 4] = _Float16(rotated(k[lane], k[lane ^ 1], a->rope, lane));
}
// The second of two workgroups gets true; no one waits.
DI bool second(uint64_t sync, uint32_t which) {
    __shared__ uint32_t mine;
    __syncthreads();
    if (__builtin_amdgcn_workitem_id_x() == 0) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        mine = __atomic_fetch_add(gp<uint32_t>(sync) + which, 1u, __ATOMIC_RELAXED) & 1u;
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return mine;
}

template <uint32_t NH> DI void body(const Args<SparseKA> a, uint32_t id, uint32_t place, uint32_t w, uint32_t lane, HeadGroup heads) {
    __shared__ union { float part[NH * 4][4][64]; float rows[4][kQbRows][4]; } lds;
    auto& part = lds.part;
    __shared__ float top[NH][4];
    const uint32_t g = place >> 4, half = (place >> 3) & 1, b = place & 7, all = kSGroups, wave = 4 * id + w, l = lane & 15, blk = lane >> 4;   // neighbours share g and half: the same scalar cache lines
    // Scratch has twelve slots. Pad each group to four only in intermediate arrays.
    const uint32_t h0 = 4 * g, qh = heads.first, tail = heads.n - 1;
#define T(off) (a->tmp + (off) * 4ull)
#define MEET(i) meet(a->sync, i, all, a->epoch, kSStatus)
    // ---- 0: q = q_b . rms(qa) gain
    if (id == all - 1 && w == 0) append(a, lane);
    {
        const Span u = split(a->nh * kHeadDim, 4 * all, wave);
        q_rows(a->q_b, a->qa, a->qa_norm, u, lane, [&](uint32_t i, float v) { if (l == 15) lds.rows[w][i][blk] = v; });
        __syncthreads();
        if (lane < u.n) { const auto& r = lds.rows[w][lane]; gp<float>(T(kUQ))[u.first + lane] = (r[0] + r[1]) + (r[2] + r[3]); }
    }
    MEET(0);
    // ---- 1: absorbed query
    const uint32_t per = per_head(4 * all, a->nh), hw = wave / per;
    const Span u = split(128, per, wave % per);
    if (hw < a->nh) k_rows(a->k_b, a->rope, T(kUQ), T(kUQh), hw, u, lane);
    if (a->sel_flag && id == 0 && w == 0 && lane == 0) wait_for(gp<uint32_t>(a->sel_flag), a->epoch, gp<uint32_t>(a->sync) + kSStatus, 8u);
    MEET(1);
    const uint32_t nsel = a->nsel ? a->nsel : gp<const uint32_t>(a->sel)[kTopPools];
    const uint32_t last = a->nsel || gp<const uint32_t>(a->sel)[kTopPools + 1] ? a->pos % kPool : kPool - 1;   // rows of the last pool: whole when the token's own pool is on another card
    // ---- 2: scores of 64 pools, 72 of 576 dimensions per wave, two workgroups share the dimensions
    const uint32_t j = 64 * b + lane;
    {
        const uint32_t d0 = 288 * half + 72 * w;
        const Warm<5> q0(T(kUQh + qh * kKvRow + d0)), q1(T(kUQh + (qh + 1) * kKvRow + d0)), q2(T(kUQh + (qh + 2) * kKvRow + d0)), q3(T(kUQh + (qh + tail) * kKvRow + d0));
        const uint32_t tile = j < nsel ? (a->sel ? gp<const uint32_t>(a->sel)[j] : j) : 0;
        const uint64_t kr = a->cache + (uint64_t(tile) * kKvRow + d0) * (kPool * 2);
        float s[NH][4];
        UN for (uint32_t i = 0; i < NH; i++) UN for (int r = 0; r < 4; r++) s[i][r] = 0;
        h8a k[4];
        __builtin_amdgcn_sched_barrier(0);
        q0.done(); q1.done(); q2.done(); q3.done();
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 9; t++) {
            UN for (int c = 0; c < 4; c++) k[c] = ld<h8a>(kr + 64 * t + 16 * c);
            __builtin_amdgcn_sched_barrier(0);
            {
                const uint64_t from = again(T(kUQh + qh * kKvRow + d0 + 8 * t));
                f8 q[NH];
                UN for (uint32_t i = 0; i < NH; i++) q[i] = sc<f8>(from + (i == 3 ? tail : i) * (kKvRow * 4));
                UN for (uint32_t i = 0; i < NH; i++) UN for (int x = 0; x < 8; x++) UN for (int r = 0; r < 4; r++) s[i][r] = __builtin_fmaf(float(k[x / 2][4 * (x & 1) + r]), q[i][x], s[i][r]);
                UN for (uint32_t i = 0; i < NH; i++) settle(s[i]);
            }
        }
        UN for (uint32_t i = 0; i < NH; i++) UN for (int r = 0; r < 4; r++) part[i * 4 + r][w][lane] = s[i][r];
    }
    __syncthreads();
    {   // wave w takes row w of the pools
        float s[NH];
        UN for (uint32_t i = 0; i < NH; i++) {
            const uint32_t p = i * 4 + w;
            s[i] = (part[p][0][lane] + part[p][1][lane]) + (part[p][2][lane] + part[p][3][lane]);
            gp<float>(T(kUS))[(half * kSH + h0 + i) * kSel + j * 4 + w] = s[i];
        }
        if (second(a->sync, kPair1 + (g * 8 + b) * kSyncStep)) {
            const bool on = j + 1 < nsel || (j + 1 == nsel && w <= last);
            UN for (uint32_t i = 0; i < NH; i++) {
                s[i] += gp<const float>(T(kUS))[((half ^ 1) * kSH + h0 + i) * kSel + j * 4 + w];
                if (!on) s[i] = -__builtin_inff();
                const float m = wave_max(s[i]);
                if (!lane) top[i][w] = m;
            }
            __syncthreads();
            UN for (uint32_t i = 0; i < NH; i++) {
                const float m = fmaxf(fmaxf(top[i][0], top[i][1]), fmaxf(top[i][2], top[i][3]));
                const float e = m > -__builtin_inff() ? __builtin_expf(s[i] - m) : 0.f, z = wave_sum(e);
                gp<float>(T(kUE))[(h0 + i) * kSel + j * 4 + w] = e;
                if (!lane) { part[i][w][0] = z; if (!w) gp<float>(T(kUM))[(h0 + i) * 16 + b] = m; }
            }
            __syncthreads();
            if (!w && lane < NH) gp<float>(T(kUZ))[(h0 + lane) * 16 + b] = (part[lane][0][0] + part[lane][1][0]) + (part[lane][2][0] + part[lane][3][0]);
        }
    }
    MEET(2);
    // ---- 3: values, 64 of 512 dimensions per workgroup, 64 pools per wave, two workgroups share the pools
    {
        using vjlane::xr;
        const uint32_t pb = 4 * half + w, n = nsel > 64 * pb ? (nsel - 64 * pb < 64 ? nsel - 64 * pb : 64) : 0, d = 64 * b + lane;
        float f[NH], o[NH];
        h4 v[8];
        const auto load = [&](h4 (&y)[8], uint32_t c) __attribute__((always_inline)) {
            uint32_t tile[8];
            if (a->sel) { typedef uint32_t u8v __attribute__((ext_vector_type(8), aligned(4))); const u8v t = sc<u8v>(a->sel + (64 * pb + c) * 4ull); UN for (int x = 0; x < 8; x++) tile[x] = t[x]; }
            else UN for (uint32_t x = 0; x < 8; x++) tile[x] = 64 * pb + c + x;
            const uint64_t base = a->cache;
            UN for (uint32_t x = 0; x < 8; x++) { uint32_t v = tile[x]; HIDE_V(v); y[x] = *reinterpret_cast<G<const h4>>(base + uint64_t(c + x < n ? v : 0) * (kTile * 2) + d * 8ull); }   // address in vector registers
        };
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t i = 0; i < NH; i++) {
            const uint32_t x = lane & 7;               // block x of 8; every group of 8 lanes does the same
            const float m = gp<const float>(T(kUM))[(h0 + i) * 16 + x], z = gp<const float>(T(kUZ))[(h0 + i) * 16 + x], sink = gp<const float>(a->sinks)[qh + (i == 3 ? tail : i)];
            float M = fmaxf(sink, m); M = fmaxf(M, xr<4>(M)); M = fmaxf(M, xr<2>(M)); M = fmaxf(M, xr<1>(M));
            const float e = __builtin_expf(m - M); float Z = z * e; Z += xr<4>(Z); Z += xr<2>(Z); Z += xr<1>(Z);
            f[i] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, e / (Z + __builtin_expf(sink - M))), pb)); o[i] = 0;
        }
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n; c += 8) {
            load(v, c);
            __builtin_amdgcn_sched_barrier(0);
            const uint64_t row = T(kUE + h0 * kSel + (64 * pb + c) * 4);
            const Warm<2> p0(row), p1(row + kSel * 4), p2(row + 2 * kSel * 4), p3(row + (NH - 1) * kSel * 4);
            __builtin_amdgcn_sched_barrier(0);
            p0.done(); p1.done(); p2.done(); p3.done();
            UN for (int x = 0; x < 4; x++) {
                const uint64_t from = again(T(kUE + h0 * kSel + (64 * pb + c + 2 * x) * 4));
                f8 p[NH];
                UN for (uint32_t i = 0; i < NH; i++) p[i] = sc<f8>(from + i * (kSel * 4));
                UN for (uint32_t i = 0; i < NH; i++) UN for (int r = 0; r < 8; r++) o[i] = __builtin_fmaf(float(v[2 * x + r / 4][r & 3]), p[i][r], o[i]);
                settle(o);
            }
        }
        UN for (uint32_t i = 0; i < NH; i++) part[i][w][lane] = o[i] * f[i];
        __syncthreads();
        float c = 0;
        const G<float> C2 = gp<float>(T(kUC2)) + (h0 + w) * kKvRank + d;
        if (w < NH) { c = (part[w][0][lane] + part[w][1][lane]) + (part[w][2][lane] + part[w][3][lane]); C2[half * kSH * kKvRank] = c; }
        if (second(a->sync, kPair2 + (g * 8 + b) * kSyncStep) && w < heads.n) gp<float>(T(kUC))[(qh + w) * kKvRank + d] = c + C2[(half ^ 1) * kSH * kKvRank];
    }
    MEET(3);
    // ---- 4: v_b
    if (hw < a->nh) v_rows(a->v_b, T(kUC), a->o, hw, u, lane);
#undef T
#undef MEET
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_sparse(SparseKA) {
    const Args<SparseKA> a;
    stamp(a->sync, 0);
    const uint32_t id = __builtin_amdgcn_workgroup_id_x(), item = __builtin_amdgcn_workitem_id_x();
    if (id >= kSGroups) {
        __shared__ float part[kGateMost * 12];
        const GateRows g{a->gate.w, a->gate.x, a->gate.y, a->gate.rows, 0};
        gate_rows(g, id - kSGroups, a->gate_groups, item, part);
        return;
    }
    const uint32_t w = __builtin_amdgcn_readfirstlane(item >> 6), lane = item & 63, n = place(id, kSGroups);
    const HeadGroup g = head_group(a->nh, n >> 4);
    body<4>(a, id, n, w, lane, g);
    __syncthreads(); stamp(a->sync, 31);
}
