// SPDX-License-Identifier: AGPL-3.0-only
// Exchange for row owners, see q4_abi_rows.hpp. Senders come first in every grid and never wait, so no group can wait for one that has not started.
#include "ops/kernels/q4/vj_q4_xchg.hip"
#include "ops/kernels/q4/q4_abi_rows.hpp"

namespace split_ar {
__device__ __forceinline__ unsigned row_owner(const uint32_t* bound, unsigned m) { return m < bound[1] ? 0u : m < bound[2] ? 1u : 2u; }
}

// Grid: rows of the other cards (one group each), then four groups for every own row. Same sum, rounding and order as vj_q4_ar_stripe.
extern "C" __global__ __launch_bounds__(256) void vj_q4_rows_reduce(const RowReduceKA k) {
    using namespace split_ar;
    __shared__ float gamma[kD], residual[kD], squares[4];
    const auto& a = k.a;
    const unsigned x0 = blockIdx.x, t = threadIdx.x, lane = t & 63, wave = Q4_UNIFORM(t >> 6), me = a.ar.me;
    const unsigned first = k.bound[me], count = k.bound[me + 1] - first, others = a.hc.M - count;
    const unsigned salt = a.ar.tag * 0x9e3779b1u + 0x7f4a7c15u;
    if (x0 < others) {
        if (me == 1 && !a.ar.half) return;
        const unsigned m = x0 < first ? x0 : x0 + count, owner = row_owner(k.bound, m);
        const float* src = VJ_GLOBAL_PTR(const float, a.hc.block_out) + m * kD + t;
        uint64_t* out = a.ar.tx[owner] + m * 1024;
        const uint64_t lo = pack4(src), hi = pack4(src + 256);
        put(out, t, lo, stamp(lo, lane, salt));
        put(out + 512, t, hi, stamp(hi, lane, salt));
        return;
    }
    const unsigned g = x0 - others, s = g & 3u, m = first + (g >> 2), at = m * 4 + s, row = m * 1024;
    if (g >= 4u * count) return;
    float* res = VJ_GLOBAL_PTR(float, a.hc.res_hc) + at * kD;
    const float* norm = a.hc.next_norm ? VJ_GLOBAL_PTR(const float, a.hc.next_norm) + s * kD : res;
    const float inj = VJ_GLOBAL_PTR(const float, a.hc.inject)[at];
    const Srd sr = make_srd(res, 4 * kD), sn = make_srd(norm, 4 * kD);
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        residual[i * 256 + t] = buf_ld<float>(sr, t * 4, i * 1024);
        gamma[i * 256 + t] = buf_ld<float>(sn, t * 4, i * 1024);
    }
    Q4_SCHED_BARRIER();
    const bool middle = a.ar.half;
    const float* src = VJ_GLOBAL_PTR(const float, a.hc.block_out) + m * kD + t;
    uint64_t mine_lo = 0, mine_hi = 0, p_lo = 0, p_hi = 0, q_lo = 0, q_hi = 0;
    if (me != 1 || middle) mine_lo = pack4(src), mine_hi = pack4(src + 256);
    Q4_SCHED_BARRIER();
    bool ok = true;
    // p, q: the other two cards in ascending order; card 1 is skipped where it has no part
    const unsigned p = me == 0 ? 1 : 0, q = me == 2 ? 1 : 2;
    if (p != 1 || middle) get2(a.ar.rx[p] + row, a.ar.rx[p] + row + 512, t, salt, a.ar.status, ok, p_lo, p_hi);
    if (q != 1 || middle) get2(a.ar.rx[q] + row, a.ar.rx[q] + row + 512, t, salt, a.ar.status, ok, q_lo, q_hi);
    float x[8], ss = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const float u = unpack(i & 1 ? mine_hi : mine_lo, i / 2), v = unpack(i & 1 ? p_hi : p_lo, i / 2), w = unpack(i & 1 ? q_hi : q_lo, i / 2);
        const float sum = me == 0 ? 0.f + u + v + w : me == 1 ? 0.f + v + u + w : 0.f + v + w + u;
        x[i] = fmaf(f16_bits_to_f32(uint16_t(f32_to_f16_bits(sum))), inj, residual[t + i * 256]);
        ss = fmaf(x[i], x[i], ss);
        if (i & 1) Q4_SCHED_BARRIER();
    }
    ss = vjred::sum64_dpp(ss);
    if (!lane) squares[wave] = ok ? ss : -1.f;
    __syncthreads();
    if (squares[0] < 0 || squares[1] < 0 || squares[2] < 0 || squares[3] < 0) return;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) res[t + i * 256] = x[i];
    if (!a.hc.next_norm) return;
    const float inv = rsqrtf((squares[0] + squares[1] + squares[2] + squares[3]) * (1.f / kD) + a.hc.eps);
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const unsigned j = i * 256 + t, idx = at * kD + j, b = idx >> 5;
        const float y = x[i] * inv * gamma[j];
        VJ_GLOBAL_PTR(float, a.hc.next_xn)[idx] = y;
        quant32_halfwave(y, VJ_GLOBAL_PTR(int8_t, a.hc.next_xq) + idx,
                         (t & 31) ? nullptr : VJ_GLOBAL_PTR(float, a.hc.next_xd) + b,
                         (t & 31) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.hc.next_xs) + b);
        if (i & 1) Q4_SCHED_BARRIER();
    }
}

// Grid (M): own rows first. Scales are fp16 values already, the sums are made again from the bytes.
extern "C" __global__ __launch_bounds__(256) void vj_q4_rows_share(const RowShareKA a) {
    using namespace split_ar;
    const unsigned x = blockIdx.x, t = threadIdx.x, lane = t & 63, me = a.me, first = a.bound[me], count = a.bound[me + 1] - first;
    if (x >= a.M) return;
    const bool own = x < count;
    const unsigned m = own ? first + x : x - count < first ? x - count : x;
    const unsigned salt = a.tag * 0x9e3779b1u + 0x2545f491u;
    uint64_t* xq = VJ_GLOBAL_PTR(uint64_t, a.xq) + m * 256 + t;
    float* xd = VJ_GLOBAL_PTR(float, a.xd) + m * 64;
    uint64_t* qk = VJ_GLOBAL_PTR(uint64_t, a.idx_qk) + m * 320;
    uint64_t* tw = VJ_GLOBAL_PTR(uint64_t, a.top_w) + m * 4;
    uint64_t* ti = VJ_GLOBAL_PTR(uint64_t, a.top_idx) + m * 4;
    const bool all = !a.scan[3];
    const unsigned reader = row_owner(a.scan, m);
    // third part: lanes 0..15 scales, 16..19 weights, 20..23 experts, 24 gate, 64..127 index keys
    const unsigned used = a.idx_qk ? 128 : 64;
    if (own) {
        const uint64_t c0 = *xq, k0 = stamp(c0, lane, salt);
        uint64_t c1 = 0, k1 = 0, c2 = 0, k2 = 0;
        if (a.idx_qk) c1 = qk[t], k1 = stamp(c1, lane, salt);
        if (t < used) {
            if (t < 16) {
#pragma unroll
                for (unsigned i = 0; i < 4; i++) c2 |= uint64_t(f32_to_f16_bits(xd[t * 4 + i])) << (16 * i);
            } else if (t >= 64) c2 = qk[256 + t - 64];
            else if (a.top_idx) {
                if (t < 20) c2 = tw[t - 16];
                else if (t < 24) c2 = ti[t - 20];
                else if (t == 24) c2 = VJ_GLOBAL_PTR(const uint32_t, a.sh_gate)[m];
            }
            k2 = stamp(c2, lane, salt);
        }
#pragma unroll
        for (unsigned i = 1; i < 3; i++) {
            const unsigned r = me + i >= 3 ? me + i - 3 : me + i;
            uint64_t* out = VJ_GLOBAL_PTR(uint64_t, a.tx[r]) + m * 1024;
            if (t < used) put(out + 520, t, c2, k2);
            put(out, t, c0, k0);
            if (a.idx_qk && (all || reader == r)) put(out + 260, t, c1, k1);
        }
        return;
    }
    const uint64_t* in = VJ_GLOBAL_PTR(const uint64_t, a.rx[row_owner(a.bound, m)]) + m * 1024;
    uint32_t* status = VJ_GLOBAL_PTR(uint32_t, a.status);
    bool ok = true;
    const uint64_t c0 = get(in, t, salt, status, ok);
    *xq = c0;
    int32_t s16 = sdot4(uint32_t(c0), 0x01010101u, 0);
    s16 = sdot4(uint32_t(c0 >> 32), 0x01010101u, s16);
    s16 += lane_xor_i32<1>(s16);
    const int32_t high = lane_xor_i32<2>(s16);
    if (!(t & 3)) VJ_GLOBAL_PTR(int32_t, a.xs)[m * 64 + (t >> 2)] = (s16 & 0xFFFF) | (high << 16);
    if (a.idx_qk && (all || reader == me)) qk[t] = get(in + 260, t, salt, status, ok);
    if (t < used) {
        const uint64_t c2 = get(in + 520, t, salt, status, ok);
        if (t < 16) {
#pragma unroll
            for (unsigned i = 0; i < 4; i++) xd[t * 4 + i] = unpack(c2, i);
        } else if (t >= 64) qk[256 + t - 64] = c2;
        else if (a.top_idx) {
            if (t < 20) tw[t - 16] = c2;
            else if (t < 24) ti[t - 20] = c2;
            else if (t == 24) VJ_GLOBAL_PTR(uint32_t, a.sh_gate)[m] = uint32_t(c2);
        }
    }
#ifdef Q4_EMU
    if (!ok) abort();
#endif
}

// The finished streams for the draft layer, only when it runs next. Grid (16, M): 256 cells of a row each, own rows first.
extern "C" __global__ __launch_bounds__(256) void vj_q4_rows_streams(const RowStreamsKA a) {
    using namespace split_ar;
    const unsigned x = blockIdx.y, b = blockIdx.x, t = threadIdx.x, lane = t & 63, me = a.me, first = a.bound[me], count = a.bound[me + 1] - first;
    if (x >= a.M || b >= 16) return;
    const unsigned m = x < count ? first + x : x - count < first ? x - count : x;
    const unsigned salt = a.tag * 0x9e3779b1u + 0x6a09e667u, at = m * kStreamCells + b * 260;
    uint64_t* res = VJ_GLOBAL_PTR(uint64_t, a.res) + m * 4096 + b * 256 + t;
    if (x < count) {
        const uint64_t c = *res, k = stamp(c, lane, salt);
#pragma unroll
        for (unsigned i = 1; i < 3; i++) put(VJ_GLOBAL_PTR(uint64_t, a.tx[me + i >= 3 ? me + i - 3 : me + i]) + at, t, c, k);
        return;
    }
    bool ok = true;
    const uint64_t c = get(VJ_GLOBAL_PTR(const uint64_t, a.rx[row_owner(a.bound, m)]) + at, t, salt, VJ_GLOBAL_PTR(uint32_t, a.status), ok);
    if (ok) *res = c;
#ifdef Q4_EMU
    if (!ok) abort();
#endif
}

// VJ_Q4_HEAD_SPLIT: this card's part of rows that another card computes. Grid (count).
extern "C" __global__ __launch_bounds__(256) void vj_q4_rows_clear(const RowClearKA a) {
    const uint32_t x = blockIdx.x, t = threadIdx.x;
    if (x >= a.count) return;
    uint4* row = VJ_GLOBAL_PTR(uint4, a.out) + (a.first + x) * (kD / 4u);
    row[t] = uint4{};
    row[t + 256u] = uint4{};
}
