// SPDX-License-Identifier: AGPL-3.0-only
// DS41 prefill only. Same Args, descriptor and CSR planes as grouped; idx/wts
// point to local router outputs, tile=8, ntiles is capacity, not a live count.
#ifndef VJ_MOE_Q3_CPU_EMU
#define VJ_MOE_TURBO_ONLY
#include "vj_prefill_moe_q3_grouped.hip"
#endif

// Each shard owns a consecutive range of assignments. Prefix in shard order
// gives stable slots even for duplicate IDs; no racing atomic scatter.
extern "C" __global__ __launch_bounds__(256, 1) void vj_moe_csr_build(Args a) {
    const unsigned i = threadIdx.x, M = a.M, E = cu32(a.desc, kOffExperts);
    const unsigned k = cu32(a.desc, kOffTopK) - 1, n = M * k;
    if (gridDim.x != 1 || !M || M > 512 || !E || E > 256 || !k || k > 7) {
        refuse(a.status, 1);
        return;
    }
    __shared__ uint16_t hist[32][257];
    __shared__ unsigned scan[256];
    __shared__ unsigned bad[32];
    const Buf ids(cu64(a.desc, kOffIdx)), wt(cu64(a.desc, kOffWts));
    const Buf tok(cu64(a.desc, kOffTokenIdx)), w(cu64(a.desc, kOffTokenWts)), slot(cu64(a.desc, kOffSlotOf));
    const Buf expid(cu64(a.desc, kOffExpertIds)), off(cu64(a.desc, kOffTokenOff)), meta(cu64(a.desc, kOffTileMeta));
    for (unsigned j = 0; j < 32; ++j)
        hist[j][i] = 0;
    __syncthreads();
    const unsigned lo = n * i / 32, hi = n * (i + 1) / 32;
    if (i < 32) {
        unsigned invalid = 0;
        for (unsigned p = lo; p < hi; ++p) {
            unsigned e = ids.u32(p * 4);
            if (e >= E) {
                if (int(e) >= 0 && wt.f32(p * 4) != 0.f) invalid = 1;
                e = 0;
            }
            ++hist[i][e];
        }
        bad[i] = invalid;
    }
    __syncthreads();
    if (!i) {
        unsigned invalid = 0;
#pragma unroll 1
        for (unsigned j = 0; j < 32; ++j)
            invalid |= bad[j];
        if (invalid) refuse(a.status, 1);
    }
    unsigned c = 0;
    for (unsigned j = 0; j < 32; ++j) {
        unsigned h = hist[j][i];
        hist[j][i] = c;
        c += h;
    }
    // Inclusive scan: 12 bits selections, 10 bits tiles, 9 bits buckets.
    unsigned x = c + (((c + 7) / 8) << 12) + ((c != 0u) << 22);
    scan[i] = x;
    for (unsigned s = 1; s < 256; s *= 2) {
        __syncthreads();
        if (i >= s) x += scan[i - s];
        __syncthreads();
        scan[i] = x;
    }
    __syncthreads();
    const unsigned start = (x & 4095) - c, b = (x >> 22) - 1, nt = (x >> 12) & 1023;
    if (c) {
        expid.st32(b * 4, i);
        off.st32(b * 4, start);
        for (unsigned p = 0; p < c; p += 8) {
            unsigned o = (nt - (c + 7) / 8 + p / 8) * 16;
            meta.st32(o, b);
            meta.st32(o + 4, start + p);
            meta.st32(o + 8, min(c - p, 8u));
            meta.st32(o + 12, 0);
        }
    }
    const unsigned nb = scan[255] >> 22, routed = (scan[255] >> 12) & 1023;
    if (!i) {
        expid.st32(nb * 4, E);
        off.st32(nb * 4, n);
        off.st32((nb + 1) * 4, n + M);
        off.st32(4096, routed);
    }
    if (i * 8 < M) {
        unsigned o = (routed + i) * 16;
        meta.st32(o, nb);
        meta.st32(o + 4, n + i * 8);
        meta.st32(o + 8, min(M - i * 8, 8u));
        meta.st32(o + 12, 1);
    }
    for (unsigned m = i; m < M; m += 256) {
        tok.st32((n + m) * 4, m);
        w.stf32((n + m) * 4, 1.f);
        slot.st32((m * (k + 1) + k) * 4, n + m);
    }
    if (i < 32)
        for (unsigned p = lo; p < hi; ++p) {
            unsigned e = ids.u32(p * 4);
            float v = int(e) < 0 ? 0.f : wt.f32(p * 4);
            if (e >= E) e = 0;
            unsigned pos = (e ? scan[e - 1] & 4095 : 0) + hist[i][e]++;
            tok.st32(pos * 4, p / k);
            w.stf32(pos * 4, v);
            slot.st32((p + p / k) * 4, pos);
        }
}

extern "C" __global__ __launch_bounds__(256, 4) void vj_moe_dn8(Args a) {
    dn_impl<8, false, true>(a);
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_moe_dns8(Args a) {
    dn_impl<8, true, true>(a);
}

// Eight K blocks per slab. The two 128-bit planes broadcast to rows at a
// common sublane. A single WG owns a complete 32-row quantization group.
extern "C" __global__ __launch_bounds__(1024, 4) void vj_moe_gu32(Args a) {
    __shared__ uint4 low[256], high[256];
    __shared__ float scale[256], sum[256], y[32][32];
    __shared__ unsigned base[32];
    __shared__ uint4 weights[256];
    __shared__ unsigned wm[256];
    const unsigned i = threadIdx.x, urow = i & 255, lane = i & 7, panel = (i / 256) * 8;
    const unsigned K = cu32(a.desc, kOffDim), N = cu32(a.desc, kOffInter);
    const Buf meta(cu64(a.desc, kOffTileMeta)), off(cu64(a.desc, kOffTokenOff));
    if (!N || !gridDim.x) {
        refuse(a.status, 1);
        return;
    }
    const unsigned ti = blockIdx.x / (N / 32), r0 = (blockIdx.x % (N / 32)) * 32;
    if (ti >= off.u32(4096) + (a.M + 7) / 8) return;
    const unsigned b = meta.u32(ti * 16), first = meta.u32(ti * 16 + 4);
    // Coalesce up to four adjacent 8-tiles without changing the down CSR.
    if ((first - off.u32(b * 4)) & 31) return;
    const unsigned count = min(32u, off.u32(b * 4 + 4) - first);
    const bool shared = meta.u32(ti * 16 + 12) != 0;
    const unsigned eid = shared ? 0 : Buf(cu64(a.desc, kOffExpertIds)).u32(b * 4);
    if (i < count) base[i] = Buf(cu64(a.desc, kOffTokenIdx)).u32((first + i) * 4) * K;
    const Buf q(cu64(a.desc, shared ? kOffXqNibble : kOffXqStripe)), xs(cu64(a.desc, kOffXs)),
        sm(cu64(a.desc, kOffXsum));
    const float limit = cf32(a.desc, kOffLimit);
#pragma unroll 1
    for (unsigned pass = 0; pass < 2; ++pass) {
        const unsigned row = urow / 8;
        const unsigned rb = eid * cu32(a.desc, kOffGuExpertStride) +
                            (r0 + row) * cu32(a.desc, shared ? kOffShGuStride : kOffGuRowStride);
        const Buf wp(cu64(a.desc, (shared ? kOffShW1 : kOffGuW1) + 8 * pass));
        float acc[8] = {};
#pragma unroll 1
        for (unsigned j = 0; j < K / 32; j += 8) {
            __syncthreads();
            if (i < 256 && (i / 64) * 8 < count) {
                // Zero-fill only the final partial panel; never refetch its first token.
                if (i / 8 < count) {
                    unsigned at = base[i / 8] + (j + lane) * 32;
                    low[i] = q.v4(at);
                    high[i] = q.v4(at + 16);
                    scale[i] = xs.f32(at / 8);
                    sum[i] = shared ? 0.f : float(int(sm.u32(at / 8)));
                } else {
                    low[i] = high[i] = uint4{};
                    scale[i] = sum[i] = 0.f;
                }
            }
            // Four waves fetch weights once for up to four eight-token panels.
            if (i >= 256 && i < 512) {
                const unsigned h = j + lane;
                if (shared) {
                    weights[urow] = wp.v4(rb + h * 16);
                    wm[urow] = wp.u16(rb + K / 2 + h * 2);
                } else {
                    unsigned o = rb + h * 12;
                    weights[urow] = uint4{wp.u32(o), wp.u32(o + 4), wp.u32(o + 8), 0};
                    wm[urow] = wp.u32(rb + K * 3 / 8 + (h / 2) * 4);
                }
            }
            __syncthreads();
            if (panel >= count) continue; // still participates in both slab barriers
            unsigned s[8];
            uint4 v = weights[urow];
            unsigned m = wm[urow];
            if (shared)
                unpack_w4(v.x, v.y, v.z, v.w, s);
            else
                unpack_q3(v.x, v.y, v.z, s);
            float d = h2f(m & 65535), z = h2f(m >> 16);
#pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                unsigned u = (panel + t) * 8 + lane;
                uint4 l = low[u], r = high[u];
                int dot = sdot4(s[0], l.x, 0);
                dot = sdot4(s[1], l.y, dot);
                dot = sdot4(s[2], l.z, dot);
                dot = sdot4(s[3], l.w, dot);
                dot = sdot4(s[4], r.x, dot);
                dot = sdot4(s[5], r.y, dot);
                dot = sdot4(s[6], r.z, dot);
                dot = sdot4(s[7], r.w, dot);
                acc[t] = fmaf(d * scale[u], float(dot) - z * sum[u], acc[t]);
#ifdef __HIPCC__
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
#pragma unroll
        for (unsigned t = 0; t < 8; ++t) {
            float v = red8_sum(acc[t]);
            if (!lane) y[panel + t][row] = pass ? swiglu_clamped(y[panel + t][row], v, limit) : v;
#ifdef __HIPCC__
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }
    __syncthreads();
    const Buf out(cu64(a.desc, kOffEaq));
    const unsigned t = i / 32;
    if (t < count) {
        unsigned e = i % 32, sel = first + t;
        float v = y[t][e], mx = red32_max(fabsf(v));
        int code = max(-127, min(127, __float2int_rn(v * (mx > 0.f ? 127.f / mx : 0.f))));
        int total = red32_sum_i(code);
        out.st8(sel * N + r0 + (shared ? e : q3_stripe_pos(e)), code & 255);
        if (!e) {
            unsigned o = cu32(a.desc, kOffRelOffsets) + (sel * (N / 32) + r0 / 32) * 8;
            out.stf32(o, mx * (1.f / 127.f));
            out.st32(o + 4, total);
        }
    }
}
