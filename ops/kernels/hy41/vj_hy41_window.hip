// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash window attention of one card in one launch: q norm, q_b, k_b and rope, scores, values, v_b and output gate.
// Lanes are rows while scoring and dimensions while summing values, the other factor sits in scalar registers,
// so every multiply-add is one v_fma_mix_f32 on the FP16 cache and no loop ends in a horizontal sum.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
// new cache row: latent = rms(latent) * gain, key rotated, fp16; K by row, V by column
DI void append(const Args<WindowKA> a, uint32_t lane) {
    const uint32_t d = lane * 8, slot = a->pos % kWindowRing;
    const f8 x = ld<f8>(a->kv + d * 4), gm = ld<f8>(a->kv_norm + d * 4);
    float ss = 0;
    UN for (int i = 0; i < 8; i++) ss = __builtin_fmaf(x[i], x[i], ss);
    const float inv = 1.f / __builtin_sqrtf(wave_sum(ss) * (1.f / kKvRank) + kRmsEps);
    h8 h;
    UN for (int i = 0; i < 8; i++) {
        h[i] = _Float16(x[i] * inv * gm[i]);
        gp<_Float16>(a->v)[(d + i) * kMirror + slot] = h[i];
        if (slot < kWindow) gp<_Float16>(a->v)[(d + i) * kMirror + slot + kWindowRing] = h[i];
    }
    *gp<h8>(a->k + win_k(a->pos, d) * 2ull) = h;
    const G<const float> k = gp<const float>(a->kv) + kKvRank;
    gp<_Float16>(a->k)[win_k(a->pos, kKvRank + lane)] = _Float16(rotated(k[lane], k[lane ^ 1], a->rope, lane));
}
template <uint32_t NH> DI void body(const Args<WindowKA> a, uint32_t id, uint32_t g, uint32_t b, uint32_t w, uint32_t lane, uint32_t all) {
    __shared__ union { float part[4][4][64]; float rows[4][kQbRows][4]; } lds;
    auto& part = lds.part;
    const uint32_t h0 = 3 * g, wave = 4 * id + w, l = lane & 15, blk = lane >> 4;
    // A three-head group reads a fourth head but never publishes it.
    const uint32_t live = g + 1 == groups3(a->nh) ? a->nh - h0 : 3;
    const uint32_t last = h0 + 3 < a->nh ? 3 : 2;
#define T(off) (a->tmp + (off) * 4ull)
    // ---- 0: q = q_b . rms(qa) gain; a wave holds all 1024 inputs, so it makes the norm itself
    if (id == all - 1 && w == 0) append(a, lane);
    {
        const Span u = split(a->nh * kHeadDim, 4 * all, wave);
        q_rows(a->q_b, a->qa, a->qa_norm, u, lane, [&](uint32_t i, float v) { if (l == 15) lds.rows[w][i][blk] = v; });
        __syncthreads();
        if (lane < u.n) { const auto& r = lds.rows[w][lane]; gp<float>(T(kTQ))[u.first + lane] = (r[0] + r[1]) + (r[2] + r[3]); }
    }
    meet(a->sync, 0, all, a->epoch, kStatus);
    // ---- 1: absorbed query, four rows of 192 weights at a time (12 of 16 lanes each); 1/16 goes in here
    const uint32_t per = per_head(4 * all, a->nh), hw = wave / per;
    const Span u = split(128, per, wave % per);
    if (hw < a->nh) k_rows(a->k_b, a->rope, T(kTQ), T(kTQh), hw, u, lane);
    meet(a->sync, 1, all, a->epoch, kStatus);
    // ---- 2: scores of 64 rows, 144 of 576 dimensions per wave
    const Span sp = window_span(a->pos);
    {
        const Warm<9> q0(T(kTQh + h0 * kKvRow + 144 * w)), q1(T(kTQh + (h0 + 1) * kKvRow + 144 * w)), q2(T(kTQh + (h0 + 2) * kKvRow + 144 * w)), q3(T(kTQh + (h0 + NH - 1) * kKvRow + 144 * w));
        const uint64_t kr = a->k + win_k(sp.first + 64 * b + lane, 144 * w) * 2ull;
        h8 k[6];
        __builtin_amdgcn_sched_barrier(0);
        q0.done(); q1.done(); q2.done(); q3.done();
        // Limit FP32 dependency depth to 36 products before the pairwise join.
        float s[4][NH] = {};
        #pragma clang loop unroll(disable)
        for (int tile = 0; tile < 3; tile++) {
          UN for (int i = 0; i < 6; i++) k[i] = ld<h8>(kr + 96 * tile + 16 * i);
          UN for (int c = 0; c < 6; c++) {
            const uint64_t from = again(T(kTQh + h0 * kKvRow + 144 * w + 48 * tile + 8 * c));
            f8 q[NH];
            UN for (uint32_t i = 0; i < NH; i++) q[i] = sc<f8>(from + (i == 3 ? last : i) * (kKvRow * 4));
            UN for (uint32_t i = 0; i < NH; i++) UN for (int j = 0; j < 8; j++) s[j & 3][i] = __builtin_fmaf(float(k[c][j]), q[i][j], s[j & 3][i]);
            UN for (int r = 0; r < 4; ++r) settle(s[r]);
          }
        }
        UN for (uint32_t i = 0; i < NH; i++) part[i][w][lane] = (s[0][i] + s[1][i]) + (s[2][i] + s[3][i]);
    }
    __syncthreads();
    if (w < live) {
        const uint32_t h = h0 + w;
        float s = (part[w][0][lane] + part[w][1][lane]) + (part[w][2][lane] + part[w][3][lane]);
        if (64 * b + lane >= sp.n) s = -__builtin_inff();
        const float m = wave_max(s), e = 64 * b < sp.n ? __builtin_expf(s - m) : 0.f, z = wave_sum(e);
        gp<float>(T(kTE))[h * kWindow + 64 * b + lane] = e;
        if (lane == 0) { gp<float>(T(kTM))[h * 16 + b] = m; gp<float>(T(kTZ))[h * 16 + b] = z; }
    }
    meet(a->sync, 2, all, a->epoch, kStatus);
    // ---- 3: values, 64 of 512 dimensions per workgroup, 128 of 512 rows per wave
    {
        const Warm<8> p0(T(kTE + h0 * kWindow + 128 * w)), p1(T(kTE + (h0 + 1) * kWindow + 128 * w)), p2(T(kTE + (h0 + 2) * kWindow + 128 * w)), p3(T(kTE + (h0 + NH - 1) * kWindow + 128 * w));
        const uint64_t vr = a->v + win_v(sp.first, 128 * w, 64 * b + lane) * 2ull;
        h8 v[8];
        __builtin_amdgcn_sched_barrier(0);
        float f[NH][2], o[NH];
        UN for (uint32_t i = 0; i < NH; i++) {
            using vjlane::xr;
            const uint32_t j = lane & 7;               // block j of 8; every group of 8 lanes does the same
            const uint32_t h = h0 + (i == 3 ? last : i);
            const float m = gp<const float>(T(kTM))[h * 16 + j], z = gp<const float>(T(kTZ))[h * 16 + j], sink = gp<const float>(a->sinks)[h];
            float M = fmaxf(sink, m); M = fmaxf(M, xr<4>(M)); M = fmaxf(M, xr<2>(M)); M = fmaxf(M, xr<1>(M));
            const float e = __builtin_expf(m - M); float Z = z * e; Z += xr<4>(Z); Z += xr<2>(Z); Z += xr<1>(Z);
            const float y = e / (Z + __builtin_expf(sink - M));
            f[i][0] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, y), 2 * w));
            f[i][1] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, y), 2 * w + 1));
            o[i] = 0;
        }
        __builtin_amdgcn_sched_barrier(0);
        p0.done(); p1.done(); p2.done(); p3.done();
        #pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            UN for (int i = 0; i < 8; i++) v[i] = ld_h8(vr + 128 * half + 16 * i);
            float s[NH];
            UN for (uint32_t i = 0; i < NH; i++) s[i] = 0;
            UN for (int c = 0; c < 8; c++) {
                const uint64_t from = again(T(kTE + h0 * kWindow + 128 * w + 64 * half + 8 * c));
                f8 p[NH];
                UN for (uint32_t i = 0; i < NH; i++) p[i] = sc<f8>(from + (i == 3 ? last : i) * (kWindow * 4));
                UN for (uint32_t i = 0; i < NH; i++) UN for (int j = 0; j < 8; j++) s[i] = __builtin_fmaf(float(v[c][j]), p[i][j], s[i]);
                settle(s);
            }
            UN for (uint32_t i = 0; i < NH; i++) o[i] = __builtin_fmaf(s[i], half ? f[i][1] : f[i][0], o[i]);
        }
        UN for (uint32_t i = 0; i < NH; i++) part[i][w][lane] = o[i];
    }
    __syncthreads();
    if (w < live) gp<float>(T(kTC))[(h0 + w) * kKvRank + 64 * b + lane] = (part[w][0][lane] + part[w][1][lane]) + (part[w][2][lane] + part[w][3][lane]);
    meet(a->sync, 3, all, a->epoch, kStatus);
    // ---- 4: v_b
    if (hw < a->nh) v_rows(a->v_b, T(kTC), a->o, hw, u, lane);
#undef T
}
}  // namespace

#ifndef VJ_WVGPR
#define VJ_WVGPR 84
#endif
#ifdef HY41_EMU
#define WINDOW_REGISTERS
#else
#define WINDOW_REGISTERS __attribute__((amdgpu_num_vgpr(VJ_WVGPR)))
#endif
extern "C" __global__ __launch_bounds__(256, 1) WINDOW_REGISTERS void vj_hy41_window(WindowKA) {
    const Args<WindowKA> a;
    stamp(a->sync, 0);
    const uint32_t id = __builtin_amdgcn_workgroup_id_x(), item = __builtin_amdgcn_workitem_id_x(), all = wgroups(a->nh);
    if (id >= all) {
        __shared__ float part[kGateMost * 12];
        const GateRows g{a->gate.w, a->gate.x, a->gate.y, a->gate.rows, 0};
        gate_rows(g, id - all, a->gate_groups, item, part);
        return;
    }
    const uint32_t w = __builtin_amdgcn_readfirstlane(item >> 6), lane = item & 63, n = place(id, all), g = n >> 3;
    body<4>(a, id, g, n & 7, w, lane, all);
    __syncthreads(); stamp(a->sync, 31);
}
