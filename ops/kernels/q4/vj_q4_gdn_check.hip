// SPDX-License-Identifier: AGPL-3.0-only
// Linear attention of a drafted check (one to eight rows per chat) in one launch.
// With records (switch 2) the state is read on every check but written only when
// its three rank-one updates are used up.
// One group owns one Q/K head and both of its V heads for one chat. No other
// group touches its part of the four-slot ring, so the ring needs no launch of
// its own. Bits equal lin_conv_check8 + verify_quad + lin_norm. The only
// difference is qkv, which stays untouched (nobody reads it afterwards).
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_check.hpp"

using namespace vegajet::q4;

namespace {
__device__ __forceinline__ void put4(const Srd& d, float4 v, uint32_t voff, uint32_t soff) {
#ifdef Q4_EMU
    memcpy(const_cast<uint8_t*>(d.p) + size_t(voff) + soff, &v, sizeof v);
#else
    using I4 = int __attribute__((ext_vector_type(4)));
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(I4, v), d, voff, soff, 0);
#endif
}
__device__ __forceinline__ void put1(const Srd& d, float v, uint32_t voff, uint32_t soff) {
#ifdef Q4_EMU
    memcpy(const_cast<uint8_t*>(d.p) + size_t(voff) + soff, &v, sizeof v);
#else
    __builtin_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(uint32_t, v), d, voff, soff, 0);
#endif
}

// A copy that the compiler cannot connect with the original: values derived from it are formed again, not carried.
__device__ __forceinline__ uint32_t again(uint32_t v) {
#ifndef Q4_EMU
    asm("" : "+v"(v));
#endif
    return v;
}

// The arguments read once more where they are needed, instead of 20 scalar registers held from the start.
#ifdef Q4_EMU
#define Q4_LATE_ARGS(name, ka) const auto& name = (ka).a
#else
#define Q4_LATE_ARGS(name, ka) \
    auto name##_p = __builtin_amdgcn_kernarg_segment_ptr(); \
    asm("" : "+s"(name##_p)); \
    const auto& name = *(const LinAttnStepKA*)name##_p
#endif

// Q4_UNIFORM is for integers only: it would round a float.
__device__ __forceinline__ float same(float v) {
#ifdef Q4_EMU
    return v;
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
#endif
}
// sum16_dpp with two steps less: after the first two all lanes of a quad hold
// the same bits, so the mirror alone finds the partner's value.
template <uint32_t Ctrl, uint32_t Swap>
__device__ __forceinline__ float partner(float v) {
#ifdef Q4_EMU
    return __shfl_xor(v, Swap, 64);
#else
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, true));
#endif
}
__device__ __forceinline__ void sum16(float& a, float& b) {
    a += partner<0xb1, 1>(a); b += partner<0xb1, 1>(b);
    a += partner<0x4e, 2>(a); b += partner<0x4e, 2>(b);
    a += partner<0x141, 7>(a); b += partner<0x141, 7>(b);  // row_half_mirror
    a += partner<0x140, 15>(a); b += partner<0x140, 15>(b);  // row_mirror
}

#ifdef Q4_STATE_HALF  // see vj_q4_gdn_half.hip
__device__ __forceinline__ float4 half4(uint2 c) {
    return {f16_bits_to_f32(uint16_t(c.x)), f16_bits_to_f32(uint16_t(c.x >> 16)), f16_bits_to_f32(uint16_t(c.y)), f16_bits_to_f32(uint16_t(c.y >> 16))};
}
__device__ __forceinline__ uint64_t half_bits(const float4& s) {
    const uint32_t lo = uint32_t(f32_to_f16_bits(s.x)) | uint32_t(f32_to_f16_bits(s.y)) << 16, hi = uint32_t(f32_to_f16_bits(s.z)) | uint32_t(f32_to_f16_bits(s.w)) << 16;
    return uint64_t(hi) << 32 | lo;
}
#endif
struct Pair { float decay, beta; };
struct Row { float4 a, b; };
__device__ __forceinline__ void scale(Row& s, float d) {
    s.a.x *= d; s.a.y *= d; s.a.z *= d; s.a.w *= d;
    s.b.x *= d; s.b.y *= d; s.b.z *= d; s.b.w *= d;
}
__device__ __forceinline__ float dot(const Row& s, const Row& k) {
    float v = fmaf(s.a.x, k.a.x, fmaf(s.a.y, k.a.y, fmaf(s.a.z, k.a.z, s.a.w * k.a.w)));
    v = fmaf(s.b.x, k.b.x, fmaf(s.b.y, k.b.y, fmaf(s.b.z, k.b.z, fmaf(s.b.w, k.b.w, v))));
    return v;
}
__device__ __forceinline__ void add(Row& s, const Row& k, float d) {
    s.a.x = fmaf(d, k.a.x, s.a.x); s.a.y = fmaf(d, k.a.y, s.a.y);
    s.a.z = fmaf(d, k.a.z, s.a.z); s.a.w = fmaf(d, k.a.w, s.a.w);
    s.b.x = fmaf(d, k.b.x, s.b.x); s.b.y = fmaf(d, k.b.y, s.b.y);
    s.b.z = fmaf(d, k.b.z, s.b.z); s.b.w = fmaf(d, k.b.w, s.b.w);
}
}  // namespace

// Grid: (qk_heads, n_seqs). 1024 threads = 64 teams of 16 lanes, two state rows per team, one V head after the other.
extern "C" __global__ __launch_bounds__(1024)
#ifndef Q4_EMU
__attribute__((amdgpu_num_vgpr(32), amdgpu_num_sgpr(100)))  // two groups per compute unit
#endif
#ifdef Q4_STATE_HALF
void vj_q4_check_half(const GdnCheckHalfKA ka) {
#else
void vj_q4_gdn_check(const GdnCheckKA ka) {
#endif
    const auto& a = ka.a;
    constexpr uint32_t N = kQ4MaxCheck, kKeep = kGdnPeriod - 1u, kSlots = kKeep + N - 1u;
    __shared__ float4 qk[N * 64];             // [row][Q 128 | K 128]
    __shared__ float val[N * 256];            // [row][head][128]: V, then the readout in its place
    __shared__ Pair gate[N * 2];              // [row][head]
    // Updates to repeat: three slots of records (aligned to their end), then the accepted drafts.
    __shared__ float4 old_k[kSlots * 32];
    __shared__ float old_v[kSlots * 256];     // record: delta, draft: V
    __shared__ Pair old_gate[kSlots * 2];
    __shared__ float part[N * 4];
    const uint32_t tid = threadIdx.x, hk = blockIdx.x, u = Q4_UNIFORM(tid >> 9), d = tid & 511u, l = tid & 127u;
    const uint32_t kind = Q4_UNIFORM((tid >> 7) & 3u);  // Q, K, V of the first head, V of the second
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts) + blockIdx.y;
    const uint32_t first = Q4_UNIFORM(starts[0]), rows = Q4_UNIFORM(starts[1]) - first;
    const uint32_t kdim = a.qk_heads * 128u, vdim = a.v_heads * 128u;

    // Convolution: rows u, u+2, u+4, u+6 of all 512 columns.
    const uint32_t col = (kind < 2u ? kind * kdim + hk * 128u : 2u * kdim + (2u * hk + kind - 2u) * 128u) + l;
    const uint32_t cb = col * 4u, line = a.conv_dim * 4u, in = a.qkv_stride * 4u;
    const Srd src = make_srd(VJ_GLOBAL_PTR(const float, a.qkv) + uint64_t(first) * a.qkv_stride, rows * in);
    // Everything that depends on the first row only is requested before the chat is known.
    const float4 w = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.conv_w))[col];
    float x0 = u < rows ? buf_ld<float>(src, cb, u * in) : 0.f;
    const uint32_t sid = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[first]);

    const Srd state = make_srd(VJ_GLOBAL_PTR(float, a.ssm_state) + (uint64_t(sid) * a.v_heads + 2u * hk) * 16384u, 2u * 16384u * 4u);
    const auto place = [](uint32_t i) { i = again(i); return (i >> 4) * 512u + (i & 15u) * 16u; };  // of a thread in the state
    // Two state rows per lane, 64 apart, share every read of K and Q.
    Row s, z;
    constexpr uint32_t kHead = kGdnLength * 4u, kRec = kGdnRecord * 4u;  // bytes
    const Srd rec = make_srd(VJ_GLOBAL_PTR(float, ka.saved) + (uint64_t(sid) * a.v_heads + 2u * hk) * kGdnLength, 2u * kHead);
    const uint32_t p0 = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.positions)[first]);
    const uint32_t pend = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.pend_n)[sid]);
    const uint32_t n_old = pend & 255u, bank = pend >> 8;
    uint32_t n0 = 0, n1 = 0;
    const bool keep = ka.saved != 0u;
    if (keep) {
        const uint32_t t0 = Q4_UNIFORM(buf_ld<uint32_t>(rec, 0u, 257u * 4u)), t1 = Q4_UNIFORM(buf_ld<uint32_t>(rec, 0u, 257u * 4u + kHead));
        const uint32_t at = p0 - n_old;
        if (at && (t0 >> 2) == at) n0 = t0 & 3u;
        if (at && (t1 >> 2) == at) n1 = t1 & 3u;
    }
#ifdef Q4_STATE_HALF
    const bool half0 = Q4_UNIFORM(buf_ld<uint32_t>(rec, 0u, 258u * 4u)), half1 = Q4_UNIFORM(buf_ld<uint32_t>(rec, 0u, 258u * 4u + kHead));
    const uint64_t cells = ka.half + (uint64_t(sid) * a.v_heads + 2u * hk) * 32768u;
    const auto load = [&](uint32_t h, bool half) {
        const uint32_t at = place(tid), o = h * 65536u;
        if (half) {
            const Srd small = make_srd(VJ_GLOBAL_PTR(const void, cells), 65536u);
            const uint2 x0 = buf_ld<uint2>(small, at >> 1, o >> 1), x1 = buf_ld<uint2>(small, at >> 1, (o >> 1) + 128u);
            const uint2 x2 = buf_ld<uint2>(small, at >> 1, (o >> 1) + 16384u), x3 = buf_ld<uint2>(small, at >> 1, (o >> 1) + 16512u);
            Q4_SCHED_BARRIER();
            s = {half4(x0), half4(x1)};
            z = {half4(x2), half4(x3)};
        } else {
            s = {buf_ld<float4>(state, at, o), buf_ld<float4>(state, at, o + 256u)};
            z = {buf_ld<float4>(state, at, o + 32768u), buf_ld<float4>(state, at, o + 33024u)};
        }
    };
#endif
    const uint32_t most = n1 > n0 ? n1 : n0, end = kKeep + n_old;
    // Room for the accepted drafts and the first new row, otherwise write the matrix.
    const bool full0 = !keep || n0 + n_old >= kKeep, full1 = !keep || n1 + n_old >= kKeep;
    const Srd ring = make_srd(VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim, 4u * line);
    // The same column in the two banks of accepted rows (K and V only): one to replay, one to fill.
    const uint32_t pline = (kind == 1u ? kdim : vdim) * 4u;
    const Srd bank2 = make_srd(VJ_GLOBAL_PTR(float, kind == 1u ? a.pend_k : a.pend_v) + uint64_t(sid * 2u * N) * (pline >> 2), 2u * N * pline);
    float* raw = kind < 2u ? reinterpret_cast<float*>(qk) + d : val + d - 256u;  // this column of row 0
    // Updates to repeat. K stands in the records of both heads.
    const uint32_t lb = l * 4u, pb = (kind == 1u ? hk : 2u * hk + (kind & 1u)) * 512u;
    const uint32_t have = kind == 1u ? most : kind == 2u ? n0 : n1, slot0 = kKeep - have + u;
    const uint32_t from = (kind == 1u ? (n1 > n0) * kHead : (kind & 1u) * kHead + 512u) - (kKeep - have) * kRec;
    auto fetch = [&](uint32_t slot) {
        return slot < kKeep ? buf_ld<float>(rec, lb, from + slot * kRec) : buf_ld<float>(bank2, lb, pb + (bank * N + slot - kKeep) * pline);
    };
    auto stage = [&](uint32_t slot, float v) {
        if (kind == 1u) reinterpret_cast<float*>(old_k)[slot * 128u + (lb >> 2)] = v;
        else old_v[slot * 256u + (kind & 1u) * 128u + (lb >> 2)] = v;
        if (kind == 1u && slot >= kKeep) {  // an accepted draft becomes a record; its delta follows from the replay
            if (!full0) put1(rec, v, lb, (n0 + slot - kKeep) * kRec);
            if (!full1) put1(rec, v, lb, (n1 + slot - kKeep) * kRec + kHead);
        }
    };
    float v0 = 0.f, v1 = 0.f;
    if (kind && slot0 < end) v0 = fetch(slot0);
    if (kind && slot0 + 2u < end) v1 = fetch(slot0 + 2u);
    if (u < rows) {
        auto input = [&](uint32_t j) {
            return j < 3u ? buf_ld<float>(ring, cb, ((p0 + j + 1u) & 3u) * line) : buf_ld<float>(src, cb, (j - 3u) * in);
        };
        float h0 = input(u), h1 = input(u + 1u);
#pragma unroll 1
        for (uint32_t row = u; row < rows; row += 2u) {
            const float h2 = input(row + 2u), x = row < 2u ? x0 : buf_ld<float>(src, cb, row * in);
            Q4_SCHED_BARRIER();
            float* snap = VJ_GLOBAL_PTR(float, a.conv_snap) + uint64_t(sid) * (3u + N) * a.conv_dim + col;
            if (!row) { snap[0] = h0; snap[a.conv_dim] = h1; snap[2u * a.conv_dim] = h2; }
            snap[(3u + row) * a.conv_dim] = x;
            const float y = silu_dev(fmaf(w.w, x, fmaf(w.z, h2, fmaf(w.y, h1, w.x * h0))));
            raw[row * 256u] = y;
            if (kind < 2u) {
                const float ss = vjred::sum64_dpp(y * y);
                if (!(tid & 63u)) part[row * 4u + ((tid >> 6) & 3u)] = ss;
            }
            h0 = h2; h1 = x;
        }
    }
    if (kind) {
        if (slot0 < end) stage(slot0, v0);
        if (slot0 + 2u < end) stage(slot0 + 2u, v1);
#pragma unroll 1
        for (uint32_t slot = slot0 + 4u; slot < end; slot += 2u) stage(slot, fetch(slot));
    }
    // The Q waves of the second row have no updates to fetch, and often no row.
    if (tid - 512u < 96u) {
        Q4_LATE_ARGS(b, ka);
        const uint32_t i = tid - 512u, h = i & 1u, row = (i & 31u) >> 1, hv = 2u * hk + h, n = h ? n1 : n0;
        const bool full = h ? full1 : full0;
        Pair g{0.f, 0.f};
        uint32_t at = ~0u;  // record that takes this decay
        if (i < 2u * rows) {
            const uint64_t from = uint64_t(first + row) * b.v_heads + hv;
            g.beta = sigmoid_dev(VJ_GLOBAL_PTR(const float, b.beta_in)[from]);
            g.decay = expf(VJ_GLOBAL_PTR(const float, b.ssm_a)[hv] *
                           softplus_dev(VJ_GLOBAL_PTR(const float, b.alpha)[from] + VJ_GLOBAL_PTR(const float, b.dt_bias)[hv]));
            gate[i] = g;
            if (row) VJ_GLOBAL_PTR(Pair, b.pend_gb)[((sid * 2u + (bank ^ 1u)) * N + row - 1u) * b.v_heads + hv] = g;
            else at = n + n_old;
        } else if (i >= 64u && row < end && row + n >= kKeep) {
            if (row < kKeep) g.decay = buf_ld<float>(rec, h * kHead + (row + n - kKeep) * kRec + 1024u);
            else {
                g = VJ_GLOBAL_PTR(const Pair, b.pend_gb)[((sid * 2u + bank) * N + row - kKeep) * b.v_heads + hv];
                at = n + row - kKeep;
            }
            old_gate[i - 64u] = g;
        }
        if (!full && at < kKeep) put1(rec, g.decay, h * kHead + at * kRec + 1024u, 0u);
    }
    Q4_SCHED_BARRIER();
    __syncthreads();
    if (keep && tid < 2u) {  // not before every wave has read the old tags
        const uint32_t tag = (tid ? full1 : full0) ? 0u : ((p0 + 1u) << 2) | ((tid ? n1 : n0) + n_old + 1u);
        put1(rec, __builtin_bit_cast(float, tag), tid * kHead + 1028u, 0u);
#ifdef Q4_STATE_HALF
        if (tid ? full1 : full0) put1(rec, __builtin_bit_cast(float, 1u), tid * kHead + 1032u, 0u);
#endif
    }
#pragma unroll 1
    for (uint32_t row = u; row < rows; row += 2u) {
        // Every reader of the ring has passed the barrier.
        if (row + 4u >= rows) put1(ring, row < 2u ? x0 : buf_ld<float>(src, cb, row * in), cb, ((p0 + row) & 3u) * line);
        if (kind < 2u || row) {
            float y = raw[row * 256u];
            if (kind < 2u) {
                y *= rsqrtf(part[row * 4u + kind * 2u] + part[row * 4u + kind * 2u + 1u] + a.eps);
                raw[row * 256u] = y;
            }
            if (kind && row) put1(bank2, y, lb, pb + ((bank ^ 1u) * N + row - 1u) * pline);
            if (kind == 1u && !row) {
                if (!full0) put1(rec, y, lb, (n0 + n_old) * kRec);
                if (!full1) put1(rec, y, lb, (n1 + n_old) * kRec + kHead);
            }
        }
    }
    __syncthreads();

    // State of the first head, on its way while Q and K are normalized.
#ifdef Q4_STATE_HALF
    load(0u, half0);
#else
    s.a = buf_ld<float4>(state, place(tid), 0u);
    s.b = buf_ld<float4>(state, place(tid), 256u);
    z = {buf_ld<float4>(state, place(tid), 32768u), buf_ld<float4>(state, place(tid), 33024u)};
#endif
#pragma unroll 1
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t n = h ? n1 : n0;
        const bool full = h ? full1 : full0;
        if (h) {
#ifdef Q4_STATE_HALF
            load(1u, half1);
#else
            const uint32_t at = place(tid);
            s = {buf_ld<float4>(state, at, 65536u), buf_ld<float4>(state, at, 65792u)};
            z = {buf_ld<float4>(state, at, 98304u), buf_ld<float4>(state, at, 98560u)};
#endif
        }
        // One update: decay, the two deltas (given or from the dot products), rank one.
        auto store_delta = [&](uint32_t t, float d0, float d1) {
            const uint32_t id = again(tid), to = (id >> 4) * 4u;
            if (!full && !(id & 15u)) {
                put1(rec, d0, to, h * kHead + t * kRec + 512u);
                put1(rec, d1, to, h * kHead + t * kRec + 768u);
            }
        };
#pragma unroll 1
        for (uint32_t t = kKeep - n; t < end; ++t) {
            const uint32_t id = again(tid), c = id & 15u, r = id >> 4;
            const Row k{old_k[t * 32u + c], old_k[t * 32u + 16u + c]};
            const float decay = same(old_gate[t * 2u + h].decay);
            scale(s, decay); scale(z, decay);
            float d0 = old_v[t * 256u + h * 128u + r], d1 = old_v[t * 256u + h * 128u + 64u + r];
            if (t >= kKeep) {
                const float beta = same(old_gate[t * 2u + h].beta);
                float p0 = dot(s, k), p1 = dot(z, k);
                sum16(p0, p1);
                d0 = (d0 - p0) * beta; d1 = (d1 - p1) * beta;
                store_delta(n + t - kKeep, d0, d1);
            }
            add(s, k, d0); add(z, k, d1);
        }
#pragma unroll 1
        for (uint32_t t = 0; t < rows; ++t) {
            {
                const uint32_t id = again(tid), c = id & 15u, r = id >> 4;
                const Row k{qk[t * 64u + 32u + c], qk[t * 64u + 48u + c]};
                const float decay = same(gate[t * 2u + h].decay), beta = same(gate[t * 2u + h].beta);
                scale(s, decay); scale(z, decay);
                float p0 = dot(s, k), p1 = dot(z, k);
                sum16(p0, p1);
                const float d0 = (val[t * 256u + h * 128u + r] - p0) * beta, d1 = (val[t * 256u + h * 128u + 64u + r] - p1) * beta;
                if (!t) store_delta(n + n_old, d0, d1);
                add(s, k, d0); add(z, k, d1);
            }
            if (!t && full) {
#ifdef Q4_STATE_HALF
                uint64_t* to = VJ_GLOBAL_PTR(uint64_t, cells) + (place(tid) >> 4) + h * 4096u;
                to[0] = half_bits(s.a); to[16] = half_bits(s.b); to[2048] = half_bits(z.a); to[2064] = half_bits(z.b);
#else
                const uint32_t to = place(tid), at = h * 65536u;
                put4(state, s.a, to, at); put4(state, s.b, to, at + 256u);
                put4(state, z.a, to, at + 32768u); put4(state, z.b, to, at + 33024u);
#endif
            }
            Q4_SCHED_BARRIER();
            const uint32_t id = again(tid), c = id & 15u, r = id >> 4;
            const Row q{qk[t * 64u + c], qk[t * 64u + 16u + c]};
            float o0 = dot(s, q), o1 = dot(z, q);
            sum16(o0, o1);
            if (!c) { val[t * 256u + h * 128u + r] = o0 * 0.0883883476f; val[t * 256u + h * 128u + 64u + r] = o1 * 0.0883883476f; }
            Q4_SCHED_BARRIER();
        }
    }

    // Output norm, gate and 8-bit rows, four rows of both heads at a time.
    Q4_LATE_ARGS(b, ka);
    const uint32_t e = again(tid), col7 = e & 127u;
    const float nw = VJ_GLOBAL_PTR(const float, b.ssm_norm)[col7];
#pragma unroll 1
    for (uint32_t base = 0; base < rows; base += 4u) {
        const uint32_t t = Q4_UNIFORM(base + (e >> 8)), h = Q4_UNIFORM((e >> 7) & 1u);
        const bool on = t < rows;
        const uint64_t out = (uint64_t(first + t) * b.v_heads + 2u * hk + h) * 128u + col7;
        float g = 0.f, ov = 0.f;
        if (on) g = sigmoid_dev(VJ_GLOBAL_PTR(const float, b.z)[uint64_t(first + t) * b.z_stride + (2u * hk + h) * 128u + col7]);
        __syncthreads();
        if (on) {
            ov = val[t * 256u + h * 128u + col7];
            const float ss = vjred::sum64_dpp(ov * ov);
            if (!(e & 63u)) part[tid >> 6] = ss;
        }
        __syncthreads();
        if (on) {
            const uint32_t w = (e >> 6) & ~1u;
            const float inv = rsqrtf((part[w] + part[w + 1u]) * (1.0f / 128.0f) + b.eps);
            quant32_halfwave((ov * inv * nw) * g, VJ_GLOBAL_PTR(int8_t, b.out_xq) + out,
                             (e & 31u) ? nullptr : VJ_GLOBAL_PTR(float, b.out_xd) + (out >> 5),
                             (e & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, b.out_xs) + (out >> 5));
        }
    }
}

#ifndef Q4_STATE_HALF
// vj_q4_state_drain for states that a check may have left behind: accepted
// drafts still wait in pend_*, so the tag lies that many positions back.
extern "C" __global__ __launch_bounds__(256) void vj_q4_check_drain(const GdnCheckFlushKA ka) {
    const auto& a = ka.f;
    __shared__ uint32_t work[4];
    const uint32_t w = Q4_UNIFORM(threadIdx.x >> 6), lane = threadIdx.x & 63u;
    const uint32_t hv = blockIdx.x * 4u + w, layer = blockIdx.z;
    const uint32_t row = VJ_GLOBAL_PTR(const uint32_t, a.starts)[blockIdx.y];
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.ids)[row];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[row] - (VJ_GLOBAL_PTR(const uint32_t, ka.pend_n)[sid] & 255u);
    const uint64_t head = uint64_t(sid) * a.heads + hv;
    const uint64_t slot = (uint64_t(layer) * a.slots * a.heads + head) * kGdnLength;
    if (!lane) {
        uint32_t n = 0;
        if (hv < a.heads) {
            uint32_t* tag = VJ_GLOBAL_PTR(uint32_t, a.saved) + slot + 257;
            const uint32_t token = *tag;
            if (token) *tag = 0;
            if (pos && (token >> 2) == pos) n = token & 3u;
        }
        work[w] = n;
    }
    __syncthreads();
    const uint32_t n = work[w];
    if (!n) return;
    float4* base = VJ_GLOBAL_PTR(float4, VJ_GLOBAL_PTR(const uint64_t, a.ssm_table)[layer]) + head * 4096u;
    const float* info = VJ_GLOBAL_PTR(const float, a.saved) + slot;
#pragma unroll 4
    for (uint32_t i = lane; i < 4096; i += 64u) {
        float4 s = base[i];
#pragma unroll 1
        for (uint32_t p = 0; p < n; ++p) {
            const float* rec = info + p * kGdnRecord;
            const float4 k = reinterpret_cast<const float4*>(rec)[i & 31u];
            const float delta = rec[128 + (i >> 5)], decay = rec[256];
            s = {fmaf(delta, k.x, s.x * decay), fmaf(delta, k.y, s.y * decay), fmaf(delta, k.z, s.z * decay), fmaf(delta, k.w, s.w * decay)};
        }
        base[i] = s;
    }
}
#endif
