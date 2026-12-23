// SPDX-License-Identifier: AGPL-3.0-only
// Production VJ_Q2G64 routed FFN for DS4.1 TP3 Raw M=1 (VJ_DS41_Q2_ROUTED_OVERLAY /
// VJ_DS41_Q2_REPACK_AT_LOAD). BOUNDED-QUALITY: 2-bit codes, see vj_ds41_q2.hpp for the format.
//
// The Q2 records replace exactly two FITQ T3 GEMVs of the stock raw route {0, 7, 12, 15}:
//   stage 7  vj_ds41_fitq_t3_gu_hdr      -> vj_ds41_q2_gu_raw   (gate + up, rotated basis)
//   stage 15 vj_ds41_fitq_raw_down_h128  -> vj_ds41_q2_down_raw (down + H128 inverse + sign plane)
// Stage 0 (signed H128 act bridge -> Q8 frame) and stage 12 (scalar bridge: inverse + SwiGLU +
// down Q8 frames) are unchanged, so the Q2 weights live in the same signed-H128 kernel basis as
// the T3 records they replace (tools/repack_t3_to_q2.py, core/ds41_q2_routed.hpp).
//
// Per expert and rank (TP3: inter 768 per rank):
//   gate / up : 768 x 5120 -> 12 blocks x 92160 B = 1,105,920 B (T3: 1,476,096 B)
//   down      : 5120 x 768 -> 80 blocks x 14336 B = 1,146,880 B (T3: 1,484,800 B)
// Block (64 rows, lane == row): codes [g][lane][16 B], then scales [p][lane][8 x f16],
// p = g / 8, the last pack zero-padded when K / 64 is not a multiple of 8 (K = 768: 12 groups).
//
// Row math (both kernels, exact integer group dots, fixed FP32 order shared with the CPU oracle):
//   t_g    = sum_{j in g} (2 c_j - 3) x_j                    (int32, x = Q8 frame payload)
//   part_w = fma(s_g, t_g, ...) over the wave's groups in its fixed order (gu_group / dn_group), from +0
//   y_rot  = (((part_0 + part_1) + ...) + part_{W-1}) * act_scale     (frame header)
// GU writes y_rot to the stock gate / up planes ([slot][768] f32). Down applies the stock
// raw_down_h128 epilogue to each 128-row group: the H128 butterfly (XOR 1..32 order), the
// 1/sqrt(128) norm and the output sign plane, into the stock combine input ([slot][5120] f32).
#pragma once
#include <stdint.h>
#include <stddef.h>

namespace vjq2ffn {
using U = uint32_t;
constexpr U abi_v1 = 0x51324631u; // "Q2F1"
constexpr U dim = 5120, inter = 768, slots = 6, lanes = 64, group = 64, pack = 8;
constexpr U gu_groups = dim / group, gu_packs = gu_groups / pack;                  // 80, 10
constexpr U dn_groups = inter / group, dn_packs = (dn_groups + pack - 1) / pack;  // 12, 2
constexpr U gu_block_bytes = lanes * (gu_groups * 16 + gu_packs * 16);            // 92160
constexpr U dn_block_bytes = lanes * (dn_groups * 16 + dn_packs * 16);            // 14336
constexpr U gu_blocks = inter / lanes, dn_blocks = dim / lanes;                   // 12, 80
constexpr uint64_t gu_expert_bytes = uint64_t(gu_blocks) * gu_block_bytes;        // 1,105,920
constexpr uint64_t dn_expert_bytes = uint64_t(dn_blocks) * dn_block_bytes;        // 1,146,880
static_assert(gu_block_bytes == 92160 && dn_block_bytes == 14336);
static_assert(gu_expert_bytes == 1105920 && dn_expert_bytes == 1146880);

// GU grid: x = 24 (proj * 12 + row block), y = 6 slots, 256 threads = 4 waves (whole-WG residency
// 6 x 4 = 24 waves/CU at <= 40 VGPRs). Wave w owns 20 groups of one 64-row block: scale packs
// 2w, 2w + 1 (groups 16w .. 16w + 15), then groups 64 + 4w .. 64 + 4w + 3 (halves 4 (w & 1) ..
// of pack 8 + (w >> 1)); gu_group(w, i) below, in that order.
constexpr U gu_threads = 256, gu_waves = 4, gu_wave_groups = gu_groups / gu_waves, gu_grid_x = 2 * gu_blocks;
// Down grid: x = 40 H128 groups, y = 6 slots, 256 threads = 4 waves; wave w owns row block
// 2x + (w >> 1) and K half h = (w & 1): groups {4h .. 4h+3, 8+2h, 9+2h} (dev::down_part).
constexpr U dn_threads = 256, dn_waves = 4, dn_wave_groups = dn_groups / 2, dn_grid_x = dim / 128;
static_assert(gu_wave_groups == 20 && dn_wave_groups == 6);
constexpr U gu_group(U w, U i) { return i < 16 ? 16 * w + i : 48 + 4 * w + i; }

// Q8 frames (fitq_act): Header {float act_scale; int32 sum_q} then the int8 payload, the header
// 8 B before a 16 B boundary. GU: one 5136 B frame (K = 5120). Down: six 784 B frames (K = 768).
constexpr U frame_header = 8, dn_frame_stride = 784;

struct alignas(8) GuArgs {
    uint64_t gate, up;          // Q2 banks: experts x gu_expert_bytes (16 B aligned)
    uint64_t frame;             // Q8 frame header (payload = frame + 8, 16 B aligned)
    uint64_t ids;               // int32 [6] router ids; ids outside [0, experts) read record 0
    uint64_t gate_out, up_out;  // f32 [6][768] rotated planes (stock stage 12 input)
    U experts, abi;
};
static_assert(sizeof(GuArgs) == 56 && offsetof(GuArgs, experts) == 48 && offsetof(GuArgs, abi) == 52);

struct alignas(8) DownArgs {
    uint64_t down;              // Q2 bank: experts x dn_expert_bytes
    uint64_t frames;            // six Q8 frames, 784 B apart (stock stage 12 output)
    uint64_t ids;               // int32 [6]
    uint64_t signs_out;         // dout sign plane, 5120 LE bits (stock raw_down_h128 g.signs_out)
    uint64_t out;               // f32 [6][5120] combine input (stock raw_down_h128 g.out)
    U experts, abi;
};
static_assert(sizeof(DownArgs) == 48 && offsetof(DownArgs, experts) == 40 && offsetof(DownArgs, abi) == 44);

inline constexpr char kGuObject[] = "vj_ds41_q2_gu.hsaco";
inline constexpr char kGuSymbol[] = "vj_ds41_q2_gu_raw";
inline constexpr char kDownObject[] = "vj_ds41_q2_down.hsaco";
inline constexpr char kDownSymbol[] = "vj_ds41_q2_down_raw";

#if defined(__HIPCC__) || defined(__HIP__)
#define Q2F_HD __host__ __device__ __forceinline__
#else
#define Q2F_HD inline
#endif
// Record of slot `id` (stock select_slot convention: out-of-range / negative ids read record 0;
// the combine masks them with a zero weight before any contribution).
Q2F_HD uint64_t record(uint64_t bank, int id, U experts, uint64_t bytes) {
    return bank + uint64_t(U(id) < experts ? U(id) : 0u) * bytes;
}
#undef Q2F_HD

#if !defined(__HIP_DEVICE_COMPILE__)
// ------------------------------------------------------------------ CPU oracle (bit-exact)
// Plain C++ with explicit fmaf: compile with -ffp-contract=off.
namespace ref {
inline float half_to_float(uint16_t h) {
    const U s = U(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    U bits;
    if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else if (e) bits = s | ((e + 112) << 23) | (m << 13);
    else if (!m) bits = s;
    else {
        // Subnormal half: normalise into an FP32 normal (exact).
        U mm = m, ee = 113;
        while (!(mm & 1024)) { mm <<= 1; --ee; }
        bits = s | (ee << 23) | ((mm & 1023) << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}
inline int t_group(const uint8_t* codes16, const int8_t* x) {
    // codes16: one lane's 16 B of a group; weight j at dword j >> 4, bit 8 (j & 3) + 2 ((j >> 2) & 3).
    int t = 0;
    for (U j = 0; j < group; ++j) {
        U w;
        __builtin_memcpy(&w, codes16 + 4 * (j >> 4), 4);
        const int c = int((w >> (8 * (j & 3) + 2 * ((j >> 2) & 3))) & 3);
        t += (2 * c - 3) * int(x[j]);
    }
    return t;
}
inline float scale_of(const uint8_t* block, U groups, U lane, U g) {
    uint16_t h;
    __builtin_memcpy(&h, block + uint64_t(groups) * lanes * 16 + uint64_t(g / pack) * lanes * 16 + lane * 16 + (g % pack) * 2, 2);
    return half_to_float(h);
}
// One lane-row partial over groups [g0, g0 + n) of a block (the kernel's per-wave FP32 chain).
inline float part(const uint8_t* block, U groups, U lane, U g0, U n, const int8_t* x) {
    float acc = 0.f;
    for (U g = g0; g < g0 + n; ++g)
        acc = __builtin_fmaf(scale_of(block, groups, lane, g), float(t_group(block + uint64_t(g) * lanes * 16 + lane * 16, x + g * group)), acc);
    return acc;
}
// Down K half h: groups {4h .. 4h+3} then {8+2h, 9+2h} (the kernel's per-wave order).
inline float down_part(const uint8_t* block, U h, U lane, const int8_t* x) {
    float acc = part(block, dn_groups, lane, 4 * h, 4, x);
    for (U g = 8 + 2 * h; g < 10 + 2 * h; ++g)
        acc = __builtin_fmaf(scale_of(block, dn_groups, lane, g), float(t_group(block + uint64_t(g) * lanes * 16 + lane * 16, x + g * group)), acc);
    return acc;
}
inline float act_scale(const uint8_t* frame) { float s; __builtin_memcpy(&s, frame, 4); return s; }

// vj_ds41_q2_gu_raw: gate_out / up_out [6][768].
inline void gu(const uint8_t* gate_bank, const uint8_t* up_bank, U experts, const uint8_t* frame,
               const int* ids, float* gate_out, float* up_out) {
    const auto* x = reinterpret_cast<const int8_t*>(frame + frame_header);
    const float as = act_scale(frame);
    for (U slot = 0; slot < slots; ++slot)
        for (U proj = 0; proj < 2; ++proj) {
            const uint8_t* rec = (proj ? up_bank : gate_bank) + (U(ids[slot]) < experts ? U(ids[slot]) : 0u) * gu_expert_bytes;
            float* out = (proj ? up_out : gate_out) + slot * inter;
            for (U b = 0; b < gu_blocks; ++b)
                for (U lane = 0; lane < lanes; ++lane) {
                    float sum = 0.f;
                    for (U w = 0; w < gu_waves; ++w) {
                        const uint8_t* blk = rec + uint64_t(b) * gu_block_bytes;
                        float p = 0.f;
                        for (U i = 0; i < gu_wave_groups; ++i) {
                            const U g = gu_group(w, i);
                            p = __builtin_fmaf(scale_of(blk, gu_groups, lane, g),
                                               float(t_group(blk + uint64_t(g) * lanes * 16 + lane * 16, x + g * group)), p);
                        }
                        sum = w ? sum + p : p;
                    }
                    out[b * lanes + lane] = sum * as;
                }
        }
}
// vj_ds41_q2_down_raw: out [6][5120] (signed, H128-inverted combine input).
inline void down(const uint8_t* bank, U experts, const uint8_t* frames, const int* ids,
                 const U* signs, float* out) {
    constexpr float norm = 0.08838834764831844f;
    for (U slot = 0; slot < slots; ++slot) {
        const uint8_t* frame = frames + slot * dn_frame_stride;
        const auto* x = reinterpret_cast<const int8_t*>(frame + frame_header);
        const float as = act_scale(frame);
        const uint8_t* rec = bank + (U(ids[slot]) < experts ? U(ids[slot]) : 0u) * dn_expert_bytes;
        for (U grp = 0; grp < dn_grid_x; ++grp) {
            float l[64], r[64];
            for (U half = 0; half < 2; ++half)
                for (U lane = 0; lane < lanes; ++lane) {
                    const uint8_t* blk = rec + uint64_t(2 * grp + half) * dn_block_bytes;
                    const float p0 = down_part(blk, 0, lane, x);
                    const float p1 = down_part(blk, 1, lane, x);
                    (half ? r : l)[lane] = (p0 + p1) * as;
                }
            for (U m = 1; m < 64; m <<= 1) {
                float nl[64], nr[64];
                for (U lane = 0; lane < 64; ++lane) {
                    nl[lane] = l[lane ^ m] + ((lane & m) ? -l[lane] : l[lane]);
                    nr[lane] = r[lane ^ m] + ((lane & m) ? -r[lane] : r[lane]);
                }
                for (U lane = 0; lane < 64; ++lane) { l[lane] = nl[lane]; r[lane] = nr[lane]; }
            }
            for (U lane = 0; lane < 64; ++lane) {
                const U j = grp * 128 + lane;
                float lo = (l[lane] + r[lane]) * norm, hi = (l[lane] - r[lane]) * norm;
                if (signs && ((signs[j >> 5] >> (j & 31)) & 1)) lo = -lo;
                if (signs && ((signs[(j + 64) >> 5] >> ((j + 64) & 31)) & 1)) hi = -hi;
                out[slot * dim + j] = lo;
                out[slot * dim + j + 64] = hi;
            }
        }
    }
}
} // namespace ref
#endif
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
// ------------------------------------------------------------------ device helpers
namespace dev {
template<class T> using Global = T __attribute__((address_space(1)))*;
template<class T> using Const = const T __attribute__((address_space(4)))*;
using V4 = U __attribute__((ext_vector_type(4)));
template<class T> __device__ __forceinline__ Global<T> gptr(uint64_t a) { return reinterpret_cast<Global<T>>(a); }
template<class T> __device__ __forceinline__ Const<T> cptr(uint64_t a) { return reinterpret_cast<Const<T>>(a); }
// Weight stream: nontemporal (the expert record is read once per token).
__device__ __forceinline__ V4 ld(uint64_t a) { return __builtin_nontemporal_load(gptr<const V4>(a)); }

// t_g = sum (2c - 3) x over one group: four dp4a chains on the masked code planes against the
// natural activation dwords (wave-uniform SGPRs), exact shifts, plus the precomputed -3 sum(x).
__device__ __forceinline__ int tdot(V4 c, Const<U> x, int nx3) {
    int a1 = 0, a4 = 0, a16 = 0;
    const U w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (U i = 0; i < 4; ++i) {
        const U q = w[i];
        a1 = __builtin_amdgcn_sdot4(int(q & 0x03030303u), int(x[4 * i + 0]), a1, false);
        a4 = __builtin_amdgcn_sdot4(int(q & 0x0c0c0c0cu), int(x[4 * i + 1]), a4, false);
        a16 = __builtin_amdgcn_sdot4(int(q & 0x30303030u), int(x[4 * i + 2]), a16, false);
        a16 = __builtin_amdgcn_sdot4(int((q >> 2) & 0x30303030u), int(x[4 * i + 3]), a16, false);
    }
    return 2 * a1 + (a4 >> 1) + (a16 >> 3) + nx3;
}
__device__ __forceinline__ float half_of(V4 s, U i) {
    const U word = i < 2 ? s.x : i < 4 ? s.y : i < 6 ? s.z : s.w;
    return float(__builtin_bit_cast(_Float16, uint16_t(word >> (16 * (i & 1)))));
}
// Exact int8 group sums: lane l reads 16 B of one group (L2-resident frame); quad_sum is the dp4a
// against ones plus the quad reduction, so the group's sum sits in all four lanes of its quad.
__device__ __forceinline__ int quad_sum(V4 v) {
    int s = __builtin_amdgcn_sdot4(int(v.x), 0x01010101, 0, false);
    s = __builtin_amdgcn_sdot4(int(v.y), 0x01010101, s, false);
    s = __builtin_amdgcn_sdot4(int(v.z), 0x01010101, s, false);
    s = __builtin_amdgcn_sdot4(int(v.w), 0x01010101, s, false);
    s += __builtin_amdgcn_mov_dpp(s, 0xb1, 15, 15, true); // quad_perm [1,0,3,2]
    s += __builtin_amdgcn_mov_dpp(s, 0x4e, 15, 15, true); // quad_perm [2,3,0,1]
    return s;
}
// GU wave w: lane-row partial over its 20 groups gu_group(w, 0 .. 19) of a 64-row block. Scale
// packs 2w, 2w + 1 (dwordx4) and the 4 halves of the shared tail pack (dwordx2 at a wave-uniform
// offset); D code tiles are in flight while one decodes (each refill is tied to the previous
// accumulator, so LLVM cannot hoist the whole stream into registers).
__device__ __forceinline__ float gu_part(uint64_t blk, U w, uint64_t payload, U lane) {
    using V2 = U __attribute__((ext_vector_type(2)));
    constexpr U N = gu_wave_groups, D = 4, tile = lanes * 16;
    const uint64_t codes = blk, scales = blk + uint64_t(gu_groups) * tile;
    U vo = lane * 16;
    // Oldest first: scales and the two activation-sum tiles (quad i: group gu_group(w, i); the
    // second tile's quads 0..3 cover groups 16..19 of the wave), then the first D code tiles.
    const V4 s0 = ld(scales + uint64_t(2 * w) * tile + vo);
    const V4 s1 = ld(scales + uint64_t(2 * w + 1) * tile + vo);
    const V2 s2 = __builtin_nontemporal_load(gptr<const V2>(scales + uint64_t(8 + (w >> 1)) * tile + 8 * (w & 1) + vo));
    const U q0 = lane >> 2, q1 = (lane >> 2) < 4 ? (lane >> 2) : 3;
    const V4 xv0 = *gptr<const V4>(payload + uint64_t(gu_group(w, q0)) * group + (lane & 3) * 16);
    const V4 xv1 = *gptr<const V4>(payload + uint64_t(gu_group(w, 16 + q1)) * group + (lane & 3) * 16);
    __builtin_amdgcn_sched_barrier(0);
    V4 buf[D];
#pragma unroll
    for (U i = 0; i < D; ++i) buf[i] = ld(codes + uint64_t(gu_group(w, i)) * tile + vo);
    __builtin_amdgcn_sched_barrier(0);
    const int qs0 = quad_sum(xv0), qs1 = quad_sum(xv1);
    int nx3[N];
#pragma unroll
    for (U i = 0; i < N; ++i) nx3[i] = -3 * __builtin_amdgcn_readlane(i < 16 ? qs0 : qs1, 4 * (i & 15));
    const auto x = cptr<U>(payload);
    float acc = 0.f;
#pragma unroll
    for (U i = 0; i < N; ++i) {
        const V4 c = buf[i % D];
        if (i + D < N) buf[i % D] = ld(codes + uint64_t(gu_group(w, i + D)) * tile + vo);
        __builtin_amdgcn_sched_barrier(0);
        const int t = tdot(c, x + gu_group(w, i) * 16, nx3[i]);
        const float s = i < 8 ? half_of(s0, i) : i < 16 ? half_of(s1, i - 8)
                      : float(__builtin_bit_cast(_Float16, uint16_t((i < 18 ? s2.x : s2.y) >> (16 * (i & 1)))));
        acc = __builtin_fmaf(s, float(t), acc);
        asm volatile("" : "+v"(vo) : "v"(acc));
    }
    return acc;
}
// Down K half h (K = 768: 12 groups, scale packs {0..7} and {8..11, pad}): one uniform code path
// for both halves. Wave h owns groups {4h .. 4h+3} (pack 0 halves 4h .. 4h+3, one dwordx2) and
// {8+2h, 9+2h} (pack 1 halves 2h, 2h+1, one dword), in that order.
__device__ __forceinline__ U dn_group(U h, U i) { return i < 4 ? 4 * h + i : 4 + 2 * h + i; }
__device__ __forceinline__ float down_part(uint64_t blk, U h, uint64_t payload, U lane) {
    using V2 = U __attribute__((ext_vector_type(2)));
    constexpr U N = dn_wave_groups, D = 4, tile = lanes * 16;
    const uint64_t codes = blk, scales = blk + uint64_t(dn_groups) * tile;
    U vo = lane * 16;
    const V2 sa = __builtin_nontemporal_load(gptr<const V2>(scales + 8 * h + vo));
    const U sb = __builtin_nontemporal_load(gptr<const U>(scales + tile + 4 * h + vo));
    // Activation group sums: lanes 4i .. 4i+3 hold group dn_group(h, i), i < 6.
    const U qi = (lane >> 2) < N ? (lane >> 2) : N - 1;
    const V4 xv = *gptr<const V4>(payload + dn_group(h, qi) * group + (lane & 3) * 16);
    // Oldest first: scales and the activation sums retire before the first code tile.
    __builtin_amdgcn_sched_barrier(0);
    V4 buf[D];
#pragma unroll
    for (U i = 0; i < D; ++i) buf[i] = ld(codes + uint64_t(dn_group(h, i)) * tile + vo);
    __builtin_amdgcn_sched_barrier(0); // all first-wave tiles in flight before the sums are consumed
    const int qs = quad_sum(xv);
    int nx3[N];
#pragma unroll
    for (U i = 0; i < N; ++i) nx3[i] = -3 * __builtin_amdgcn_readlane(qs, 4 * i);
    const auto x = cptr<U>(payload);
    float acc = 0.f;
#pragma unroll
    for (U i = 0; i < N; ++i) {
        const V4 c = buf[i % D];
        if (i + D < N) buf[i % D] = ld(codes + uint64_t(dn_group(h, i + D)) * tile + vo);
        __builtin_amdgcn_sched_barrier(0);
        const int t = tdot(c, x + dn_group(h, i) * 16, nx3[i]);
        const U word = i < 2 ? sa.x : i < 4 ? sa.y : sb;
        const float s = float(__builtin_bit_cast(_Float16, uint16_t(word >> (16 * (i & 1)))));
        acc = __builtin_fmaf(s, float(t), acc);
        asm volatile("" : "+v"(vo) : "v"(acc));
    }
    return acc;
}
// Launch shape from the dispatch packet with scalar loads (HIP's blockDim / gridDim helpers
// can emit a vector u16 load and a full VM drain): workgroup_size_x (bits 0..15 of dword 1),
// grid_size_x / grid_size_y (dwords 3 / 4) in work-items.
__device__ __forceinline__ bool launch_is(U wg, U groups_x, U groups_y) {
    const auto p = (Const<U>)__builtin_amdgcn_dispatch_ptr();
    return (p[1] & 0xffffu) == wg && p[3] == wg * groups_x && p[4] == groups_y;
}
} // namespace dev
#endif
} // namespace vjq2ffn
