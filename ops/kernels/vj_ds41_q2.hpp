// SPDX-License-Identifier: AGPL-3.0-only
// Rung 1: Q2 2.25-bpw routed-expert format ("VJ_Q2G64") and its exact integer math.
// BOUNDED-QUALITY format (2-bit codes), shared by the GPU streamer, the CPU
// oracles and tools/repack_t3_to_q2.py.
//
// Weights: level(c) = 2c - 3 in {-3,-1,+1,+3}, c = 2-bit code; one FP16 scale per
// group of 64 consecutive K values: w = scale * (2c - 3). 64 x 2 + 16 = 144 bits
// per 64 weights = 2.25 bpw.
//
// Lane == row layout (64-row block, K = 64 * G):
//   codes : [g = 0..G-1][lane 0..63][16 B]   one global_load_dwordx4 per lane per group
//   scales: [g8 = 0..G/8-1][lane][8 x f16]   one global_load_dwordx4 per lane per 8 groups
// Inside a 16-byte group, dword i holds weights 16i..16i+15; weight 16i + 4q + b lives in
// byte b at bit 2q, so `dword & (0x03030303 << 2q)` is directly a dp4a operand against the
// natural activation dword x[4i + q] (bytes x[16i+4q .. 16i+4q+3]).
//
// Activation frame (wave-uniform, scalar loads): int8 x[K] then int32 nx3[G] = -3 * sum(x in g).
// Group dot: t_g = 2 * sum(c * x) - 3 * sum(x) = sum((2c - 3) * x), exact int32.
// Row output: acc = fma(float(scale_g), float(t_g), acc) in group order, then * act_scale.
#pragma once
#include <stdint.h>
#include <stddef.h>

namespace vjq2 {
using U = uint32_t;
constexpr U group = 64, lanes = 64, scale_pack = 8, group_bytes = 16;
constexpr U k = 5120, groups_per_row = k / group, packs_per_row = groups_per_row / scale_pack; // 80, 10
constexpr U row_bytes = groups_per_row * group_bytes + groups_per_row * 2; // 1280 code + 160 scale = 1440 B
static_assert(row_bytes == 1440 && row_bytes * 8 == k * 9 / 4, "2.25 bpw");
constexpr U block_bytes = lanes * row_bytes;            // 92160 B per 64-row block
constexpr U codes_bytes = groups_per_row * lanes * 16;   // 81920
constexpr U act_bytes = k + groups_per_row * 4;          // 5440
constexpr U wgs = 360, threads = 256, waves_per_wg = threads / 64, waves = wgs * waves_per_wg; // 1440

#if defined(__HIPCC__) || defined(__HIP__)
#define Q2_HD __host__ __device__ __forceinline__
#else
#define Q2_HD inline
#endif

// Byte/bit position of weight j (0..63) inside its 16-byte group.
Q2_HD U code_dword(U j) { return j >> 4; }
Q2_HD U code_shift(U j) { return 8 * (j & 3) + 2 * ((j >> 2) & 3); }

Q2_HD int dot4(U a, U b, int acc) {
    // Signed 8-bit dot, identical to v_dot4_i32_i8 (no clamp).
    for (U i = 0; i < 4; ++i)
        acc += int(int8_t(uint8_t(a >> 8 * i))) * int(int8_t(uint8_t(b >> 8 * i)));
    return acc;
}

// Exact group dot from four code dwords and sixteen activation dwords (host model of the kernel).
template<class X>
Q2_HD int group_dot_ref(const U* c, X x, int nx3) {
    int a1 = 0, a4 = 0, a16 = 0;
    for (U i = 0; i < 4; ++i) {
        const U q = c[i];
        a1 = dot4(q & 0x03030303u, x(4 * i + 0), a1);
        a4 = dot4(q & 0x0c0c0c0cu, x(4 * i + 1), a4);
        a16 = dot4(q & 0x30303030u, x(4 * i + 2), a16);
        a16 = dot4((q >> 2) & 0x30303030u, x(4 * i + 3), a16);
    }
    // a4 and a16 are exact multiples of 4 and 16 -> exact arithmetic shifts.
    return 2 * a1 + (a4 >> 1) + (a16 >> 3) + nx3;
}

struct alignas(8) Stream {
    uint64_t weights;   // batches x waves x block_bytes
    uint64_t act;       // act_bytes, 16-byte aligned
    uint64_t output;    // float [batches * waves * 64] (decode) / uint32 (stream-only)
    uint64_t times;     // u64 [wgs * 2] s_memrealtime start/end per WG
    U batches, k_dim;   // k_dim must equal vjq2::k
    float act_scale;
    U abi;              // abi_v1
};
static_assert(sizeof(Stream) == 48 && offsetof(Stream, batches) == 32 && offsetof(Stream, abi) == 44);
constexpr U abi_v1 = 0x51324731u; // "Q2G1"
inline constexpr char kObject[] = "vj_ds41_q2_dp4a_streamer.hsaco";
inline constexpr char kSymbol[] = "vj_ds41_q2_dp4a_streamer";
inline constexpr char kStreamSymbol[] = "vj_ds41_q2_stream_only";
#undef Q2_HD
} // namespace vjq2
