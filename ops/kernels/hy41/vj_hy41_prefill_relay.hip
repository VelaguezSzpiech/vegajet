// SPDX-License-Identifier: AGPL-3.0-only
// Exchange of the batched prefill by relay (switch pf::relay_exchange, engine --relay / --with-relay): the same sums as vj_hy41_pre_ex_tx/_rx,
// (card 0 + card 1) + card 2 in FP32, but card 1 (x8 link) sends and receives one vector instead of two.
//   Card 0 adds columns 0..1535, card 2 columns 1536..3071 ("half" 0 and 2). Two launches:
//   relay_tx  card 1: sends each half to its adder, waits for nobody. Cards 0, 2, in turns: wave 2i ("gate") sends the own block i to the other adder
//             as soon as card 1's block i has come; wave 2i+1 ("adder") waits for block i of both others, adds, stores the sum, sends it to both.
//   relay_rx  takes the sums of the other halves.
// Block = one wave = 16 lines of 64 bytes, each 15 floats and a check over all of them, the tag, the line number and the kind of block.
// No cycle: a gate waits for card 1 only; an adder i for card 1 and gate i of the other adder. Groups start in order 0, 1, 2 ..., gate i before adder i, so
// the first unfinished gate always has a place (proof with places: tests/test_hy41_prefill_relay.cpp). Every wait ends after 0.2 s with a status word.
#include "vj_hy41_prefill_common.hiph"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
// tx[p], rx[p]: box half of this tag as in the plain exchange. Parts lie at 0, sums at sum_at. part, more (or 0), out: f32[N/32][3072][32].
struct VjHy41PreRelayArgs { uint64_t tx[3], rx[3], status, part, more, out; uint32_t card, tag, N, sum_at; };
enum : uint32_t { kRlHalf = 1536u * 32u, kRlLines = (kRlHalf + 14u) / 15u };       // floats and lines of one half of one group of 32 tokens: 49152, 3277 (the last one holds 12)
enum : uint32_t { kRlGate = 0x101u, kRlAdd = 0x102u, kRlTake = 0x103u };           // status: which wait ran out
VJ_FI uint32_t vj_rl_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
VJ_FI float vj_rl_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
// One word per quarter of a line, as in vj_hy41_prefill_split.hip; the check word itself counts as zero.
VJ_FI uint32_t vj_rl_mix(uint32_t h, uint32_t w) { h = (h ^ w) * 0xCC9E2D51u; return h ^ h >> 15; }
VJ_FI uint32_t vj_rl_part(uint32_t q, VjU4 u) {
    uint32_t h = vj_rl_mix(vj_rl_mix(vj_rl_mix(vj_rl_mix(0x1B873593u * (2u * q + 1u), u[0]), u[1]), u[2]), q == 3u ? 0u : u[3]);
    h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ h >> 16;
}
// Different for every tag of the same line and kind (odd factor), so a whole line of an earlier exchange can never pass.
VJ_FI uint32_t vj_rl_stamp(uint32_t tag, uint32_t line, uint32_t kind) { return tag * 0x9E3779B1u ^ (line * 4u + kind + 1u) * 0x2545F491u; }
template <class F> VJ_FI uint32_t vj_rl_quad(uint32_t v, uint32_t q, F others) {
#ifdef VJ_EMU
    for (uint32_t i = 0; i < 4u; ++i) if (i != q) v ^= others(i);
    return v;
#else
    v ^= (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0xB1, 15, 15, false);        // quad_perm 1 0 3 2, then 2 3 0 1
    return v ^ (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x4E, 15, 15, false);
#endif
}
#ifndef VJ_EMU
#define VJ_RL_CLOCK() __builtin_amdgcn_s_memrealtime()
#define VJ_RL_ANY(c) (__ballot(c) != 0ull)
#define VJ_RL_READ(u, p) asm volatile("global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u) : "v"(p) : "memory")
#define VJ_RL_READ2(u, v, p, r) asm volatile("global_load_dwordx4 %0, %2, off glc slc\n\tglobal_load_dwordx4 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u), "=&v"(v) : "v"(p), "v"(r) : "memory")
#define VJ_RL_SEND(p, u) asm volatile("global_store_dwordx4 %0, %1, off glc slc" : : "v"(p), "v"(u) : "memory")
#define VJ_RL_HELD(x, y) asm volatile("" : "+s"(x), "+s"(y))                           // both addresses are in registers here
#define VJ_RL_LOADED() asm volatile("s_waitcnt vmcnt(0)" : : : "memory")
#define VJ_RL_STATUS(p, s) asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(s) : "v"(p) : "memory")
#endif
VJ_FI uint32_t vj_rl_all_lines(const VjHy41PreRelayArgs& a) { return (a.N >> 5) * kRlLines; }
// Cell (line, q) of half h: offset in bytes in [N/32][3072][32] and number of values (4, 3 in the last quarter, 0 behind the end of a group).
VJ_FI uint64_t vj_rl_at(uint32_t line, uint32_t q, uint32_t h, uint32_t& n) {
    const uint32_t g = line / kRlLines, l = line - g * kRlLines;
    n = q < 3u ? 4u : l + 1u < kRlLines ? 3u : 0u;
    return (((uint64_t)g * 3072u + (h ? 1536u : 0u)) * 32u + l * 15u + q * 4u) * 4u;
}
VJ_FI VjF4 vj_rl_own(const VjHy41PreRelayArgs& a, uint64_t at, uint32_t n) {
    VjF4 y{0.f, 0.f, 0.f, 0.f};
    if (n) { y = vj_ld<VjF4>(a.part + at); if (a.more) { const VjF4 m = vj_ld<VjF4>(a.more + at); y = VjF4{y[0] + m[0], y[1] + m[1], y[2] + m[2], y[3] + m[3]}; } }
    return y;                                                                            // n = 3: y[3] is the first value of the next line, not used
}
VJ_FI void vj_rl_keep(const VjHy41PreRelayArgs& a, uint64_t at, uint32_t n, VjF4 y) {
    typedef VjF4 __attribute__((aligned(4))) U;                                          // lines of 15 values: no multiple of 16 bytes
    if (n == 4u) *(__attribute__((address_space(1))) U*)(a.out + at) = y;
    else if (n == 3u) for (uint32_t i = 0; i < 3u; ++i) vj_st<float>(a.out + at + i * 4u, y[i]);
}
VJ_FI VjU4 vj_rl_pack(VjF4 y, uint32_t q, uint32_t stamp, const VjF4* all) {              // all: the four cells of the line, emulator only
    VjU4 u{vj_rl_bits(y[0]), vj_rl_bits(y[1]), vj_rl_bits(y[2]), q == 3u ? 0u : vj_rl_bits(y[3])};
    const uint32_t w = vj_rl_quad(vj_rl_part(q, u), q, [&](uint32_t i) { return vj_rl_part(i, VjU4{vj_rl_bits(all[i][0]), vj_rl_bits(all[i][1]), vj_rl_bits(all[i][2]), i == 3u ? 0u : vj_rl_bits(all[i][3])}); });
    if (q == 3u) u[3] = w ^ stamp;
    return u;
}
// The same answer in all four lanes of the line. box: address of the line.
VJ_FI bool vj_rl_good(uint64_t box, uint32_t q, uint32_t stamp, VjU4 u) {
    const auto word = [&](uint32_t i, VjU4 v) { return i == 3u ? vj_rl_part(3u, v) ^ v[3] ^ stamp : vj_rl_part(i, v); };
    return vj_rl_quad(word(q, u), q, [&](uint32_t i) { return word(i, vj_ld<VjU4>(box + i * 16ull)); }) == 0u;
}
VJ_FI bool vj_rl_dead(const VjHy41PreRelayArgs& a) { uint32_t s = 0; if (threadIdx.x == 0u) VJ_RL_STATUS(a.status, s); return VJ_RL_ANY(s != 0u); }
// First the last line of the block alone (four lanes ask), then all lines of the block. two: from two cards. all = false: the last line is enough (gate).
// True when everything is there, false after 0.2 s or when another wait of this card has run out.
VJ_FI bool vj_rl_wait(const VjHy41PreRelayArgs& a, uint64_t b0, uint32_t s0, uint64_t b1, uint32_t s1, bool two, bool all, uint32_t line, uint32_t lines, uint32_t code, VjU4& u, VjU4& v) {
    const uint32_t q = threadIdx.x & 3u, first = line - (threadIdx.x >> 2), last = first + 15u < lines ? first + 15u : lines - 1u;
    const uint64_t start = VJ_RL_CLOCK(), p0 = b0 + last * 64ull, p1 = b1 + last * 64ull;
    bool whole = false;
    for (;;) {
        bool ok = true;
        if (!whole) {
            if (threadIdx.x < 4u) {
                VjU4 x; VJ_RL_READ(x, p0 + q * 16ull); ok = vj_rl_good(p0, q, vj_rl_stamp(a.tag, last, s0), x);
                if (two) { VjU4 y; VJ_RL_READ(y, p1 + q * 16ull); ok &= vj_rl_good(p1, q, vj_rl_stamp(a.tag, last, s1), y); }
            }
        } else if (line < lines) {
            const uint64_t r0 = b0 + line * 64ull, r1 = b1 + line * 64ull;
            if (two) { VJ_RL_READ2(u, v, r0 + q * 16ull, r1 + q * 16ull); ok = vj_rl_good(r1, q, vj_rl_stamp(a.tag, line, s1), v); }
            else VJ_RL_READ(u, r0 + q * 16ull);
            ok &= vj_rl_good(r0, q, vj_rl_stamp(a.tag, line, s0), u);
        }
        if (!VJ_RL_ANY(!ok)) { if (whole || !all) return true; whole = true; continue; }
        const bool late = VJ_RL_CLOCK() - start > 5000000ull;                              // 25 MHz: 0.2 s
        if (vj_rl_dead(a)) return false;
        if (late) { if (threadIdx.x == 0u) vj_st<uint32_t>(a.status, code); return false; }
    }
}
// Kind of a block for its stamp: sender, and part or sum
VJ_FI uint32_t vj_rl_kind(uint32_t sender, bool sum) { return sender + (sum ? 3u : 0u); }
VJ_FI void vj_rl_send_part(const VjHy41PreRelayArgs& a, uint32_t line, uint32_t lines, uint32_t half, bool wait) {
    const uint32_t q = threadIdx.x & 3u; uint32_t n = 0; const uint64_t at = vj_rl_at(line, q, half, n);
    VjF4 y{0.f, 0.f, 0.f, 0.f}, all[4];
    if (line < lines) y = vj_rl_own(a, at, n);
#ifdef VJ_EMU
    if (line < lines) for (uint32_t i = 0; i < 4u; ++i) { uint32_t m; const uint64_t t = vj_rl_at(line, i, half, m); all[i] = vj_rl_own(a, t, m); }
#endif
    const VjU4 c = vj_rl_pack(y, q, vj_rl_stamp(a.tag, line, vj_rl_kind(a.card, false)), all);
    if (wait) { VjU4 u, v; if (!vj_rl_wait(a, a.rx[1], vj_rl_kind(1u, false), 0ull, 0u, false, false, line, lines, kRlGate, u, v)) return; }
    VJ_RL_LOADED();
    if (line < lines) VJ_RL_SEND(a.tx[half] + line * 64ull + q * 16ull, c);
}
VJ_FI void vj_rl_add(const VjHy41PreRelayArgs& a, uint32_t line, uint32_t lines) {
    const uint32_t q = threadIdx.x & 3u, me = a.card, other = 2u - me; uint32_t n = 0; const uint64_t at = vj_rl_at(line, q, me, n);
    VjF4 y{0.f, 0.f, 0.f, 0.f}; VjU4 u{0, 0, 0, 0}, v{0, 0, 0, 0};                         // u from card 1, v from the other adder
    if (line < lines) y = vj_rl_own(a, at, n);
    if (!vj_rl_wait(a, a.rx[1], vj_rl_kind(1u, false), a.rx[other], vj_rl_kind(other, false), true, true, line, lines, kRlAdd, u, v)) { if (line < lines) vj_rl_keep(a, at, n, VjF4{0.f, 0.f, 0.f, 0.f}); return; }
    if (line >= lines) return;
    const auto sum = [&](VjF4 o, VjU4 one, VjU4 two) { VjF4 s;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) { const float b = vj_rl_float(one[i]), c = vj_rl_float(two[i]); s[i] = me == 0u ? (o[i] + b) + c : (c + b) + o[i]; }
        return s; };
    VjF4 all[4]; const VjF4 s = sum(y, u, v);
#ifdef VJ_EMU
    for (uint32_t i = 0; i < 4u; ++i) { uint32_t m; const uint64_t t = vj_rl_at(line, i, me, m); all[i] = sum(vj_rl_own(a, t, m), vj_ld<VjU4>(a.rx[1] + line * 64ull + i * 16ull), vj_ld<VjU4>(a.rx[other] + line * 64ull + i * 16ull)); if (!m) all[i] = VjF4{0.f, 0.f, 0.f, 0.f}; }
#endif
    const VjU4 c = vj_rl_pack(n ? s : VjF4{0.f, 0.f, 0.f, 0.f}, q, vj_rl_stamp(a.tag, line, vj_rl_kind(me, true)), all);
    uint64_t t0 = a.tx[1] + a.sum_at, t1 = a.tx[other] + a.sum_at; VJ_RL_HELD(t0, t1);      // no load, not even of an argument, behind the first store to a card
    VJ_RL_LOADED();
    vj_rl_keep(a, at, n, s);
    const uint64_t to = line * 64ull + q * 16ull;
    VJ_RL_SEND(t0 + to, c); VJ_RL_SEND(t1 + to, c);
}
VJ_FI void vj_rl_tx(const VjHy41PreRelayArgs& a) {
    const uint32_t lines = vj_rl_all_lines(a), line = (blockIdx.x >> 1) * 16u + (threadIdx.x >> 2), odd = blockIdx.x & 1u;
    if (vj_rl_dead(a)) { if (a.card != 1u && odd && line < lines) { uint32_t n = 0; const uint64_t at = vj_rl_at(line, threadIdx.x & 3u, a.card, n); vj_rl_keep(a, at, n, VjF4{0.f, 0.f, 0.f, 0.f}); } return; }
    if (a.card == 1u) vj_rl_send_part(a, line, lines, odd * 2u, false);
    else if (!odd) vj_rl_send_part(a, line, lines, 2u - a.card, true);
    else vj_rl_add(a, line, lines);
}
VJ_FI void vj_rl_rx(const VjHy41PreRelayArgs& a) {
    const bool mid = a.card == 1u; const uint32_t lines = vj_rl_all_lines(a), q = threadIdx.x & 3u;
    const uint32_t line = (mid ? blockIdx.x >> 1 : blockIdx.x) * 16u + (threadIdx.x >> 2), from = mid ? (blockIdx.x & 1u) * 2u : 2u - a.card;
    uint32_t n = 0; const uint64_t at = vj_rl_at(line, q, from, n); VjU4 u{0, 0, 0, 0}, v;
    if (vj_rl_dead(a) || !vj_rl_wait(a, a.rx[from] + a.sum_at, vj_rl_kind(from, true), 0ull, 0u, false, true, line, lines, kRlTake, u, v)) u = VjU4{0, 0, 0, 0};
    if (line < lines) vj_rl_keep(a, at, n, VjF4{vj_rl_float(u[0]), vj_rl_float(u[1]), vj_rl_float(u[2]), vj_rl_float(u[3])});
}
#ifndef VJ_EMU
// The local memory is a claim, not a store: 32 KB a group = at most 2 groups (waves) on a unit, 120 on the card. So few groups wait at a time, and blocks leave
// and are awaited in about the same order.
#define VJ_RL_CLAIM() do { __shared__ uint32_t claim[8192]; if (a.card > 2u) { claim[blockIdx.x & 8191u] = threadIdx.x; __syncthreads(); vj_st<uint32_t>(a.status, claim[threadIdx.x]); return; } } while (0)
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void vj_hy41_pre_relay_tx(VjHy41PreRelayArgs a) { VJ_RL_CLAIM(); vj_rl_tx(a); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void vj_hy41_pre_relay_rx(VjHy41PreRelayArgs a) { VJ_RL_CLAIM(); vj_rl_rx(a); }
#endif
