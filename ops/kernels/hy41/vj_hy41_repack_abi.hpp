// SPDX-License-Identifier: AGPL-3.0-only
// Experts of one card, between the order of the file (prefill) and the 64-row tiles of the decode engine (pack_gu_row64_expert, pack_down_x64_expert), both ways, without changing a weight.
// Everything of an expert stays inside its own piece: gate+up is one piece (file order in it: all gate rows, then all up rows), down is one piece.
// One lane = one row of 64, one call = two blocks of 256 columns of it: 2 * bytes(block) is a multiple of 4, so no 32-bit word of the file order belongs to two groups. The two 16-bit columns of a tile are written as 16 bits.
#pragma once
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"
#if defined(__HIP__)
#define HY41_RP __device__ __forceinline__
#else
#define HY41_RP inline
#endif
namespace vegajet::hy41::repack {
constexpr uint32_t kAbi = 0x4B505248u;
struct alignas(8) RepackKA { uint64_t from, to; uint32_t experts, stride, abi, back; };      // from and to must not overlap; whole pieces at e * stride. back 0: file to tiles, 1: tiles to file
static_assert(sizeof(RepackKA) == 32);
struct alignas(8) CopyBackKA { uint64_t from, to, words, pad; };                             // words of 4 bytes, a multiple of 1024
struct alignas(8) HashKA { uint64_t from, to, stride; uint32_t pieces, waves, abi, pad; };   // to: u32[pieces][waves][64][2], one pair a lane; stride a multiple of 4 bytes, lane places are fixed by the place of the word in the piece
static_assert(sizeof(CopyBackKA) == 32 && sizeof(HashKA) == 40);
struct alignas(8) Q8KA { uint64_t from, to; uint32_t rows, cols, abi, back; };                // one Q8_0 matrix, rows and cols multiples of 64: file order [cols x int8 | cols/32 x fp16] a row, or records of 64 x 64 (vj_hy41_q8s_abi.hpp)
struct alignas(8) RowsKA { uint64_t from, to, from_stride, to_stride; uint32_t rows, bytes, abi, pad; };      // bytes of every row to another row distance, all multiples of 16. Joined matrices (kJoinShared, kJoinUpDown) are 2 and 4 of these
struct alignas(8) WidenKA { uint64_t from, to; uint32_t words, abi; };                       // BF16 to F32, exact; words a multiple of 2
static_assert(sizeof(Q8KA) == 32 && sizeof(RowsKA) == 48 && sizeof(WidenKA) == 24);
constexpr uint32_t kRec = 4352u;                                                             // 64 x 64 weights: u32[64] two scales of a row | 4 x [64][16] int8
constexpr uint32_t q8_groups(uint32_t rows, uint32_t cols) { return rows / 64u * (cols / 64u); }
constexpr uint32_t gu_groups(uint32_t experts) { return experts * 48u; }                     // expert, then 3 pairs of blocks x (8 gate tiles | 8 up tiles)
constexpr uint32_t down_groups(uint32_t experts) { return experts * 24u; }
constexpr uint32_t gu_piece(uint32_t gf, uint32_t uf) { return 3072u * (gu_lut_bb(gf) + gu_lut_bb(uf)); }
constexpr uint32_t down_piece(uint32_t f) { return 3072u * gu_lut_bb(f); }

HY41_RP uint32_t r32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
HY41_RP uint32_t r16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
HY41_RP void w32(uint8_t* p, uint32_t v) { *reinterpret_cast<uint32_t*>(p) = v; }
HY41_RP void w16(uint8_t* p, uint32_t v) { *reinterpret_cast<uint16_t*>(p) = uint16_t(v); }
HY41_RP uint32_t swap_bits(uint32_t x, uint32_t m, uint32_t s) { const uint32_t t = (x ^ (x >> s)) & m; return x ^ t ^ (t << s); }
HY41_RP uint32_t reverse_halves(uint32_t x) {      // bits 0..15 and 16..31 each in reverse
#if defined(__HIP__)
    x = __builtin_bitreverse32(x); return (x >> 16) | (x << 16);
#else
    x = (x >> 1 & 0x55555555u) | (x & 0x55555555u) << 1, x = (x >> 2 & 0x33333333u) | (x & 0x33333333u) << 2, x = (x >> 4 & 0x0F0F0F0Fu) | (x & 0x0F0F0F0Fu) << 4;
    return (x >> 8 & 0x00FF00FFu) | (x & 0x00FF00FFu) << 8;
#endif
}
HY41_RP uint32_t signs(uint32_t x) {               // perm_sg32_fdot2: even bits 2 k to 15 - k, odd bits 2 k + 1 to 31 - k
    x = swap_bits(x, 0x22222222u, 1u), x = swap_bits(x, 0x0C0C0C0Cu, 2u), x = swap_bits(x, 0x00F000F0u, 4u), x = swap_bits(x, 0x0000FF00u, 8u); return reverse_halves(x);
}
HY41_RP uint32_t signs_back(uint32_t x) {
    x = reverse_halves(x); x = swap_bits(x, 0x0000FF00u, 8u), x = swap_bits(x, 0x00F000F0u, 4u), x = swap_bits(x, 0x0C0C0C0Cu, 2u); return swap_bits(x, 0x22222222u, 1u);
}
HY41_RP uint32_t squeeze(uint32_t x) { x &= 0x0F0F0F0Fu; x |= x >> 4; return (x & 0xFFu) | (x >> 8 & 0xFF00u); }             // the low nibbles of 4 bytes as 16 bits
HY41_RP uint32_t spread(uint32_t x) { x = (x & 0xFFu) | (x & 0xFF00u) << 8; return (x | x << 4) & 0x0F0F0F0Fu; }

// Two running values over (word, its number in the piece): a changed, moved or swapped word changes them.
HY41_RP void hash_word(uint32_t& a, uint32_t& b, uint32_t w, uint32_t i) {
    uint32_t x = (w ^ (i * 0x9E3779B1u)) * 0x85EBCA77u; x ^= x >> 15; a += x * 0xC2B2AE3Du; uint32_t y = (w + i * 0x27D4EB2Fu) * 0x165667B1u; y ^= y >> 13; b ^= y * 0x9E3779B1u + (y << 7);
}
// The n words of one row of the file order, 16 bytes at a time where they fit (one address per lane and line on the card).
#if defined(__HIP__)
typedef uint32_t Quad __attribute__((ext_vector_type(4), aligned(4)));
template <uint32_t N> HY41_RP void load_row(uint32_t* w, const uint8_t* p) { uint32_t i = 0;
#pragma unroll
    for (; i + 4u <= N; i += 4u) { const Quad q = *reinterpret_cast<const Quad*>(p + i * 4u); w[i] = q.x, w[i + 1u] = q.y, w[i + 2u] = q.z, w[i + 3u] = q.w; }
#pragma unroll
    for (; i < N; ++i) w[i] = r32(p + i * 4u); }
template <uint32_t N> HY41_RP void store_row(uint8_t* p, const uint32_t* w) { uint32_t i = 0;
#pragma unroll
    for (; i + 4u <= N; i += 4u) { const Quad q = {w[i], w[i + 1u], w[i + 2u], w[i + 3u]}; *reinterpret_cast<Quad*>(p + i * 4u) = q; }
#pragma unroll
    for (; i < N; ++i) w32(p + i * 4u, w[i]); }
#else
template <uint32_t N> inline void load_row(uint32_t* w, const uint8_t* p) { for (uint32_t i = 0; i < N; ++i) w[i] = r32(p + i * 4u); }
template <uint32_t N> inline void store_row(uint8_t* p, const uint32_t* w) { for (uint32_t i = 0; i < N; ++i) w32(p + i * 4u, w[i]); }
#endif

// One block of a row as words, its first byte at place 0 or 2; get and put take byte places that are multiples of 2, or single bytes.
struct Row {
    uint32_t w[36];
    HY41_RP uint32_t get(uint32_t at) const { return at & 2u ? w[at >> 2] >> 16 | w[(at >> 2) + 1u] << 16 : w[at >> 2]; }
    HY41_RP uint32_t half(uint32_t at) const { return w[at >> 2] >> (at & 2u) * 8u & 0xFFFFu; }
    HY41_RP uint32_t byte(uint32_t at) const { return w[at >> 2] >> (at & 3u) * 8u & 0xFFu; }
    HY41_RP void put(uint32_t at, uint32_t v) { if (at & 2u) w[at >> 2] |= v << 16, w[(at >> 2) + 1u] |= v >> 16; else w[at >> 2] |= v; }
    HY41_RP void put_half(uint32_t at, uint32_t v) { w[at >> 2] |= v << (at & 2u) * 8u; }
    HY41_RP void put_byte(uint32_t at, uint32_t v) { w[at >> 2] |= v << (at & 3u) * 8u; }
};
// The block that starts at byte o of x to and from lane r of its tile d. F: 16 IQ2_XXS, 22 IQ2_S, 18 IQ3_XXS, 21 IQ3_S, 23 IQ4_XS. DOWN: only IQ4_XS differs, its nibbles stand in pairs.
template <uint32_t F, bool DOWN> HY41_RP void to_tile(const Row& x, uint32_t o, uint8_t* d, uint32_t r) {
    w16(d + r * 2u, x.half(o));
    if constexpr (F == 21u) w32(d + 128u + r * 4u, x.get(o + 106u)), w32(d + 384u + r * 4u, x.get(o + 66u)), w32(d + 640u + r * 4u, x.get(o + 70u));
    if constexpr (F == 23u) w16(d + 128u + r * 2u, x.half(o + 2u)), w32(d + 256u + r * 4u, x.get(o + 4u));
    for (uint32_t g = 0; g < 8u; ++g) {
        if constexpr (F == 22u) {
            uint8_t* q = d + 128u + g * 640u; w32(q + r * 4u, x.get(o + 2u + g * 4u)), w32(q + 256u + r * 4u, signs(x.get(o + 34u + g * 4u))), w16(q + 512u + r * 2u, x.byte(o + 66u + g) | x.byte(o + 74u + g) << 8);
        } else if constexpr (F == 23u) {
            uint8_t* q = d + 512u + g * 1024u; uint32_t a[4]; for (uint32_t i = 0; i < 4u; ++i) a[i] = x.get(o + 8u + g * 16u + i * 4u);
            if constexpr (DOWN) { const uint32_t b[4] = {squeeze(a[0]) | squeeze(a[1]) << 16, squeeze(a[2]) | squeeze(a[3]) << 16, squeeze(a[0] >> 4) | squeeze(a[1] >> 4) << 16, squeeze(a[2] >> 4) | squeeze(a[3] >> 4) << 16}; for (uint32_t i = 0; i < 4u; ++i) a[i] = b[i]; }
            for (uint32_t i = 0; i < 4u; ++i) w32(q + i * 256u + r * 4u, a[i]);
        } else {
            uint8_t* q = d + (F == 21u ? 896u : 128u) + g * (F == 16u ? 512u : 768u); w32(q + r * 4u, x.get(o + 2u + g * 8u)), w32(q + 256u + r * 4u, x.get(o + 6u + g * 8u));
            if constexpr (F == 18u) w32(q + 512u + r * 4u, x.get(o + 66u + g * 4u)); if constexpr (F == 21u) w32(q + 512u + r * 4u, signs(x.get(o + 74u + g * 4u)));
        }
    }
}
template <uint32_t F, bool DOWN> HY41_RP void from_tile(Row& x, uint32_t o, const uint8_t* d, uint32_t r) {
    x.put_half(o, r16(d + r * 2u));
    if constexpr (F == 21u) x.put(o + 106u, r32(d + 128u + r * 4u)), x.put(o + 66u, r32(d + 384u + r * 4u)), x.put(o + 70u, r32(d + 640u + r * 4u));
    if constexpr (F == 23u) x.put_half(o + 2u, r16(d + 128u + r * 2u)), x.put(o + 4u, r32(d + 256u + r * 4u));
    for (uint32_t g = 0; g < 8u; ++g) {
        if constexpr (F == 22u) {
            const uint8_t* q = d + 128u + g * 640u; const uint32_t s = r16(q + 512u + r * 2u); x.put(o + 2u + g * 4u, r32(q + r * 4u)), x.put(o + 34u + g * 4u, signs_back(r32(q + 256u + r * 4u))), x.put_byte(o + 66u + g, s & 0xFFu), x.put_byte(o + 74u + g, s >> 8);
        } else if constexpr (F == 23u) {
            const uint8_t* q = d + 512u + g * 1024u; uint32_t a[4]; for (uint32_t i = 0; i < 4u; ++i) a[i] = r32(q + i * 256u + r * 4u);
            if constexpr (DOWN) { const uint32_t b[4] = {spread(a[0]) | spread(a[2]) << 4, spread(a[0] >> 16) | spread(a[2] >> 16) << 4, spread(a[1]) | spread(a[3]) << 4, spread(a[1] >> 16) | spread(a[3] >> 16) << 4}; for (uint32_t i = 0; i < 4u; ++i) a[i] = b[i]; }
            for (uint32_t i = 0; i < 4u; ++i) x.put(o + 8u + g * 16u + i * 4u, a[i]);
        } else {
            const uint8_t* q = d + (F == 21u ? 896u : 128u) + g * (F == 16u ? 512u : 768u); x.put(o + 2u + g * 8u, r32(q + r * 4u)), x.put(o + 6u + g * 8u, r32(q + 256u + r * 4u));
            if constexpr (F == 18u) x.put(o + 66u + g * 4u, r32(q + 512u + r * 4u)); if constexpr (F == 21u) x.put(o + 74u + g * 4u, signs_back(r32(q + 512u + r * 4u)));
        }
    }
}
// One lane of one group. file: first of the two blocks in the piece in file order (row r already added), t0, t1: the tiles of the two blocks.
// The blocks go one after the other (fewer registers); where a block ends in the middle of a word, that word is carried into the second one, so every word is written once.
template <uint32_t F, bool DOWN> HY41_RP void lane(const uint8_t* from, uint8_t* to, uint64_t file, uint64_t t0, uint64_t t1, uint32_t r, uint32_t back) {
    constexpr uint32_t bb = gu_lut_bb(F), full = bb / 4u, off = bb % 4u, n0 = (bb + 3u) / 4u, n1 = (off + bb + 3u) / 4u; static_assert((2u * bb) % 4u == 0u);
    if (!back) {
        { Row x; load_row<n0>(x.w, from + file); to_tile<F, DOWN>(x, 0u, to + t0, r); }
        { Row x; load_row<n1>(x.w, from + file + full * 4u); to_tile<F, DOWN>(x, off, to + t1, r); }
    } else {
        uint32_t carry = 0;
        { Row x; for (uint32_t i = 0; i < n0; ++i) x.w[i] = 0; from_tile<F, DOWN>(x, 0u, from + t0, r); store_row<full>(to + file, x.w); if constexpr (off != 0u) carry = x.w[full]; }
        { Row x; x.w[0] = carry; for (uint32_t i = 1; i < n1; ++i) x.w[i] = 0; from_tile<F, DOWN>(x, off, from + t1, r); store_row<n1>(to + file + full * 4u, x.w); }
    }
}
template <uint32_t G, uint32_t U> HY41_RP void gu_lane(const RepackKA& a, uint32_t group, uint32_t r) {
    constexpr uint32_t gt = 64u * gu_lut_bb(G), ut = 64u * gu_lut_bb(U), sb = 8u * (gt + ut), gate = 48u * gt; const uint32_t e = group / 48u, k = group % 48u, pair = k / 16u, t = k % 8u;
    const uint64_t at = uint64_t(e) * a.stride; const uint8_t* from = reinterpret_cast<const uint8_t*>(a.from) + at; uint8_t* to = reinterpret_cast<uint8_t*>(a.to) + at; const uint64_t s = uint64_t(2u * pair) * sb;
    if (k % 16u < 8u) lane<G, false>(from, to, uint64_t(t * 64u + r) * 6u * gu_lut_bb(G) + 2u * pair * gu_lut_bb(G), s + t * gt, s + sb + t * gt, r, a.back);
    else lane<U, false>(from, to, gate + uint64_t(t * 64u + r) * 6u * gu_lut_bb(U) + 2u * pair * gu_lut_bb(U), s + 8u * gt + t * ut, s + sb + 8u * gt + t * ut, r, a.back);
}
template <uint32_t F> HY41_RP void down_lane(const RepackKA& a, uint32_t group, uint32_t r) {
    constexpr uint32_t tb = 64u * gu_lut_bb(F); const uint32_t e = group / 24u, t = group % 24u; const uint64_t at = uint64_t(e) * a.stride;
    lane<F, true>(reinterpret_cast<const uint8_t*>(a.from) + at, reinterpret_cast<uint8_t*>(a.to) + at, uint64_t(t * 64u + r) * 2u * gu_lut_bb(F), uint64_t(t) * tb, uint64_t(24u + t) * tb, r, a.back);
}
// One wave = one record, lane = row.
HY41_RP void q8_lane(const Q8KA& a, uint32_t group, uint32_t r) {
    const uint32_t recs = a.cols / 64u, tile = group / recs, rec = group % recs; const uint64_t stride = uint64_t(a.cols) + a.cols / 16u, row = uint64_t(tile * 64u + r) * stride, d = uint64_t(group) * kRec; const uint64_t file = a.back ? a.to : a.from, packed = a.back ? a.from : a.to;
    uint32_t w[16];
    if (!a.back) {
        load_row<16>(w, reinterpret_cast<const uint8_t*>(file + row + rec * 64u)); const uint32_t s = r32(reinterpret_cast<const uint8_t*>(file + row + a.cols + rec * 4u)); uint8_t* q = reinterpret_cast<uint8_t*>(packed + d); w32(q + r * 4u, s);
        for (uint32_t p = 0; p < 4u; ++p) store_row<4>(q + 256u + p * 1024u + r * 16u, w + p * 4u);
    } else {
        const uint8_t* q = reinterpret_cast<const uint8_t*>(packed + d); const uint32_t s = r32(q + r * 4u); for (uint32_t p = 0; p < 4u; ++p) load_row<4>(w + p * 4u, q + 256u + p * 1024u + r * 16u);
        store_row<16>(reinterpret_cast<uint8_t*>(file + row + rec * 64u), w); w32(reinterpret_cast<uint8_t*>(file + row + a.cols + rec * 4u), s);
    }
}
constexpr uint32_t rows_groups(uint32_t rows, uint32_t bytes) { return uint32_t((uint64_t(rows) * (bytes / 16u) + 255u) / 256u); }      // 256 lanes of 16 bytes
HY41_RP void rows_lane(const RowsKA& a, uint32_t group, uint32_t t) {
    const uint32_t per = a.bytes / 16u, i = group * 256u + t, r = i / per, c = i % per; if (r >= a.rows) return;
    uint32_t w[4]; load_row<4>(w, reinterpret_cast<const uint8_t*>(a.from + r * a.from_stride + c * 16u)); store_row<4>(reinterpret_cast<uint8_t*>(a.to + r * a.to_stride + c * 16u), w);
}
constexpr uint32_t widen_groups(uint32_t words) { return (words / 2u + 255u) / 256u; }        // 256 lanes of two values
HY41_RP void widen_lane(const WidenKA& a, uint32_t group, uint32_t t) {
    const uint32_t i = group * 256u + t; if (i >= a.words / 2u) return; const uint32_t v = r32(reinterpret_cast<const uint8_t*>(a.from + i * 4ull)); uint8_t* q = reinterpret_cast<uint8_t*>(a.to + i * 8ull); w32(q, v << 16), w32(q + 4u, v & 0xFFFF0000u);
}
// The moves of a joined matrix. shared: gate rows | up rows (file) against gate r, up r in turn; else routed_up | shared_down (file) against both side by side in a row [int8 1536 | int8 512 | scales 96 | scales 32].
struct Move { uint64_t from, to, from_stride, to_stride; uint32_t rows, bytes; };
#if !defined(__HIP__)
inline uint32_t joined_moves(bool shared, uint32_t back, Move (&m)[4]) {
    if (shared) { const uint64_t st = 3264u, all = 512u * st; m[0] = {0, 0, st, 2u * st, 512u, 3264u}, m[1] = {all, st, st, 2u * st, 512u, 3264u}; }
    else { const uint64_t a = 1632u, b = 544u, j = 2176u, up = 3072u * a; m[0] = {0, 0, a, j, 3072u, 1536u}, m[1] = {1536u, 2048u, a, j, 3072u, 96u}, m[2] = {up, 1536u, b, j, 3072u, 512u}, m[3] = {up + 512u, 2144u, b, j, 3072u, 32u}; }
    const uint32_t n = shared ? 2u : 4u; if (back) for (uint32_t i = 0; i < n; ++i) m[i] = {m[i].to, m[i].from, m[i].to_stride, m[i].from_stride, m[i].rows, m[i].bytes};
    return n;
}
constexpr uint64_t kSharedBytes = 1024ull * 3264u, kUpDownBytes = 3072ull * 2176u;
#endif
}  // namespace vegajet::hy41::repack
