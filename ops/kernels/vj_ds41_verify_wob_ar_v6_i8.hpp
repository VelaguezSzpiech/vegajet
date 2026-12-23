// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_BAR0_INT8=1 (opt-in, default OFF): block-scaled INT8 BAR0 wire twin of
// vj_ds41_verify_wob_ar_v6. Reuses the exact v5::i8 128-column symmetric layout
// (128 int8 payload + FP16 scale header + 12 B pad = 144 B slot; 132 B pushed per
// peer per token-tile vs 256 B FP16, 1.94x wire compression).
//
// The fused v6 dense phase writes one complete 128-column tile image per token into
// shared memory (`ybuf`). The helpers below consume that LDS image directly with one
// 32-lane half-wave per token row, so the INT8 arithmetic is byte-identical to
// vjds41split::v5::i8::push_i8 / consume_i8_t while avoiding a global partial reload.
#include "ops/kernels/vj_ds41_verify_ar_post_v5_i8.hpp"
#include "ops/kernels/vj_ds41_verify_wob_ar_v6.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vjwar6 {
inline constexpr const char* kI8Object = "vj_ds41_verify_wob_ar_v6_i8.hsaco";
inline constexpr const char* kI8Symbols[] = {"vj_ds41_verify_wob_ar_v6_i8_m4",
                                             "vj_ds41_verify_wob_ar_v6_i8_m6",
                                             "vj_ds41_verify_wob_ar_v6_i8_m12"};
inline constexpr const char* kI8M1Symbol = "vj_ds41_verify_wob_ar_v6_i8_m1";
inline constexpr const char* i8_symbol(uint32_t M) {
    if (M == 1u) return kI8M1Symbol;
    if (M >= 2u && M <= 4u) return kI8Symbols[0];
    if (M > 4u && M <= narrow::kMaxM) return kI8Symbols[1];
    if (M > narrow::kMaxM && M <= kMaxM) return kI8Symbols[2];
    return nullptr;
}
inline bool bar0_i8_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_BAR0_INT8");
    return v && !std::strcmp(v, "1");
}

namespace i8 {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace v5 = sp::v5;
namespace v5i8 = sp::v5::i8;

// Push one 128-column tile row from the WG's FP32 LDS tile image (`y[m * kRows + col]`).
// 1024 threads = 32 half-waves (tid >> 5); half-wave `m` owns token row m with 32 lanes,
// each lane packing one 4-column quad. The cross-lane absmax reduction uses 5 shfl_xor
// steps within the 32-lane half-wave, exactly matching v5::i8::push_i8.
VJ_FHD bool push_rows_i8(const sp::ArArgs& a, uint32_t tile, uint32_t tid, const float* y) {
    const uint32_t hw = tid >> 5u, sub = tid & 31u;
    if (hw >= a.M) return true;
    const uint32_t m = hw;
    const float* src = y + m * kRows + sub * 4u;
    const v5::F4 q{src[0], src[1], src[2], src[3]};
    uint32_t mx = v5i8::quad_maxabs_bits(q);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (unsigned s = 16u; s; s >>= 1u)
        mx = v5i8::max_bits(mx, __shfl_xor(mx, s, 32));
#else
    // Host replay: each lane sees the whole 128-column row (matching the scalar absmax).
    mx = 0u;
    for (uint32_t l = 0; l < 32u; ++l) {
        const float* p = y + m * kRows + l * 4u;
        const v5::F4 ql{p[0], p[1], p[2], p[3]};
        mx = v5i8::max_bits(mx, v5i8::quad_maxabs_bits(ql));
    }
#endif
    if ((mx & 0x7f800000u) == 0x7f800000u) return false;
    const v5i8::ScaleInfo sc = v5i8::scale_from_amax(vjf::as_f32(mx));
    const uint32_t w = v5i8::pack4(q, sc.inv_scale);
    const uint32_t blk_u32 = v5i8::block_u32(a.M, a.epoch, a.me, m, tile);
    const uint32_t hdr = uint32_t(sc.scale_h);
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (uint32_t r = 0; r < b::kTp; ++r) {
        auto dst = vjg<uint32_t>(a.peer_rx[r]) + blk_u32;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(w, dst + sub);
        if (sub == 0u) __builtin_nontemporal_store(hdr, dst + sp::kI8ScaleU32);
#else
        std::memcpy(dst + sub, &w, sizeof w);
        if (sub == 0u) std::memcpy(dst + sp::kI8ScaleU32, &hdr, sizeof hdr);
#endif
    }
    return true;
}

// Consume all three ranks' INT8 blocks for one token row and update the four HC planes
// in place. One 32-lane half-wave per token row (tid >> 5 == m), same reduction and
// post_update arithmetic as v5::i8::consume_i8_t.
VJ_FHD void finish_i8(const sp::ArArgs& a, uint32_t tile, uint32_t tid, bool ok,
                   const v5::Weights* mix) {
    if (!tid) vjg<sp::Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;
    const uint32_t hw = tid >> 5u, sub = tid & 31u;
    if (hw >= a.M) return;
    const uint32_t m = hw;
    const uint32_t col = tile * b::kTile + sub * 4u;
    const uint32_t elem = m * v5::D + col;
    const uint32_t block_pitch = a.M * b::kTiles * sp::kI8BlockU32;
    const uint32_t blk_base = v5i8::block_u32(a.M, a.epoch, 0u, m, tile);
    const auto rx0 = vjgc<uint32_t>(a.rx) + blk_base;
    const auto rx1 = rx0 + block_pitch;
    const auto rx2 = rx1 + block_pitch;
    const uint32_t w0 = v5::load_nt(rx0 + sub);
    const uint32_t w1 = v5::load_nt(rx1 + sub);
    const uint32_t w2 = v5::load_nt(rx2 + sub);
    uint32_t s0h = sub == 0u ? v5::load_nt(rx0 + sp::kI8ScaleU32) : 0u;
    uint32_t s1h = sub == 0u ? v5::load_nt(rx1 + sp::kI8ScaleU32) : 0u;
    uint32_t s2h = sub == 0u ? v5::load_nt(rx2 + sp::kI8ScaleU32) : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    s0h = __shfl(s0h, 0, 32);
    s1h = __shfl(s1h, 0, 32);
    s2h = __shfl(s2h, 0, 32);
#else
    s0h = v5::load_nt(rx0 + sp::kI8ScaleU32);
    s1h = v5::load_nt(rx1 + sp::kI8ScaleU32);
    s2h = v5::load_nt(rx2 + sp::kI8ScaleU32);
#endif
    const float s0 = v5::widen<false>(uint16_t(s0h));
    const float s1 = v5::widen<false>(uint16_t(s1h));
    const float s2 = v5::widen<false>(uint16_t(s2h));
    const v5::F4 f = v5i8::reduce3(w0, s0, w1, s1, w2, s2);
    if (!a.hc) return;
    auto hc = vjg<v5::F4>(a.hc) + (elem + 3u * m * v5::D) / 4u;
    const v5::F4 q0 = hc[0], q1 = hc[v5::D / 4u], q2 = hc[2u * v5::D / 4u], q3 = hc[3u * v5::D / 4u];
#if defined(__HIPCC__)
#pragma nounroll
#endif
    for (uint32_t k = 0; k < 4u; ++k)
        hc[k * (v5::D / 4u)] = v5::update_t<false>(mix[4u * m + k], f, q0, q1, q2, q3);
}
} // namespace i8
} // namespace vjwar6
