// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"

// Symmetric block-scaled INT8 BAR0 wire format (opt-in VJ_DS41_VERIFY_BAR0_INT8=1).
//
// Each (bank, rank, token m, tile t) block owns exactly 128 contiguous columns
// (matching vjds41batch::kTile == 128, vjds41batch::kTiles == 40):
//   bytes [  0..127]: 128 signed int8_t payloads (col_in_tile 0..127)
//   bytes [128..131]: uint32_t header (low 16 bits = FP16 absmax/127 scale; high 16 = 0)
//   bytes [132..143]: 12 B alignment pad (slot stride = 144 B = 9 x uint4; never pushed/read)
//
// Footprint & PCIe Gen3 x8 wire savings vs FP16 (256 B = 16 x uint4):
//   RX buffer stride : 144 B vs 256 B  (1.778x smaller; fits inside existing FP16 RX buffer)
//   Transmitted bytes: 132 B vs 256 B  (1.939x fewer bytes pushed per peer per token-tile)
//
// Shared host/device helpers keep the CPU replay numerically identical to the GPU kernel.
namespace vjds41split::v5::i8 {

static_assert(b::kTile == 128u && b::kTiles == 40u && b::kTp == 3u);
static_assert(kI8BlockBytes == 144u && kI8BlockU4 == 9u && kI8BlockU32 == 36u &&
              kI8ScaleOff == 128u && kI8ScaleU32 == 32u);

// Offset in uint32_t words for (bank = epoch & 1, rank, token m, tile).
// Always a multiple of kI8BlockU32 = 36 (144 B = 16-byte aligned).
VJ_FHD uint32_t block_u32(uint32_t M, uint32_t epoch, uint32_t rank, uint32_t m, uint32_t tile) {
    return (((epoch & 1u) * b::kTp + rank) * (M * b::kTiles) + m * b::kTiles + tile) * kI8BlockU32;
}

VJ_FHD uint16_t f32_to_f16_rn(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return vegajet::vmar::ar_f32_to_f16(x);
#else
    return vjf::f2h(x);
#endif
}

struct ScaleInfo {
    uint16_t scale_h;   // IEEE FP16 scale written to bytes [128..129]
    float inv_scale;    // 1.0f / decode(scale_h), or 0.0f when zero/NaN
};

// Compute symmetric FP16 scale from tile absmax (128 columns).
// Uses the FP16-rounded scale to derive inv_scale so quantization tracks the
// exact multiplier the receiver decodes. Clamps premature underflow for
// near-zero channels representable in FP16 and prevents +Inf scales that
// would turn 0 * Inf into spurious NaN on unpack.
VJ_FHD ScaleInfo scale_from_amax(float mx) {
    if ((vjf::as_u32(mx) & 0x7f800000u) == 0x7f800000u) return {0x7e00u, 0.0f};
    if (mx == 0.0f) return {0x0000u, 0.0f};
    const float raw = mx * (1.0f / 127.0f);
    uint16_t h = f32_to_f16_rn(raw);
    if (h == 0u && mx >= 0x1p-25f) h = 0x0001u; // smallest positive FP16 subnormal (2^-24)
    if ((h & 0x7fffu) >= 0x7c00u) h = 0x7bffu;  // max finite FP16 (65504.0f)
    // Round scale up by 1 FP16 ULP when truncated below amax/127 so peak/subnormal
    // channels never clip at +-127 (cuts U(-1e-5, 1e-5) error ~40x, 0 extra VGPRs).
    if (h != 0u && h < 0x7bffu && widen<false>(h) * 127.0f < mx) ++h;
    const float s_eff = widen<false>(h);
    const float inv = (s_eff > 0.0f && isfinite(s_eff)) ? (1.0f / s_eff) : 0.0f;
    return {h, inv};
}

VJ_FHD int8_t quant_scalar(float v, float inv) {
    if (inv == 0.0f) return 0;
    float s = v * inv;
    if (!(s == s)) return 0;
    s = s > 127.0f ? 127.0f : (s < -127.0f ? -127.0f : s);
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int8_t>(__float2int_rn(s));
#else
    return static_cast<int8_t>(lrintf(s));
#endif
}

VJ_FHD uint32_t pack4(F4 q, float inv) {
    return (uint32_t(uint8_t(quant_scalar(q[0], inv)))) |
           (uint32_t(uint8_t(quant_scalar(q[1], inv))) << 8) |
           (uint32_t(uint8_t(quant_scalar(q[2], inv))) << 16) |
           (uint32_t(uint8_t(quant_scalar(q[3], inv))) << 24);
}

VJ_FHD F4 unpack4(uint32_t w, float scale) {
    F4 out;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t j = 0; j < 4u; ++j) {
        const int8_t c = static_cast<int8_t>((w >> (8u * j)) & 0xffu);
        out[j] = float(c) * scale;
    }
    return out;
}

// Fused dequant + TP=3 reduction: c0*s0 + c1*s1 + c2*s2 via two FMAs per lane element.
VJ_FHD F4 reduce3(uint32_t w0, float s0, uint32_t w1, float s1, uint32_t w2, float s2) {
    F4 out;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t j = 0; j < 4u; ++j) {
        const float c0 = float(static_cast<int8_t>((w0 >> (8u * j)) & 0xffu));
        const float c1 = float(static_cast<int8_t>((w1 >> (8u * j)) & 0xffu));
        const float c2 = float(static_cast<int8_t>((w2 >> (8u * j)) & 0xffu));
        out[j] = fmaf(c2, s2, fmaf(c1, s1, c0 * s0));
    }
    return out;
}

// Unsigned IEEE magnitudes order every NaN/Inf above every finite value.
// Reduce bits, not fmaxf (which drops a lone NaN), then test the tile exponent.
VJ_FHD uint32_t max_bits(uint32_t a, uint32_t b) { return a > b ? a : b; }
VJ_FHD uint32_t quad_maxabs_bits(F4 q) {
    const uint32_t mask = 0x7fffffffu;
    return max_bits(max_bits(vjf::as_u32(q[0]) & mask, vjf::as_u32(q[1]) & mask),
                    max_bits(vjf::as_u32(q[2]) & mask, vjf::as_u32(q[3]) & mask));
}

// Quantize one tile's partial vectors to symmetric block-scaled INT8 and push
// to all three peers' BAR0 receive banks.
// Thread mapping: 8 half-waves (hw = tid >> 5, 0..7) x 32 lanes (sub = tid & 31).
// Each active half-wave handles one token's 128 columns (4 elems/lane = 1 F4).
// Half-wave reduction via 5 __shfl_xor(..., s, 32) avoids LDS and barriers.
template<bool Combine = false>
VJ_FHD bool push_i8(const ArArgs& a, uint32_t tile, uint32_t tid) {
    const uint32_t hw = tid >> 5u;   // 0..7
    const uint32_t sub = tid & 31u;  // 0..31 (4 cols per lane -> 128 cols)
    const uint32_t pitch = a.M * (D / 4u);
#if defined(__HIPCC__)
    #pragma nounroll
#endif
    for (uint32_t m = hw; m < a.M; m += 8u) {
        const uint32_t elem = m * D + tile * b::kTile + sub * 4u;
        const auto src = vjgc<F4>(a.partial) + elem / 4u;
        const F4 q = Combine ? combine_quad<false>(src, pitch) : load_nt(src);
        uint32_t mx = quad_maxabs_bits(q);
#if defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
        for (unsigned s = 16u; s; s >>= 1u)
            mx = max_bits(mx, __shfl_xor(mx, s, 32));
#else
        // Host single-lane helper computes absmax across all 128 cols of this token-tile.
        mx = 0u;
        const uint32_t base_elem = m * D + tile * b::kTile;
        const auto base_src = vjgc<F4>(a.partial) + base_elem / 4u;
        for (uint32_t l = 0; l < 32u; ++l) {
            const F4 ql = Combine ? combine_quad<false>(base_src + l, pitch) : load_nt(base_src + l);
            mx = max_bits(mx, quad_maxabs_bits(ql));
        }
#endif
        if ((mx & 0x7f800000u) == 0x7f800000u) return false;
        const ScaleInfo sc = scale_from_amax(vjf::as_f32(mx));
        const uint32_t w = pack4(q, sc.inv_scale);
        const uint32_t blk_u32 = block_u32(a.M, a.epoch, a.me, m, tile);
        const uint32_t hdr = uint32_t(sc.scale_h);
#if defined(__HIPCC__)
        #pragma unroll
#endif
        for (uint32_t r = 0; r < b::kTp; ++r) {
            auto dst = vjg<uint32_t>(a.peer_rx[r]) + blk_u32;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_nontemporal_store(w, dst + sub);
            if (sub == 0u) __builtin_nontemporal_store(hdr, dst + kI8ScaleU32);
#else
            memcpy(dst + sub, &w, sizeof w);
            if (sub == 0u) memcpy(dst + kI8ScaleU32, &hdr, sizeof hdr);
#endif
        }
    }
    return true;
}

// Consume all three ranks' INT8 wire blocks for one tile after publish/wait.
// Lane sub==0 of each half-wave reads the 3 FP16 scales and broadcasts via __shfl(32).
template<bool Moe>
VJ_FHD void consume_i8_t(const ArArgs& a, uint32_t tile, uint32_t tid, const Weights* mix) {
    const uint32_t hw = tid >> 5u;
    const uint32_t sub = tid & 31u;
    const uint32_t block_pitch = a.M * b::kTiles * kI8BlockU32;
    const uint32_t col = tile * b::kTile + sub * 4u;
#if defined(__HIPCC__)
    #pragma nounroll
#endif
    for (uint32_t m = hw; m < a.M; m += 8u) {
        const uint32_t elem = m * D + col;
        const uint32_t blk_base = block_u32(a.M, a.epoch, 0u, m, tile);
        const auto rx0 = vjgc<uint32_t>(a.rx) + blk_base;
        const auto rx1 = rx0 + block_pitch;
        const auto rx2 = rx1 + block_pitch;
        // Overlap all 3 payload reads and all 3 leader-only scale reads.
        const uint32_t w0 = load_nt(rx0 + sub);
        const uint32_t w1 = load_nt(rx1 + sub);
        const uint32_t w2 = load_nt(rx2 + sub);
        uint32_t s0h = sub == 0u ? load_nt(rx0 + kI8ScaleU32) : 0u;
        uint32_t s1h = sub == 0u ? load_nt(rx1 + kI8ScaleU32) : 0u;
        uint32_t s2h = sub == 0u ? load_nt(rx2 + kI8ScaleU32) : 0u;
#if defined(__HIP_DEVICE_COMPILE__)
        s0h = __shfl(s0h, 0, 32);
        s1h = __shfl(s1h, 0, 32);
        s2h = __shfl(s2h, 0, 32);
#else
        s0h = load_nt(rx0 + kI8ScaleU32);
        s1h = load_nt(rx1 + kI8ScaleU32);
        s2h = load_nt(rx2 + kI8ScaleU32);
#endif
        const float s0 = widen<false>(uint16_t(s0h));
        const float s1 = widen<false>(uint16_t(s1h));
        const float s2 = widen<false>(uint16_t(s2h));
        const F4 f = reduce3(w0, s0, w1, s1, w2, s2);
        if constexpr (Moe) vjg<F4>(a.out)[elem / 4u] = f;
        if (!a.hc) continue;
        auto hc = vjg<F4>(a.hc) + (elem + 3u * m * D) / 4u;
        const F4 q0 = hc[0], q1 = hc[D / 4u], q2 = hc[2u * D / 4u], q3 = hc[3u * D / 4u];
#if defined(__HIPCC__)
        #pragma nounroll
#endif
        for (uint32_t k = 0; k < 4u; ++k)
            hc[k * (D / 4u)] = update_t<Moe>(mix[4u * m + k], f, q0, q1, q2, q3);
    }
}

template<bool Moe>
VJ_FHD void finish_i8_t(const ArArgs& a, uint32_t tile, uint32_t tid, bool ok, const Weights* mix) {
    if constexpr (!Moe)
        if (!tid) vjg<Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;
    consume_i8_t<Moe>(a, tile, tid, mix);
}

} // namespace vjds41split::v5::i8
