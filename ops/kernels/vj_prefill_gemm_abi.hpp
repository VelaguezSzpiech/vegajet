// SPDX-License-Identifier: AGPL-3.0-only
// Host/device ABI of the tiled Q8_0 x Q8_1 prefill GEMM (gfx906, v_dot4_i32_i8).
//
// Why a descriptor: the kernel takes exactly 24 B of explicit kernargs so that the compiler-emitted
// hidden args (hidden_block_count_x) sit at offset 24 == kernarg_bytes, which is the launch contract the
// VegaJet runtime already uses for the M<=8 verify batch (ops dispatch: fd.kernarg_bytes = 24). Everything
// else (planes, dims, strides) is read from one descriptor in device memory, built once per layer.
//
// Weight plane (VegaJet VJ_Q8_DP4A, "Q8_0" as produced by the packer):
//   codes : int8  [N][K]         row = output row, row stride w_ld bytes (>= K)
//   scales: u16   [N][K/32]      one scale per 32-element block, row stride wds_ld bytes, 2 B per block
//           f16 (Q8_0) or bf16 (--outtype bf16 scale planes), selected by kFlagWScaleBf16
// Activation plane (VegaJet Q8_1):
//   codes : int8  [M][K]         row stride x_ld bytes
//   scales: f32   [M][K/32]      block step xds_bstep = 4 (plain d) or 8 (ggml block_q8_1 {float d, float s})
//          Only the d/scale word of each block is read: Q8_0 weights are symmetric (no zero point), so the
//          Q8_1 "s" (sum of codes) term of the ggml reference is not needed for the dot product.
// Output:
//   y : f32 [M][y_ld]            y_ld in floats (>= N), row = token
//
//   y[m][n] = sum_b  f32(wd[n][b]) * f32(xd[m][b]) * (int32 dot of 32 int8 codes)   accumulated over b,
// the exact integer dot of ggml's Q8_0 x Q8_1 vec_dot and the same per-block float combine order.
#pragma once
#include <cstddef>
#include <cstdint>

namespace vjq8_abi {

// Explicit kernarg block: exactly 24 B. hidden_block_count_x follows at +24.
struct alignas(8) Args {
    uint64_t desc;       // Desc* (device VA)
    uint32_t m_tiles;    // grid.x actually launched, i.e. ceil(M / BT); the kernel refuses on mismatch
    uint32_t flags;      // reserved, 0
    uint64_t status;     // optional IoBlock::status: bit 0 = the launch was refused (stale grid/descriptor)
};
static_assert(sizeof(Args) == 24 && offsetof(Args, status) == 16, "q8 prefill gemm kernarg ABI: hidden args at +24");

enum : uint32_t {
    kFlagWScaleBf16 = 1u << 0,  // weight scale plane is bf16 (else f16)
};

struct alignas(16) Desc {
    uint64_t w_qs, w_ds, x_qs, x_ds, y;  // plane base addresses
    uint32_t N, K, M;                    // output rows, reduction length, tokens
    uint32_t w_ld, x_ld;                 // codes row stride, bytes
    uint32_t wds_ld, wds_bstep;          // weight scale row stride (B), block step (B) = 2
    uint32_t xds_ld, xds_bstep;          // activation scale row stride (B), block step (B) = 4 or 8
    uint32_t y_ld;                       // output row stride, floats
    uint32_t flags;
    uint32_t reserved[3];
};
static_assert(sizeof(Desc) == 96 && offsetof(Desc, flags) == 80, "q8 prefill gemm descriptor ABI");

// Tile geometry shared by the two shipped instantiations.
enum : uint32_t {
    kBN = 64u,  // weight rows per workgroup tile
    kBK = 64u,  // reduction elements per K tile (2 x 32-element blocks)
};

// Convenience: fill a descriptor for the VM's plain Q8_1 activation scale plane (one f32 per 32-block,
// xds_bstep = 4) and f16 weight scales. `xscale_pair = true` selects the legacy Q8_1_16 layout whose
// 32-block carries two f32 (the _h16 code objects).
//
// Target geometry examples (all K a multiple of 64, N arbitrary, M 1..128):
//   (N=5120, K=5120) o_proj/wo_b   (N=1280, K=5120) q_a   (N=32768, K=1280) q_b
//   (N=5120, K=8192) wo_b          (N=768, K=5120) gate/up   (N=5120, K=768) down
//   (N=129280, K=5120) head (caller chunks N if the output plane would exceed the 2 GiB MUBUF offset)
inline Desc make_desc(const void* w_qs, const void* w_ds, const void* x_qs, const void* x_ds, void* y,
                      uint32_t N, uint32_t K, uint32_t M, uint32_t w_ld = 0, uint32_t x_ld = 0,
                      uint32_t y_ld = 0, bool wscale_bf16 = false, bool xscale_pair = false) {
    Desc d{};
    d.w_qs = reinterpret_cast<uint64_t>(w_qs);
    d.w_ds = reinterpret_cast<uint64_t>(w_ds);
    d.x_qs = reinterpret_cast<uint64_t>(x_qs);
    d.x_ds = reinterpret_cast<uint64_t>(x_ds);
    d.y = reinterpret_cast<uint64_t>(y);
    d.N = N;
    d.K = K;
    d.M = M;
    d.w_ld = w_ld ? w_ld : K;
    d.x_ld = x_ld ? x_ld : K;
    d.wds_ld = (K / 32u) * 2u;
    d.wds_bstep = 2u;
    d.xds_ld = (K / 32u) * (xscale_pair ? 8u : 4u);
    d.xds_bstep = xscale_pair ? 8u : 4u;
    d.y_ld = y_ld ? y_ld : N;
    d.flags = wscale_bf16 ? kFlagWScaleBf16 : 0u;
    return d;
}

// Shape + 32-bit MUBUF range check shared by the host dispatcher and the tests.
inline bool shape_ok(const Desc& d) {
    if (d.N == 0u || d.M == 0u || d.K == 0u || (d.K % 32u) != 0u) return false;
    if (d.w_ld < d.K || d.x_ld < d.K || d.y_ld < d.N) return false;
    const uint32_t nb = d.K / 32u;
    if (d.wds_bstep != 2u || d.wds_ld < nb * 2u) return false;
    if (d.xds_bstep != 8u && d.xds_bstep != 4u) return false;
    if (d.xds_ld < nb * d.xds_bstep) return false;
    if (!d.w_qs || !d.w_ds || !d.x_qs || !d.x_ds || !d.y) return false;
    // every plane offset is a 32-bit MUBUF vaddr into a 2 GiB buffer resource
    const uint64_t y_bytes = uint64_t(d.M) * d.y_ld * 4ull;
    if (y_bytes > 0x7fffffffull) return false;
    return true;
}

}  // namespace vjq8_abi
