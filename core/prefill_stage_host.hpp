// SPDX-License-Identifier: AGPL-3.0-only
// Host launch descriptors for the staged large-M prefill kernels and the deterministic Split-KV MLA.
//
// Additive header: it depends only on the ABI headers under ops/kernels/ and pins the two dispatch
// invariants every one of these code objects relies on:
//   * kernarg_bytes == 24 (hidden_block_count_x sits at +24);
//   * AQL grid_x is the WORKITEM count (workgroups * wg_x), while the kernel reads gridDim.x as the
//     number of workgroups.
// Nothing here is wired into the engine yet: a caller obtains a Launch per chunk and enqueues it
// through its existing batch-dispatch path.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "../ops/kernels/vj_mla_attn_abi.hpp"
#include "../ops/kernels/vj_moe_q3_grouped_abi.hpp"
#include <cstdlib>
#include <cstring>
#include "../ops/kernels/vj_prefill_gemm_abi.hpp"

namespace vegajet::prefill_stage {

constexpr uint32_t kKernargBytes = 24u;

struct KernelArgs {
    uint64_t desc = 0;
    uint32_t word1 = 0;   // m_tiles (Q8) / wph (split MLA) / M (flash MLA, grouped MoE)
    uint32_t word2 = 0;   // reserved / pos0
    uint64_t status = 0;
};
static_assert(sizeof(KernelArgs) == 24u && offsetof(KernelArgs, status) == 16u, "24 B kernarg ABI");

struct Launch {
    const char* symbol = nullptr;
    uint32_t wgs_x = 0, wgs_y = 1, wgs_z = 1;  // workgroups
    uint32_t wg_x = 0, wg_y = 1, wg_z = 1;     // threads per workgroup
    uint32_t kernarg_bytes = kKernargBytes;
    KernelArgs args{};
    uint32_t grid_x() const { return wgs_x * wg_x; }  // workitems, never workgroups
};

inline bool finish(Launch* l, std::string* why) {
    auto bad = [&](const char* m) {
        if (why) *why = m;
        return false;
    };
    if (!l || !l->symbol || !l->symbol[0]) return bad("prefill: no kernel symbol");
    if (!l->wg_x || !l->wgs_x || !l->wgs_y || !l->wgs_z) return bad("prefill: empty grid");
    if (l->kernarg_bytes != kKernargBytes) return bad("prefill: kernarg_bytes must be 24");
    if (uint64_t(l->wgs_x) * l->wg_x > 0x7fffffffull) return bad("prefill: grid_x out of range");
    return true;
}

// ---- Q8_0 x Q8_1 tiled prefill GEMM ---------------------------------------------------------------
inline bool make_q8_launch(const vjq8_abi::Desc& d, uint64_t desc_va, uint64_t status_va, Launch* out,
                           std::string* why) {
    if (!out) return false;
    if (!vjq8_abi::shape_ok(d)) {
        if (why) *why = "q8: descriptor shape_ok failed";
        return false;
    }
    if (d.flags & vjq8_abi::kFlagWScaleBf16) {
        if (why) *why = "q8: bf16 weight scales are not wired by this caller";
        return false;
    }
    if ((d.xds_bstep == 4u) == false) {
        if (why) *why = "q8: plain f32 activation scales expected (xds_bstep == 4)";
        return false;
    }
    const bool tile64 = d.M > 32u;
    Launch l{};
    l.symbol = tile64 ? "vj_prefill_gemm_q8_64x64_kernel" : "vj_prefill_gemm_q8_32x64_kernel";
    l.wgs_x = (d.M + (tile64 ? 63u : 31u)) / (tile64 ? 64u : 32u);
    l.wgs_y = (d.N + 63u) / 64u;
    l.wg_x = tile64 ? 256u : 128u;
    l.args = KernelArgs{desc_va, l.wgs_x, 0u, status_va};
    if (!finish(&l, why)) return false;
    *out = l;
    return true;
}

// ---- deterministic Split-KV sparse MLA (decode path) ------------------------------------------------
inline bool make_split_mla_launch(const vjmla_abi::SplitDesc& d, uint64_t desc_va, uint64_t status_va,
                                  uint32_t wph, Launch* out, std::string* why) {
    if (!out) return false;
    if (!vjmla_abi::split_desc_ok(d, wph)) {
        if (why) *why = "mla split: descriptor shape_ok failed";
        return false;
    }
    Launch l{};
    l.symbol = "vj_mla_splitkv";
    l.wgs_x = d.heads * wph;
    l.wg_x = vjmla_abi::kSplitThreads;
    l.args = KernelArgs{desc_va, wph, 0u, status_va};
    if (!finish(&l, why)) return false;
    *out = l;
    return true;
}

// ---- tiled causal Flash-MLA prefill ------------------------------------------------------------------
inline bool make_flash_mla_launch(const vjmla_abi::FlashDesc& d, uint64_t desc_va, uint64_t status_va,
                                  uint32_t M, Launch* out, std::string* why) {
    if (!out) return false;
    if (!vjmla_abi::flash_desc_ok(d, M)) {
        if (why) *why = "mla flash: descriptor shape_ok failed";
        return false;
    }
    Launch l{};
    l.symbol = "vj_mla_flash_prefill";
    l.wgs_x = d.n_tiles;
    l.wgs_y = d.heads;
    l.wg_x = vjmla_abi::kPreThreads;
    l.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&l, why)) return false;
    *out = l;
    return true;
}

// ---- grouped Q3/W4 MoE prefill (prep, gate+up, down routed, down shared, combine) ---------------------
inline bool turbo_moe() {
    static const bool enabled = [] {
        const char* all = std::getenv("VJ_DS41_PREFILL_TURBO");
        const char* sub = std::getenv("VJ_DS41_TURBO_MOE");
        return all && !std::strcmp(all, "1") &&
               (!sub || (std::strcmp(sub, "0") && std::strcmp(sub, "off")));
    }();
    return enabled;
}
inline constexpr const char* kMoeTurboSymbols[] = {"vj_moe_csr_build", "vj_moe_gu32", "vj_moe_dn8", "vj_moe_dns8"};

struct MoeLaunches {
    Launch prep, gu, dn, dns, combine;
    uint32_t gu_symbol_tile = 0;
    Launch csr;
};

inline uint32_t moe_wgs(uint32_t units, uint32_t per_cu) {
    const uint32_t cap = 60u * per_cu;
    return units < cap ? (units ? units : 1u) : cap;
}

inline bool make_grouped_moe_launches(const vjq3::GroupedQ3Desc& d, uint64_t desc_va, uint64_t status_va,
                                      uint32_t M, MoeLaunches* out, std::string* why) {
    if (!out) return false;
    if (!vjq3::shape_ok(d, M)) {
        if (why) *why = "moe: descriptor shape_ok failed";
        return false;
    }
    const uint32_t tile = d.tile;
    if (tile != vjq3::kTile4 && tile != vjq3::kTile8) {
        if (why) *why = "moe: tile must be 4 or 8";
        return false;
    }
    MoeLaunches ml{};
    const bool tile8 = tile == vjq3::kTile8;
    ml.gu_symbol_tile = tile;
    // prep: grid = ceil(M * dim/32 / 4) workgroups of 128 threads (4 blocks per WG)
    const uint32_t prep_blocks = M * (d.dim / 32u);
    ml.prep.symbol = "vj_prefill_moe_q3_prep";
    ml.prep.wgs_x = (prep_blocks + 3u) / 4u;
    ml.prep.wg_x = 128u;
    ml.prep.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&ml.prep, why)) return false;
    // gu: persistent tiles, 256 threads, 4 WGs/CU -> up to 240 WGs
    ml.gu.symbol = tile8 ? "vj_prefill_moe_q3_gu8" : "vj_prefill_moe_q3_gu4";
    ml.gu.wgs_x = moe_wgs(d.ntiles, 4u);
    ml.gu.wg_x = vjq3::kThreads;
    ml.gu.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&ml.gu, why)) return false;
    // down: routed Q3 object + shared W4 object (each skips the other codec's tiles)
    ml.dn.symbol = tile8 ? "vj_prefill_moe_q3_dn8" : "vj_prefill_moe_q3_dn4";
    ml.dn.wgs_x = moe_wgs(d.ntiles, 4u);
    ml.dn.wg_x = vjq3::kThreads;
    ml.dn.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&ml.dn, why)) return false;
    ml.dns.symbol = tile8 ? "vj_prefill_moe_q3_dns8" : "vj_prefill_moe_q3_dns4";
    ml.dns.wgs_x = moe_wgs(d.ntiles, 4u);
    ml.dns.wg_x = vjq3::kThreads;
    ml.dns.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&ml.dns, why)) return false;
    // combine: elementwise over M * drows
    const uint32_t elems = M * d.drows;
    ml.combine.symbol = "vj_prefill_moe_q3_combine";
    ml.combine.wgs_x = moe_wgs((elems + 255u) / 256u, 4u);
    ml.combine.wg_x = 256u;
    ml.combine.args = KernelArgs{desc_va, M, 0u, status_va};
    if (!finish(&ml.combine, why)) return false;
    *out = ml;
    return true;
}

// CSR capacity is a host upper bound, not a readback. Each active expert
// contributes at most one partial tile; GU coalesces four consecutive tiles.
inline bool turbo_geometry(const vjq3::GroupedQ3Desc& d, uint32_t M, MoeLaunches& ml, std::string* why) {
    ml.csr = ml.gu;
    ml.csr.symbol = kMoeTurboSymbols[0];
    ml.csr.wgs_x = 1;
    ml.gu.symbol = kMoeTurboSymbols[1];
    ml.gu.wg_x = 1024;
    ml.gu.wgs_x = d.ntiles * (d.inter / 32u);
    ml.gu_symbol_tile = 32;
    ml.dn.symbol = kMoeTurboSymbols[2];
    ml.dns.symbol = kMoeTurboSymbols[3];
    ml.dns.wgs_x = moe_wgs(7u * ((M + 7u) / 8u), 4u);
    return finish(&ml.csr, why) && finish(&ml.gu, why) && finish(&ml.dns, why);
}

}  // namespace vegajet::prefill_stage
