// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_wire.hpp"
#include "core/ds41_trunk_mega_env.hpp"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_fitq_ep3.hip"
#include "core/ds41_fitq_coprune.hpp"
#include "ops/kernels/vj_ds41_tail_abi.hpp"
#include "ops/kernels/vj_ds41_kv_comp_fused.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/ds41_ep3_moe.hpp"
#include "ops/kernels/vj_ds41_verify_compact.hpp"
#include "ops/kernels/vj_dspark_straight_abi.hpp"

#include "core/ds41_defaults.hpp"
#include "core/ds41_scratch_alias.hpp"
#include "core/ds41_verify_cache.hpp"
#include "core/ds41_verify_driftguard.hpp"
#include "core/ds41_verify_idx.hpp"
#include "core/ds41_verify_shared_mega.hpp"
#include "core/ds41_verify_macro.hpp"
#include "core/ds41_verify_mega_fuse.hpp"
#include "core/ds41_verify_dense_trunk_fused.hpp"
#include "core/ds41_verify_wob_moe.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/engram_io.hpp"
#include "core/vj_ds41_day1_guards.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_slot_batch.hpp"
#include "ops/kernels/vj_ds41_engram_batch_gather.hpp"
#include "ops/kernels/vj_ds41_fast_dense_grid.hpp"
#include "ops/kernels/vj_ds41_head_batch.hpp"
#include "ops/kernels/vj_ds41_head_shortlist.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#include "ops/kernels/vj_ds41_verify_dense_tile.hip"
#include "ops/kernels/vj_ds41_verify_dense_v3.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v6.hpp"
#include "ops/kernels/vj_ds41_verify_down_v3.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_verify_flat.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v4.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v5.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include "ops/kernels/vj_ds41_verify_woa_v4.hpp"
#include "ops/kernels/vj_ds41_verify_woa_pair12.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_router_onepass.hpp"
#include "ops/kernels/vj_ds41_verify_router_v2.hpp"
#include "ops/kernels/vj_ds41_verify_router_v3.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_router_r3k6.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmengine::ds41hot {

namespace dg = ::ds41::driftguard;

constexpr uint64_t kAlign = 256;

unsigned ds41_attn_dpp() {
    const char* v = std::getenv("VJ_DS41_ATTN_DPP");
    if (!v || !*v) return 0u;
    return v[0] >= '0' && v[0] <= '7' && !v[1] ? unsigned(v[0] - '0') : 8u;
}

bool ds41_verify_env_on(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

bool ds41_m6_turbo(uint32_t M) {
    return (M == 5 || M == 6) && ds41_verify_env_on("VJ_DS41_VERIFY_M6_TURBO");
}

bool ds41_router_tiled(uint32_t M) {
    constexpr auto name = "VJ_DS41_VERIFY_ROUTER_TILED";
    return std::getenv(name) ? ds41_verify_env_on(name) : ds41_m6_turbo(M);
}

bool ds41_dspark_mri_on() {
    // The short spelling is used in operator recipes. An explicit canonical
    // setting (including 0) wins; socket requests can override it temporarily.
    return ds41_verify_env_on(std::getenv("VJ_DS41_DSPARK_MRI") ?
                              "VJ_DS41_DSPARK_MRI" : "VJ_DSPARK_MRI");
}

// VJ_DS41_CSA_SPLITKV=1 (default 0): arm the deterministic 7-WG Split-KV sparse MLA plumbing: load
// vj_mla_splitkv.hsaco and allocate its single shared 954,368 B per-rank workspace. Off by default so the v1
// csa_attn path and its allocation layout stay byte-identical for 1-at-a-time A/B.
bool ds41_csa_splitkv_on() {
    const char* v = std::getenv("VJ_DS41_CSA_SPLITKV");
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
}
// VJ_DS41_SCRATCH_ALIAS=1 (default 0): see core/ds41_scratch_alias.hpp. Off keeps every arena offset unchanged.
bool ds41_scratch_alias_on() { return ds41_scratch_alias::env_on(); }

// VEGAJET_DS41_VERIFY=2..12 (default 0): opt-in batched speculative verify for the DS41 standalone plan.
// It reuses the Ling hybrid batch machinery (vb: RankState::hy4_hybrid + hy4_verify) but expands every standalone
// DS41 launch per token unless batchable. The k=7 FFN has separate M4, M6 and M12 kernels.
// Unset / 0 / out of range: serial verify, nothing allocated.
uint32_t ds41_verify_rows(const vmplan::TokenPlan& plan) {
    const char* v = ds41_verify_setting();
    if (!v || !*v) {
        for (const auto& l : plan.launches)
            if (l.tag == "mtp_draft_embed" && l.attrs.count("m_verify"))
                return std::min(6u, uint32_t(l.attrs.at("m_verify")));
        return 0u;
    }
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    return (end && *end == 0 && n >= 2ul && n <= vjburst::width) ? static_cast<uint32_t>(n) : 0u;
}
uint64_t verify_rx_bytes(uint32_t M) {
    return vjds41batch::kRxBytes * (M > 6 ? 2u : 1u);
}
// VJ_DS41_VERIFY_DEDUP (default ON after exact CPU parity): weight-major expert-union dedup in the
// vj_ds41_verify_m4/m6 kernels. Explicit 0/off/false/no is the serial-verify A/B control.
bool ds41_verify_dedup_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_DEDUP");
    if (!v || !*v) return true;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}
// VJ_DS41_VERIFY_REG_TILE (default OFF, opt-in): replace per-token M=1 dense trunk GEMVs during a DS41 verify
// pass with the 2D register-tiled weight-once vj_ds41_verify_dense_tile_m4/m6 kernel. Explicit 1/on/true/yes arms it.
bool ds41_fast_verify_on() {
    const char* v = std::getenv("VJ_DS41_FAST_VERIFY");
    return v && !std::strcmp(v, "1");
}
// Verify-only replacement of Mega and the separate ZERO_VM router stages.
bool ds41_verify_batch_boundary_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_BATCH_BOUNDARY");
    return v && !std::strcmp(v, "1");
}
bool ds41_verify_batch_router_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_BATCH_ROUTER");
    return v && !std::strcmp(v, "1");
}

bool ds41_verify_router_v2_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_ROUTER_V2");
    return v && (!std::strcmp(v, "1") || !std::strcmp(v, "legacy"));
}
bool ds41_verify_macro_fused_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MACRO_FUSED");
    return v && !std::strcmp(v, "1");
}
bool ds41_macro_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MACRO_FUSE");
    return (v && !std::strcmp(v, "1")) || ds41_verify_macro_fused_on() || vjmacro::moe_prep_on();
}
bool ds41_verify_collapse_on() {
    // The W83 dense-fx packet collapse used an atomic-ticket spin chain across work-groups.
    // That protocol is banned: collapse is fenced to spin-free static packet rewrites only,
    // and no such rewrite exists today, so the flag can never activate a spin kernel.
    return false;
}
bool ds41_verify_ar_opt_on() { return ds41_verify_env_on("VJ_DS41_VERIFY_AR_OPT"); }
bool ds41_verify_bar0_int8_on() { return ds41_verify_env_on("VJ_DS41_VERIFY_BAR0_INT8"); }
bool ds41_verify_prebuilt_packets_on() {
    return ds41_verify_env_on("VJ_DS41_VERIFY_PREBUILT_PACKETS") || ds41_verify_ar_opt_on();
}
bool ds41_verify_dense_tile_fuse_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_DENSE_TILE_FUSE");
    return v && !std::strcmp(v, "1");
}
bool ds41_verify_router_onepass_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_ROUTER_ONEPASS");
    return v && !std::strcmp(v, "1");
}
bool ds41_verify_qkv_dual_on() {
    if (vmds41::verify_v5_sources_on()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_QKV_DUAL");
    return v && !std::strcmp(v, "1");
}
bool verify_template_cache_on() {
    return ds41_verify_env_on("VJ_DS41_VERIFY_TEMPLATE_CACHE") || ds41_verify_zero_host_on() ||
           ds41_verify_host_zero_on();
}
// ZERO_HOST already opts into full-table replay. Other template-cache users
// can opt into the startup cost explicitly; 0 restores lazy construction.
std::vector<VerifyWindow> ds41_prewarm_windows(const Replica& r, uint32_t ctx) {
    const char* setting = "VJ_DS41_VERIFY_PREWARM";
    if (r.st.empty() || r.st.size() != r.ranks.size() || r.st.size() > kfd::kMaxGpus ||
        !r.st.front().ds41_verify || !verify_template_cache_on() || std::getenv("VEGAJET_BATCH_VERIFY_OFF") ||
        !(std::getenv(setting) ? ds41_verify_env_on(setting) : ds41_verify_zero_host_on())) return {};
    uint32_t cap = vjburst::width;
    for (const auto& s : r.st) {
        if (!s.batch_eligible || !s.ds41_verify || !s.hy4_hybrid || !s.pos_patch.empty()) return {};
        cap = std::min(cap, s.batch_M);
        if (s.hybrid_verify_rows) cap = std::min(cap, s.hybrid_verify_rows);
    }
    // Representative steady windows, not token positions from a particular request.
    // The full key still checks every site's cut, including small compressor pools.
    constexpr uint32_t ring = vjds41verifyattn::kSlots;
    std::vector<VerifyWindow> windows;
    for (uint32_t m = 1; m <= cap; ++m) {
        if (m < std::min(ctx, ring)) windows.push_back({std::min(ctx, ring) - m, m});
        if (ctx >= ring + m) windows.push_back({ring, m});
        if (ctx >= 512u + m) windows.push_back({512u, m}); // indexer / shared CSA switch
    }
    // At full draft depth a single step can straddle the ring at any
    // alignment. KV-only seed writers require exact masks (W20-05). Cover
    // those O(cap) keys, not O(cap^2) crossings of all possible tail widths.
    if (cap && !r.st.front().ds41_undo.empty())
        for (uint32_t n = 1; n < cap && ring + n <= ctx; ++n)
            windows.push_back({ring + n - cap, cap});
    return windows;
}

bool hc_super_on() { return ds41_verify_env_on("VJ_DS41_VERIFY_HC_SUPER"); }
bool hc_fused_on() { return vmds41::verify_v5_sources_on() || ds41_verify_env_on("VJ_DS41_VERIFY_HC_FUSED") || hc_super_on(); }
bool idx_batch_on() { return ds41_verify_env_on("VJ_DS41_VERIFY_IDX_BATCH"); }
// W72 VJ_DS41_SKIP_IDX_SHORT=1: at verify windows whose last token is < 512, every compressed row is visible and
// the ascending top-k selection is the identity. Drop the query-side indexer launches (iq/iw projections, iqf fp4,
// idx_score, idx_select = 5 per index_source layer, 40 per DS41 step) while keeping the pool / ikey / cmp cache
// updates; the verify CSA kernels use the same identity path while cv <= n_sel.
bool ds41_skip_idx_short_on() { return ds41_verify_env_on("VJ_DS41_SKIP_IDX_SHORT"); }
bool ds41_skip_idx_short_pos(uint32_t pos0, uint32_t M) {
    return M != 0u && uint64_t(pos0) + uint64_t(M) - 1u < 512ull;
}
bool ds41_skip_idx_short_launch(const vmplan::TokenPlan& plan, uint32_t li) {
    if (li >= plan.launches.size()) return false;
    const auto& l = plan.launches[li];
    if (l.attrs.count("draft_only")) return false;
    if (l.tag == vmds41::kTagTrunkGemv) {
        for (const auto& role : l.roles)
            if (role == "indexer.attn_q_b.weight" || role == "indexer.proj.weight") return true;
        return false;
    }
    if (l.tag == vmds41::kTagCsaFp4) {
        // Only the query iqf row (dst 0) is dead; dst 1 (ikey) and dst 2 (cmp) maintain the shared caches.
        const auto dst = l.attrs.find("dst");
        return dst != l.attrs.end() && dst->second == 0.0;
    }
    return l.tag == vmds41::kTagCsaScore || l.tag == vmds41::kTagCsaSelect;
}
bool ds41_verify_ar_post_split_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_AR_POST_SPLIT");
    return hc_fused_on() || vmds41::verify_ar_from_env().version != vmds41::VerifyAr::V1 || (v && !std::strcmp(v, "1"));
}
const char* ds41_dense_symbol(uint32_t M, bool fast) {
    if (fast) return M <= 4 ? "vj_verify_fast_dense_tile_m4" : "vj_verify_fast_dense_tile_m6";
    return M <= 4 ? "vj_verify_dense_tile_m4" : "vj_verify_dense_tile_m6";
}
bool ds41_verify_reg_tile_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_REG_TILE");
    if (!v || !*v) return false;
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes");
}
// VJ_DS41_VERIFY_MOE_V2=1 (default OFF): select the weight-once/owner-only v2 twins only when armed.
const char* ds41_verify_gu_symbol(uint32_t M) {
    if (vmds41::verify_pmc_kill_on()) {
        if (vjultra::active(M)) return M == 2 ? vjpmc::gu2 : vjultra::gu3;
        // PMC2 accepts the exact 168-WG M=1 grid; only active owners are read.
        if (M == 1u && vjultra::short_on()) return vjpmc::gu2;
        if (M == 2u && vmds41::verify_lean_m2_on()) return vjpmc::gu2;
        return vjpmc::gu(M);
    }
    if (M > 6) return vjburst::gu;
    if (vmds41::verify_gu_compact_on()) return vjverify::compact::gu(M, false);
    if (vmds41::verify_gu_v6_on()) return M <= 4u ? vjverify::v6::kGuM4Symbol : vjverify::v6::kGuM6Symbol;
    if (vmds41::verify_gu_v5_on()) return M <= 4u ? vjverify::v5::kGuM4Symbol : vjverify::v5::kGuM6Symbol;
    if (vmds41::verify_gu_v4_on()) return M <= 4u ? vjverify::v4::kGuM4Symbol : vjverify::v4::kGuM6Symbol;
    if (vmds41::verify_gu_woa_v3_on()) return M <= 4u ? vjverify::v3::kGuM4Symbol : vjverify::v3::kGuM6Symbol;
    if (vmds41::verify_moe_v2_on()) return M <= 4u ? "vj_verify_gu_m4_v2" : "vj_verify_gu_m6_v2";
    return M <= 4u ? "vj_verify_gu_m4" : "vj_verify_gu_m6";
}
const char* ds41_verify_down_symbol(uint32_t M, bool down_v3) {
    if ((M > 6 || down_v3) && vmds41::verify_pmc_kill_on()) {
        if (vjultra::active(M)) return M == 2 ? vjpmc::down2 : vjultra::down3;
        if (M == 1u && vjultra::short_on()) return vjpmc::down2;
        if (M == 2u && vmds41::verify_lean_m2_on()) return vjpmc::down2;
        return vjpmc::down(M);
    }
    if (M > 6) return vjburst::down;
    if (down_v3 && vmds41::verify_sol_v2_on()) return vjsol::down;
    if (down_v3 && vmds41::verify_down_v4_on())
        return M <= 4u ? vjverify::downv4::kM4Symbol : vjverify::downv4::kM6Symbol;
    if (down_v3)
        return M <= 4u ? vjverify::downv3::kM4Symbol : vjverify::downv3::kM6Symbol;
    if (vmds41::verify_moe_v2_on()) return M <= 4u ? "vj_verify_down_m4_v2" : "vj_verify_down_m6_v2";
    return M <= 4u ? "vj_verify_down_m4" : "vj_verify_down_m6";
}

// ---- VEGAJET_DS41_VERIFY: standalone-plan M-token verify expansion -------------------------------------------
// Scalar kernargs are rebound against their own launch, not an arena-wide VA
// map: two qualified values can have the same scalar address, even at equal widths.
static_assert(sizeof(vjverify::VerifyDownMArgs) <= sizeof(BatchDispatch::kernarg));
bool ds41_value_row(const RankState& s, size_t li, uint64_t p, uint32_t m, uint64_t* out,
                    uint64_t* bytes, bool exact_base) {
    const uint32_t pitch = s.verify_pitch ? s.verify_pitch : s.batch_M;
    if (!p || m >= pitch || !s.batch_values) return false;
    const auto* span = s.ds41_verify_layout.find(li, p);
    if (!span || (exact_base && span->scalar != p)) return false;
    if (out) *out = ds41rows::row(s.batch_values, span->offset, pitch, m, span->bytes) + (p - span->scalar);
    if (bytes) *bytes = span->bytes;
    return true;
}
bool ds41_batch_base(const vmplan::TokenPlan& plan, const RankState& s, uint32_t li, uint64_t p, uint64_t* out,
                     uint64_t* bytes, const char* what, std::string* why) {
    if (ds41_value_row(s, li, p, 0, out, bytes, /*exact_base=*/true)) return true;
    if (why) *why = std::string("ds41 verify: ") + what + " is not a plan value base in launch " +
                    std::to_string(li) + (li < plan.launches.size() ? " (" + plan.launches[li].tag + ")" : "");
    return false;
}
// A general router writes k_eff even in scalar fallback. Unlike a padded
// logits stride, a bad k_eff binding cannot be fixed by declining a native split.
bool ds41_router_keff_safe(const RankState& s, const vmplan::Launch& l, uint32_t li, size_t si, uint32_t M) {
    if (si >= s.standalone.size() || s.standalone[si].launch != li) return true;
    const auto& sd = s.standalone[si];
    if (sd.kernarg_bytes != 76u && sd.symbol.rfind("vj_router_sqrtsf_topp_", 0) != 0) return true;
    if (!s.standalone_args || si >= s.standalone_args->size() || (*s.standalone_args)[si].size() != 76u)
        return false;
    uint64_t keff, bytes;
    std::memcpy(&keff, (*s.standalone_args)[si].data() + 32, 8);
    if (!keff || keff % alignof(uint32_t)) return false;
    if (keff >= s.values && keff - s.values < s.values_bytes)
        return ds41_value_row(s, li, keff, 0, nullptr, &bytes, /*exact_base=*/true) && bytes == sizeof(uint32_t);
    const auto it = s.ds41_keff_scratch.find(l.layer);
    return keff % kAlign == 0 && it != s.ds41_keff_scratch.end() && keff == it->second.first &&
           it->second.second >= M * sizeof(uint32_t) && it->second.second <= UINT64_MAX - keff;
}

bool ds41_batch_engram_on() { return ds41_verify_env_on("VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER"); }

// Promote only the existing sharded gather. Keep its scalar descriptor intact
// for decode and for all-rank fallback; emission/replay supplies the epoch.
bool ds41_batch_engram_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                            size_t rank, uint32_t li, size_t si, uint32_t M, BatchDispatch& d) {
    using namespace engram_gather;
    if (ranks.size() != kRanks || rank >= kRanks || !M || M > kMaxM || li >= plan.launches.size() ||
        plan.launches[li].tag != vmds41::kTagEngramGather) return false;
    const auto& s = ranks[rank];
    const auto ko = s.ds41_verify_k.find(kBatchSymbol);
    if (ko == s.ds41_verify_k.end() || !ko->second || M > s.batch_M || si >= s.standalone.size() ||
        !s.standalone_args || si >= s.standalone_args->size()) return false;
    const auto& sd = s.standalone[si];
    const auto& bytes = s.standalone_args->at(si);
    if (sd.launch != li || sd.symbol != "vj_ds41_engram_gather" || !sd.kernel_object || sd.bar0_tropical ||
        sd.grid_x != kTiles * kThreads || sd.wg_x != kThreads || sd.grid_y != 1 || sd.bar0_ar_tiles != kTiles ||
        sd.bar0_epoch_off != kBatchEpoch || sd.kernarg_bytes != sizeof(Args) || bytes.size() != sizeof(Args)) return false;
    Args scalar{};
    std::memcpy(&scalar, bytes.data(), sizeof scalar);
    BatchArgs a{scalar.ar, scalar.status, M, 0};
    auto& ar = a.ar;
    if (scalar.full_rows != kFull || ar.rows != kPitch || ar.tile_rows != kTile || ar.n != kRanks ||
        ar.me != rank || !a.status || ar.rx != ar.peer_rx[rank] || ar.flag != s.flag) return false;
    const uint64_t need = rx_bytes(kFull) * M;
    for (uint32_t c = 0; c < kRanks; ++c) {
        const auto& p = ranks[c];
        if (!p.rx || !p.rx_bytes || !p.flag || p.ds41_verify_engram_rx_bytes < need ||
            p.rx_bytes > UINT64_MAX - p.rx || ar.peer_rx[c] != p.rx + p.rx_bytes || ar.peer_flag[c] != p.flag ||
            ar.peer_rx[c] > UINT64_MAX - need || ((ar.peer_rx[c] | p.flag) & 3u)) return false;
    }
    uint64_t in_bytes, out_bytes;
    if (!ds41_batch_base(plan, s, li, ar.partial, &ar.partial, &in_bytes, "Engram shard", nullptr) ||
        !ds41_batch_base(plan, s, li, ar.out, &ar.out, &out_bytes, "Engram result", nullptr) ||
        !ar.partial || !ar.out || ((ar.partial | ar.out | a.status | in_bytes) & 3u) ||
        in_bytes < 4ull * (cut(kFull, rank + 1) - cut(kFull, rank)) || in_bytes > 4ull * kPitch ||
        out_bytes != 4ull * kFull || ar.partial > UINT64_MAX - M * in_bytes || ar.out > UINT64_MAX - M * out_bytes ||
        (ar.partial < ar.out + M * out_bytes && ar.out < ar.partial + M * in_bytes)) return false;
    a.local_pitch = in_bytes / 4;
    ar.epoch = 0; // not dispatchable until ordered emission
    d = {};
    d.kernel_object = ko->second;
    d.grid_x = kTiles * kThreads;
    d.wg_x = kThreads;
    d.barrier = true;
    d.system_collective = d.bar0_collective = 1;
    d.bar0_va = ar.out;
    d.bar0_tiles = kTiles;
    d.kernarg_bytes = sizeof a;
    std::memcpy(d.kernarg, &a, sizeof a);
    return true;
}

// Build a candidate without advancing the epoch. A cut is installed only if
// all ranks can make it; its single epoch is assigned in dispatch order below.
bool ds41_verify_batch_boundary_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                                     size_t rank, uint32_t li, size_t si, uint32_t M, BatchDispatch& d,
                                     std::array<BatchDispatch, 2>* split_tail,
                                     VerifyRouterPair router) {
    namespace b = vjds41batch;
    namespace v2 = vjds41routerv2;
    namespace v3 = vjds41routerv3;
    const bool paired = router != VerifyRouterPair::None;
    const bool router_v3 = router == VerifyRouterPair::V3;
    namespace sp = vjds41split;
    namespace spec = vjds41spec;
    if (ranks.size() != b::kTp || M < b::kMinM || M > (split_tail ? vjburst::width : b::kMaxM)) return false;
    const auto& l = plan.launches[li];
    const bool boundary = l.tag == vmds41::kTagHcBoundaryFused && (ds41_verify_batch_boundary_on() || split_tail != nullptr);
    const bool logits = l.tag == vmds41::kTagRouterLogits;
    if (!boundary && !logits && l.tag != vmds41::kTagRouter) return false;
    const auto& s = ranks[rank];
    const auto ko = s.ds41_verify_k.find(boundary ? (split_tail ? vmds41::verify_ar_symbol() : b::kBoundary) :
                                        router_v3 ? (logits ? v3::kLogitsSymbol : v3::kTop6Symbol) :
                                        paired ? (logits ? v2::kLogitsSymbol : v2::kTop6Symbol) :
                                        (logits ? b::kLogits : b::kTop6));
    if (ko == s.ds41_verify_k.end() || !ko->second || M > s.batch_M || si >= s.standalone.size() ||
        !s.standalone_args || si >= s.standalone_args->size() || s.ds41_undo.count(li)) return false;
    const auto& sd = s.standalone[si];
    const auto& bytes = (*s.standalone_args)[si];
    if (sd.launch != li || !sd.kernel_object || sd.grid_y != 1 || sd.bar0_tropical ||
        bytes.size() != sd.kernarg_bytes ||
        std::any_of(s.pos_patches.begin(), s.pos_patches.end(), [si](const auto& p) { return p.arg == si; }) ||
        std::any_of(s.handoff_patch.begin(), s.handoff_patch.end(), [si](const auto& p) { return p.args == si; })) return false;
    const auto bind = [&](uint64_t& va, uint64_t expected, uint64_t* width = nullptr) {
        uint64_t out, n;
        if (!ds41_batch_base(plan, s, li, va, &out, &n, "verify boundary/router", nullptr)) return false;
        if ((!width && n != expected) || (width && n < expected) || out % 4) return false;
        if (width) *width = n;
        va = out;
        return true;
    };
    const auto pack = [](BatchDispatch& out, uint64_t object, const auto& a, uint32_t gx, uint32_t wg, uint32_t gy) {
        static_assert(sizeof a <= sizeof out.kernarg);
        out = {};
        out.kernel_object = object;
        out.barrier = true;
        out.grid_x = gx; out.grid_y = gy; out.wg_x = wg;
        out.kernarg_bytes = sizeof a;
        std::memcpy(out.kernarg, &a, sizeof a);
    };
    const auto args = [&](const auto& a, uint32_t gx, uint32_t wg, uint32_t gy = 1u) {
        pack(d, ko->second, a, gx, wg, gy);
    };
    if (boundary) {
        constexpr size_t ep_off = offsetof(spec::HcBoundaryArgs, epoch);
        if (sd.symbol != "vj_ds41_hc_boundary_mega" || bytes.size() != sizeof(spec::HcBoundaryArgs) ||
            sd.grid_x != vjhcmega::kBlocks * b::kThreads || sd.wg_x != b::kThreads ||
            sd.bar0_epoch_off != ep_off || !s.ds41_verify_boundary_rx ||
            (!split_tail && (!s.ds41_verify_boundary_scratch || s.ds41_verify_boundary_scratch % alignof(b::Scratch))) ||
            !::ds41::guards::rx_fits(M, b::kTp, b::kDim, sizeof(uint16_t), verify_rx_bytes(M)).fits) return false;
        b::HcBoundaryMArgs a{};
        std::memcpy(&a.hc, bytes.data(), bytes.size());
        auto& h = a.hc;
        if (!vjhcmega::supports(h.dim, h.tile_rows, h.nranks, h.iters, h.flags & spec::kHcBoundaryWireF16) ||
            h.me != rank || !s.io || h.status != s.io + offsetof(IoBlock, status) || h.rx != s.rx ||
            !h.flag || h.flag != s.flag || !h.hc_fn || !h.hc_scale ||
            !h.hc_base || (h.flags & ~15u) || bool(h.y) != bool(h.flags & spec::kHcBoundaryOutF32) ||
            bool(h.ybf16) != bool(h.flags & spec::kHcBoundaryOutBf16) ||
            bool(h.yq8) != bool(h.flags & spec::kHcBoundaryOutQ8) || bool(h.yq8) != bool(h.yq8s) ||
            bool(h.yq1) != bool(h.flags & spec::kHcBoundaryOutQ8_1)) return false;
        for (size_t t = 0; t < ranks.size(); ++t) {
            if (!ranks[t].ds41_verify_boundary_rx || h.peer_rx[t] != ranks[t].rx ||
                !h.peer_flag[t] || h.peer_flag[t] != ranks[t].flag) return false;
            h.peer_rx[t] = ranks[t].ds41_verify_boundary_rx;
        }
        if (!bind(h.partial, 4u*b::kDim) || h.partial % 8 || !bind(h.hc, 16u*b::kDim) || h.hc % 16 ||
            !bind(h.ar_post, 16) || !bind(h.ar_comb, 64) || !bind(h.pre_in, 16) || h.pre_in % 16 ||
            !bind(h.pre_out, 16) || !bind(h.post_out, 16) || !bind(h.comb_out, 64)) return false;
        if ((h.y && !bind(h.y, 4u*b::kDim)) || (h.ybf16 && !bind(h.ybf16, 2u*b::kDim)) ||
            (h.yq8 && (!bind(h.yq8, b::kDim) || !bind(h.yq8s, b::kDim/8u))) ||
            (h.yq1 && !bind(h.yq1, b::kDim/32u*36u))) return false;
        const auto overlaps = [M](uint64_t x, uint64_t xn, uint64_t y, uint64_t yn) {
            return x && y && (x <= y ? y - x < xn*M : x - y < yn*M);
        };
        // H is updated before the epilogue, but the mix and collapse WGs run
        // concurrently. Do not promote a plan with overlapping live operands.
        for (const auto& [va, n] : {std::pair<uint64_t,uint64_t>{h.partial,4u*b::kDim},
             {h.ar_post,16}, {h.ar_comb,64}, {h.pre_in,16}, {h.pre_out,16}, {h.post_out,16}, {h.comb_out,64},
             {h.y,4u*b::kDim}, {h.ybf16,2u*b::kDim}, {h.yq8,b::kDim}, {h.yq8s,b::kDim/8u}, {h.yq1,b::kDim/32u*36u}})
            if (overlaps(h.hc,16u*b::kDim,va,n)) return false;
        const std::pair<uint64_t,uint64_t> epilogue[] = {{h.pre_in,16}, {h.pre_out,16}, {h.post_out,16}, {h.comb_out,64},
            {h.y,4u*b::kDim}, {h.ybf16,2u*b::kDim}, {h.yq8,b::kDim}, {h.yq8s,b::kDim/8u}, {h.yq1,b::kDim/32u*36u}};
        for (size_t i = 0; i < std::size(epilogue); ++i)
            for (size_t j = i + 1; j < std::size(epilogue); ++j)
                if (overlaps(epilogue[i].first, epilogue[i].second, epilogue[j].first, epilogue[j].second)) return false;
        uint32_t ar_tiles = b::kTiles;
        if (split_tail) {
            const auto variant = vmds41::verify_ar_from_env();
            ar_tiles = variant.tiles;
            const auto mix = s.ds41_verify_k.find(sp::kMixKernel), out = s.ds41_verify_k.find(sp::kCollapseKernel);
            const uint64_t scratch = s.ds41_verify_split_scratch;
            if (mix == s.ds41_verify_k.end() || !mix->second || out == s.ds41_verify_k.end() || !out->second ||
                !scratch || scratch % alignof(sp::Scratch) || h.hc_fn % 16) return false;
            sp::ArArgs ar{h.partial, h.hc, h.ar_post, h.ar_comb, s.ds41_verify_boundary_rx, h.flag, h.status, scratch,
                          {}, {}, M, h.me, 0, 0}; // epoch patched at emission, never submitted as-is
            std::copy_n(h.peer_rx, b::kTp, ar.peer_rx);
            std::copy_n(h.peer_flag, b::kTp, ar.peer_flag);
            sp::HcArgs pre{h.hc, h.hc_fn, h.hc_scale, h.hc_base, h.pre_in, h.norm_w, h.pre_out, h.post_out,
                                 h.comb_out, h.y, h.ybf16, h.yq8, h.yq8s, h.yq1, h.status, scratch,
                                 h.hc_eps, h.norm_eps, M, h.flags};
            if (variant.version == vmds41::VerifyAr::V5 && !sp::ar_v5_supported(ar)) return false;
            args(ar, ar_tiles*variant.threads, variant.threads);
            if (ds41_verify_bar0_int8_on()) {
                const auto ids = ds41wire::bindings(s.ds41_verify_k, M);
                if (!ids.valid() || variant.version != vmds41::VerifyAr::V5 ||
                    sp::ar_v5_i8_rx_bytes(M) > s.ds41_verify_boundary_rx_bytes) return false;
                d.kernel_object = ids.ar;
            } else if (M <= sp::kArV5MaxM && variant.version == vmds41::VerifyAr::V5 && ds41_verify_ar_opt_on()) {
                const auto opt = s.ds41_verify_k.find(sp::kArV5OptKernel);
                if (opt != s.ds41_verify_k.end() && opt->second) d.kernel_object = opt->second;
            }
            if (variant.version == vmds41::VerifyAr::V2) pre.flags |= sp::kMixArV2;
            if (variant.version == vmds41::VerifyAr::V4) {
                if ((h.partial | h.hc) & 15ull) return false;
                pre.flags |= sp::kMixArV4;
            }
            const auto all_bind = [&](const char* name) {
                return std::all_of(ranks.begin(), ranks.end(), [&](const auto& peer) {
                    const auto it = peer.ds41_verify_k.find(name);
                    return peer.ds41_verify_arrivals && it != peer.ds41_verify_k.end() && it->second;
                });
            };
            const bool pmc = vmds41::verify_pmc_kill_on();
            const auto hc_symbol = pmc ? vjpmc::hc(M) : M > 6 ? vjburst::hc : vjsol::hc;
            const bool sol = (M > 6 || vmds41::verify_v5_sources_on()) && all_bind(hc_symbol) &&
                             !((h.norm_w | h.y) % 16 || (h.yq8 | h.yq1) % 4);
            if (M > 6 && !sol) return false; // legacy split scratch has only six rows
            const bool hc_pmc_v2 = sol && pmc && M <= 6u && ds41_verify_macro_fused_on() &&
                                    s.ds41_verify_k.count(vjpmc::hc6_v2) && s.ds41_verify_k.at(vjpmc::hc6_v2);
            const bool hc_pmc_flat = sol && pmc && !hc_pmc_v2 && M <= 6u && vjflat::on() &&
                                     s.ds41_verify_k.count(vjflat::hc6) && s.ds41_verify_k.at(vjflat::hc6);
            const bool super = !sol && hc_super_on() && M >= 5u && all_bind(sp::kSuperCombined);
            if ((M > 6 || hc_fused_on()) && (sol || super || all_bind(sp::kCombined))) {
                // PMC M<=6 uses the row-tile grid (one x2 + one collapse block per token group);
                // VJ_DS41_VERIFY_MACRO_FUSED=1 uses the T=3/R=1 v2 grid; FLAT_FUSE uses 26 WGs/token.
                const uint32_t hc_blocks = super ? sp::kSuperBlocks
                                          : (sol && pmc) ? (hc_pmc_v2 ? vjpmc::v2_blocks(M) :
                                                            hc_pmc_flat ? vjflat::hc_blocks :
                                                            M <= 6u ? sp::kPmcBlocks : sp::kSuperBlocks)
                                                         : sp::kMixBlocks;
                const uint32_t hc_rows = super ? M
                                          : (sol && pmc && !hc_pmc_v2 && M <= 6u) ?
                                                (hc_pmc_flat ? vjflat::hc_grid_y(M) : sp::pmc_grid_y(M)) : M;
                const char* hc_pick = hc_pmc_v2 ? vjpmc::hc6_v2 : hc_pmc_flat ? vjflat::hc6 : hc_symbol;
                pack((*split_tail)[0], s.ds41_verify_k.at(sol ? hc_pick :
                                                                 super ? sp::kSuperCombined : sp::kCombined),
                     sp::CombinedArgs{pre,s.ds41_verify_arrivals}, hc_blocks * sp::kHcThreads, sp::kHcThreads, hc_rows);
                (*split_tail)[1] = {};
            } else {
                pack((*split_tail)[0], mix->second, pre, sp::kMixBlocks*sp::kHcThreads, sp::kHcThreads, M);
                pre.flags = h.flags;
                pack((*split_tail)[1], out->second, pre, (h.flags ? sp::kOutBlocks : 1u)*sp::kHcThreads, sp::kHcThreads, M);
            }
        } else {
            h.scratch = s.ds41_verify_boundary_scratch;
            h.rx = s.ds41_verify_boundary_rx;
            h.tile_rows = b::kTile;
            h.epoch = 0; // patched at emission, never submitted as-is
            a.M = M;
            args(a, b::kTiles*b::kThreads, b::kThreads);
        }
        d.system_collective = d.bar0_collective = 1u;
        d.bar0_tiles = ar_tiles;
        d.bar0_va = h.partial;
        return true;
    }
    if (sd.bar0_epoch_off != 0xffffffffu || sd.bar0_ar_tiles) return false;
    if (logits) {
        b::RouterLogitsMArgs a{};
        auto& q = a.logits;
        if (sd.symbol != "vj_ds41_router_logits" || bytes.size() != sizeof q ||
            sd.grid_x != 240u*256u || sd.wg_x != 256u) return false;
        std::memcpy(&q, bytes.data(), sizeof q);
        uint64_t width;
        // The batched logits kernel (vj_ds41_verify_router_logits) loops over q.rows, so the non-paired
        // 2-launch path accepts any ragged per-layer kept-expert count. Only the V2/V3 pair kernels are
        // fixed 136-row shapes and keep the exact b::kExperts check below.
        if (!q.rows || q.rows > 1024u || q.dim != b::kDim || !q.w || q.w_fmt > 1 ||
            (paired && q.rows != b::kExperts) ||
            !bind(q.x, 4u*q.dim) || q.x % 16 || !bind(q.y, 4u*q.rows, &width) || width % 4 || width/4 > UINT32_MAX)
            return false;
        a.logits_stride = static_cast<uint32_t>(width/4);
        a.M = M;
        if (paired) {
            static_assert(b::kExperts == v2::kRows && b::kDim == v2::kDim);
            if (a.logits_stride != v2::kLogitsStride || q.w % 16 || (q.flags & ~1u)) return false;
            const v2::LogitsArgs qargs{q.x, q.w, q.y, M, q.w_fmt, q.flags, a.logits_stride};
            if (router_v3) return vmds41::pack_verify_router_v3_logits(qargs, ko->second, d);
            const uint32_t wg = q.w_fmt == 0u && q.flags ? v2::kF32Threads : v2::kWave;
            args(qargs, v2::kRows * wg, wg);
        } else {
            args(a, sd.grid_x, sd.wg_x, M); // unchanged scalar GEMV mapping in X, one token per Y
        }
        return true;
    }
    b::RouterTop6Args a{};
    uint64_t keff = 0;
    uint32_t top_k = 6;
    float top_p = 0.0f;
    int32_t min_k = 1, renorm = 0;
    if (router != VerifyRouterPair::V2 && sd.symbol == "vj_ds41_router_top6_136_kernel" &&
        bytes.size() == 48u && sd.wg_x == 64u && sd.grid_x == 64u) {
        std::memcpy(&a, bytes.data(), 48u);
    } else if (sd.symbol == "vj_router_sqrtsf_topp_r3k6" && bytes.size() == 76u &&
               sd.wg_x == vj_r3k6::kThreads && sd.grid_x == sd.wg_x) {
        // V3 carries the scalar R3/K6 cap and nucleus policy; the older batch
        // selectors may replace only an uncapped, non-nucleus route.
        uint32_t experts;
        std::memcpy(&keff, bytes.data() + 32, 8);
        std::memcpy(&experts, bytes.data() + 44, 4);
        std::memcpy(&top_k, bytes.data() + 48, 4);
        std::memcpy(&top_p, bytes.data() + 64, 4);
        // vj_ds41_verify_router_top6_136 is compiled for the fixed 136-row Wave64 network. A non-136
        // ragged layer (e.g. 120/160/182 experts) must NOT be fed to it: return false so the caller keeps
        // the generic per-token router or the dynamic verify_router_onepass (6..384 rows) path.
        if (experts != b::kExperts || (router_v3 ? (top_k == 0 || top_k > 6) : (top_k != 6 || !(top_p <= 0.0f))))
            return false;
        if (router_v3) {
            std::memcpy(&min_k, bytes.data() + 68, 4);
            std::memcpy(&renorm, bytes.data() + 72, 4);
        }
        if (paired) {
            if (!ds41_router_keff_safe(s, l, li, si, M)) return false;
            if (keff >= s.values && keff - s.values < s.values_bytes && !bind(keff, 4)) return false;
        } else {
            const auto it = s.ds41_keff_scratch.find(l.layer);
            if (it == s.ds41_keff_scratch.end() || !keff || keff != it->second.first || it->second.second < 4 ||
                (keff >= s.values && keff - s.values < s.values_bytes)) return false;
        }
        std::memcpy(&a, bytes.data(), 32);
        std::memcpy(&a.M, bytes.data() + 40, sizeof a.M);
        std::memcpy(&a.slot_stride, bytes.data() + 52, sizeof a.slot_stride);
        std::memcpy(&a.gate_temp, bytes.data() + 56, sizeof a.gate_temp);
        std::memcpy(&a.route_scale, bytes.data() + 60, sizeof a.route_scale);
    } else return false;
    uint64_t width;
    if (a.M != 1 || !a.bias || a.slot_stride < 6 || !(a.gate_temp > 0) ||
        !bind(a.logits, 4u*b::kExperts, &width) || width % 4 || width/4 > UINT32_MAX ||
        !bind(a.ids, 4ull*a.slot_stride) || !bind(a.weights, 4ull*a.slot_stride)) return false;
    a.M = static_cast<int32_t>(M);
    a.logits_stride = static_cast<uint32_t>(width/4);
    if (paired) {
        if (a.logits_stride != v2::kLogitsStride || a.slot_stride != 6) return false;
        if (router_v3) return vmds41::pack_verify_router_v3_top6(
            {a.logits, a.bias, a.ids, a.weights, keff, M, top_k, a.gate_temp, a.route_scale, top_p, min_k, renorm, 0},
            ko->second, d);
        args(v2::Top6Args{a.logits, a.bias, a.ids, a.weights, keff, M, 6u, a.logits_stride,
                          a.gate_temp, a.route_scale, 0u}, M * v2::kWave, v2::kWave);
    } else {
        args(a, M*64u, 64u);
    }
    return true;
}

// VJ_DS41_VERIFY_ROUTER_ONEPASS=1: promote the adjacent router logits + Top-6 pair on
// every TP rank into one self-resetting M=2..6 launch. The kernel reads n_experts from the Args
// (grid_wgs(n_experts)) and covers all 6..384 ragged per-layer kept-expert counts, not only 136/384.
bool ds41_verify_router_onepass_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                                     size_t rank, uint32_t li, uint32_t li_top, size_t si, size_t si_top,
                                     uint32_t M, BatchDispatch& d) {
    namespace op = vjds41verifyonepass;
    namespace b = vjds41batch;
    if (rank >= ranks.size() || li_top != li + 1u || li_top >= plan.launches.size()) return false;
    const auto& s = ranks[rank];
    if (M < op::kMinM || M > vjburst::width || M > s.batch_M || !s.ds41_verify_onepass_count) return false;
    const bool scalar_order = M > 6 || ds41_macro_on();
    const auto ko = s.ds41_verify_k.find(scalar_order ? vjburst::router : op::kSymbol);
    if (ko == s.ds41_verify_k.end() || !ko->second) return false;
    const auto& gl = plan.launches[li];
    const auto& tl = plan.launches[li_top];
    if (gl.tag != vmds41::kTagRouterLogits || tl.tag != vmds41::kTagRouter || gl.layer != tl.layer ||
        gl.attrs.count("draft_only") || tl.attrs.count("draft_only")) return false;
    if (si >= s.standalone.size() || si_top >= s.standalone.size() || !s.standalone_args ||
        si >= s.standalone_args->size() || si_top >= s.standalone_args->size()) return false;
    const auto& sdl = s.standalone[si];
    const auto& sdt = s.standalone[si_top];
    if (sdl.launch != li || sdt.launch != li_top || !sdl.kernel_object || !sdt.kernel_object ||
        sdl.grid_y != 1 || sdt.grid_y != 1 || sdl.bar0_tropical || sdt.bar0_tropical ||
        sdl.bar0_epoch_off != UINT32_MAX || sdt.bar0_epoch_off != UINT32_MAX ||
        sdl.bar0_ar_tiles || sdt.bar0_ar_tiles) return false;
    const auto& bl = (*s.standalone_args)[si];
    const auto& bt = (*s.standalone_args)[si_top];
    if (bl.size() != sdl.kernarg_bytes || bt.size() != sdt.kernarg_bytes) return false;
    const auto patched = [&](size_t idx) {
        return std::any_of(s.pos_patches.begin(), s.pos_patches.end(), [idx](const auto& p) { return p.arg == idx; }) ||
               std::any_of(s.handoff_patch.begin(), s.handoff_patch.end(), [idx](const auto& h) { return h.args == idx; });
    };
    if (patched(si) || patched(si_top)) return false;
    const auto bind_at = [&](uint32_t at, uint64_t& va, uint64_t expected, uint64_t* width = nullptr) {
        uint64_t out, n;
        if (!ds41_batch_base(plan, s, at, va, &out, &n, "verify router onepass", nullptr)) return false;
        if ((!width && n != expected) || (width && n < expected) || out % 4) return false;
        if (width) *width = n;
        va = out;
        return true;
    };
    // The producer is scalar (48 B), not the 64 B *batched* logits ABI.
    // Only the wide onepass has the scalar BF16 Wave64 reduction order;
    // do not activate the legacy four-wave variant for a scalar descriptor.
    vjds41spec::RouterLogitsArgs q{};
    const size_t expected = scalar_order ? sizeof q : sizeof(b::RouterLogitsMArgs);
    if (sdl.symbol != "vj_ds41_router_logits" || bl.size() != expected ||
        sdl.grid_x != 240u * 256u || sdl.wg_x != 256u) return false;
    std::memcpy(&q, bl.data(), sizeof q);
    uint64_t lwidth = 0;
    if (!q.x || !q.w || !q.y || q.w_fmt != 1u || q.rows < op::kTopK || q.rows > op::kMaxRows ||
        !q.dim || q.dim > 5120u || (q.dim & 31u) || (q.w & 15u) ||
        !bind_at(li, q.x, 4u * q.dim) || q.x % 16 ||
        !bind_at(li, q.y, 4u * q.rows, &lwidth) || lwidth % 4 || lwidth / 4 > UINT32_MAX) return false;
    const uint32_t logits_stride = static_cast<uint32_t>(lwidth / 4);
    if (logits_stride < q.rows) return false;
    if (bt.size() != 76u || sdt.symbol.rfind("vj_router_sqrtsf_topp_", 0) != 0 ||
        sdt.grid_x != sdt.wg_x || (sdt.wg_x != vj_r3k6::kThreads && sdt.wg_x != 256u)) return false;
    uint64_t keff = 0, logits_t = 0, bias_t = 0, ids_t = 0, weights_t = 0;
    uint32_t experts = 0, top_k = 0;
    int32_t m_raw = 0, slot_stride = 0;
    float top_p = 0.0f, gate_temp = 0.0f, route_scale = 0.0f;
    std::memcpy(&logits_t, bt.data() + 0, 8);
    std::memcpy(&bias_t, bt.data() + 8, 8);
    std::memcpy(&ids_t, bt.data() + 16, 8);
    std::memcpy(&weights_t, bt.data() + 24, 8);
    std::memcpy(&keff, bt.data() + 32, 8);
    std::memcpy(&m_raw, bt.data() + 40, 4);
    std::memcpy(&experts, bt.data() + 44, 4);
    std::memcpy(&top_k, bt.data() + 48, 4);
    std::memcpy(&slot_stride, bt.data() + 52, 4);
    std::memcpy(&gate_temp, bt.data() + 56, 4);
    std::memcpy(&route_scale, bt.data() + 60, 4);
    std::memcpy(&top_p, bt.data() + 64, 4);
    if (m_raw != 1 || experts != q.rows || top_k != 6u || !(top_p <= 0.0f) || !bias_t ||
        slot_stride < 6 || !(gate_temp > 0.0f)) return false;
    if (!ds41_router_keff_safe(s, tl, li_top, si_top, M)) return false;
    if (keff >= s.values && keff - s.values < s.values_bytes && !bind_at(li_top, keff, 4u)) return false;
    uint64_t top_lw = 0;
    if (!bind_at(li_top, logits_t, 4u * q.rows, &top_lw) || logits_t != q.y || top_lw != lwidth ||
        top_lw % 4 || top_lw / 4 != logits_stride ||
        !bind_at(li_top, ids_t, 4ull * slot_stride) || !bind_at(li_top, weights_t, 4ull * slot_stride)) return false;
    op::Args a{};
    a.x = q.x; a.w = q.w; a.logits = q.y;
    a.bias = bias_t; a.ids = ids_t; a.weights = weights_t;
    a.k_eff = keff; a.count = s.ds41_verify_onepass_count;
    a.M = M; a.n_experts = q.rows; a.dim = q.dim; a.logits_stride = logits_stride;
    a.slot_stride = static_cast<uint32_t>(slot_stride); a.pad = 0u;
    a.gate_temp = gate_temp; a.route_scale = route_scale;
    d = {};
    d.kernel_object = ko->second;
    d.barrier = true;
    d.grid_x = (scalar_order ? (q.rows + 3u) / 4u : op::grid_wgs(q.rows)) * op::kThreads;
    d.grid_y = 1u; d.wg_x = op::kThreads;
    const op::WideArgs wide{a, 0, 0};
    static_assert(sizeof wide <= sizeof d.kernarg);
    d.kernarg_bytes = scalar_order ? sizeof wide : sizeof a;
    std::memcpy(d.kernarg, &wide, d.kernarg_bytes);
    return true;
}

// Use an allowlisted native token-grid/row kernel to cover the whole window.
// This is an allowlist, not a grid rewrite of arbitrary by-value launches. Unknown layouts stay token-inner.
bool ds41_stateless_verify_step(const vmplan::TokenPlan& plan, const RankState& s, uint32_t li, size_t si,
                                uint32_t M, BatchDispatch& d, bool micro, bool fast) {
    const auto& tag = plan.launches[li].tag;
    const bool rows = micro && (tag == vmds41::kTagRmsQuant || tag == vmds41::kTagRmsQuantPair ||
                                tag == vmds41::kTagQuantF32);
    const bool native_hc = micro && (tag == vmds41::kTagHcPre ||
        (tag == vmds41::kTagHcPreFused && vjtm::enabled()));
    const bool engram = (M > 6 || ds41_macro_on()) && tag == vmds41::kTagEngram;
    if (!fast && !rows && !native_hc) return false;
    if (tag != vmds41::kTagWoA && tag != vmds41::kTagHcPre && tag != vmds41::kTagHcPost &&
        tag != vmds41::kTagBf16 && tag != vmds41::kTagRouter && tag != vmds41::kTagHcPreFused &&
        tag != vmds41::kTagRmsQuantPair && tag != vmds41::kTagRmsQuant && tag != vmds41::kTagHcSplit &&
        tag != vmds41::kTagRouterLogitsR3K6 && !rows && !engram) return false;
    if (M < 1u || M > vjburst::width || M > s.batch_M || si >= s.standalone.size() || !s.standalone_args ||
        si >= s.standalone_args->size()) return false;
    const auto& sd = s.standalone[si];
    const auto& a = (*s.standalone_args)[si];
    if (sd.launch != li || !sd.kernel_object || sd.bar0_epoch_off != 0xffffffffu ||
        sd.bar0_ar_tiles || sd.bar0_tropical ||
        std::any_of(s.pos_patches.begin(), s.pos_patches.end(), [si](const auto& p) { return p.arg == si; }) ||
        std::any_of(s.handoff_patch.begin(), s.handoff_patch.end(), [si](const auto& p) { return p.args == si; }) ||
        a.size() != sd.kernarg_bytes || a.size() > sizeof d.kernarg) return false;
    if (rows && sd.grid_y == 1) {
        vjmicro::Args args{};
        const char* kernel = nullptr;
        const auto resolve = [&](uint64_t va, uint64_t* base, uint64_t* stride) {
            return va >= s.values && va - s.values < s.values_bytes &&
                   ds41_batch_base(plan, s, li, va, base, stride, "micro row", nullptr);
        };
        if (vmds41::pack_micro_rows(sd.symbol, a.data(), a.size(), sd.wg_x, sd.grid_x, M, resolve, args, kernel)) {
            const bool flat_rms = vjflat::on() && std::strcmp(kernel, vjmicro::kRmsSymbol) == 0 &&
                                  s.ds41_verify_k.count(vjflat::rms) && s.ds41_verify_k.at(vjflat::rms);
            const char* rms_pick = flat_rms ? vjflat::rms : kernel;
            const auto it = s.ds41_verify_k.find(rms_pick);
            if (it != s.ds41_verify_k.end() && it->second) {
                d.kernel_object = it->second;
                // Spread the tiny RMS norm over kRmsWorkgroups WGs per (row, token) (or 32 flat);
                // aux keeps its original single WG.
                const uint32_t rms_wgs = flat_rms ? vjflat::rms_groups :
                                         std::strcmp(kernel, vjmicro::kRmsSymbol) == 0
                                             ? vjmicro::kRmsWorkgroups
                                             : sd.grid_x / sd.wg_x;
                d.grid_x = 256u * rms_wgs;
                d.grid_y = M;
                d.wg_x = 256;
                d.kernarg_bytes = sizeof args;
                std::memcpy(d.kernarg, &args, sizeof args);
                return true;
            }
        }
    }
    if ((!fast && !native_hc) || tag == vmds41::kTagQuantF32) return false;
    d.kernel_object = sd.kernel_object;
    d.grid_x = sd.grid_x; d.grid_y = sd.grid_y; d.wg_x = sd.wg_x;
    d.kernarg_bytes = sd.kernarg_bytes;
    std::memcpy(d.kernarg, a.data(), a.size());
    const auto u32 = [&](size_t off) { uint32_t v; std::memcpy(&v, a.data() + off, 4); return v; };
    const auto set = [&](size_t off, uint32_t v) { std::memcpy(d.kernarg + off, &v, 4); };
    const auto row = [&](size_t off, uint64_t expected, bool optional = false) {
        uint64_t va, bva, bytes;
        std::memcpy(&va, a.data() + off, 8);
        if (!va) return optional;
        if (va < s.values || va - s.values >= s.values_bytes ||
            !ds41_batch_base(plan, s, li, va, &bva, &bytes, "stateless row", nullptr) || bytes != expected)
            return false;
        std::memcpy(d.kernarg + off, &bva, 8);
        return true;
    };
    if (engram) {
        // The preceding gather is promoted independently, on all ranks or none.
        if (sd.symbol != "vj_ds41_engram" || sd.grid_y != 1 || sd.wg_x != 256 || sd.grid_x != 4 * 256 ||
            a.size() != 36 || u32(24) != 1 || !u32(28) || !row(0, 16ull * u32(28)) || !row(8, 20ull * u32(28)))
            return false;
        set(24, M);
        d.grid_x *= M;
    } else if (tag == vmds41::kTagWoA) {
        // Prefer HEAD's weight-once W4 path when installed.
        if (s.ds41_woa_w4_verify_ko && (sd.object == vmds41::kWoAW4Object || sd.object == vmds41::kWoAW4UltraObject ||
                                          sd.object == vmds41::kWoAW4V2Object)) return false;
        // MT=1 and W4 objects already implement one token per blockIdx.z. In particular do NOT use
        // the FP8 persistent 37V decode symbol (it ignores z), or switch reduction order to MT=4.
        if (sd.symbol != vmds41::kWoAW4Symbol && sd.symbol != vmds41::kWoAW4UltraSymbol &&
            sd.symbol != vmds41::kWoAW4V2Symbol &&
            sd.symbol != "_ZN7vjdelta21olora_wo_a_fp8_kernelILi1EEEvPKtPKhPvjjjjjj" &&
            sd.symbol != "_ZN7vjdelta17olora_wo_a_kernelILi1EEEvPKtS2_Pvjjjjjj") return false;
        if (a.size() != 48u || u32(24) != 1u || !row(0, uint64_t(u32(36)) * 2u) ||
            !row(16, uint64_t(u32(40)) * ((u32(44) & vmds41::kFlagOutF32) ? 4u : 2u))) return false;
        set(24, M);
        d.grid_z = M;
    } else if (tag == vmds41::kTagRmsQuantPair || tag == vmds41::kTagRmsQuant) {
        const bool pair = tag == vmds41::kTagRmsQuantPair;
        const auto it = s.ds41_verify_k.find(pair ? "vj_ds41_verify_rms_pair" : "vj_ds41_verify_rms");
        const bool fast_pair = pair && sd.symbol == "vj_ds41_rms_quant_pair_fast";
        if (it == s.ds41_verify_k.end() || !it->second || sd.grid_y != 1u ||
            sd.wg_x != (fast_pair ? 512u : 256u) || sd.grid_x != sd.wg_x * (pair ? 2u : 1u) ||
            a.size() != (pair ? 128u : 64u) ||
            (!fast_pair && sd.symbol != (pair ? "vj_ds41_rms_quant_pair" : "vj_ds41_rms_quant"))) return false;
        for (size_t i = 0; i < a.size(); i += 64u) {
            const uint32_t cols = u32(i + 40), mode = u32(i + 44);
            if (!cols || cols > 8192u || cols % 32u || mode > 2u || !row(i, cols * 4u) ||
                !row(i + 16, cols * 4u, mode == 1u)) return false;
            if (mode != 2u && (!row(i + 24, mode ? cols : cols / 2u) ||
                               !row(i + 32, cols / 32u * (mode ? 4u : 8u)))) return false;
        }
        d.kernel_object = it->second;
        d.wg_x = 256u;
        d.grid_x = pair ? 512u : 256u;
        d.grid_y = M;
    } else if (tag == vmds41::kTagHcPreFused) {
        const bool fast_hc = sd.symbol == "vj_ds41_hc_pre_fast" || sd.symbol == vmds41::kHcPreV2Symbol;
        const size_t tail = fast_hc ? 128u : 120u;
        if ((!fast_hc && sd.symbol != "vj_ds41_hc_pre_fused") || a.size() != tail + 24u ||
            u32(tail) != 1u || sd.wg_x != 256u || sd.grid_y != 1u) return false;
        const uint64_t n = u32(tail + 4u);
        if (!row(0, n * 16u) || !row(32, 16u) || !row(48, 16u) || !row(56, 16u) || !row(64, 64u) ||
            !row(72, n * 4u, true) || !row(80, n * 2u, true) || !row(88, n, true) ||
            !row(96, n / 8u, true) || !row(104, n / 32u * 36u, true)) return false;
        // The streaming verify kernel reads pre_in concurrently with all three outputs.
        const auto it = s.ds41_verify_k.find("vj_ds41_verify_hc_pre");
        const bool grid_ok = fast_hc ? (sd.grid_x == 64u * 256u || sd.grid_x == vmds41::kHcPreFastBlocks * 256u ||
                                        sd.grid_x == vmds41::kHcPreV2Blocks * 256u)
                                     : sd.grid_x == 25u * 256u;
        if (!grid_ok || !s.ds41_verify_arrivals || it == s.ds41_verify_k.end() ||
            !it->second || (u32(tail + 12u) & vmds41::kHcPreSkipMixes)) return false;
        const auto va = [&](size_t off) {
            uint64_t v;
            std::memcpy(&v, d.kernarg + off, sizeof v);
            return v;
        };
        struct HcSpan { uint64_t va; uint64_t bytes; };
        const HcSpan spans[4] = {
            {va(32), 16u * M}, {va(48), 16u * M}, {va(56), 16u * M}, {va(64), 64u * M},
        };
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                const uint64_t a = spans[i].va, b = spans[j].va;
                if (b >= a ? b - a < spans[i].bytes : a - b < spans[j].bytes) return false;
            }
        }
        // The fast scalar ABI inserts a scratch pointer before n/dim/iters/flags/eps.
        if (fast_hc) std::memcpy(d.kernarg + 120, a.data() + tail, 24);
        std::memcpy(d.kernarg + 112, &s.ds41_verify_arrivals, 8);
        d.kernarg_bytes = 144u;
        d.kernel_object = it->second;
        d.grid_x = 25u * 256u;
        d.grid_y = M;
        namespace sp = vjds41split;
        const auto super_stream = s.ds41_verify_k.find(sp::kSuperPre);
        const bool sol = (M > 6 || vmds41::verify_v5_sources_on()) && !((va(40) | va(72)) % 16 || (va(88) | va(104)) % 4);
        const bool super = !sol && hc_super_on() && M >= 5u && super_stream != s.ds41_verify_k.end() && super_stream->second;
        if (M > 6 && !sol) return false;
        const bool pmc = sol && vmds41::verify_pmc_kill_on();
        auto stream = super ? super_stream : s.ds41_verify_k.end();
        bool pmc_v2 = false, pmc_flat = false;
        if (!super) {
            // Standalone attention pre is upstream of QKV, not part of the FFN router.
            const auto moe_pre = M == vjburst::width ? vjmacro::moe_pre12 : vjmacro::moe_pre6;
            if (pmc && (M <= 6 || M == vjburst::width) && (M == 1 || vjmacro::moe_prep_on()) &&
                s.ds41_verify_k.count(moe_pre) && s.ds41_verify_k.at(moe_pre)) {
                stream = s.ds41_verify_k.find(moe_pre);
                pmc_flat = true;
            } else if (pmc && M <= 6u && ds41_verify_macro_fused_on()) {
                const auto it = s.ds41_verify_k.find(vjpmc::pre6_v2);
                if (it != s.ds41_verify_k.end() && it->second) { stream = it; pmc_v2 = true; }
            }
            if (!pmc_v2 && !pmc_flat && pmc && M <= 6u && vjflat::on() && s.ds41_verify_k.count(vjflat::pre6) &&
                s.ds41_verify_k.at(vjflat::pre6)) {
                stream = s.ds41_verify_k.find(vjflat::pre6);
                pmc_flat = true;
            }
            if (!pmc_v2 && !pmc_flat)
                stream = s.ds41_verify_k.find(pmc ? vjpmc::pre(M) :
                    M > 6 ? vjburst::pre : sol ? vjsol::pre : sp::kPreStream);
        }
        if ((M > 6 || hc_fused_on()) && stream != s.ds41_verify_k.end() && stream->second && s.ds41_verify_split_scratch &&
            n == vjds41batch::kDim && u32(tail+8) == vjhcmega::kIters && u32(tail+12) && !(va(0)%16 || va(8)%16 || va(32)%16)) {
            sp::CombinedArgs combined{};
            auto& h = combined.hc;
            static_assert(offsetof(sp::HcArgs,status) == 112);
            std::memcpy(&h,d.kernarg,112); // identical first fourteen operands
            std::memcpy(&h.hc_eps,d.kernarg+136,4);
            std::memcpy(&h.norm_eps,d.kernarg+140,4);
            h.flags = u32(tail+12);
            h.M = M;
            h.scratch = s.ds41_verify_split_scratch;
            combined.arrivals = s.ds41_verify_arrivals;
            d.kernel_object = stream->second;
            if (super) d.grid_x = sp::kSuperBlocks * sp::kHcThreads;
            else if (pmc) {
                if (pmc_v2) {
                    d.grid_x = vjpmc::v2_blocks(M) * sp::kHcThreads;
                    d.grid_y = 1u;
                } else if (pmc_flat) {
                    d.grid_x = vjflat::hc_blocks * sp::kHcThreads;
                    d.grid_y = vjflat::hc_grid_y(M);
                } else {
                    d.grid_x = (M <= 6u ? sp::kPmcBlocks : sp::kSuperBlocks) * sp::kHcThreads;
                    if (M <= 6u) d.grid_y = sp::pmc_grid_y(M);
                }
            }
            d.kernarg_bytes = sizeof combined;
            std::memcpy(d.kernarg,&combined,sizeof combined);
        }
    } else if (tag == vmds41::kTagRouterLogitsR3K6) {
        const auto it = s.ds41_verify_k.find("vj_ds41_verify_router_r3k6");
        if (it == s.ds41_verify_k.end() || !it->second || !s.ds41_verify_arrivals ||
            sd.symbol != "vj_ds41_router_logits_r3k6" || sd.grid_y != 1u || sd.wg_x != 256u ||
            a.size() != sizeof(vjds41spec::RouterLogitsR3K6Args) ||
            !row(0, uint64_t(u32(32)) * 4u) || !row(16, uint64_t(u32(36)) * 4u) ||
            !row(56, 24u) || !row(64, 24u)) return false;
        // No cross-launch overlap: reuse the self-resetting arrival array. k_eff is
        // write-only scratch, disjoint from the counters and the scalar decode path.
        // A short verify must not leave k_eff in a later wide pass's counters.
        const uint64_t keff = s.ds41_verify_arrivals + (s.hybrid_verify_rows > 6 || M > 6 ? 64u : 32u);
        std::memcpy(d.kernarg + 72, &keff, 8);
        std::memcpy(d.kernarg + 80, &s.ds41_verify_arrivals, 8);
        d.kernel_object = it->second;
        d.grid_y = M;
    } else if (tag == vmds41::kTagHcSplit) {
        if (sd.symbol != "vj_ds41_hc_split_sinkhorn" || a.size() != 60u || u32(48) != 1u ||
            !row(0, 96u) || !row(24, 16u) || !row(32, 16u) || !row(40, 64u)) return false;
        set(48, M);  // all rows fit in the original wave
    } else if (tag == vmds41::kTagHcPre) {
        if (sd.symbol != "vj_ds41_hc_pre" || a.size() != 32u || u32(24) != 1u ||
            !row(0, uint64_t(u32(28)) * 16u) || !row(8, 16u) || !row(16, uint64_t(u32(28)) * 4u)) return false;
        set(24, M);
        d.grid_y = M;
    } else if (tag == vmds41::kTagHcPost) {
        if (sd.symbol != "vj_ds41_hc_post" || a.size() != 48u || u32(40) != 1u ||
            !row(0, uint64_t(u32(44)) * 4u) || !row(8, uint64_t(u32(44)) * 16u) ||
            !row(16, 16u) || !row(24, 64u) || !row(32, uint64_t(u32(44)) * 16u)) return false;
        set(40, M);
        d.grid_y = M;
    } else if (tag == vmds41::kTagBf16) {
        if (sd.symbol != "vj_ds41_f32_to_bf16" || a.size() != 20u) return false;
        const uint32_t n = u32(16);
        if (!n || n > UINT32_MAX / M || !row(0, uint64_t(n) * 4u) || !row(8, uint64_t(n) * 2u)) return false;
        set(16, M * n);
        const uint32_t total = M * n;
        d.grid_x = (total / 256u + (total % 256u != 0u)) * sd.wg_x;
    } else {
        const bool dpp3 = sd.symbol == "vj_ds41_router_top3_kernel";
        const bool dpp6 = sd.symbol == "vj_ds41_router_top6_kernel";
        const bool dpp136 = sd.symbol == "vj_ds41_router_top6_136_kernel";
        // DPP variants have a fixed expert width; the general wave64 variants carry it in their ABI.
        const bool dpp = dpp3 || dpp6 || dpp136;
        if (a.size() != (dpp ? 48u : 76u) || (!dpp && sd.symbol.rfind("vj_router_sqrtsf_topp_", 0) != 0))
            return false;
        const size_t n_off = dpp ? 32u : 40u;
        const uint32_t experts = dpp3 ? 128u : dpp6 ? 384u : dpp136 ? 136u : u32(44);
        const uint64_t bytes = uint64_t(u32(dpp ? 36u : 52u)) * 4u;
        if (u32(n_off) != 1u || !row(0, uint64_t(experts) * 4u) || !row(16, bytes) || !row(24, bytes)) return false;
        if (!dpp) {
            uint64_t keff;
            std::memcpy(&keff, a.data() + 32, 8);
            if (keff >= s.values && keff - s.values < s.values_bytes && !row(32, 4u)) return false;
        }
        set(n_off, M);
        d.grid_x = vmds41::router_workgroups(sd.symbol, M) * sd.wg_x;
    }
    return true;
}

bool ds41_write_patch(uint8_t* args, size_t size, const RankState::Ds41PosPatch& pp, uint32_t pos) {
    if (pp.kind > 4 || pp.offset > size || size - pp.offset < (pp.kind == 3 ? 8u : 4u)) return false;
    if ((pp.kind == 1 || pp.kind == 3) && !pp.div) return false;
    if (pp.kind == 3) {
        const uint64_t row = pos / pp.div;
        if (row && pp.stride > (UINT64_MAX - pp.base) / row) return false;
        const uint64_t v = pp.base + row * pp.stride;
        std::memcpy(args + pp.offset, &v, sizeof v);
        return true;
    }
    const uint32_t v = pp.kind == 4 ? pos + pp.div : pp.kind == 0 ? pos : pp.kind == 2 ? pos + 1u - pp.div : (pos + 1u) / pp.div;
    std::memcpy(args + pp.offset, &v, sizeof v);
    return true;
}

uint32_t ds41_next_epoch(uint32_t& epoch) {
    return ds41wire::next(epoch);
}

struct Ds41PruneArgs {
    uint32_t flags, kmin, cap;
    float wmin;
};
Ds41PruneArgs ds41_prune_args(Ds41VerifyPass* pass, uint32_t M, int32_t layer, uint32_t layers,
                              uint32_t experts, uint32_t topk) {
    if (M > 6) return {}; // wide bursts always retain the complete ordered top six
    const vjcoprune::Config cp = pass ? pass->cp : vjcoprune::Config{};
    // AcceptMoE (VJ_DS41_ACCEPTMOE=1): token 0 keeps its full top-k (k_min = topk for pos 0) and m >= 1
    // self-size by commitment-weighted residual demand entropy. beta travels in coprune_wmin.
    if (pass && cp.acceptmoe && M >= 2u && topk)
        return {vjcoprune::kFlagAcceptMoe, topk, 0u, cp.acceptmoe_beta};
    const auto route = dg::routing(cp, pass && pass->adaptive, M, layer, layers, experts, topk);
    if (pass && route.flags && (route.cap || cp.w_min > 0.0f)) pass->pruned = true;
    return {route.flags, cp.k_min, route.cap, cp.w_min};
}

template <class Args>
void ds41_set_prune(Args& args, const Ds41PruneArgs& p) {
    args.coprune_flags = p.flags;
    args.coprune_kmin = p.kmin;
    args.coprune_max_unique = p.cap;
    args.coprune_wmin = p.wmin;
}

void ds41_apply_patch(const Ds41VerifyTemplateCache::Patch& p, std::vector<BatchDispatch>& ds, size_t base,
                      const vmplan::TokenPlan& plan, RankState& s, uint32_t M, uint32_t pos0,
                      Ds41VerifyPass* pass) {
    using Patch = Ds41VerifyTemplateCache::Patch;
    auto& d = ds[base + p.packet];
    switch (p.kind) {
    case Patch::Position:
        ds41_write_patch(d.kernarg, d.kernarg_bytes, p.position, pos0 + p.token);
        break;
    case Patch::Bar0:
    case Patch::Handoff: {
        const uint32_t ep = ds41_next_epoch(p.kind == Patch::Bar0 ? s.epoch : s.handoff_epoch);
        std::memcpy(d.kernarg + p.offset, &ep, sizeof ep);
        if (p.mirror_epoch) d.bar0_epoch = ep;
        break;
    }
    case Patch::Bar0Same: {
        // Split publish/consume AR pair: the consume packet shares the epoch issued by the producer's
        // Bar0 patch (applied earlier in this list) without advancing the monotonic stream.
        const uint32_t ep = s.epoch;
        std::memcpy(d.kernarg + p.offset, &ep, sizeof ep);
        if (p.mirror_epoch) d.bar0_epoch = ep;
        break;
    }
    case Patch::TreeRing: {
        // The scalar seed writer adds its own slot offset to this base.
        const uint64_t dst = p.position.base - uint64_t((pos0 + p.token) % p.undo.slots) * p.undo.bytes;
        std::memcpy(d.kernarg + p.offset, &dst, sizeof dst);
        break;
    }
    case Patch::UndoSrc: {
        const uint64_t src = p.undo.live(pos0 + p.token);
        std::memcpy(d.kernarg + 8, &src, sizeof src);
        break;
    }
    case Patch::Coprune: {
        const auto v = ds41_prune_args(pass, M, p.layer, plan.n_layers, p.experts, p.topk);
        constexpr auto gu = offsetof(vjverify::VerifyGuMArgs, coprune_flags);
        // Staged GU (including V5) replays into the prep packet's embedded V3 args.
        static_assert(offsetof(vjverify::v5::GuArgs, gu) == 0);
        static_assert(offsetof(vjverify::VerifyGuMArgs, coprune_wmin) == gu + 12);
        static_assert(offsetof(vjverify::VerifyDownMArgs, coprune_wmin) ==
                      offsetof(vjverify::VerifyDownMArgs, coprune_flags) + 12);
        static_assert(sizeof v == 16);
        std::memcpy(d.kernarg + gu, &v, sizeof v);
        std::memcpy(ds[base + p.down_packet].kernarg + p.offset, &v, sizeof v);
        // AcceptMoE commitment pointer is fixed per rank; patch it into the cached packets (GU offset 136,
        // down commit sits 16 B after the 16 B CoPrune parameter block in both VerifyDownMArgs and downv3::Args).
        const uint64_t cva = (pass && pass->cp.acceptmoe) ? s.ds41_verify_commit_va : 0ull;
        constexpr auto gu_commit = offsetof(vjverify::VerifyGuMArgs, commit);
        std::memcpy(d.kernarg + gu_commit, &cva, sizeof cva);
        std::memcpy(ds[base + p.down_packet].kernarg + p.offset + 16, &cva, sizeof cva);
        break;
    }
    }
}

// Exact write set of ds41_apply_patch / ds41_replay_full, not a sampled
// diff. Include both halves of pointers and both GU and down destinations.
std::vector<kfd::RawWordSet> ds41_verify_mutable_words(
        const std::vector<Ds41VerifyTemplateCache::Patch>& patches, const std::vector<BatchDispatch>& ds) {
    using Patch = Ds41VerifyTemplateCache::Patch;
    std::vector<kfd::RawWordSet> words(ds.size(), kfd::RawWordSet{1});
    const auto add = [&](size_t i, uint32_t off, uint32_t bytes) {
        if (i >= ds.size() || off > ds[i].kernarg_bytes || bytes > ds[i].kernarg_bytes - off) return false;
        for (uint32_t j = 0; j < bytes; j += 4)
            if (!words[i].add(off + j)) return false;
        return true;
    };
    for (const auto& p : patches) {
        switch (p.kind) {
        case Patch::Position:
            if (!add(p.packet, p.position.offset, p.position.kind == 3 ? 8 : 4)) return {};
            break;
        case Patch::Bar0:
        case Patch::Handoff:
        case Patch::Bar0Same:
            if (!add(p.packet, p.offset, 4)) return {};
            break;
        case Patch::TreeRing:
        case Patch::UndoSrc:
            if (!add(p.packet, p.kind == Patch::TreeRing ? p.offset : 8, 8)) return {};
            break;
        case Patch::Coprune:
            if (!add(p.packet, offsetof(vjverify::VerifyGuMArgs, coprune_flags), 16) ||
                !add(p.packet, offsetof(vjverify::VerifyGuMArgs, commit), 8) ||
                !add(p.down_packet, p.offset, 24)) return {};
            break;
        default: return {};
        }
    }
    return words;
}

// Compile common 32-bit writes once after all packet insertions. Keep one
// word per patch in original order (the two epoch streams are stateful).
std::vector<Ds41VerifyTemplateCache::Word> ds41_compile_words(
        const std::vector<Ds41VerifyTemplateCache::Patch>& patches, const std::vector<BatchDispatch>& ds) {
    using Patch = Ds41VerifyTemplateCache::Patch;
    using Word = Ds41VerifyTemplateCache::Word;
    std::vector<Word> words;
    words.reserve(patches.size());
    for (const auto& p : patches) {
        Word w{Word::General, false, 0, 0, p.token};
        const uint32_t off = p.kind == Patch::Position ? p.position.offset : p.offset;
        if (p.packet < ds.size() && p.packet <= UINT32_MAX && off <= UINT16_MAX &&
            off + 4u <= ds[p.packet].kernarg_bytes && off + 4u <= sizeof ds[p.packet].kernarg) {
            w.packet = static_cast<uint32_t>(p.packet);
            w.offset = static_cast<uint16_t>(off);
            if (p.kind == Patch::Bar0 || p.kind == Patch::Handoff) {
                w.op = p.kind == Patch::Bar0 ? Word::Epoch : Word::Handoff;
                w.mirror = p.mirror_epoch;
            } else if (p.kind == Patch::Bar0Same) {
                w.op = Word::EpochSame;
                w.mirror = p.mirror_epoch;
            } else if (p.kind == Patch::Position) {
                switch (p.position.kind) {
                case 0: w.op = Word::AddPosition; break;
                case 2: w.op = Word::AddPosition; w.bias += 1u - p.position.div; break;
                case 4: w.op = Word::AddPosition; w.bias += p.position.div; break;
                }
            }
        }
        words.push_back(w);
    }
    return words;
}

void ds41_replay_full(const std::vector<Ds41VerifyTemplateCache::Word>& words,
                      const std::vector<Ds41VerifyTemplateCache::Patch>& patches, std::vector<BatchDispatch>& ds,
                      const vmplan::TokenPlan& plan, RankState& s, uint32_t M, uint32_t pos0, Ds41VerifyPass* pass) {
    using Word = Ds41VerifyTemplateCache::Word;
    for (size_t i = 0; i < words.size(); ++i) {
        const auto& w = words[i];
        if (w.op == Word::General) {
            ds41_apply_patch(patches[i], ds, 0, plan, s, M, pos0, pass);
            continue;
        }
        const uint32_t v = w.op == Word::AddPosition ? pos0 + w.bias :
                           w.op == Word::EpochSame ? s.epoch :
                           ds41_next_epoch(w.op == Word::Epoch ? s.epoch : s.handoff_epoch);
        auto& d = ds[w.packet];
        std::memcpy(d.kernarg + w.offset, &v, sizeof v);
        if (w.mirror) d.bar0_epoch = v;
    }
}

void ds41_replay_run(const Ds41VerifyTemplateCache::Run& run, const vmplan::TokenPlan& plan,
                     RankState& s, uint32_t M, uint32_t pos0, Ds41VerifyPass* pass,
                     std::vector<BatchDispatch>& ds,
                     std::vector<Ds41VerifyTemplateCache::Patch>* translated) {
    using Patch = Ds41VerifyTemplateCache::Patch;
    const size_t base = ds.size();
    if (translated)
        for (auto p : run.patches) {
            p.packet += base;
            if (p.kind == Patch::Coprune) p.down_packet += base;
            translated->push_back(p);
        }
    ds.insert(ds.end(), run.packets.begin(), run.packets.end());
    for (const auto& p : run.patches) ds41_apply_patch(p, ds, base, plan, s, M, pos0, pass);
}

Ds41VerifyTemplateCache::Key ds41_template_key(const vmplan::TokenPlan& plan, const RankState& s,
                                                uint32_t M, uint32_t pos0, uint32_t op_end, bool fast,
                                                bool batch_boundary, bool batch_router, bool ar_post_split,
                                                bool batch_attn, bool batch_attn_long, bool router_v2, bool router_v3,
                                                bool router_onepass, bool qkv_dual, bool down_v3, bool head_batch,
                                                bool macro_gu, bool fold_long, uint64_t tree_anc, uint32_t moe_live_rows, bool fitq_prune) {
    // Keep the short one-dispatch path, and key the long opt-in separately from serial fallback.
    const bool short_attn = batch_attn && M <= vjds41verifyattn::kSlots && pos0 <= vjds41verifyattn::kSlots - M;
    const bool skip_idx_short = ds41_skip_idx_short_allowed(ds41_skip_idx_short_on(), pos0, M, tree_anc != 0u, batch_attn);
    Ds41VerifyTemplateCache::Key key{&plan, M, op_end, fast, batch_boundary, batch_router, ar_post_split,
                                     batch_attn, short_attn, batch_attn_long, router_v2, router_v3, router_onepass, qkv_dual,
                                     vmds41::verify_gu_compact_on(), vmds41::verify_gu_v6_on(),
                                     vmds41::verify_gu_v5_on(), vmds41::verify_gu_v4_on(),
                                     vmds41::verify_gu_woa_v3_on(), vmds41::verify_woa_csa_v2_on(),
                                     down_v3, down_v3 && vmds41::verify_down_v4_on(),
                                     vmds41::verify_ar_from_env().version, head_batch,
                                     vmds41::verify_micro_batch_on(), hc_fused_on(), idx_batch_on(),
                                     verify_template_cache_on(), hc_super_on(), vmds41::verify_v5_sources_on(),
                                     ds41_verify_zero_host_on(), ds41_macro_on(), macro_gu, vmds41::verify_pmc_kill_on(),
                                     skip_idx_short, {}, {}};
    key.wob_moe_fuse = vjwmo::enabled();
    key.ar_v6 = vjwar6::env_on();
    key.ar_v7 = vjwar7::env_on();
    key.mega_fuse = vjmega::env_on();
    key.dense_trunk_fused = vjdt::env_on();
    key.head_shortlist = vmds41::lmhead_shortlist_fast_on();
    key.ttft_zero_copy = ds41_verify_env_on("VJ_DS41_TTFT_ZERO_COPY");
    key.restore_coalesce = ds41_verify_env_on("VJ_DS41_RESTORE_COALESCE");
    key.deep_prefetch = ds41_engram_deep_prefetch_on();
    key.phrase_slots = ds41_verify_env_on("VJ_DS41_MTP_PHRASE_SLOTS");
    key.multislot_batch = ds41_multislot_batch_opt_enabled();
    key.tree_anc = tree_anc;
    key.fitq_prune = fitq_prune;
    key.fitq_g37 = M == fitq_verify::max_m && vmds41::fitq_gu_m12_g37_on();
    key.fitq_shared = vmds41::fitq_shared_fused_on();
    key.moe_live_rows = moe_live_rows;
    key.tile_fuse = M >= 2 && M <= 6 && ds41_verify_dense_tile_fuse_on();
    key.compact_seed = M <= vjburst::width && ds41_verify_env_on("VJ_DS41_VERIFY_COMPACT_SEED");
    key.trunk_mega = M >= 2 && M <= 12 && vjtm::enabled();
    key.trunk_mega_no_pre = key.trunk_mega && vjtm::no_pre();
    key.ar_opt = M <= vjds41split::kArV5MaxM && ds41_verify_ar_opt_on();
    key.bar0_int8 = M <= vjds41split::kArV5MaxM && ds41_verify_bar0_int8_on();
    key.combine_rq = key.ar_opt && !key.bar0_int8 && M <= 6 && ds41_verify_env_on("VJ_DS41_VERIFY_COMBINE_RQ_FUSE");
    key.combine_v5 = M <= vjds41split::kArV5MaxM && (ds41_verify_env_on("VJ_DS41_VERIFY_COMBINE_V5") || key.ar_opt);
    // Spin-free static collapse only: the ticket-chained dense-fx path is fenced off.
    key.collapse = false;
    key.macro_fused = ds41_verify_macro_fused_on();
    key.moe_prep = vjmacro::moe_prep_on();
    key.mla_fused = vjmacro::mla_decode_fused_on();
    key.ultra = vjultra::active(M);
    key.short_verify = M <= 2 && vjultra::short_on();
    key.m2_sol = M == 2 && vjultra::m2_sol_on();
    key.m6_turbo = ds41_m6_turbo(M);
    key.moe_ep3 = vmds41::moe_ep3_on();  // VJ_DS41_MOE_EP3=1: EP3 MoE verify packet layout
    key.router_tiled = router_onepass && ds41_router_tiled(M);
    key.fold_bits = vjsm::fold_bits() & 59u;
    key.router_groups = router_onepass && ds41_verify_env_on("VJ_DS41_FUSE_ROUTER_GROUPS") && (key.fold_bits & 8u);
    {
        const char* ov = std::getenv("VJ_DS41_BAR0_AR_OVERLAP");
        key.bar0_ar_overlap = ov && !std::strcmp(ov, "1");
    }
    ds41_bind_template_rank(key, s, pos0, op_end, fold_long);
    return key;
}

void ds41_bind_template_rank(Ds41VerifyTemplateCache::Key& key, const RankState& s,
                             uint32_t pos0, uint32_t op_end, bool fold_long) {
    const uint32_t M = key.M;
    key.op_end = op_end;
    key.fitq_g37_generation = key.fitq_g37 ? s.ds41_g37_generation : UINT64_MAX;
    key.score_end = vjidx::score_bucket_end(pos0);
    key.batch_engram = ds41_batch_engram_on() && s.ds41_verify_k.count(engram_gather::kBatchSymbol);
    key.csa_regime.clear();
    key.csa_regime.reserve(s.grid_patches.size() + 2);
    key.undo_shape.clear();
    key.undo_shape.reserve(s.ds41_undo.size());
    const auto mask = [&](uint32_t cut) {
        return ds41cache::cut_mask(fold_long && cut == vjds41verifyattn::kSlots ? cut : pos0, M, cut);
    };
    for (const auto& gp : s.grid_patches) key.csa_regime.push_back(mask(gp.pos_cut));
    // M-shared attention hard-limits the entire window to 512 positions.
    const bool mshared = key.batch_attn && vmds41::verify_csa_m_shared_on() && pos0 <= 512u - M;
    key.csa_regime.push_back(static_cast<uint8_t>(mshared));
    const bool csa_v2 = key.batch_attn && key.woa_csa_v2 && pos0 <= 512u - M;
    key.csa_regime.push_back(static_cast<uint8_t>(csa_v2));
    for (const auto& [li, w] : s.ds41_undo) key.undo_shape.push_back(mask(w.slots));
}

Ds41VerifyTemplateCache::Entry& ds41_template_entry(std::list<Ds41VerifyTemplateCache::Entry>& entries,
                                                      const vmplan::TokenPlan& plan, const RankState& s,
                                                      uint32_t M, uint32_t pos0, uint32_t op_end, bool fast,
                                                      bool batch_boundary, bool batch_router, bool ar_post_split,
                                                      bool batch_attn, bool batch_attn_long, bool router_v2, bool router_v3,
                                                      bool router_onepass, bool qkv_dual, bool down_v3, bool head_batch, bool macro_gu,
                                                      uint64_t tree_anc, uint32_t moe_live_rows, bool fitq_prune) {
    auto key = ds41_template_key(plan, s, M, pos0, op_end, fast, batch_boundary, batch_router, ar_post_split,
                                 batch_attn, batch_attn_long, router_v2, router_v3, router_onepass, qkv_dual, down_v3, head_batch, macro_gu,
                                 /*fold_long=*/false, tree_anc, moe_live_rows, fitq_prune);
    const bool lru = key.template_cache;
    if (auto* entry = ds41cache::find(entries, key, [](const auto& e) -> const auto& { return e.key; }, lru))
        return *entry;
    return ds41cache::insert_bucketed(entries, Ds41VerifyTemplateCache::Entry{std::move(key), {}}, lru,
                                      [](const Ds41VerifyTemplateCache::Entry& e) { return e.key.M; });
}

Ds41VerifyTemplateCache::FullEntry* ds41_full_find(Ds41VerifyTemplateCache& cache,
                                                   const std::vector<Ds41VerifyTemplateCache::Key>& keys) {
    return ds41cache::find(cache.full, keys, [](const auto& e) -> const auto& { return e.keys; },
                           !keys.empty() && keys.front().template_cache);
}

// VJ_DS41_VERIFY_TABLE_REBIND=1: a table that differs from the wanted key only in its 256-position block is moved to the new
// block instead of being built again. Inside one key the block sets nothing but grid_x of the batched index-score packets.
// Every score packet of every rank must first reproduce its present grid from the plan; otherwise nothing is written and the
// caller builds a fresh table. The certificate is dropped, so the submit path re-checks the table and rewrites its packets.
Ds41VerifyTemplateCache::FullEntry* ds41_full_rebind(Ds41VerifyTemplateCache& cache,
                                                     const std::vector<Ds41VerifyTemplateCache::Key>& keys,
                                                     const std::vector<RankState>& st) {
    if (keys.empty() || keys.size() != st.size() || !keys.front().template_cache || keys.front().tree_anc) return nullptr;
    const uint32_t M = keys.front().M, end = keys.front().score_end;
    if (M < 2u || M > 6u) return nullptr;
    for (auto it = cache.full.rbegin(); it != cache.full.rend(); ++it) {
        auto& fe = *it;
        if (!fe.valid || fe.keys.size() != keys.size() || fe.packets.size() != keys.size()) continue;
        const uint32_t was = fe.keys.front().score_end;
        bool same = true;
        for (size_t t = 0; t < keys.size() && same; ++t) {
            auto k = fe.keys[t];
            same = k.score_end == was && keys[t].score_end == end;
            k.score_end = end;
            same = same && k == keys[t];
        }
        if (!same) continue;
        std::vector<std::pair<BatchDispatch*, uint32_t>> writes;
        bool ok = true;
        for (size_t t = 0; t < st.size() && ok; ++t) {
            const auto& s = st[t];
            std::vector<uint64_t> batched, scalar;
            std::vector<std::pair<uint32_t, uint32_t>> sites; // capacity grid, ratio, in plan order
            for (size_t si = 0; si < s.standalone.size(); ++si) {
                const auto& sd = s.standalone[si];
                if (vjidx::classify(sd.symbol) != vjidx::Score) continue;
                uint32_t ratio = 0;
                for (const auto& p : s.pos_patches) if (p.arg == si && p.kind == 1 && p.offset == 32) ratio = p.div;
                sites.push_back({sd.grid_x, ratio});
                scalar.push_back(sd.kernel_object);
                for (const bool undo : {false, true}) {
                    const auto ko = s.ds41_verify_k.find(vjidx::batched_symbol(vjidx::Score, undo, vjidx::ikey_mx4(sd.symbol)));
                    if (ko != s.ds41_verify_k.end() && ko->second) batched.push_back(ko->second);
                }
            }
            size_t n = 0;
            for (auto& d : fe.packets[t]) {
                if (std::find(scalar.begin(), scalar.end(), d.kernel_object) != scalar.end()) { ok = false; break; }
                if (std::find(batched.begin(), batched.end(), d.kernel_object) == batched.end()) continue;
                if (n >= sites.size() || !sites[n].second ||
                    d.grid_x != vjidx::score_grid(sites[n].first, was, M, sites[n].second)) { ok = false; break; }
                writes.push_back({&d, vjidx::score_grid(sites[n].first, end, M, sites[n].second)});
                ++n;
            }
            // Either every site was emitted, or the short-position plan left all of them out.
            if (n != sites.size() && !(n == 0 && keys[t].skip_idx_short)) ok = false;
        }
        if (!ok) return nullptr;
        for (auto& [d, gx] : writes) d->grid_x = gx;
        for (auto& k : fe.keys) k.score_end = end;
        fe.replay.reset();
        cache.full.splice(cache.full.end(), cache.full, std::next(it).base());
        return &cache.full.back();
    }
    return nullptr;
}

Ds41VerifyTemplateCache::FullEntry& ds41_full_entry(Ds41VerifyTemplateCache& cache,
                                                    std::vector<Ds41VerifyTemplateCache::Key> keys) {
    if (auto* e = ds41_full_find(cache, keys)) return *e;
    const bool lru = !keys.empty() && keys.front().template_cache;
    Ds41VerifyTemplateCache::FullEntry fe;
    fe.keys = std::move(keys);
    return ds41cache::insert_bucketed(cache.full, std::move(fe), lru,
                                      [](const Ds41VerifyTemplateCache::FullEntry& e) {
                                          return e.keys.empty() ? 0u : e.keys.front().M;
                                      });
}
// Allowlist only row-dependent pointer fields. Packed word indices follow the
// corresponding pack_* in vm_ds41_dispatch.cpp (not a pointer-prefix heuristic).
// Weight, mailbox, scalar and persistent KV fields never enter either row map.
template<class Launch, class Visit>
static bool token_fields(const Launch& l, size_t bytes, Visit visit) {
    using namespace vmds41;
    using namespace vjds41spec;
    const auto& t = l.tag;
    const auto words = [&](std::initializer_list<size_t> indices) {
        for (auto i : indices) if (!visit(i * sizeof(uint64_t))) return false;
        return true;
    };
    const auto rope = [&](size_t base) {
        for (size_t i = 0; i < kRopeMultiMax; ++i)
            if (!visit(base + offsetof(RopeMultiArgs, x) + i * sizeof(uint64_t))) return false;
        return true;
    };
    // Stateful layouts: persistent fields are bound separately below.
    if (t == kTagCsaRopeRingFused) return rope(offsetof(RopeRingFusedArgs, rope));
    if (t == kTagAttnChain) return words({2,3,4}) && rope(offsetof(AttnChainArgs, ring));
    if (t == kTagRingWrite || t == kTagRingFuse) return words({0}); // src
    if (t == kTagCsaPool) return words({0,1,4}); // value, gate, lat
    if (t == kTagCsaScore) return words({0,2,3}); // iq, iw, score
    if (t == kTagCsaScoreSelect) return words({0,2,3,4,5,6}); // also sel, mask, raw iq
    if (t == kTagCsaAttn) return visit(offsetof(MlaLatentArgs, qh)) && visit(offsetof(MlaLatentArgs, sel)) &&
        visit(offsetof(MlaLatentArgs, oq)) && visit(offsetof(MlaLatentArgs, os));
    if (t == kTagCsaFp4) return words({0,1}); // src, value or position-patched dst
    if (t == "kv_comp_fused") return visit(offsetof(vjkvcomp::Args, x)) && visit(offsetof(vjkvcomp::Args, xs));
    if (t == kTagCsaIndexFront) {
        using A = vjds41tail::IdxFrontArgs;
        return bytes == sizeof(A) && visit(offsetof(A, x_qb)) && visit(offsetof(A, xs_qb)) &&
            visit(offsetof(A, y_qb)) && visit(offsetof(A, x_hid)) && visit(offsetof(A, xs_hid)) &&
            visit(offsetof(A, y_proj)) && visit(offsetof(A, y_ckv)) && visit(offsetof(A, y_cgate));
    }
    if (t == kTagCsaIndexTail) {
        using A = vjds41tail::IdxTailArgs;
        return visit(offsetof(A, cv)) && visit(offsetof(A, cg)) && visit(offsetof(A, lat)) &&
            visit(offsetof(A, clq)) && visit(offsetof(A, cls)) && visit(offsetof(A, ik)) &&
            visit(offsetof(A, ikn)) && visit(offsetof(A, iq)) && visit(offsetof(A, iw)) &&
            visit(offsetof(A, iqf)) && visit(offsetof(A, score)) && visit(offsetof(A, sel)) && visit(offsetof(A, cand_mask));
    }
    // KV-stateless scalar layouts.
    if (t == kTagCsaRopeFused) return rope(0);
    if (t == kTagCsaRope || t == kTagHead || t == kTagHeadScreen) return words({0});
    if (t == kTagCsaSelect || t == kTagCandSelect || t == kTagHcPre || t == kTagEngram ||
        t == "mtp_main_tap" || t == "mtp_head_collapse") return words({0,1,2});
    if (t == "mtp_seed_quant") return bytes == sizeof(vjdsparkstraight::QuantArgs) && words({0,1,2});
    if (t == "mtp_main_proj" || t == "mtp_main_kv") return bytes == sizeof(vjdsparkstraight::DenseArgs) && words({2,3,4});
    if (t == "mtp_seed_norm") return bytes == sizeof(vjdsparkstraight::NormArgs) && words({0,2,3,4});
    if (t == kTagCandApply || t == kTagBf16 || t == kTagEngramGather) return words({0,1});
    if (t == kTagHcSplit) return words({0,3,4,5});
    if (t == kTagHcPost) return words({0,1,2,3,4});
    if (t == kTagHcPreFused) return words({0,4,6,7,8,9,10,11,12,13});
    if (t == kTagHcPostArFused) return words({0,10,11,12,13,14});
    // The two boundary ABIs are both 256 bytes. Use the same discriminator as the packer.
    if (t == kTagHcAttnBoundaryFused && l.attrs.count("k7") && l.attrs.at("k7") > 0.5) {
        using A = K7AttnBoundaryArgs;
        return bytes == sizeof(A) && visit(offsetof(A, eaq)) && visit(offsetof(A, eas)) &&
            visit(offsetof(A, easum)) && visit(offsetof(A, idx)) && visit(offsetof(A, w)) &&
            visit(offsetof(A, ar_out)) && visit(offsetof(A, hc)) && visit(offsetof(A, post)) &&
            visit(offsetof(A, comb)) && visit(offsetof(A, pre_in)) && visit(offsetof(A, pre_out)) &&
            visit(offsetof(A, post_out)) && visit(offsetof(A, comb_out)) && visit(offsetof(A, yq8)) && visit(offsetof(A, yq8s));
    }
    if (t == kTagHcBoundaryFused || t == kTagHcAttnBoundaryFused) {
        using A = HcBoundaryArgs;
        // raw_mega appends a fixed projection table VA and padding.
        return (bytes == sizeof(A) || bytes == sizeof(A) + 16) && visit(offsetof(A, partial)) &&
            visit(offsetof(A, ar_post)) && visit(offsetof(A, ar_comb)) && visit(offsetof(A, hc)) &&
            visit(offsetof(A, pre_in)) && visit(offsetof(A, pre_out)) && visit(offsetof(A, post_out)) &&
            visit(offsetof(A, comb_out)) && visit(offsetof(A, y)) && visit(offsetof(A, ybf16)) &&
            visit(offsetof(A, yq8)) && visit(offsetof(A, yq8s)) && visit(offsetof(A, yq1));
    }
    if (t == kTagWoA || t == kTagRouterLogits) return words({0,2});
    if (t == kTagTrunkGemv) return words({2,3,4});
    if (t == kTagTrunkGemvDual) return words({4,5,6,7});
    if (t == kTagRmsQuant || t == kTagQuantF32) return words({0,2,3,4});
    if (t == kTagRmsQuantPair) return words({0,2,3,4,8,10,11,12});
    if (t == kTagRouter) return words({0,2,3}) && (bytes == 48 || words({4}));
    if (t == kTagRouterGemv) return words({0,3,4});
    if (t == kTagRouterFused) return words({0,4,5,6,7});
    if (t == kTagRouterSuper || t == kTagRouterOnepass) return words({0,2,4,5});
    if (t == kTagRouterLogitsR3K6 || t == kTagRouterLogits136Ultra)
        return words({0,2}) && visit(offsetof(RouterLogitsR3K6Args, ids)) &&
            visit(offsetof(RouterLogitsR3K6Args, wt)) && visit(offsetof(RouterLogitsR3K6Args, k_eff));
    if (t == kTagK7Quant) return words({0,1,2,3});
    if (t == kTagK7Gu) return bytes == sizeof(K7GuFusedArgs) ? words({5,6,7,8,9}) :
        bytes == sizeof(K7GuArgs) && words({5,6,7,8,9,10,11}); // x/quant, idx, eaq/eas/easum
    if (t == kTagK7Q2) return bytes == sizeof(K7Q2Args) && words({5,6,7,8,9,10,11,12,13});
    if (t == kTagK7Down) {
        using A = K7DownArgs;
        return bytes == sizeof(A) && visit(offsetof(A, eaq)) && visit(offsetof(A, eas)) &&
            visit(offsetof(A, easum)) && visit(offsetof(A, idx)) && visit(offsetof(A, w)) &&
            visit(offsetof(A, ar) + offsetof(ArTileDesc, partial)) && visit(offsetof(A, ar) + offsetof(ArTileDesc, out)) &&
            visit(offsetof(A, hc)) && visit(offsetof(A, post)) && visit(offsetof(A, comb));
    }
    if (t == kTagFitq) {
        const auto it = l.attrs.find("fitq_stage");
        if (it == l.attrs.end()) return false;
        const auto stage = it->second;
        if (stage == 0) return words({0}); // activation input
        if (stage == 3 || stage == 4 || stage == 6 || stage == kFitqScalarBridgeStage) return true; // fixed scratch
        if (stage == 1 || stage == 2 || stage == 5 || stage == kFitqGuStage || stage == kFitqDownH128Stage ||
            stage == kFitqRawGuStage || stage == kFitqRawDownStage || stage == kFitqRawDownH128Stage)
            return visit(offsetof(fitq_hdr::RoutedArgs, ids)) && (stage != kFitqRawGuStage || words({2}));
    }
    return false; // including unknown read-only descriptors without an undo entry
}

// Verify and prefill clone per-token dispatches instead of using patch_positions().
void ds41_select_csa_ultra(const RankState& s, const RankState::StandaloneDispatch& sd, uint32_t pos,
                           uint64_t& ko, uint32_t& gx) {
    if (sd.csa_ultra_patch >= s.grid_patches.size()) return;
    const auto& gp = s.grid_patches[sd.csa_ultra_patch];
    ko = gp.kernel_at(pos);
    gx = gp.grid_at(pos);
}
bool ds41_single_token_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t launch_li, size_t sa_idx,
                            uint32_t token_m, uint32_t pos, std::vector<vmling::VerifyStep>* out, std::string* why,
                            bool probe, uint32_t sid, uint32_t score_slack) {
    const auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (launch_li >= plan.launches.size() || sa_idx >= s.standalone.size())
        return fail("ds41 verify: launch index out of range");
    const auto& l = plan.launches[launch_li];
    const auto& sd = s.standalone[sa_idx];
    if (sd.launch != launch_li) return fail("ds41 verify: standalone dispatch does not match its launch");
    if ((l.tag == vmds41::kTagK7Gu || l.tag == vmds41::kTagK7Down) && !l.attrs.count("fitq_signed"))
        return fail("ds41 verify: internal k7 launch reached the single-token expander");
    if (!s.standalone_args || sa_idx >= s.standalone_args->size()) return fail("ds41 verify: missing host args");
    const auto& tmpl = (*s.standalone_args)[sa_idx];
    if (tmpl.size() != sd.kernarg_bytes) return fail("ds41 verify: kernarg size mismatch");
    std::vector<uint8_t> args(tmpl.begin(), tmpl.end());
    if (l.tag == vmds41::kTagDualQkvRms) {
        // Never batch the grid along Y or rebase the arrival words. Each token
        // is an ordered, barriered dispatch; the previous launch reset both.
        vjds41trunk_b::DualQkvRmsArgs a{};
        if (args.size() != sizeof(a) || sd.wg_x != 256u || sd.grid_y != 1u || token_m >= s.batch_M)
            return fail("ds41 verify: invalid dual QKV RMS dispatch");
        std::memcpy(&a, args.data(), sizeof a);
        for (auto* p : {&a.gemv.x, &a.gemv.xs, &a.gemv.y_a, &a.gemv.y_b, &a.qn, &a.kvn, &a.qq, &a.qs}) {
            if (!*p && a.q_mode == vmds41::kRmsF32Only && (p == &a.qq || p == &a.qs)) continue;
            if (!ds41_value_row(s, launch_li, *p, token_m, p))
                return fail("ds41 verify: cannot rebase dual QKV RMS value");
        }
        std::memcpy(args.data(), &a, sizeof a);
    } else {
        bool field_error = false;
        const auto relocate = [&](size_t off) {
            if (off > args.size() || args.size() - off < sizeof(uint64_t)) return false;
            uint64_t p = 0, np = 0;
            std::memcpy(&p, args.data() + off, 8);
            if (p >= s.values && p - s.values < s.values_bytes) {
                if (!ds41_value_row(s, launch_li, p, token_m, &np)) {
                    field_error = true;
                    return fail("ds41 verify: unbound value in launch " + std::to_string(launch_li) +
                                " (" + l.tag + ") at kernarg byte " + std::to_string(off));
                }
            } else if (const auto it = s.ds41_tok_state.find(p); it != s.ds41_tok_state.end()) {
                const auto va = s.ds41_tok_state_va.find(p);
                if (va == s.ds41_tok_state_va.end() || token_m >= s.batch_M) {
                    field_error = true;
                    return fail("ds41 verify: missing selection/mask rows");
                }
                np = va->second + token_m * it->second.second;
            } else return true;
            std::memcpy(args.data() + off, &np, 8);
            return true;
        };
        if (!token_fields(l, args.size(), relocate)) {
            if (field_error) return false;
            return fail("unsupported DS41 row layout: " + l.tag);
        }
    }
    // Relocate the typed host payload before append_steps chooses inline or wide storage.
    // Scratch (including RMS arrivals, score/selection rows and peer mailboxes) is not KV.
    if (sid != UINT32_MAX) {
        const auto bind = [&](size_t offset, bool optional = false) {
            if (offset > args.size() || args.size() - offset < 8) return false;
            uint64_t base, va;
            std::memcpy(&base, args.data() + offset, 8);
            if (!base && optional) return true;
            if (!ds41slots::kv_address(s, sid, base, 0, 1, va)) return false;
            std::memcpy(args.data() + offset, &va, 8);
            return true;
        };
        bool ok = true;
        using namespace vjds41spec;
        if (l.tag == vmds41::kTagCsaRopeRingFused)
            ok = bind(offsetof(RopeRingFusedArgs, ring_dst));
        else if (l.tag == vmds41::kTagAttnChain)
            ok = bind(offsetof(AttnChainArgs, ring) + offsetof(RopeRingFusedArgs, ring_dst));
        else if (l.tag == vmds41::kTagRingWrite || l.tag == vmds41::kTagRingFuse ||
                 l.tag == vmds41::kTagCsaScore || l.tag == vmds41::kTagCsaScoreSelect)
            ok = bind(8); // pack_ring_{write,fuse}.dst or pack_{raw_}idx_score.ikey
        else if (l.tag == vmds41::kTagCsaPool) ok = bind(24, true); // fourth pointer in pack_pool
        else if (l.tag == "kv_comp_fused") ok = bind(offsetof(vjkvcomp::Args, pool));
        else if (l.tag == vmds41::kTagCsaIndexTail)
            ok = bind(offsetof(vjds41tail::IdxTailArgs, pool), true) && bind(offsetof(vjds41tail::IdxTailArgs, ikey_src));
        else if (l.tag == vmds41::kTagCsaAttn) {
            MlaLatentArgs a{};
            if (args.size() != sizeof a) return fail("invalid slot CSA ABI");
            std::memcpy(&a, args.data(), sizeof a);
            ok = bind(offsetof(MlaLatentArgs, win)) && (!a.pad || bind(offsetof(MlaLatentArgs, cmp)));
        } else if (s.ds41_undo.count(launch_li)) ok = false;
        if (!ok) return fail("unbound slot KV in " + l.tag);
    }
    uint32_t score_ratio = 0;
    for (const auto& pp : s.pos_patches) {
        if (pp.arg != sa_idx) continue;
        if (pp.kind == 1 && pp.offset == 32 && l.tag == vmds41::kTagCsaScore) score_ratio = pp.div;
        if (pp.kind == 3 && sid != UINT32_MAX) {
            uint64_t va;
            if (!pp.div || pp.stride > UINT64_MAX / std::max(1u, pos / pp.div) ||
                pp.offset > args.size() || args.size() - pp.offset < 8 ||
                !ds41slots::kv_address(s, sid, pp.base, uint64_t(pos / pp.div) * pp.stride, pp.stride, va))
                return fail("slot compressed KV row outside allocation");
            std::memcpy(args.data() + pp.offset, &va, 8);
        } else if (!ds41_write_patch(args.data(), args.size(), pp, pos)) {
            return fail("ds41 verify: invalid position patch in " + l.tag);
        }
    }
    bool bar0 = false, tropical = false;
    uint32_t bar0_epoch = 0, bar0_tiles = 0;
    for (const auto& e : s.ar_epoch_mirror_host) {
        if (e.first != sa_idx) continue;
        if (e.second + 4u > args.size()) return fail("ds41 verify: AllReduce epoch offset outside args");
        uint32_t ep = 1u;
        if (!probe) {
            ep = ds41_next_epoch(s.epoch);
            if (!ep) return fail("DS41 verify: BAR0 epoch exhausted");
        }
        std::memcpy(args.data() + e.second, &ep, 4);
        bar0 = true;
        bar0_epoch = ep;
        bar0_tiles = sd.bar0_ar_tiles ? sd.bar0_ar_tiles : 1u;
    }
    // Work-group hand-off / fast LM-head epoch: point the head kernel's grid barrier and its BAR0 tropical
    // argmax mailbox at a fresh, non-zero, strictly increasing epoch on every token and every rank. Without
    // this the head re-used the template epoch 1 for every token of an M-token verify batch.
    // VJ_DS41_HEAD_Q2_SCREEN=1: the stage-2 rescore launch writes token m's exact (id, logit)
    // pair into the batch argmax hand-off slot so the M-token verify preds stay position-major.
    if (l.tag == vmds41::kTagHead && !l.attrs.count("head_q2_screen")) {
        constexpr size_t off = offsetof(vjds41spec::HeadArgs, out_next);
        if (args.size() < off + 8 || !s.batch_toks_va) return fail("ds41 verify: missing head output");
        const uint64_t dst = s.batch_toks_va + token_m * ds41rows::stride(true);
        std::memcpy(args.data() + off, &dst, sizeof dst);
    } else if (l.tag == vmds41::kTagHead) {
        constexpr size_t off = offsetof(vjds41spec::HeadRescoreArgs, out_pairs);
        if (args.size() < off + 8 || !s.batch_toks_va) return fail("ds41 verify: missing rescore output");
        const uint64_t op = s.batch_toks_va + static_cast<uint64_t>(token_m) * 8ull;
        std::memcpy(args.data() + off, &op, sizeof op);
    }
    for (const auto& h : s.handoff_patch) {
        if (h.args != sa_idx) continue;
        if (h.offset + 4u > args.size()) return fail("ds41 verify: hand-off epoch offset outside args");
        uint32_t ep = 1u;
        if (!probe) {
            ep = ds41_next_epoch(s.handoff_epoch);
            if (!ep) return fail("DS41 verify: handoff epoch exhausted");
        }
        std::memcpy(args.data() + h.offset, &ep, 4);
        if (sd.bar0_tropical) {
            bar0 = true;
            tropical = true;
            bar0_epoch = ep;
            bar0_tiles = 1u;
        }
    }
    vmling::VerifyStep st;
    st.kind = vmling::VerifyStep::Kind::Kernel;
    st.kernel_object = sd.kernel_object;
    st.grid_x = score_ratio ? vjidx::score_grid(sd.grid_x, pos, 1 + score_slack, score_ratio) : sd.grid_x;
    ds41_select_csa_ultra(s, sd, pos, st.kernel_object, st.grid_x);
    st.grid_y = sd.grid_y;
    st.wg_x = sd.wg_x;
    st.barrier = true;
    st.system_collective = bar0;
    st.bar0_tropical = tropical;
    st.bar0_tiles = bar0 ? bar0_tiles : 0u;
    st.bar0_epoch = bar0_epoch;
    st.bar0_epoch_stream = tropical ? 1u : 0u;
    st.bar0_va = bar0 ? sd.bar0_va : 0ull;
    st.args = std::move(args);
    out->push_back(std::move(st));
    return true;
}
bool ds41_verify_idx_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t li, size_t si,
                                  uint32_t M, uint32_t pos0, BatchDispatch& d, uint32_t score_slack) {
    if (si >= s.standalone.size() || M > s.batch_M) return false;
    const auto& sd = s.standalone[si];
    const auto op = vjidx::classify(sd.symbol);
    if (op == vjidx::Unknown || sd.launch != li || sd.grid_y != 1 || sd.wg_x != 256) return false;
    const bool inline_undo = M > 6 || ds41_macro_on();
    const char* symbol = vjidx::batched_symbol(op, inline_undo, vjidx::ikey_mx4(sd.symbol));
    if (inline_undo && M <= 4 && op == vjidx::Select) symbol = vjmacro::select;
    const auto ko = s.ds41_verify_k.find(symbol);
    if (ko == s.ds41_verify_k.end() || !ko->second) return false;
    uint32_t ratio = 0;
    uint64_t append = 0;
    for (const auto& p : s.pos_patches) {
        if (p.arg != si) continue;
        if (ratio || !p.div) return false;
        if (op == vjidx::Fp4 && p.kind == 3 && p.offset == 8 && p.stride) append = p.stride;
        else if (op == vjidx::Pool) {
            if (p.kind != 0 || p.offset != 40) return false;
        } else if (op == vjidx::Score || op == vjidx::Select) {
            if (p.kind != 1 || p.offset != (op == vjidx::Score ? 32u : 24u)) return false;
        } else return false;
        ratio = p.div;
    }
    const auto probe = [&](unsigned m, unsigned bytes, uint64_t* ptr, unsigned n, uint32_t* params) {
        std::vector<vmling::VerifyStep> one;
        if (!ds41_single_token_step(plan,s,li,si,m,0,&one,nullptr,true) || one.size()!=1 ||
            one[0].args.size()!=bytes || one[0].system_collective) return false;
        std::memcpy(ptr,one[0].args.data(),n*8);
        std::memcpy(params,one[0].args.data()+n*8,bytes-n*8);
        return true;
    };
    vjidx::Args a{};
    if (!vjidx::pack(op,M,pos0,ratio,append,probe,a,d.grid_y,inline_undo)) return false;
    if (inline_undo && op == vjidx::Pool) {
        vjidx::PoolArgs p{a, 0};
        if (sd.grid_x != sd.wg_x || !a.param[2]) return false;
        if (a.param[1] > 1) {
            const auto u = s.ds41_undo.find(li);
            if (u == s.ds41_undo.end() || !u->second.undo || u->second.base != a.base[3] ||
                u->second.slots != a.param[1] || u->second.bytes != 8ull * a.param[2]) return false;
            p.undo = u->second.undo;
        }
        d.kernarg_bytes = sizeof p;
        std::memcpy(d.kernarg, &p, sizeof p);
    } else {
        d.kernarg_bytes = sizeof a;
        std::memcpy(d.kernarg, &a, sizeof a);
    }
    d.kernel_object = ko->second;
    d.grid_x = op == vjidx::Score ? vjidx::score_grid(sd.grid_x, pos0, M + score_slack, ratio) : sd.grid_x;
    return true;
}
// Bind the pair together, on all ranks or none. Compressed KV is append-only
// for completed groups; per-token selections already exist even on consumer
// layers. The window ring is the only attention input that needs undo reads.
bool ds41_verify_attn_pair(const RankState& s, size_t ri, size_t ci, uint32_t pos0, uint32_t M, bool long_attn,
                                  BatchDispatch& rope, BatchDispatch& csa, BatchDispatch& reduce) {
    using namespace vjds41verifyattn;
    static_assert(kSlots == vmds41::kCsaGridPosCut);
    if (M < 1u || M > kMaxRows || M > s.batch_M || pos0 > UINT32_MAX - M || !s.batch_k.memcpy_u32 ||
            !s.standalone_args || ri >= ci || ci >= s.standalone.size() || ci >= s.standalone_args->size()) return false;
    const auto ko = [&](const char* name) -> uint64_t {
        const auto it = s.ds41_verify_k.find(name);
        return it == s.ds41_verify_k.end() ? 0u : it->second;
    };
    const auto& rs = s.standalone[ri];
    const auto& cs = s.standalone[ci];
    const auto& ra = (*s.standalone_args)[ri];
    const auto& ca = (*s.standalone_args)[ci];
    const bool ultra = vmds41::csa_single_wavegroup(cs.symbol);
    RopeRingMArgs r{};
    CsaAttnMArgs c{};
    if (rs.symbol != "vj_ds41_rope_ring_fused" || (!ultra && cs.symbol != vmds41::kCsaAttnSymbol) ||
            rs.wg_x != 256u || cs.wg_x != 256u || rs.grid_y != 1u || cs.grid_y != 1u ||
            ra.size() != sizeof r.ring || ca.size() != sizeof c.csa || rs.bar0_ar_tiles || cs.bar0_ar_tiles)
        return false;
    std::memcpy(&r.ring, ra.data(), ra.size());
    std::memcpy(&c.csa, ca.data(), ca.size());
    auto& rr = r.ring;
    auto& a = c.csa;
    const auto u = s.ds41_undo.find(rs.launch);
    if (u == s.ds41_undo.end() || !u->second.undo || u->second.base != rr.ring_dst ||
            u->second.slots != kSlots || u->second.bytes != kWinBytes || s.ds41_undo.count(cs.launch) ||
            a.win != rr.ring_dst || !a.win || (a.win & 3u) || a.win_stride != kWinBytes ||
            a.win_slots != kSlots || a.window != kSlots || rr.m != 1u || rr.D != 512u ||
            rr.ring_slots != kSlots || rr.fmt != vmds41::kFmtFp8E4m3 ||
            rr.rope.n > vjds41spec::kRopeMultiMax || rr.ring_task >= rr.rope.n ||
            rr.rope.rows[rr.ring_task] != 1u || rr.rope.dim[rr.ring_task] != rr.D || rr.rope.sign[rr.ring_task] != 1)
        return false;
    const auto row = [&](size_t li, uint64_t& va, uint32_t& stride, uint64_t min_bytes) {
        uint64_t bytes = 0;
        if (!ds41_value_row(s, li, va, 0, &va, &bytes, /*exact_base=*/true) ||
            bytes < min_bytes || bytes > UINT32_MAX || (bytes & 3u)) return false;
        stride = static_cast<uint32_t>(bytes);
        return true;
    };
    uint32_t task_positions = 0;
    bool ring_position = false;
    for (const auto& pp : s.pos_patches) {
        if (pp.arg != ri) continue;
        constexpr size_t first = offsetof(vjds41spec::RopeMultiArgs, pos);
        if (pp.offset == offsetof(vjds41spec::RopeRingFusedArgs, start_pos) && pp.kind == 0) {
            ring_position = true;
        } else if (pp.offset >= first && pp.offset < first + rr.rope.n * 4u && (pp.offset - first) % 4u == 0u &&
                   (pp.kind == 0 || (pp.kind == 2 && pp.div > 0u && pp.div <= 16u))) {
            const uint32_t t = (pp.offset - first) / 4u;
            rr.rope.pos[t] = pp.kind == 2 ? 1u - pp.div : 0u;
            task_positions |= 1u << t;
        } else return false;
    }
    if (!ring_position || task_positions != (1u << rr.rope.n) - 1u || rr.rope.pos[rr.ring_task] != 0u) return false;
    uint64_t side_pairs = 0;
    for (uint32_t t = 0; t < rr.rope.n; ++t) {
        if (!rr.rope.table[t] || rr.rope.dim[t] < 64u || !rr.rope.rows[t] ||
            !row(rs.launch, rr.rope.x[t], r.x_stride[t], uint64_t(rr.rope.rows[t]) * rr.rope.dim[t] * 4u)) return false;
        if (t != rr.ring_task) side_pairs += uint64_t(rr.rope.rows[t]) * 32u;
    }
    if (rs.grid_x != ((side_pairs + 255u) / 256u + 1u) * 256u) return false;
    rr.start_pos = pos0;

    const uint32_t strip = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
    const uint32_t heads = strip ? strip : a.heads;
    const uint32_t gx = heads * 256u;
    const uint32_t cvmax = a.pad > 0u ? (pos0 + M) / a.pad : a.cmp_visible;
    const bool csa_v2 = vmds41::verify_woa_csa_v2_on() && M >= 2u && M <= kMaxRows && pos0 <= 512u - M &&
                        cvmax <= 512u && s.ds41_verify_csa_scratch && ko(kCsaV2Symbol) && ko(kCsaV2ReduceSymbol);
    const bool mshared = !csa_v2 && vmds41::verify_csa_m_shared_on() && M >= 2u && M <= kMaxRows && pos0 + M <= 512u;
    const bool split = !csa_v2 && !mshared && a.os && long_attn && pos0 + M > kSlots;
    uint32_t wph = 1u;
    if (csa_v2) {
        if (!gx || !s.ds41_verify_csa_scratch) return false;
        wph = 4u;
    } else if (split) {
        if (!gx || !s.ds41_verify_csa_scratch || cs.csa_ultra_patch >= s.grid_patches.size()) return false;
        const auto& gp = s.grid_patches[cs.csa_ultra_patch];
        if (gp.pos_cut != kSlots || gp.grid_at(0) != gx || gp.grid_at(kSlots) % gx) return false;
        wph = gp.grid_at(kSlots) / gx;
        if (wph < 2u || wph > kMaxWph) return false;
    } else if (mshared) {
        if (!gx || (cs.grid_x != gx && !(a.os && ultra && pos0 + M > kSlots))) return false;
    } else if (cs.grid_x != gx || (a.os && (!ultra || pos0 + M > kSlots))) return false;
    const bool long_rope = split || ((mshared || csa_v2) && pos0 + M > kSlots);
    const uint64_t rk = ko(long_rope ? kRopeRingLongMSymbol : kRopeRingMSymbol);
    const uint64_t ck = csa_v2 ? ko(kCsaV2Symbol)
                         : mshared ? ko(M <= 4u ? kCsaMSharedM4Symbol : kCsaMSharedM6Symbol)
                                   : ko(split ? kCsaSplitKvMSymbol : kCsaAttnMSymbol);
    const uint64_t reduce_ko = csa_v2 ? ko(kCsaV2ReduceSymbol)
                                      : split ? ko(kCsaSplitKvReduceMSymbol) : 0u;
    if (!rk || !ck || ((split || csa_v2) && !reduce_ko)) return false;
    if (!row(cs.launch, a.qh, c.q_stride, uint64_t(heads) * 512u * 4u) || (a.qh & 15u) || (c.q_stride & 15u) ||
            !row(cs.launch, a.oq, c.out_stride, uint64_t(a.heads) * 512u * 2u) || (a.oq & 3u)) return false;
    if (a.n_sel) {
        const auto info = s.ds41_tok_state.find(a.sel);
        const auto base = s.ds41_tok_state_va.find(a.sel);
        if (info == s.ds41_tok_state.end() || base == s.ds41_tok_state_va.end() ||
            !base->second || info->second.second < uint64_t(a.n_sel) * 4u || info->second.second > UINT32_MAX)
            return false;
        c.sel_stride = static_cast<uint32_t>(info->second.second);
        a.sel = base->second;
    }
    a.pos = pos0;
    a.os = (split || csa_v2) ? s.ds41_verify_csa_scratch : 0u;
    c.undo = u->second.undo;
    c.ultra_short = ultra;
    const auto pack = [M](BatchDispatch& d, uint64_t kernel, uint32_t x, uint32_t y, const auto& args) {
        static_assert(sizeof args <= sizeof d.kernarg);
        d.kernel_object = kernel;
        d.grid_x = x;
        d.grid_y = y;
        d.grid_z = M;
        d.kernarg_bytes = sizeof args;
        std::memcpy(d.kernarg, &args, sizeof args);
    };
    if (csa_v2) {
        if (long_rope) pack(rope, rk, rs.grid_x, 1, RopeRingLongMArgs{r, c.undo, 0});
        else pack(rope, rk, rs.grid_x, 1, r);
        CsaV2MArgs va{};
        va.attn = c;
        va.M = M;
        va.wph = 4u;
        BatchDispatch d{};
        d.kernel_object = ck;
        d.grid_x = gx * M;  // (lh * 4 splits) x (M * 64 threads)
        d.grid_y = 1u;
        d.grid_z = 1u;
        d.wg_x = M * 64u;
        d.kernarg_bytes = sizeof(CsaV2MArgs);
        std::memcpy(d.kernarg, &va, sizeof va);
        csa = d;
        pack(reduce, reduce_ko, gx, 1, va);
        return true;
    }
    if (mshared) {
        // One launch for all M rows; grid_z=1, M carried in the ABI.
        if (long_rope) pack(rope, rk, rs.grid_x, 1, RopeRingLongMArgs{r, c.undo, 0});
        else pack(rope, rk, rs.grid_x, 1, r);
        BatchDispatch d{};
        d.kernel_object = ck;
        d.grid_x = gx;
        d.grid_y = 1u;
        d.grid_z = 1u;
        d.kernarg_bytes = sizeof(CsaMSharedMArgs);
        const CsaMSharedMArgs ma{c, M, {}};
        std::memcpy(d.kernarg, &ma, sizeof ma);
        csa = d;
        return true;
    }
    if (split) {
        pack(rope, rk, rs.grid_x, 1, RopeRingLongMArgs{r, c.undo, 0});
        const CsaSplitKvMArgs args{c, wph, {}};
        pack(csa, ck, gx, wph, args);
        pack(reduce, reduce_ko, gx, 1, args);
    } else {
        pack(rope, rk, rs.grid_x, 1, r);
        pack(csa, ck, gx, 1, c);
    }
    return true;
}

// W88 tree verify twins. The binding checks are ds41_verify_attn_pair's; the tree twin always runs the Split-KV
// body (wph from the scalar grid patch, else 2; rows before the 128-slot cut use only split 0), never saves undo,
// and resolves every logical position > pos0 through the ancestor chain into the rank's branch scratch.
bool ds41_tree_attn_pair(const RankState& s, size_t ri, size_t ci, uint32_t pos0, uint32_t M, uint64_t anc,
                         BatchDispatch& rope, BatchDispatch& csa, BatchDispatch& reduce) {
    using namespace vjds41verifyattn;
    const auto& tr = s.ds41_tree;
    if (!tr.ready || M < 2u || M > tr.rows || M > s.batch_M || pos0 > UINT32_MAX - M ||
            !s.standalone_args || ri >= ci || ci >= s.standalone.size() || ci >= s.standalone_args->size() ||
            !s.ds41_verify_csa_scratch || !tr.k_rope || !tr.k_csa || !tr.k_reduce) return false;
    const auto& rs = s.standalone[ri];
    const auto& cs = s.standalone[ci];
    const auto& ra = (*s.standalone_args)[ri];
    const auto& ca = (*s.standalone_args)[ci];
    const bool ultra = vmds41::csa_single_wavegroup(cs.symbol);
    RopeRingMArgs r{};
    CsaAttnMArgs c{};
    if (rs.symbol != "vj_ds41_rope_ring_fused" || (!ultra && cs.symbol != vmds41::kCsaAttnSymbol) ||
            rs.wg_x != 256u || cs.wg_x != 256u || rs.grid_y != 1u || cs.grid_y != 1u ||
            ra.size() != sizeof r.ring || ca.size() != sizeof c.csa || rs.bar0_ar_tiles || cs.bar0_ar_tiles)
        return false;
    std::memcpy(&r.ring, ra.data(), ra.size());
    std::memcpy(&c.csa, ca.data(), ca.size());
    auto& rr = r.ring;
    auto& a = c.csa;
    const auto* win = tr.find(rr.ring_dst);
    if (!win || win->kind != 0u || win->n != kSlots || win->row_bytes != kWinBytes || tr.find(a.win) != win ||
            a.win != rr.ring_dst || !a.win || (a.win & 3u) || a.win_stride != kWinBytes ||
            a.win_slots != kSlots || a.window != kSlots || rr.m != 1u || rr.D != 512u ||
            rr.ring_slots != kSlots || rr.fmt != vmds41::kFmtFp8E4m3 ||
            rr.rope.n > vjds41spec::kRopeMultiMax || rr.ring_task >= rr.rope.n ||
            rr.rope.rows[rr.ring_task] != 1u || rr.rope.dim[rr.ring_task] != rr.D || rr.rope.sign[rr.ring_task] != 1)
        return false;
    const auto row = [&](size_t li, uint64_t& va, uint32_t& stride, uint64_t min_bytes) {
        uint64_t bytes = 0;
        if (!ds41_value_row(s, li, va, 0, &va, &bytes, /*exact_base=*/true) ||
            bytes < min_bytes || bytes > UINT32_MAX || (bytes & 3u)) return false;
        stride = static_cast<uint32_t>(bytes);
        return true;
    };
    uint32_t task_positions = 0;
    bool ring_position = false;
    for (const auto& pp : s.pos_patches) {
        if (pp.arg != ri) continue;
        constexpr size_t first = offsetof(vjds41spec::RopeMultiArgs, pos);
        if (pp.offset == offsetof(vjds41spec::RopeRingFusedArgs, start_pos) && pp.kind == 0) {
            ring_position = true;
        } else if (pp.offset >= first && pp.offset < first + rr.rope.n * 4u && (pp.offset - first) % 4u == 0u &&
                   (pp.kind == 0 || (pp.kind == 2 && pp.div > 0u && pp.div <= 16u))) {
            const uint32_t t = (pp.offset - first) / 4u;
            rr.rope.pos[t] = pp.kind == 2 ? 1u - pp.div : 0u;
            task_positions |= 1u << t;
        } else return false;
    }
    if (!ring_position || task_positions != (1u << rr.rope.n) - 1u || rr.rope.pos[rr.ring_task] != 0u) return false;
    uint64_t side_pairs = 0;
    for (uint32_t t = 0; t < rr.rope.n; ++t) {
        if (!rr.rope.table[t] || rr.rope.dim[t] < 64u || !rr.rope.rows[t] ||
            !row(rs.launch, rr.rope.x[t], r.x_stride[t], uint64_t(rr.rope.rows[t]) * rr.rope.dim[t] * 4u)) return false;
        if (t != rr.ring_task) side_pairs += uint64_t(rr.rope.rows[t]) * 32u;
    }
    if (rs.grid_x != ((side_pairs + 255u) / 256u + 1u) * 256u) return false;
    rr.start_pos = pos0;

    const uint32_t strip = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
    const uint32_t heads = strip ? strip : a.heads;
    const uint32_t gx = heads * 256u;
    if (!gx || heads > kMaxHeads) return false;
    uint32_t wph = 2u;
    if (cs.csa_ultra_patch < s.grid_patches.size()) {
        const auto& gp = s.grid_patches[cs.csa_ultra_patch];
        if (gp.pos_cut == kSlots && gp.grid_at(0) == gx && gp.grid_at(kSlots) % gx == 0u) wph = gp.grid_at(kSlots) / gx;
    }
    if (wph < 2u || wph > kMaxWph) return false;
    if (!row(cs.launch, a.qh, c.q_stride, uint64_t(heads) * 512u * 4u) || (a.qh & 15u) || (c.q_stride & 15u) ||
            !row(cs.launch, a.oq, c.out_stride, uint64_t(a.heads) * 512u * 2u) || (a.oq & 3u)) return false;
    if (a.n_sel) {
        const auto info = s.ds41_tok_state.find(a.sel);
        const auto base = s.ds41_tok_state_va.find(a.sel);
        if (info == s.ds41_tok_state.end() || base == s.ds41_tok_state_va.end() ||
            !base->second || info->second.second < uint64_t(a.n_sel) * 4u || info->second.second > UINT32_MAX)
            return false;
        c.sel_stride = static_cast<uint32_t>(info->second.second);
        a.sel = base->second;
    }
    // Compressed rows completed at depth >= 1 live in the branch scratch of this layer's cmp cache.
    uint64_t tree_cmp = 0;
    if (a.cmp && a.pad > 0u) {
        const auto* cmp = tr.find(a.cmp);
        if (!cmp || cmp->kind != 1u || cmp->n != a.pad || cmp->live_stride != a.cmp_stride ||
            cmp->tree_stride != a.cmp_stride) return false;
        tree_cmp = cmp->tree;
    }
    a.pos = pos0;
    a.os = s.ds41_verify_csa_scratch;
    c.undo = 0;
    c.ultra_short = 0;
    vjds41tree::RopeRingTreeArgs rt{};
    rt.rope = r;
    rt.tree_win = win->tree;
    rt.anc = anc;
    vjds41tree::CsaTreeArgs ct{};
    ct.split = CsaSplitKvMArgs{c, wph, {}};
    ct.anc = anc;
    ct.tree_win = win->tree;
    ct.tree_cmp = tree_cmp;
    const auto pack = [M](BatchDispatch& d, uint64_t kernel, uint32_t x, uint32_t y, const auto& args) {
        static_assert(sizeof args <= sizeof d.kernarg);
        d = BatchDispatch{};
        d.kernel_object = kernel;
        d.grid_x = x;
        d.grid_y = y;
        d.grid_z = M;
        d.kernarg_bytes = sizeof args;
        std::memcpy(d.kernarg, &args, sizeof args);
    };
    pack(rope, tr.k_rope, rs.grid_x, 1, rt);
    pack(csa, tr.k_csa, gx, wph, ct);
    pack(reduce, tr.k_reduce, gx, 1, ct);
    return true;
}

bool ds41_tree_idx_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t li, size_t si,
                        uint32_t M, uint32_t pos0, uint64_t anc, BatchDispatch& d, uint32_t score_slack) {
    const auto& tr = s.ds41_tree;
    if (!tr.ready || si >= s.standalone.size() || M > s.batch_M || M > tr.rows) return false;
    const auto& sd = s.standalone[si];
    const bool mx4 = vjidx::ikey_mx4(sd.symbol);
    const auto op = vjidx::classify(sd.symbol);
    if (op == vjidx::Unknown || sd.launch != li || sd.grid_y != 1 || sd.wg_x != 256) return false;
    uint32_t ratio = 0;
    uint64_t append = 0;
    for (const auto& p : s.pos_patches) {
        if (p.arg != si) continue;
        if (ratio || !p.div) return false;
        if (op == vjidx::Fp4 && p.kind == 3 && p.offset == 8 && p.stride) append = p.stride;
        else if (op == vjidx::Pool) {
            if (p.kind != 0 || p.offset != 40) return false;
        } else if (op == vjidx::Score || op == vjidx::Select) {
            if (p.kind != 1 || p.offset != (op == vjidx::Score ? 32u : 24u)) return false;
        } else return false;
        ratio = p.div;
    }
    const auto probe = [&](unsigned m, unsigned bytes, uint64_t* ptr, unsigned n, uint32_t* params) {
        std::vector<vmling::VerifyStep> one;
        if (!ds41_single_token_step(plan,s,li,si,m,0,&one,nullptr,true) || one.size()!=1 ||
            one[0].args.size()!=bytes || one[0].system_collective) return false;
        std::memcpy(ptr,one[0].args.data(),n*8);
        std::memcpy(params,one[0].args.data()+n*8,bytes-n*8);
        return true;
    };
    vjidx::TreeIdxArgs t{};
    uint32_t grid_y = M;
    // inline_undo only relaxes pack()'s M <= ratio rule for the linear pool; the tree pool never writes a live slot
    // other than the root's own, in physical row order inside one WG.
    if (!vjidx::pack(op, M, pos0, ratio, append, probe, t.rows, grid_y, /*inline_undo=*/true)) return false;
    t.anc = anc;
    uint64_t kernel = 0;
    switch (op) {
    case vjidx::Pool: {
        kernel = tr.k_pool;
        grid_y = 1;
        if (sd.grid_x != sd.wg_x || !t.rows.param[2]) return false;
        const uint32_t r = t.rows.param[1];
        if (r > 1u) {
            const auto* e = tr.find(t.rows.base[3]);
            if (!e || e->kind != 0u || e->n != r || e->row_bytes != 8u * t.rows.param[2] || !tr.gather_va) return false;
            t.tree = e->tree;
            t.tree_stride = e->tree_stride;
            t.gather = tr.gather_va;
        }
        break;
    }
    case vjidx::Fp4:
    case vjidx::Score: {
        const bool write = op == vjidx::Fp4;
        kernel = write ? (mx4 ? tr.k_mx4_write : tr.k_fp4) : (mx4 ? tr.k_mx4_score : tr.k_score);
        if (write && !mx4 && !ratio) break;  // row-local query quantization
        const auto* e = tr.find(t.rows.base[1]);
        if (!ratio || !e || e->kind != 1u || e->n != ratio) return false;
        if (write && e->live_stride != t.rows.stride[1]) return false;
        if (mx4) {
            // Live rows are 68 B; the scratch pitch includes padding, which must never be committed.
            constexpr uint32_t bytes = vmds41::ikey_mx4_row_bytes(128);
            static_assert(bytes == vjds41tree::kMx4RowBytes);
            if (t.rows.param[write ? 1 : 2] != 128 || (write && t.rows.param[2] != 2) || !e->tree ||
                e->row_bytes != bytes || e->live_stride != bytes || e->tree_stride < bytes ||
                (e->tree_stride & 3u)) return false;
        } else if (!write && e->live_stride != 4u * t.rows.param[2]) return false;
        t.tree = e->tree;
        t.tree_stride = e->tree_stride;
        break;
    }
    case vjidx::Select:
        // Past the W72 identity window the unchanged radix-select body runs per row with n = visible(pos0 + depth).
        kernel = tr.k_select;
        break;
    default: return false;
    }
    if (!kernel) return false;
    d = BatchDispatch{};
    d.kernel_object = kernel;
    d.grid_x = sd.grid_x;
    if (op == vjidx::Score) {
        uint32_t deepest = 0;
        for (uint32_t m = 0; m < M; ++m) deepest = std::max(deepest, vjds41tree::depth(anc, m));
        d.grid_x = vjidx::score_grid(sd.grid_x, pos0, deepest + 1 + score_slack, ratio);
    }
    d.grid_y = grid_y;
    d.kernarg_bytes = sizeof t;
    std::memcpy(d.kernarg, &t, sizeof t);
    return true;
}

bool ds41_tree_commit_dispatch(const RankState& s, uint32_t pos0, const ds41tree::Acceptance& acc, BatchDispatch& d) {
    const auto& tr = s.ds41_tree;
    if (!tr.ready || !tr.k_commit || !tr.commit_table_va || tr.commits.empty()) return false;
    const auto a = ds41tree::commit_args(tr.commit_table_va, uint32_t(tr.commits.size()), s.csa_status_va, pos0, acc);
    d = BatchDispatch{};
    d.kernel_object = tr.k_commit;
    d.grid_x = uint32_t(tr.commits.size()) * 256u;
    d.kernarg_bytes = sizeof a;
    std::memcpy(d.kernarg, &a, sizeof a);
    return true;
}

// Stateless cut in the token-inner verify run. Rank-local groups may start
// inside the input value; TP output strips still occupy plan-wide token slots.
bool ds41_woa_w4_step(const RankState& s, size_t sa, uint32_t M,
                             vmling::VerifyStep* step, bool verify_layout) {
    if (M < (verify_layout ? 1u : 2u) || M > (verify_layout ? vjburst::width : 6u) || M > s.batch_M || !s.ds41_woa_w4_verify_ko || sa >= s.standalone.size() ||
        !s.standalone_args || sa >= s.standalone_args->size()) return false;
    const auto& sd = s.standalone[sa];
    const auto& src = (*s.standalone_args)[sa];
    vjverify::v3::WoABaseArgs a{};
    if ((sd.object != vmds41::kWoAW4Object && sd.object != vmds41::kWoAW4UltraObject &&
         sd.object != vmds41::kWoAW4V2Object) ||
            src.size() != sizeof(a) || sd.wg_x != 256u) return false;
    std::memcpy(&a, src.data(), sizeof a);
    uint64_t bytes = 0, in_bytes = 0;
    const uint32_t width = (a.flags & vmds41::kFlagOutF32) ? 4u : 2u;
    const auto row = [&](uint64_t& p, uint64_t& n, bool exact) {
        if (verify_layout || !s.ds41_prefill) return ds41_value_row(s, sd.launch, p, 0, &p, &n, exact);
        // Fast prefill has its own arena; do not change its binding or lifetime rules.
        for (const auto& [va, b] : sd.value_spans) {
            if (p < va || p - va >= b || (exact && va != p)) continue;
            n = b;
            p = ds41rows::row(s.batch_values, va - s.values, s.batch_M, 0, b) + (p - va);
            return true;
        }
        return false;
    };
    if (!row(a.o, in_bytes, false) || in_bytes != uint64_t(a.o_stride) * 2u || !row(a.out, bytes, true) ||
        bytes % width || bytes / width < a.out_stride || bytes / width > UINT32_MAX) return false;
    a.m = M;
    a.out_stride = static_cast<uint32_t>(bytes / width);
    step->kind = vmling::VerifyStep::Kind::Kernel;
    step->kernel_object = s.ds41_woa_w4_verify_ko;
    step->wg_x = sd.wg_x;
    step->grid_x = ((a.rows + 7u) / 8u) * sd.wg_x;
    step->grid_y = sd.grid_y;
    step->barrier = true;
    step->args.resize(sizeof a);
    std::memcpy(step->args.data(), &a, sizeof a);
    return true;
}
// Size from the rank-local group extent, not the model or the global TP shape.
// A zero size leaves the existing WoA schedule in place for unsupported shapes.
uint64_t ds41_woa_v3_bytes(const vjverify::v3::WoABaseArgs& a, uint32_t groups, uint32_t M) {
    if (!groups || !a.rows || !a.dg || (a.dg & 31u) || uint64_t(groups) * a.dg > a.o_stride ||
        uint64_t(groups) * a.rows > a.out_stride) return 0;
    if (uint64_t(groups) * a.rows * (a.dg / 2u) > 0x7fffffffull) return 0;
    const uint64_t bytes = uint64_t(groups) * M * (a.dg / 32u) * sizeof(vjverify::v3::Q8Block);
    return bytes <= 0x7fffffffull ? bytes : 0;
}

bool ds41_woa_w4_steps(const RankState& s, size_t sa, uint32_t M, std::vector<vmling::VerifyStep>* out) {
    namespace v3 = vjverify::v3;
    vmling::VerifyStep step;
    if (!ds41_woa_w4_step(s, sa, M, &step, /*verify_layout=*/true)) return false;
    if ((M > 6 || vmds41::verify_gu_woa_v3_on() || vmds41::verify_sol_v2_on() || vmds41::verify_woa_csa_v2_on()) &&
        s.ds41_verify_v3_scratch) {
        v3::WoAArgs a{};
        std::memcpy(&a.base, step.args.data(), sizeof a.base);
        const uint64_t bytes = ds41_woa_v3_bytes(a.base, step.grid_y, M);
        if (bytes && bytes <= s.ds41_verify_v3_scratch_bytes) {
            a.scratch = s.ds41_verify_v3_scratch;
            const char* woa_sym = M > 6 ? vjburst::woa : v3::kWoASymbol;
            if (M >= 2 && vmds41::verify_woa_csa_v2_on()) {
                const char* v2sym = M <= 4u ? v3::kWoAV2M4Symbol : v3::kWoAV2M12Symbol;
                if (s.ds41_verify_k.count(v2sym)) woa_sym = v2sym;
            }
            step.kernel_object = s.ds41_verify_k.at(woa_sym);
            step.args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
            auto prep = step;
            prep.kernel_object = s.ds41_verify_k.at(M > 6 ? vjburst::woa_prep : v3::kWoAPrepSymbol);
            prep.grid_x = v3::woa_prep_grid(a.base.dg / 32u, M) * v3::kThreads;
            out->push_back(std::move(prep));
            // Bound only on opt-in. After copying prep, combine two complete v3 WGs;
            // grid_x is in workitems and does not change. Preserve explicit v2 precedence.
            if (woa_sym == vjburst::woa && vjverify::pair12::shape_ok(M, a.base.rows, a.base.dg)) {
                static_assert(vjverify::pair12::kThreads * v3::kWoARowsPerWG == v3::kThreads * vjverify::pair12::kRows);
                const auto pair = s.ds41_verify_k.find(vjverify::pair12::kSymbol);
                if (pair != s.ds41_verify_k.end() && pair->second) {
                    step.kernel_object = pair->second;
                    step.wg_x = vjverify::pair12::kThreads;
                }
            }
            // v4: same args / scratch / grid.y (the kernel derives the scale plane from gridDim.y); only the WG
            // size and grid.x change. The prep step above was copied before this, so it keeps 256 threads.
            if (woa_sym == v3::kWoASymbol && vmds41::verify_woa_v4_on() &&
                vjverify::woa4::shape_ok(M, a.base.rows, a.base.dg) && step.grid_y >= 1u) {
                const auto v4k = s.ds41_verify_k.find(vjverify::woa4::kSymbol);
                if (v4k != s.ds41_verify_k.end() && v4k->second) {
                    step.kernel_object = v4k->second;
                    step.wg_x = vjverify::woa4::kThreads;
                    step.grid_x = vjverify::woa4::wgs_per_group(a.base.rows, step.grid_y) * vjverify::woa4::kThreads;
                }
            }
        }
    }
    if (M > 6 && step.args.size() != sizeof(v3::WoAArgs)) return false;
    out->push_back(std::move(step));
    return true;
}

static bool ds41_append_gu(const RankState& s, uint64_t ko, const vjverify::VerifyGuMArgs& gu,
                           std::vector<vmling::VerifyStep>* out) {
    namespace v3 = vjverify::v3;
    vmling::VerifyStep step;
    step.kind = vmling::VerifyStep::Kind::Kernel;
    step.kernel_object = ko;
    step.grid_y = 1u;
    step.barrier = true;
    const bool compact = gu.M > 6 || vmds41::verify_gu_compact_on();
    const bool gu_v6 = !compact && vmds41::verify_gu_v6_on();
    const bool gu_v5 = compact || vmds41::verify_gu_v5_on();
    const bool gu_v4 = !gu_v6 && !gu_v5 && vmds41::verify_gu_v4_on();
    if (gu_v6 || gu_v5 || gu_v4 || vmds41::verify_gu_woa_v3_on()) {
        namespace v4 = vjverify::v4;
        const char* prep_symbol = gu.M > 6 ? (vmds41::verify_pmc_kill_on() ? vjpmc::prep : vjburst::prep) : compact ? vjverify::compact::prep(gu.M) : gu_v4 ? (gu.M <= 4u ? v4::kGuPrepM4Symbol : v4::kGuPrepM6Symbol) :
                                         (gu.M <= 4u ? v3::kGuPrepM4Symbol : v3::kGuPrepM6Symbol);
        const auto prep_ko = s.ds41_verify_k.find(prep_symbol);
        if (prep_ko == s.ds41_verify_k.end() || !s.ds41_verify_v3_scratch) return false;
        v3::GuArgs a{gu, s.ds41_verify_v3_scratch, 0};
        step.wg_x = v3::kThreads;
        auto prep = step;
        prep.kernel_object = prep_ko->second;
        prep.grid_x = v3::gu_prep_grid(gu.M) * prep.wg_x;
        prep.args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
        out->push_back(std::move(prep));
        // Only prep needs the selector state; cache replay patches that packet.
        a.gu.w = 0;
        ds41_set_prune(a.gu, {});
        step.args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    } else {
        step.wg_x = vjverify::kVerifyGuThreads;
        step.args.assign(reinterpret_cast<const uint8_t*>(&gu), reinterpret_cast<const uint8_t*>(&gu) + sizeof gu);
    }
    if (gu_v6) step.wg_x = vjverify::v6::kThreads;
    const bool pmc_gu_fast = compact && gu.M <= 6u && vmds41::verify_pmc_kill_on() && !vmds41::q2_moe_on();
    // MaxM of the selected pmc_gu{2,3,4,6} object. Lean M=2 uses the exact 13*24 = 312-WG grid
    // (1,248 waves / 60 CUs = 20.8 waves/CU), not the legacy MaxM=4 600-WG grid (40 waves/CU).
    // The PMC kernel also accepts cur_grid: only (6 routed + 1 shared) * 24 WGs at k=0.
    const uint32_t pmc_gu_m = (gu.M == 1u || vjultra::active(gu.M)) ? gu.M :
        (gu.M == 2u && vmds41::verify_lean_m2_on()) ? 2u : (gu.M > 4u ? 6u : 4u);
    step.grid_x = (compact ? (pmc_gu_fast ? vjverify::verify_gu_grid(pmc_gu_m) : vjverify::compact::kGrid)
                           : vjverify::verify_gu_grid(gu.M)) * step.wg_x;
    out->push_back(std::move(step));
    return true;
}

bool ds41_append_down(const std::vector<RankState>& ranks, const RankState& s, uint64_t ko_down,
                      const vjverify::VerifyDownMArgs& dn, bool down_v3,
                      std::vector<vmling::VerifyStep>* out, std::string* why, uint32_t fitq_probe = 0,
                      const vjds41spec::K7DownArgs* fitq_batch = nullptr, bool ep3 = false,
                      bool shared_fused = false) {
    namespace d3 = vjverify::downv3;
    namespace sp = vjds41split;
    namespace b = vjds41batch;
    const auto& ar = dn.ar;
    vmling::VerifyStep step;
    step.kernel_object = ko_down;
    step.wg_x = 1024;
    step.grid_x = vjverify::verify_down_grid() * step.wg_x;
    step.system_collective = true;
    step.bar0_tiles = static_cast<uint32_t>(vmar::ar_tiles(ar));
    step.bar0_epoch = ar.epoch;
    step.bar0_va = ar.out;
    const auto pack = [](vmling::VerifyStep& st, const auto& a) {
        static_assert(sizeof a <= sizeof(BatchDispatch::kernarg));
        const auto* p = reinterpret_cast<const uint8_t*>(&a);
        st.args.assign(p, p + sizeof a);
    };
    if (!down_v3) {
        if (ds41_verify_bar0_int8_on()) {
            if (why) *why = "DS41 INT8 requires split DOWN";
            return false;
        }
        pack(step, dn);
        out->push_back(std::move(step));
        return true;
    }

    const auto fail = [&](const char* message) {
        if (why) *why = std::string("ds41 verify split down: ") + message;
        return false;
    };
    const uint64_t partial = s.ds41_verify_v3_scratch, bytes = d3::partial_bytes(dn.M);
    const bool sol = !fitq_batch && (dn.M > 6 || vmds41::verify_sol_v2_on());
    const auto extent = sol ? vjsol::down_bytes(dn.M) : bytes;
    if (!partial || partial % (sol ? 16 : 8) || extent > s.ds41_verify_v3_scratch_bytes || extent > UINT64_MAX - partial)
        return fail("missing or undersized FP32 partial scratch");
    const bool q2 = dn.q3_stride == 10u*d3::kBlocks && vmds41::q2_down_on();
    // The overlap check below must cover the real packed slab, not a fictional Q3 extent.
    const bool stride_ok = fitq_probe ? dn.expert_stride && dn.expert_stride == fitq_image_bytes(fitq_probe, d3::kDim, ep3 ? vegajet::ds41::ep3::kInterFull : dn.inter)
                                      : dn.expert_stride >= uint64_t(dn.q3_stride)*d3::kDim;
    if ((!q2 && dn.q3_stride != 14u*d3::kBlocks) || dn.w4_stride != 18u*d3::kBlocks || !dn.experts ||
        !dn.down_img || !dn.sh_down_img || !stride_ok ||
        dn.expert_stride > UINT64_MAX / dn.experts || !s.io || dn.status != s.io + offsetof(IoBlock, status))
        return fail("invalid weight geometry or status VA");
    if (!dn.eaq || !dn.eas || !dn.easum || !dn.idx || !dn.w || dn.eaq % 16 ||
        (dn.eas | dn.easum | dn.idx | dn.w | ar.out | dn.hc | dn.post | dn.comb) % 4)
        return fail("unbound or misaligned operand");
    const std::pair<uint64_t, uint64_t> live[] = {{ar.out, bytes}, {dn.hc, 4*bytes}, {dn.post, 16ull*dn.M},
        {dn.comb, 64ull*dn.M}, {dn.eaq, dn.M*d3::kSlots*d3::kBlocks*32ull},
        {dn.eas, dn.M*d3::kSlots*d3::kBlocks*4ull}, {dn.easum, dn.M*d3::kSlots*d3::kBlocks*4ull},
        {dn.idx, dn.M*d3::kRouted*4ull}, {dn.w, dn.M*d3::kRouted*4ull}, {s.io, sizeof(IoBlock)},
        {dn.down_img, ep3 ? vegajet::ds41::ep3::Scratch::bytes : fitq_batch ? vmds41::kFitqBatchScratch : dn.expert_stride*dn.experts}, {dn.sh_down_img, dn.w4_stride*uint64_t(d3::kDim)},
        {s.ds41_verify_boundary_rx, verify_rx_bytes(dn.M)}, {s.flag, kfd::kArFlagGpuBytes}};
    for (const auto& [va, n] : live)
        if (va && (va <= partial ? partial - va < n : va - partial < extent))
            return fail("partial scratch aliases a live operand");

    const auto ar_ko = s.ds41_verify_k.find(vmds41::verify_ar_symbol());
    if (ar_ko == s.ds41_verify_k.end() || !ar_ko->second || ranks.size() != b::kTp || ar.me >= b::kTp ||
        &ranks[ar.me] != &s || ar.rx != s.rx || ar.flag != s.flag ||
        !::ds41::guards::rx_fits(dn.M, b::kTp, d3::kDim, sizeof(uint16_t), verify_rx_bytes(dn.M)).fits)
        return fail("missing split AR object or incompatible TP=3 BAR0 descriptor");
    sp::ArArgs post{partial, dn.hc, dn.post, dn.comb, s.ds41_verify_boundary_rx, ar.flag, dn.status, {},
                    {}, {}, dn.M, ar.me, ar.epoch, 1};
    post.out = ar.out;
    for (uint32_t t = 0; t < b::kTp; ++t) {
        if (!ranks[t].ds41_verify_boundary_rx || ar.peer_rx[t] != ranks[t].rx || ar.peer_flag[t] != ranks[t].flag)
            return fail("missing dedicated verify receive banks or mismatched peer VAs");
        post.peer_rx[t] = ranks[t].ds41_verify_boundary_rx;
        post.peer_flag[t] = ar.peer_flag[t];
    }
    const d3::Args gemv{dn.down_img, dn.expert_stride, dn.sh_down_img, dn.eaq, dn.eas, dn.easum,
                         dn.idx, dn.w, dn.status, partial, dn.M, dn.experts,
                         dn.coprune_flags, dn.coprune_kmin, dn.coprune_max_unique, dn.coprune_wmin, dn.commit};
    vmling::VerifyStep compute;
    compute.kernel_object = ko_down;
    compute.wg_x = d3::kThreads;
    const bool pmc_down_fast = sol && dn.M <= 6u && vmds41::verify_pmc_kill_on() && !vmds41::q2_moe_on();
    compute.grid_x = (sol ? (pmc_down_fast ? 360u : vjsol::workers) : d3::kGrid) * compute.wg_x;
    if (fitq_batch) {
        auto a=*fitq_batch;
        a.eaq=dn.eaq; a.eas=dn.eas; a.easum=dn.easum; a.idx=dn.idx; a.w=dn.w;
        a.ar.out=partial;
        a.pad=dn.M; // W4 combine owns all tokens; no token axis in the grid
        if (shared_fused) {
            // Fused shared combine: 160 workgroups of 256 threads own 32 rows each.
            compute.wg_x=256; compute.grid_x=160*256; compute.grid_y=1;
        } else {
            compute.wg_x=128; compute.grid_x=320*128; compute.grid_y=1;
        }
        pack(compute,a);
    } else pack(compute, gemv);
    const auto variant = vmds41::verify_ar_from_env();
    const bool fused = sol && ds41_macro_on() && variant.version != vmds41::VerifyAr::V5 && s.ds41_verify_k.count(vjmacro::ar);
    // Unlike macro_ar, this keeps V5's 256 threads, FP16 vector wire and all 40 tiles.
    const char* combine_sel = vjcompact::combine;
    if (ds41_verify_ar_opt_on()) {
        const auto opt = s.ds41_verify_k.find(vjcompact::combine_opt);
        if (opt != s.ds41_verify_k.end() && opt->second) combine_sel = vjcompact::combine_opt;
    }
    const bool fused_v5 = sol && dn.M <= sp::kArV5MaxM && variant.version == vmds41::VerifyAr::V5 &&
        (ds41_verify_env_on("VJ_DS41_VERIFY_COMBINE_V5") || ds41_verify_ar_opt_on()) &&
        s.ds41_verify_k.count(combine_sel) && s.ds41_verify_k.at(combine_sel) &&
        variant.threads == sp::kArV5Threads && variant.tiles == b::kTiles;
    if (sol && !fused && !fused_v5) {
        const auto reduce = s.ds41_verify_k.find(vjsol::combine);
        if (reduce == s.ds41_verify_k.end() || !reduce->second || dn.M < 1 || dn.M > vjburst::width)
            return fail("missing SOL combine or invalid batch size");
        out->push_back(compute);
        compute.kernel_object = reduce->second;
        compute.wg_x = vjsol::combine_threads;
        compute.grid_x = vjsol::combine_grid(gemv.M) * compute.wg_x;
    }
    out->push_back(std::move(compute));
    uint64_t ar_step_ko = fused_v5 ? s.ds41_verify_k.at(combine_sel) :
                          fused ? s.ds41_verify_k.at(vjmacro::ar) : ar_ko->second;
    if (ds41_verify_bar0_int8_on()) {
        const auto ids = ds41wire::bindings(s.ds41_verify_k, dn.M);
        if (!ids.valid() || fused || variant.version != vmds41::VerifyAr::V5 ||
            sp::ar_v5_i8_rx_bytes(dn.M) > s.ds41_verify_boundary_rx_bytes)
            return fail("INT8 requires bound V5/V6 and sufficient dedicated RX");
        ar_step_ko = fused_v5 ? ids.combine : ids.ar;
    }
    step.kernel_object = ar_step_ko;
    if (variant.version == vmds41::VerifyAr::V4 &&
        ((post.partial | post.out | post.hc | post.rx) & 15ull)) return fail("V4 AR requires 16-byte aligned operands");
    if (!fused && variant.version == vmds41::VerifyAr::V5 && !sp::ar_v5_supported(post))
        return fail("V5 AR requires M=1..12 and 16-byte aligned vector operands");
    step.wg_x = fused ? sp::kArThreads : variant.threads;
    step.bar0_tiles = fused ? b::kTiles : variant.tiles;
    step.grid_x = step.bar0_tiles * step.wg_x;
    pack(step, post);
    out->push_back(std::move(step));
    return true;
}

bool ds41_k7_batch_steps(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks, RankState& s,
                         uint32_t sa_gu, uint32_t sa_down, uint32_t M, bool down_v3,
                         std::vector<vmling::VerifyStep>* out, std::string* why, bool probe, Ds41VerifyPass* pass,
                         bool ep3) {
    const uint32_t tp = static_cast<uint32_t>(ranks.size());
    const uint64_t rx_bytes = s.rx_bytes;
    const auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (!ds41wire::compatible(ds41_verify_bar0_int8_on(), ep3)) return fail("DS41 INT8 cannot share EP3 flags");
    if (M < 1u || M > vjburst::width || (M > 6 && !down_v3)) return fail("ds41 verify: invalid k7 width or missing split down");
    if (!s.standalone_args || sa_gu >= s.standalone_args->size() || sa_down >= s.standalone_args->size())
        return fail("ds41 verify: missing k7 standalone args");
    const auto& gab = (*s.standalone_args)[sa_gu];
    const auto& dab = (*s.standalone_args)[sa_down];
    const bool gu_fused_q = (gab.size() == sizeof(vjds41spec::K7GuFusedArgs));
    if ((!gu_fused_q && gab.size() != sizeof(vjds41spec::K7GuArgs)) || dab.size() != sizeof(vjds41spec::K7DownArgs))
        return fail("ds41 verify: unexpected k7 kernarg size");
    vjds41spec::K7GuArgs ga{};
    vjds41spec::K7GuFusedArgs gf{};
    vjds41spec::K7DownArgs da{};
    if (gu_fused_q) std::memcpy(&gf, gab.data(), sizeof gf);
    else std::memcpy(&ga, gab.data(), sizeof ga);
    std::memcpy(&da, dab.data(), sizeof da);
    uint64_t g_gate = 0, g_up = 0, g_estride = 0, g_shgate = 0, g_shup = 0;
    uint64_t g_x = 0, g_xs = 0, g_xsum = 0, g_idx = 0, g_eaq = 0, g_eas = 0, g_easum = 0, g_status = 0;
    uint32_t g_dim = 0, g_inter = 0, g_q3 = 0, g_w4 = 0, g_experts = 0;
    float g_lim = 0.0f;
    if (gu_fused_q) {
        g_gate = gf.gate_img; g_up = gf.up_img; g_estride = gf.expert_stride;
        g_shgate = gf.sh_gate_img; g_shup = gf.sh_up_img;
        g_x = gf.x; g_idx = gf.idx; g_eaq = gf.eaq; g_eas = gf.eas; g_easum = gf.easum; g_status = gf.status;
        g_dim = gf.dim; g_inter = gf.inter; g_q3 = gf.q3_stride; g_w4 = gf.w4_stride;
        g_experts = gf.experts; g_lim = gf.swiglu_limit;
    } else {
        g_gate = ga.gate_img; g_up = ga.up_img; g_estride = ga.expert_stride;
        g_shgate = ga.sh_gate_img; g_shup = ga.sh_up_img;
        g_x = ga.xq; g_xs = ga.xs; g_xsum = ga.xsum; g_idx = ga.idx;
        g_eaq = ga.eaq; g_eas = ga.eas; g_easum = ga.easum; g_status = ga.status;
        g_dim = ga.dim; g_inter = ga.inter; g_q3 = ga.q3_stride; g_w4 = ga.w4_stride;
        g_experts = ga.experts; g_lim = ga.swiglu_limit;
    }
    if (g_dim != vjverify::kVerifyDim || g_inter != vjverify::kVerifyInter)
        return fail("ds41 verify: k7 MoE shape is not the fixed 5120 x 768 verify geometry");
    const bool hc_post = (da.hc != 0ull || da.post != 0ull || da.comb != 0ull);
    if (hc_post && (!da.hc || !da.post || !da.comb))
        return fail("ds41 verify: fused k7 hc_post needs hc, post and comb together");
    uint64_t xq_b = 0, xs_b = 0, xsum_b = 0, idx_b = 0, eaq_b = 0, eas_b = 0, easum_b = 0, w_b = 0;
    uint64_t xq_n = 0, xs_n = 0, xsum_n = 0, idx_n = 0, eaq_n = 0, eas_n = 0, easum_n = 0, w_n = 0;
    uint64_t hc_b = 0, post_b = 0, comb_b = 0, hc_n = 0, post_n = 0, comb_n = 0;
    if (sa_gu >= s.standalone.size() || sa_down >= s.standalone.size())
        return fail("ds41 verify: k7 standalone index out of range");
    const uint32_t l_gu = s.standalone[sa_gu].launch, l_down = s.standalone[sa_down].launch;
    if (!ds41_batch_base(plan, s, l_gu, g_x, &xq_b, &xq_n, gu_fused_q ? "k7 fused fr" : "k7 xq", why) ||
        (!gu_fused_q && (!ds41_batch_base(plan, s, l_gu, g_xs, &xs_b, &xs_n, "k7 xs", why) ||
                         !ds41_batch_base(plan, s, l_gu, g_xsum, &xsum_b, &xsum_n, "k7 xsum", why))) ||
        !ds41_batch_base(plan, s, l_gu, g_idx, &idx_b, &idx_n, "k7 idx", why) ||
        !ds41_batch_base(plan, s, l_gu, g_eaq, &eaq_b, &eaq_n, "k7 eaq", why) ||
        !ds41_batch_base(plan, s, l_gu, g_eas, &eas_b, &eas_n, "k7 eas", why) ||
        !ds41_batch_base(plan, s, l_gu, g_easum, &easum_b, &easum_n, "k7 easum", why))
        return false;
    if (!ds41_batch_base(plan, s, l_down, da.w, &w_b, &w_n, "k7 down weights", why)) return false;
    uint64_t fo_b = 0, fo_n = 0;
    if (!ds41_batch_base(plan, s, l_down, da.ar.out, &fo_b, &fo_n, "k7 AllReduce output", why)) return false;
    const uint64_t dim = g_dim, inter = g_inter, nb_k = dim / 32u, nb_o = inter / 32u;
    if (fo_n != 4ull * dim)
        return fail("ds41 verify: k7 AllReduce output value is not fp32 [dim]");
    if ((gu_fused_q ? (xq_n != 4ull * dim)
                    : (xq_n != dim || xs_n != nb_k * 4u || xsum_n != nb_k * 4u)) ||
        idx_n != 6u * 4u || w_n != 6u * 4u ||
        eaq_n != 7ull * inter || eas_n != 7ull * nb_o * 4u || easum_n != 7ull * nb_o * 4u)
        return fail("ds41 verify: k7 value token stride does not match the M-token verify ABI");
    if (hc_post) {
        if (!ds41_batch_base(plan, s, l_down, da.hc, &hc_b, &hc_n, "k7 hc", why) ||
            !ds41_batch_base(plan, s, l_down, da.post, &post_b, &post_n, "k7 post", why) ||
            !ds41_batch_base(plan, s, l_down, da.comb, &comb_b, &comb_n, "k7 comb", why))
            return false;
        if (hc_n != 16ull * dim || post_n != 16ull || comb_n != 64ull)
            return fail("ds41 verify: k7 hc_post value token widths do not match fp32 [4][dim] / [4] / [16]");
    }
    const auto& attrs = plan.launches[l_down].attrs;
    const auto fitq = attrs.find("fitq_format");
    namespace ep = vegajet::ds41::ep3;
    const auto owner = s.ds41_ep3_layers.find(plan.launches[l_gu].layer);
    if (ep3 != (owner != s.ds41_ep3_layers.end())) return fail("FITQ verify: ownership mode mismatch");
    const bool batch = fitq != attrs.end() && attrs.count("fitq_signed") && (ep3 || M>=2) && down_v3 &&
                       (ep3 || s.ds41_verify_k.count("vj_ds41_fitq_groups"));
    if (ep3 && (!batch || M>s.batch_M || tp!=ep::kRanks || !vmds41::moe_ep3_on() ||
                da.down_img!=s.ds41_ep3_scratch || fitq->second!=vjpack::manifest::VJ_FMT_FITQ_T3))
        return fail("EP3 requires signed T3 TP3 split verify");
    if (fitq != attrs.end() && !probe && !batch) return fail("FITQ verify is sizing-only");
    const bool q2_gu = plan.launches[l_gu].attrs.count("q2_moe");
    const bool q2_dn = attrs.count("q2_down");
    if (M > 6 && (q2_gu || q2_dn)) return fail("ds41 wide verify requires lossless Q3/W4 MoE");
    if (g_q3 != nb_k * (q2_gu ? 10 : 14) || da.q3_stride != nb_o * (q2_dn ? 10 : 14) ||
        (q2_gu && (!gu_fused_q || !vmds41::verify_gu_compact_on())) ||
        (q2_dn && (!q2_gu || !down_v3 || !vmds41::q2_down_on())))
        return fail("ds41 verify: routed weight format or verify object mismatch");
    // VJ_DS41_SHARED_COMBINE_FUSED=1 (opt-in, default OFF): replace the shared
    // expert's pack + w4_gu_act + w4_combine with two fused kernels. Scope is the
    // non-EP3 grouped verify path; EP3 keeps its existing shared sequence.
    const bool shared_fused = batch && !ep3 && vmds41::fitq_shared_fused_on();
    const bool fused_act = !shared_fused && batch && s.ds41_verify_k.count(vmds41::kFitqW4GuAct);
    const bool retile = fused_act && M >= 2 && s.ds41_verify_k.count(vmds41::kFitqW4GuRetile);
    const char* gu_sym = retile ? vmds41::kFitqW4GuRetile : fused_act ? vmds41::kFitqW4GuAct :
                         batch ? "vj_ds41_fitq_w4_gu" : q2_gu ? vjverify::compact::gu(M, true) : ds41_verify_gu_symbol(M);
    const char* down_sym = batch ? (shared_fused ? vjfitqshared::shared_combine_symbol(M) : "vj_ds41_fitq_w4_combine")
                                 : q2_dn ? vjverify::compact::down(M) : ds41_verify_down_symbol(M, down_v3);
    const uint64_t ko_gu = s.ds41_verify_k.count(gu_sym) ? s.ds41_verify_k.at(gu_sym) : 0ull;
    const uint64_t ko_down = s.ds41_verify_k.count(down_sym) ? s.ds41_verify_k.at(down_sym) : 0ull;
    if (shared_fused) {
        const char* sgu = vjfitqshared::gu_fused_symbol(vjfitqshared::gu_group(M, nullptr));
        const auto it = s.ds41_verify_k.find(sgu ? sgu : "");
        if (!ko_down || it == s.ds41_verify_k.end() || !it->second)
            return fail("ds41 verify: the fused shared expert verify objects are not loaded");
    } else if (!ko_gu || !ko_down)
        return fail("ds41 verify: the selected vj_ds41_verify_m4/m6 object is not loaded");
    // One routing decision for the pair; no CoPrune outside a speculative verify pass.
    const int32_t cp_layer = l_gu < plan.launches.size() ? plan.launches[l_gu].layer : -1;
    const auto prune = ds41_prune_args(batch ? nullptr : pass, M, cp_layer, plan.n_layers, g_experts,
                                       static_cast<uint32_t>(idx_n / sizeof(int32_t)));
    vjverify::VerifyGuMArgs gu{};
    gu.gate_img = g_gate; gu.up_img = g_up; gu.expert_stride = g_estride;
    gu.sh_gate_img = g_shgate; gu.sh_up_img = g_shup;
    gu.xq = xq_b; gu.xs = xs_b; gu.xsum = xsum_b; gu.idx = idx_b;
    gu.eaq = eaq_b; gu.eas = eas_b; gu.easum = easum_b; gu.status = g_status;
    gu.M = M; gu.dim = g_dim; gu.inter = g_inter; gu.q3_stride = g_q3; gu.w4_stride = g_w4;
    gu.experts = g_experts; gu.swiglu_limit = g_lim;
    gu.flags = gu_fused_q ? vjverify::kVerifyGuInputFp32 : 0u;
    gu.w = w_b;
    ds41_set_prune(gu, prune);
    if (prune.flags & vjcoprune::kFlagAcceptMoe) gu.commit = s.ds41_verify_commit_va;
    vjverify::VerifyDownMArgs dn{};
    dn.down_img = da.down_img; dn.expert_stride = da.expert_stride; dn.sh_down_img = da.sh_down_img;
    dn.eaq = eaq_b; dn.eas = eas_b; dn.easum = easum_b; dn.idx = idx_b; dn.w = w_b; dn.status = da.status;
    dn.M = M; dn.dim = static_cast<uint32_t>(dim); dn.inter = da.inter; dn.q3_stride = da.q3_stride;
    dn.w4_stride = da.w4_stride; dn.experts = da.experts;
    dn.hc = hc_b; dn.post = post_b; dn.comb = comb_b;
    ds41_set_prune(dn, prune);
    if (prune.flags & vjcoprune::kFlagAcceptMoe) dn.commit = s.ds41_verify_commit_va;
    vmar::ArTileDesc ar{};
    static_assert(sizeof(ar) == sizeof(da.ar), "ArTileDesc ABI twin");
    std::memcpy(&ar, &da.ar, sizeof ar);
    // The kernel writes token m's output row at ar.out + m*dim: rebase the by-value descriptor output (and unused
    // partial) from the M=1 value arena to the batch arena's token-0 slot. Leaving the M=1 arena pointer here made
    // an M=4..6 verify overwrite the single-token arena instead of the batch `fo` slots.
    ar.partial = fo_b;
    ar.out = fo_b;
    ar.rows = static_cast<uint32_t>(M * dim);
    ar.tile_rows = vjverify::verify_down_descriptor_tile_rows(M);
    ar.reserved[0] |= vmar::kArFlagFp16Wire;
    ar.reserved[1] = ar.rows;
    ar.epoch = probe ? 1u : ds41_next_epoch(s.epoch);
    if (ar.n != 3u || !ar.epoch || ar.tile_rows < 512u || (ar.tile_rows & 7u))
        return fail("ds41 verify: BAR0 AllReduce descriptor is not a 3-card FP16-wire tile with tile_rows >= 512");
    if (vmar::ar_tiles(ar) > ::ds41::guards::kArFlagTiles)
        return fail("ds41 verify: BAR0 AllReduce needs " + std::to_string(vmar::ar_tiles(ar)) +
                    " tiles > 64 flag slots (tile 64 aliases tile 0)");
    if (tp > 1u && rx_bytes) {
        const auto rx = ::ds41::guards::rx_fits(M, tp, static_cast<uint32_t>(dim), 2u, rx_bytes);
        if (!rx.fits)
            return fail("ds41 verify: BAR0 AllReduce RX payload exceeds the receive buffer (" + std::to_string(rx.need_bytes) +
                        " B > " + std::to_string(rx.capacity_bytes) + " B)");
    }
    if (!ar.rx || !ar.flag || !ar.out)
        return fail("ds41 verify: BAR0 descriptor lacks its receive / flag / output VA");
    for (uint32_t c = 0; c < 3u; ++c)
        if (!ar.peer_rx[c] || !ar.peer_flag[c]) return fail("ds41 verify: BAR0 descriptor lacks peer receive / flag buffers");
    dn.ar = ar;
    if (batch) {
        // K7DownArgs.down_img names rank scratch. The real bank is in the
        // scalar RoutedArgs, one step before shared GU for H128, two otherwise.
        const auto& gu_attrs = plan.launches[l_gu].attrs;
        const bool h128 = gu_attrs.count("fitq_down_h128");
        const unsigned distance = h128 ? 1u : 2u;
        if (!gu_fused_q || sa_gu < distance || sa_down != sa_gu+1 || l_down != l_gu+1 ||
            s.standalone[sa_gu-distance].launch + distance != l_gu ||
            s.standalone[sa_gu-distance].symbol != (ep3 ? "vj_ds41_fitq_ep3_project" : h128 ? "vj_ds41_fitq_down_h128" : "vj_ds41_fitq_t3_routed_hdr") ||
            M>fitq_verify::max_m || !gf.sh_gate_img || !gf.sh_up_img || !(gf.swiglu_limit>0.f) ||
            gf.w4_stride!=2880 || da.w4_stride!=432 || gf.experts!=da.experts ||
            da.idx!=gf.idx || !da.down_img || (da.down_img & 15u) || !idx_b || !xq_b || !w_b || !eaq_b || !eas_b || !easum_b)
            return fail("FITQ verify: incompatible shared or routed binding");
        fitq_hdr::RoutedArgs down{};
        const auto& buf=(*s.standalone_args)[sa_gu-distance];
        if (ep3) {
            // TP attention already replicated the FP32 row and the router slots.
            // Use one copy, not three wire-rounded copies, and reduce only after W4.
            fitq_ep3::Project p{};
            if (buf.size()!=sizeof p || h128) return fail("EP3 verify: down ABI mismatch");
            std::memcpy(&p,buf.data(),sizeof p);
            const auto& meta=owner->second;
            down=p.local;
            if (p.first!=meta.e0 || p.total!=meta.total || p.total!=gf.experts || down.experts!=meta.count ||
                down.ids!=gf.idx || down.stride!=da.expert_stride || down.gemv.rows!=ep::kDim ||
                down.gemv.k!=ep::kInterFull || down.gemv.out!=da.down_img+ep::Scratch::dy ||
                !da.sh_down_img || gf.swiglu_limit!=10.f || gf.expert_stride!=ep::fitq_t3_bytes(ep::kInterFull,ep::kDim))
                return fail("EP3 verify: inconsistent bank or ownership");
        } else {
            if (buf.size()!=sizeof down) return fail("FITQ verify: down ABI mismatch");
            std::memcpy(&down,buf.data(),sizeof down);
            if (!fitq_hdr::valid(down.gemv) || down.gemv.k!=768 || down.gemv.rows!=5120 ||
                down.ids!=gf.idx || down.experts!=gf.experts || down.stride!=da.expert_stride ||
                (h128 && (!down.gemv.signs_out || down.gemv.out!=da.down_img)))
                return fail("FITQ verify: inconsistent down bank");
        }
        constexpr auto table_offset=12*vmds41::kFitqScratch;
        static_assert(table_offset+72*sizeof(fitq_verify::Group)==vmds41::kFitqBatchScratch);
        const uint64_t groups=da.down_img+table_offset;
        const auto add=[&](uint64_t ko, uint32_t wg, uint32_t grid, uint32_t y, const auto& args) {
            vmling::VerifyStep st;
            st.kernel_object=ko; st.wg_x=wg; st.grid_x=grid; st.grid_y=y;
            const auto* p=reinterpret_cast<const uint8_t*>(&args);
            st.args.assign(p,p+sizeof args);
            out->push_back(std::move(st));
        };
        const fitq_verify::Prep prep{idx_b,groups,M,gf.experts};
        const auto policy=fitq_verify::policy();
        if (!ep3 && pass && pass->allow_fitq_prune && !probe && policy.active(cp_layer,plan.n_layers)) {
            auto it=s.ds41_verify_k.find(fitq_verify::prune_symbol);
            if (it==s.ds41_verify_k.end() || !it->second || gf.experts>fitq_verify::max_experts)
                return fail("FITQ verify: incompatible CoPrune binding");
            add(it->second,128,128,1,fitq_verify::PrunePrep{prep,w_b,policy.kmin,0});
        } else if (!ep3) {
            add(s.ds41_verify_k.at("vj_ds41_fitq_groups"),128,128,1,prep);
        }
        const bool fused_gu = !ep3 && s.ds41_verify_k.count(vmds41::kFitqBatchGu);
        for (unsigned j=0;j<(h128 ? 6u : 7u);++j) {
            if (fused_gu && (j==2 || j==4)) continue;
            const unsigned stage = fused_gu && j==1 ? vmds41::kFitqBatchGuStage :
                                   fused_gu && j==3 ? vmds41::kFitqBatchBridgeStage :
                                   h128 && j==5 ? vmds41::kFitqBatchDownStage : j;
            vmling::Dispatch d;
            if (ep3) {
                const auto& meta=owner->second;
                if (!vmds41::pack_fitq_ep3(stage,{gf.gate_img,gf.up_img,down.gemv.codes,xq_b,idx_b,da.down_img,meta.count,M},
                                            meta.e0,meta.total,&d,why)) return false;
            } else if (!vmds41::pack_fitq_route(stage,{gf.gate_img,gf.up_img,down.gemv.codes,xq_b,groups,da.down_img,gf.experts,M},&d,why))
                return false;
            auto it=s.ds41_verify_k.find(d.symbol);
            if (it==s.ds41_verify_k.end() || !it->second) return fail("FITQ verify: missing "+d.symbol);
            vmling::VerifyStep st;
            st.kernel_object=it->second; st.wg_x=d.wg_x; st.grid_x=d.grid_x; st.grid_y=d.grid_y;
            st.args=std::move(d.args);
            out->push_back(std::move(st));
        }
        // Both routed paths have finished with dy; the first (inverse) plane
        // at da.down_img stays live until combine. No additional VRAM.
        const auto pack=s.ds41_verify_k.find("vj_ds41_fitq_w4_pack");
        const auto act=s.ds41_verify_k.find("vj_ds41_fitq_w4_act");
        if (shared_fused) {
            // Fused shared GU + pack + SwiGLU + Q8: 24 1024-thread workgroups (one per
            // 32-row inter-block) x grid_y token groups. No pack launch, no `work`
            // plane; the activation is quantised straight into LDS.
            unsigned gy = 1;
            const uint32_t tpg = vjfitqshared::gu_group(M, &gy);
            const char* sgu = vjfitqshared::gu_fused_symbol(tpg);
            const auto it = s.ds41_verify_k.find(sgu ? sgu : "");
            if (it == s.ds41_verify_k.end() || !it->second)
                return fail("FITQ verify: missing fused shared GU symbol");
            const vjfitqshared::GuFusedArgs sg{gf.sh_gate_img, gf.sh_up_img, xq_b, eaq_b, eas_b, easum_b,
                                               M, tpg, vjfitqshared::kDim, vjfitqshared::kInter, g_lim, 0u};
            add(it->second, 1024, 24*1024, gy, sg);
        } else {
            if (pack==s.ds41_verify_k.end() || !pack->second || act==s.ds41_verify_k.end() || !act->second)
                return fail("FITQ verify: missing shared W4 pack or activation");
            static_assert(ep::Scratch::shared+fitq_verify::w4_gu+2*fitq_verify::max_m*768*4 <= ep::Scratch::bytes);
            const uint64_t dy=da.down_img+(ep3 ? ep::Scratch::shared : M*6ull*5120*4);
            const fitq_verify::W4Gu shared{gf.sh_gate_img,gf.sh_up_img,xq_b,dy,eaq_b,eas_b,easum_b,M,g_lim};
            add(pack->second,256,20*256,M,shared);
            if (fused_act) {
                add(ko_gu,1024,24*1024,retile ? (M+1)/2 : (M>8 ? 3 : 2),shared);
            } else {
                add(ko_gu,128,192*128,2,shared);
                add(act->second,256,3*256,M,shared);
            }
        }
        return ds41_append_down(ranks,s,ko_down,dn,true,out,why,static_cast<uint32_t>(fitq->second),&da,ep3,shared_fused);
    }
    if (!ds41_append_gu(s, ko_gu, gu, out)) return fail("ds41 verify: missing GU prep or scratch");
    return ds41_append_down(ranks, s, ko_down, dn, down_v3, out, why,
                            fitq == attrs.end() ? 0u : static_cast<uint32_t>(fitq->second));
}
bool ds41_head_batch_steps(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                           size_t rank, uint32_t li, uint32_t M, std::vector<vmling::VerifyStep>& steps) {
    namespace hb = vjds41headbatch;
    const auto& s = ranks[rank];
    const auto it = std::find_if(s.standalone.begin(), s.standalone.end(),
                                 [li](const auto& sd) { return sd.launch == li; });
    const size_t si = it - s.standalone.begin();
    const bool fast = vmds41::lmhead_shortlist_fast_on();
    if (it == s.standalone.end() || it->symbol != (fast ? vjds41headsl::kM1Symbol : vjds41spec::kHeadSymbol) ||
        !s.standalone_args || si >= s.standalone_args->size() || M > s.batch_M ||
        !s.batch_toks_va || s.ds41_undo.count(li)) return false;
    vjds41spec::HeadArgs a{};
    const auto& bytes = (*s.standalone_args)[si];
    if (fast) {
        vjds41headsl::SingleArgs scalar{};
        if (bytes.size() != sizeof scalar) return false;
        std::memcpy(&scalar, bytes.data(), sizeof scalar);
        // Never promote a restricted draft row list to a target projection.
        if (scalar.row_ids || scalar.n_rows || scalar.flags) return false;
        a = scalar.head;
    } else {
        if (bytes.size() != sizeof a) return false;
        std::memcpy(&a, bytes.data(), sizeof a);
    }
    uint64_t x = 0, stride = 0;
    if (!ds41_batch_base(plan, s, li, a.x, &x, &stride, "head batch input", nullptr) ||
        stride != sizeof(float) * a.dim) return false;

    const bool tropical = a.tp_n > 1u;
    if (tropical != bool(it->bar0_tropical) || (tropical &&
        (a.tp_n != ranks.size() || a.tp_n > 3u || a.me != rank))) return false;
    a.x = x;
    a.out_next = s.batch_toks_va;
    a.bar = s.ds41_head_batch_bar;
    a.part = s.ds41_head_batch_part;
    a.epoch = 0; // patched once per rank at emission
    if (tropical) {
        // TP=2/3 never addresses source 3 of the UC flag slice. The
        // scalar tropical payload and flags live at the far end of it.
        static_assert(3 * hb::kPeerPairBytes <= kfd::kArFlagPeerBytes - 512u);
        for (size_t t = 0; t < ranks.size(); ++t) {
            if (!ranks[t].flag || a.peer_flag[t] != ranks[t].argmax_flag_va || !a.peer_flag[t]) return false;
            a.peer_pair[t] = ranks[t].flag + 3u * kfd::kArFlagPeerBytes;
        }
    }
    static_assert(hb::kNextLogitOffset == offsetof(IoBlock, reserved[11]) - offsetof(IoBlock, next));
    vmling::Dispatch prep, project;
    if (!vmds41::pack_verify_head_batch(a, s.ds41_head_batch_activation, M, ds41rows::stride(true),
                                      s.ds41_head_batch_cus, &prep, &project)) return false;
    for (auto* d : {&prep, &project}) {
        const auto ko = s.ds41_verify_k.find(d->symbol);
        if (ko == s.ds41_verify_k.end() || !ko->second) return false;
        vmling::VerifyStep st{};
        st.kind = vmling::VerifyStep::Kind::Kernel;
        st.kernel_object = ko->second;
        st.grid_x = d->grid_x;
        st.wg_x = d->wg_x;
        st.grid_y = d->grid_y;
        st.barrier = true;
        if (d == &project && tropical) {
            st.system_collective = st.bar0_tropical = true;
            st.bar0_tiles = 1u;
            st.bar0_epoch_stream = 1u;
            st.bar0_va = a.peer_pair[rank];
        }
        st.args = std::move(d->args);
        steps.push_back(std::move(st));
    }
    return true;
}

bool ds41_head_screen_batch_steps(const vmplan::TokenPlan& plan, RankState& s, uint32_t sa_screen, uint32_t sa_head,
                                  uint32_t M, std::vector<vmling::VerifyStep>* out, std::string* why, bool probe) {
    const auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (M < 1u || M > 6u) return fail("ds41 verify: head_q2_screen verify needs M = 1..6");
    if (sa_screen >= s.standalone.size() || sa_head >= s.standalone.size())
        return fail("ds41 verify: head_q2_screen standalone index out of range");
    const auto& sd_sc = s.standalone[sa_screen];
    const auto& sd_hr = s.standalone[sa_head];
    if (sd_sc.launch >= plan.launches.size() || sd_hr.launch >= plan.launches.size())
        return fail("ds41 verify: head_q2_screen launch index out of range");
    const auto& l_sc = plan.launches[sd_sc.launch];
    const auto& l_hr = plan.launches[sd_hr.launch];
    if (l_sc.tag != vmds41::kTagHeadScreen || l_hr.tag != vmds41::kTagHead || !l_hr.attrs.count("head_q2_screen"))
        return fail("ds41 verify: head_q2_screen pair does not match screen + rescore launches");
    if (!sd_sc.kernel_object || !sd_hr.kernel_object)
        return fail("ds41 verify: head_q2_screen or head_rescore kernel object is missing");
    if (!s.standalone_args || sa_screen >= s.standalone_args->size() || sa_head >= s.standalone_args->size())
        return fail("ds41 verify: missing head_q2_screen standalone args");
    const auto& sab = (*s.standalone_args)[sa_screen];
    const auto& hab = (*s.standalone_args)[sa_head];
    if (sab.size() != sizeof(vjds41spec::HeadQ2ScreenArgs) || hab.size() != sizeof(vjds41spec::HeadRescoreArgs))
        return fail("ds41 verify: unexpected head_q2_screen / head_rescore kernarg size");
    vjds41spec::HeadQ2ScreenArgs sc{};
    vjds41spec::HeadRescoreArgs hr{};
    std::memcpy(&sc, sab.data(), sizeof sc);
    std::memcpy(&hr, hab.data(), sizeof hr);
    if (!sc.dim || sc.dim != hr.dim || !sc.rows || sc.rows != hr.rows)
        return fail("ds41 verify: head_q2_screen / head_rescore geometry mismatch");
    if (!s.batch_toks_va) return fail("ds41 verify: batch_toks_va is not allocated for batched rescore");
    uint64_t sc_xb = 0, sc_xn = 0, hr_xb = 0, hr_xn = 0;
    if (!ds41_batch_base(plan, s, sd_sc.launch, sc.x, &sc_xb, &sc_xn, "head_q2_screen x", why) ||
        !ds41_batch_base(plan, s, sd_hr.launch, hr.x, &hr_xb, &hr_xn, "head_rescore x", why))
        return false;
    if (sc_xn != 4ull * sc.dim || hr_xn != 4ull * hr.dim || sc_xb != hr_xb)
        return fail("ds41 verify: head_q2_screen / head_rescore input hcur batch slot mismatch");
    if (!sc.logits || !sc.cand || !sc.bar || !hr.cand || sc.cand != hr.cand || !hr.bar || !hr.part)
        return fail("ds41 verify: head_q2_screen scratch buffers are incomplete");
    if (sd_sc.bar0_tropical && !sd_sc.bar0_va)
        return fail("ds41 verify: head_q2_screen BAR0 tropical collective has no VA");
    if (sd_hr.bar0_tropical && !sd_hr.bar0_va)
        return fail("ds41 verify: head_rescore BAR0 tropical collective has no VA");

    uint32_t ep1 = 1u, ep2 = 2u;
    if (!probe) {
        if (!ds41wire::room(s.handoff_epoch, 2)) return fail("DS41 verify: handoff epoch exhausted");
        ep1 = ds41_next_epoch(s.handoff_epoch);
        ep2 = ds41_next_epoch(s.handoff_epoch);
    }
    sc.x = sc_xb;
    sc.epoch = ep1;
    sc.M = M;
    hr.x = hr_xb;
    hr.out_pairs = s.batch_toks_va;
    hr.out_next = 0ull;
    hr.epoch = ep2;
    hr.M = M;

    vmling::VerifyStep st_sc{};
    st_sc.kind = vmling::VerifyStep::Kind::Kernel;
    st_sc.kernel_object = sd_sc.kernel_object;
    st_sc.grid_x = sd_sc.grid_x;
    st_sc.grid_y = 1u;
    st_sc.wg_x = sd_sc.wg_x;
    st_sc.barrier = true;
    st_sc.system_collective = (sd_sc.bar0_tropical != 0u);
    st_sc.bar0_tropical = (sd_sc.bar0_tropical != 0u);
    st_sc.bar0_tiles = sd_sc.bar0_tropical ? 1u : 0u;
    st_sc.bar0_epoch = sd_sc.bar0_tropical ? ep1 : 0u;
    st_sc.bar0_epoch_stream = sd_sc.bar0_tropical ? 1u : 0u;
    st_sc.bar0_va = sd_sc.bar0_tropical ? sd_sc.bar0_va : 0ull;
    st_sc.args.assign(reinterpret_cast<const uint8_t*>(&sc), reinterpret_cast<const uint8_t*>(&sc) + sizeof sc);
    out->push_back(std::move(st_sc));

    vmling::VerifyStep st_hr{};
    st_hr.kind = vmling::VerifyStep::Kind::Kernel;
    st_hr.kernel_object = sd_hr.kernel_object;
    st_hr.grid_x = sd_hr.grid_x;
    st_hr.grid_y = M;
    st_hr.wg_x = sd_hr.wg_x;
    st_hr.barrier = true;
    st_hr.system_collective = (sd_hr.bar0_tropical != 0u);
    st_hr.bar0_tropical = (sd_hr.bar0_tropical != 0u);
    st_hr.bar0_tiles = sd_hr.bar0_tropical ? 1u : 0u;
    st_hr.bar0_epoch = sd_hr.bar0_tropical ? ep2 : 0u;
    st_hr.bar0_epoch_stream = sd_hr.bar0_tropical ? 1u : 0u;
    st_hr.bar0_va = sd_hr.bar0_tropical ? sd_hr.bar0_va : 0ull;
    st_hr.args.assign(reinterpret_cast<const uint8_t*>(&hr), reinterpret_cast<const uint8_t*>(&hr) + sizeof hr);
    out->push_back(std::move(st_hr));
    return true;
}

// ---- VEGAJET_DS41_VERIFY helpers: k7_gu-only batch, k7_down-only batch, and dense trunk 2D register tile ------
// k7_gu batched M-token step (used when VJ_DS41_FUSE_ATTN_BOUNDARY=1 folds k7_down + hc_post + next-layer Attn
// hc_pre into the next layer's hc_attn_boundary_fused launch: k7_gu still runs once over all M tokens and the
// fused boundary runs per token, so the verify plan mirrors the fused Raw plan instead of falling back to serial).
bool ds41_k7_gu_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t sa_gu, uint32_t M,
                     std::vector<vmling::VerifyStep>* out, std::string* why, bool probe) {
    (void)probe;
    const auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (M < 1u || M > 6u) return fail("ds41 verify: k7 verify needs M = 1..6");
    if (!s.standalone_args || sa_gu >= s.standalone_args->size() || sa_gu >= s.standalone.size())
        return fail("ds41 verify: missing k7 gu standalone args");
    const auto& gab = (*s.standalone_args)[sa_gu];
    const bool gu_fused_q = (gab.size() == sizeof(vjds41spec::K7GuFusedArgs));
    if (!gu_fused_q && gab.size() != sizeof(vjds41spec::K7GuArgs))
        return fail("ds41 verify: unexpected k7 gu kernarg size");
    vjds41spec::K7GuArgs ga{};
    vjds41spec::K7GuFusedArgs gf{};
    if (gu_fused_q) std::memcpy(&gf, gab.data(), sizeof gf);
    else std::memcpy(&ga, gab.data(), sizeof ga);
    uint64_t g_gate = 0, g_up = 0, g_estride = 0, g_shgate = 0, g_shup = 0;
    uint64_t g_x = 0, g_xs = 0, g_xsum = 0, g_idx = 0, g_eaq = 0, g_eas = 0, g_easum = 0, g_status = 0;
    uint32_t g_dim = 0, g_inter = 0, g_q3 = 0, g_w4 = 0, g_experts = 0;
    float g_lim = 0.0f;
    if (gu_fused_q) {
        g_gate = gf.gate_img; g_up = gf.up_img; g_estride = gf.expert_stride;
        g_shgate = gf.sh_gate_img; g_shup = gf.sh_up_img;
        g_x = gf.x; g_idx = gf.idx; g_eaq = gf.eaq; g_eas = gf.eas; g_easum = gf.easum; g_status = gf.status;
        g_dim = gf.dim; g_inter = gf.inter; g_q3 = gf.q3_stride; g_w4 = gf.w4_stride;
        g_experts = gf.experts; g_lim = gf.swiglu_limit;
    } else {
        g_gate = ga.gate_img; g_up = ga.up_img; g_estride = ga.expert_stride;
        g_shgate = ga.sh_gate_img; g_shup = ga.sh_up_img;
        g_x = ga.xq; g_xs = ga.xs; g_xsum = ga.xsum; g_idx = ga.idx;
        g_eaq = ga.eaq; g_eas = ga.eas; g_easum = ga.easum; g_status = ga.status;
        g_dim = ga.dim; g_inter = ga.inter; g_q3 = ga.q3_stride; g_w4 = ga.w4_stride;
        g_experts = ga.experts; g_lim = ga.swiglu_limit;
    }
    if (g_dim != vjverify::kVerifyDim || g_inter != vjverify::kVerifyInter)
        return fail("ds41 verify: k7 MoE shape is not the fixed 5120 x 768 verify geometry");
    uint64_t xq_b = 0, xs_b = 0, xsum_b = 0, idx_b = 0, eaq_b = 0, eas_b = 0, easum_b = 0;
    uint64_t xq_n = 0, xs_n = 0, xsum_n = 0, idx_n = 0, eaq_n = 0, eas_n = 0, easum_n = 0;
    const uint32_t l_gu = s.standalone[sa_gu].launch;
    if (!ds41_batch_base(plan, s, l_gu, g_x, &xq_b, &xq_n, gu_fused_q ? "k7 fused fr" : "k7 xq", why) ||
        (!gu_fused_q && (!ds41_batch_base(plan, s, l_gu, g_xs, &xs_b, &xs_n, "k7 xs", why) ||
                         !ds41_batch_base(plan, s, l_gu, g_xsum, &xsum_b, &xsum_n, "k7 xsum", why))) ||
        !ds41_batch_base(plan, s, l_gu, g_idx, &idx_b, &idx_n, "k7 idx", why) ||
        !ds41_batch_base(plan, s, l_gu, g_eaq, &eaq_b, &eaq_n, "k7 eaq", why) ||
        !ds41_batch_base(plan, s, l_gu, g_eas, &eas_b, &eas_n, "k7 eas", why) ||
        !ds41_batch_base(plan, s, l_gu, g_easum, &easum_b, &easum_n, "k7 easum", why))
        return false;
    const uint64_t dim = g_dim, inter = g_inter, nb_k = dim / 32u, nb_o = inter / 32u;
    if ((gu_fused_q ? (xq_n != 4ull * dim)
                    : (xq_n != dim || xs_n != nb_k * 4u || xsum_n != nb_k * 4u)) ||
        idx_n != 6u * 4u ||
        eaq_n != 7ull * inter || eas_n != 7ull * nb_o * 4u || easum_n != 7ull * nb_o * 4u)
        return fail("ds41 verify: k7 gu value token stride does not match the M-token verify ABI");
    const char* gu_name = ds41_verify_gu_symbol(M);
    const uint64_t ko_gu = s.ds41_verify_k.count(gu_name) ? s.ds41_verify_k.at(gu_name) : 0ull;
    if (!ko_gu) return fail("ds41 verify: the selected vj_ds41_verify_m4/m6 object is not loaded");
    vjverify::VerifyGuMArgs gu{};
    gu.gate_img = g_gate; gu.up_img = g_up; gu.expert_stride = g_estride;
    gu.sh_gate_img = g_shgate; gu.sh_up_img = g_shup;
    gu.xq = xq_b; gu.xs = xs_b; gu.xsum = xsum_b; gu.idx = idx_b;
    gu.eaq = eaq_b; gu.eas = eas_b; gu.easum = easum_b; gu.status = g_status;
    gu.M = M; gu.dim = g_dim; gu.inter = g_inter; gu.q3_stride = g_q3; gu.w4_stride = g_w4;
    gu.experts = g_experts; gu.swiglu_limit = g_lim;
    gu.flags = gu_fused_q ? vjverify::kVerifyGuInputFp32 : 0u;
    // The fused-attn-boundary path pairs this gu with vj_ds41_hc_attn_boundary_fused (unmodified lossless down),
    // so CoPrune remains disarmed here to keep the gu/down expert sets identical.
    gu.w = 0ull;
    gu.coprune_flags = 0u; gu.coprune_kmin = 2u; gu.coprune_max_unique = 0u; gu.coprune_wmin = 0.0f;
    return ds41_append_gu(s, ko_gu, gu, out) || fail("ds41 verify: missing GU prep or scratch");
}

// k7_down batched M-token step (used for a hybrid VJ_DS41_HYBRID_Q2_LAYERS k7_q2 layer whose per-token k7_q2
// outputs feed one shared vj_verify_down launch, and as the down half of the k7_gu pair).
bool ds41_k7_down_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks, RankState& s,
                       uint32_t sa_down, uint32_t M, bool down_v3, std::vector<vmling::VerifyStep>* out,
                       std::string* why, bool probe) {
    const uint32_t tp = static_cast<uint32_t>(ranks.size());
    const uint64_t rx_bytes = s.rx_bytes;
    const auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (M < 1u || M > 6u) return fail("ds41 verify: k7 verify needs M = 1..6");
    if (!s.standalone_args || sa_down >= s.standalone_args->size() || sa_down >= s.standalone.size())
        return fail("ds41 verify: missing k7 down standalone args");
    const auto& dab = (*s.standalone_args)[sa_down];
    if (dab.size() != sizeof(vjds41spec::K7DownArgs)) return fail("ds41 verify: unexpected k7 down kernarg size");
    vjds41spec::K7DownArgs da{};
    std::memcpy(&da, dab.data(), sizeof da);
    const bool hc_post = (da.hc != 0ull || da.post != 0ull || da.comb != 0ull);
    if (hc_post && (!da.hc || !da.post || !da.comb))
        return fail("ds41 verify: fused k7 hc_post needs hc, post and comb together");
    if (da.inter != vjverify::kVerifyInter)
        return fail("ds41 verify: k7 MoE shape is not the fixed 5120 x 768 verify geometry");
    const uint32_t l_down = s.standalone[sa_down].launch;
    uint64_t w_b = 0, w_n = 0, fo_b = 0, fo_n = 0;
    uint64_t eaq_b = 0, eas_b = 0, easum_b = 0, idx_b = 0;
    uint64_t eaq_n = 0, eas_n = 0, easum_n = 0, idx_n = 0;
    if (!ds41_batch_base(plan, s, l_down, da.w, &w_b, &w_n, "k7 down weights", why)) return false;
    if (!ds41_batch_base(plan, s, l_down, da.ar.out, &fo_b, &fo_n, "k7 AllReduce output", why)) return false;
    if (!ds41_batch_base(plan, s, l_down, da.eaq, &eaq_b, &eaq_n, "k7 eaq", why) ||
        !ds41_batch_base(plan, s, l_down, da.eas, &eas_b, &eas_n, "k7 eas", why) ||
        !ds41_batch_base(plan, s, l_down, da.easum, &easum_b, &easum_n, "k7 easum", why) ||
        !ds41_batch_base(plan, s, l_down, da.idx, &idx_b, &idx_n, "k7 idx", why))
        return false;
    const uint64_t dim = vjverify::kVerifyDim, inter = da.inter, nb_o = inter / 32u;
    if (fo_n != 4ull * dim) return fail("ds41 verify: k7 AllReduce output value is not fp32 [dim]");
    if (w_n != 6u * 4u || eaq_n != 7ull * inter || eas_n != 7ull * nb_o * 4u || easum_n != 7ull * nb_o * 4u ||
        idx_n != 6u * 4u)
        return fail("ds41 verify: k7 value token stride does not match the M-token verify ABI");
    uint64_t hc_b = 0, post_b = 0, comb_b = 0, hc_n = 0, post_n = 0, comb_n = 0;
    if (hc_post) {
        if (!ds41_batch_base(plan, s, l_down, da.hc, &hc_b, &hc_n, "k7 hc", why) ||
            !ds41_batch_base(plan, s, l_down, da.post, &post_b, &post_n, "k7 post", why) ||
            !ds41_batch_base(plan, s, l_down, da.comb, &comb_b, &comb_n, "k7 comb", why))
            return false;
        if (hc_n != 16ull * dim || post_n != 16ull || comb_n != 64ull)
            return fail("ds41 verify: k7 hc_post value token widths do not match fp32 [4][dim] / [4] / [16]");
    }
    (void)nb_o;
    const char* down_name = ds41_verify_down_symbol(M, down_v3);
    const uint64_t ko_down = s.ds41_verify_k.count(down_name) ? s.ds41_verify_k.at(down_name) : 0ull;
    if (!ko_down) return fail("ds41 verify: the selected vj_ds41_verify_m4/m6 object is not loaded");
    vjverify::VerifyDownMArgs dn{};
    dn.down_img = da.down_img; dn.expert_stride = da.expert_stride; dn.sh_down_img = da.sh_down_img;
    dn.eaq = eaq_b; dn.eas = eas_b; dn.easum = easum_b; dn.idx = idx_b; dn.w = w_b; dn.status = da.status;
    dn.M = M; dn.dim = static_cast<uint32_t>(dim); dn.inter = da.inter; dn.q3_stride = da.q3_stride;
    dn.w4_stride = da.w4_stride; dn.experts = da.experts;
    dn.hc = hc_b; dn.post = post_b; dn.comb = comb_b;
    // The hybrid k7_q2 consumer runs its gate/up per token (not through vj_verify_gu_m4/m6), so CoPrune stays
    // disarmed here; otherwise down would prune against an unpruned gu activation table.
    dn.coprune_flags = 0u; dn.coprune_kmin = 2u; dn.coprune_max_unique = 0u; dn.coprune_wmin = 0.0f;
    vmar::ArTileDesc ar{};
    static_assert(sizeof(ar) == sizeof(da.ar), "ArTileDesc ABI twin");
    std::memcpy(&ar, &da.ar, sizeof ar);
    ar.partial = fo_b;
    ar.out = fo_b;
    ar.rows = static_cast<uint32_t>(M * dim);
    ar.tile_rows = vjverify::verify_down_descriptor_tile_rows(M);
    ar.reserved[0] |= vmar::kArFlagFp16Wire;
    ar.reserved[1] = ar.rows;
    ar.epoch = probe ? 1u : ds41_next_epoch(s.epoch);
    if (ar.n != 3u || !ar.epoch || ar.tile_rows < 512u || (ar.tile_rows & 7u))
        return fail("ds41 verify: BAR0 AllReduce descriptor is not a 3-card FP16-wire tile with tile_rows >= 512");
    if (vmar::ar_tiles(ar) > ::ds41::guards::kArFlagTiles)
        return fail("ds41 verify: BAR0 AllReduce needs " + std::to_string(vmar::ar_tiles(ar)) +
                    " tiles > 64 flag slots (tile 64 aliases tile 0)");
    if (tp > 1u && rx_bytes) {
        const auto rx = ::ds41::guards::rx_fits(M, tp, static_cast<uint32_t>(dim), 2u, rx_bytes);
        if (!rx.fits)
            return fail("ds41 verify: BAR0 AllReduce RX payload exceeds the receive buffer (" + std::to_string(rx.need_bytes) +
                        " B > " + std::to_string(rx.capacity_bytes) + " B)");
    }
    if (!ar.rx || !ar.flag || !ar.out)
        return fail("ds41 verify: BAR0 descriptor lacks its receive / flag / output VA");
    for (uint32_t c = 0; c < 3u; ++c)
        if (!ar.peer_rx[c] || !ar.peer_flag[c]) return fail("ds41 verify: BAR0 descriptor lacks peer receive / flag buffers");
    dn.ar = ar;
    return ds41_append_down(ranks, s, ko_down, dn, down_v3, out, why);
}

// Build one (trunk GEMV) or two (compatible dual pair) M-token dispatches.
// A declined promotion leaves the original per-token launch intact.
static_assert(sizeof(vjdensev2::Args) <= sizeof(BatchDispatch::kernarg));

// Retarget only surviving v5 packets after fusion, before full-table caching.
// Keep per-run templates canonical for consumer matchers. No grid/patch changes.
void ds41_promote_m6_dense(const RankState& s, std::vector<BatchDispatch>& ds, uint32_t M) {
    if (M != 5 && M != 6) return;
    for (unsigned f : {vjdensev3::kQ8, vjdensev3::kW4A8}) {
        const auto src = s.ds41_verify_k.find(vjsol::dense[1][f]);
        const auto dst = s.ds41_verify_k.find(kM6TurboDense[f - 1]);
        if (src == s.ds41_verify_k.end() || dst == s.ds41_verify_k.end() || !src->second || !dst->second) continue;
        for (auto& d : ds) {
            vjsol::DualArgs a;
            if (d.kernel_object != src->second || d.kernarg_bytes != sizeof a || d.wg_x != vjsol::threads ||
                d.grid_y != 1 || d.grid_z != 1 || d.system_collective || d.bar0_collective) continue;
            std::memcpy(&a, d.kernarg, sizeof a);
            if (a.M == M && a.format == f && !a.flags && a.cols && !(a.cols % (f == vjdensev3::kQ8 ? 512 : 1024)) &&
                d.grid_x == vjsol::grid(a) * vjsol::threads)
                d.kernel_object = dst->second;
        }
    }
}

DenseSwitches ds41_dense_switches(uint32_t M) {
    return {ds41_verify_env_on("VJ_DS41_VERIFY_DENSE_PAIR"), M > 6 || vmds41::verify_v5_sources_on(),
            vjultra::active(M), M == 2 && vmds41::verify_lean_m2_on(),
            M >= 2 && M <= 6 && ds41_verify_dense_tile_fuse_on(),
            M > 4 && M <= 6 && vmds41::verify_dense_v6_on(), M > 6 || ds41_verify_qkv_dual_on(),
            vjtm::enabled()};
}

bool ds41_dense_trunk_steps(const vmplan::TokenPlan& plan, const RankState& s, uint32_t launch_li, size_t sa_idx,
                            uint32_t M, std::vector<vmling::VerifyStep>* out, std::string* why, bool fast,
                            const DenseSwitches& switches) {
    if (launch_li >= plan.launches.size() || sa_idx >= s.standalone.size()) return false;
    const auto& l = plan.launches[launch_li];
    const auto& sd = s.standalone[sa_idx];
    if (sd.launch != launch_li) return false;
    const bool weight_once = M > 6 || s.ds41_verify_dense != vmds41::VerifyDense::Off;
    const bool v4 = M > 6 || s.ds41_verify_dense == vmds41::VerifyDense::V4;
    const bool v3 = s.ds41_verify_dense == vmds41::VerifyDense::V3;
    if (!weight_once && !s.ds41_verify_reg_tile) return false;
    if (weight_once && (M > s.batch_M || sd.bar0_epoch_off != UINT32_MAX || sd.bar0_ar_tiles || sd.bar0_tropical)) return false;
    if (l.tag != vmds41::kTagTrunkGemv && l.tag != vmds41::kTagTrunkGemvDual) return false;
    if (!s.standalone_args || sa_idx >= s.standalone_args->size()) return false;
    const auto& tmpl = (*s.standalone_args)[sa_idx];
    if (tmpl.size() != sd.kernarg_bytes) return false;
    const auto kernel = [&](const char* name) -> uint64_t {
        if (!name) return 0;
        const auto it = s.ds41_verify_k.find(name);
        return it == s.ds41_verify_k.end() ? 0u : it->second;
    };
    const uint64_t legacy_ko = weight_once ? 0u : kernel(ds41_dense_symbol(M, fast));
    if (!weight_once && !legacy_ko) return false;
    const auto u64 = [&](size_t off) -> uint64_t {
        uint64_t v = 0;
        if (off + 8u <= tmpl.size()) std::memcpy(&v, tmpl.data() + off, 8u);
        return v;
    };
    const auto u32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        if (off + 4u <= tmpl.size()) std::memcpy(&v, tmpl.data() + off, 4u);
        return v;
    };
    const auto push_sol = [&](vjsol::DualArgs a) {
        const bool mega_pair = switches.mega && a.rows_b && a.format == vjdensev3::kW4A8;
        const bool mega_wob = switches.mega && M >= 2 && !a.rows_b && a.rows_a == 5120 &&
                              a.format == vjdensev3::kW4A4 && (a.cols == 2048 || a.cols == 3072 || a.cols == 4096);
        const bool stream = !mega_pair && M >= 2u && switches.pair_stream && (a.format == vjdensev3::kQ8 || a.format == vjdensev3::kW4A8);
        if (M > vjburst::width || !v4 || !switches.sol ||
            a.cols % (M > 6 || stream ? 256u : a.format == vjdensev3::kQ8 ? 512u :
                      a.format == vjdensev3::kW4A4 ? 256u : 1024u)) return false;
        const auto ko = kernel(M == 1u ? vjsol::dense_m1[a.format]
                               : switches.ultra ? (M == 2 ? vjsol::dense_m2 : vjultra::dense3)[a.format]
                               : stream ? vjsol::stream_symbols[M > 6 ? 2 : M > 4][a.format - 1]
                               : switches.lean_m2 ? vjsol::dense_m2[a.format]
                               : M > 6 ? vjburst::dense[a.format] : vjsol::dense[M > 4][a.format]);
        if (!ko) return false;
        const auto append = [&](uint64_t object, uint32_t wg, uint32_t gx, uint32_t gy, const auto& args) {
            vmling::VerifyStep st;
            st.kernel_object = object;
            st.wg_x = wg; st.grid_x = gx * wg; st.grid_y = gy;
            const auto* p = reinterpret_cast<const uint8_t*>(&args);
            st.args.assign(p, p + sizeof args);
            out->push_back(std::move(st));
        };
        // VJ_DS41_VERIFY_DENSE_TILE_FUSE=1: absorb the standalone quant packet into the
        // dense consumer's per-work-group raw-FP32 staging prologue (zero cross-wave wait).
        // Flags become kFuseQ and x_tok_bytes keeps the raw FP32 token stride.
        const bool raw_fuse = !mega_wob && !stream && !switches.ultra && a.flags != 0u && switches.tile_fuse &&
            !((a.x | a.x_tok_bytes) & 15u) && a.x_tok_bytes >= 4u * a.cols && a.format <= vjdensev3::kW4A8 &&
            kernel(vjsol::dense_fq[M > 4u][a.format]);
        if (raw_fuse) {
            const uint64_t fqko = kernel(vjsol::dense_fq[M > 4u][a.format]);
            a.xs = 0u;
            a.xs_tok_bytes = 0u;
            a.flags = vjdensev2::kFuseQ;
            append(fqko, vjsol::threads, vjsol::grid(a), 1, a);
            return true;
        }
        // Keep quantization once per input even under macro fusion. Repeating
        // it in every output WG lost the Card-0 screen (see W50A).
        if (a.flags) {
            const auto scratch = s.ds41_verify_v3_scratch;
            if (!scratch || scratch % 16 || s.ds41_verify_v3_scratch_bytes < (M > 6 ? 2u : 1u) * vjsol::quant_bytes || !kernel(vjsol::prep)) return false;
            const auto q = vjsol::prepare(a, scratch);
            const auto g = vjsol::quant_grid(q);
            append(kernel(vjsol::prep), vjsol::quant_threads, g.x, g.y, q);
        }
        if (stream) {
            append(ko, vjsol::threads, vjsol::stream_grid(a), M > 6 && a.format == vjdensev3::kQ8 ? 2u : 1u, a);
            return true;
        }
        // Same DualArgs, pre-quantized activations: promote the M 5..6 W4A8/W4A4
        // trunk GEMVs to the barrier-once v6 kernel. Q-B (K = 1280) stays on v5,
        // which is what fold_chain matches when it folds into the macro chain.
        if (!mega_pair && !mega_wob && switches.dense_v6 && vjdv6::supported(a)) {
            if (const auto k6 = kernel(vjdv6::symbol(a.format))) {
                append(k6, vjdv6::threads(a.format), vjdv6::grid(a), 1, a);
                return true;
            }
        }
        append(ko, vjsol::threads, vjsol::grid(a), 1, a);
        return true;
    };
    const auto push_step = [&](const vjdensetile::VerifyDenseTileArgs& dt) {
        vmling::VerifyStep st;
        st.kind = vmling::VerifyStep::Kind::Kernel;
        st.grid_y = 1;
        st.barrier = true;
        if (weight_once) {
            const vjdensev2::Args a{dt.w, dt.ws, dt.x, dt.xs, dt.y, dt.rows, dt.cols, dt.format, dt.flags,
                                   dt.M, dt.x_tok_bytes, dt.xs_tok_bytes, dt.y_tok_bytes};
            if (!vjdensev2::compatible(a, vjburst::width)) return false;
            if (push_sol(vjsol::single(a))) return true;
            if (M > 6) return false; // never pass wide descriptors to legacy tiles
            st.kernel_object = kernel(v4 ? vjdensev4::symbol(M, a.format) : v3 ? vjdensev3::symbol(M, a.format) : vjdensev2::symbol(M, a.format));
            if (!st.kernel_object) return false;
            st.wg_x = v4 ? vjdensev4::threads(a.rows) : v3 ? vjdensev3::kThreads : vjdensev2::kThreads;
            st.grid_x = (v4 ? vjdensev4::grid(a.rows) : v3 ? vjdensev3::grid(a.rows) : vjdensev2::grid(a.rows)) * st.wg_x;
            st.args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
        } else {
            st.kernel_object = legacy_ko;
            st.wg_x = fast ? vjfastdense::kThreads : vjdensetile::kThreads;
            st.grid_x = (fast ? vjfastdense::dense_tile_grid(dt.rows) : vjdensetile::dense_tile_grid(dt.rows)) * st.wg_x;
            st.args.assign(reinterpret_cast<const uint8_t*>(&dt), reinterpret_cast<const uint8_t*>(&dt) + sizeof dt);
        }
        out->push_back(std::move(st));
        return true;
    };
    if (l.tag == vmds41::kTagTrunkGemvDual) {
        if (tmpl.size() != 96u) return false;
        const uint64_t w_a = u64(0), ws_a = u64(8), w_b = u64(16), ws_b = u64(24);
        const uint64_t x = u64(32), xs = u64(40), y_a = u64(48), y_b = u64(56);
        const uint32_t rows_a = u32(64), rows_b = u32(68), cols = u32(72), flags = u32(84);
        // dual_ultra uses the same descriptor as dual: its workgroup geometry
        // is not a flag. Accept only the known Q8 and W4A8 codecs, not fused RMS.
        if ((flags != 0u && (!weight_once || (flags != vjdensetile::kQ8 && flags != vjdensetile::kW4A8))) ||
            !rows_a || !rows_b || !cols || (cols & 31u) || cols > vjdensetile::kMaxCols) return false;
        const uint32_t nb = cols >> 5;
        uint64_t x_b = 0, x_n = 0, xs_b = 0, xs_n = 0, ya_b = 0, ya_n = 0, yb_b = 0, yb_n = 0;
        if (!ds41_batch_base(plan, s, launch_li, x, &x_b, &x_n, "dense tile x", why) ||
            !ds41_batch_base(plan, s, launch_li, xs, &xs_b, &xs_n, "dense tile xs", why) ||
            !ds41_batch_base(plan, s, launch_li, y_a, &ya_b, &ya_n, "dense tile y_a", why) ||
            !ds41_batch_base(plan, s, launch_li, y_b, &yb_b, &yb_n, "dense tile y_b", why))
            return false;
        if (x_n < cols || xs_n < uint64_t(nb) * 4u || ya_n < uint64_t(rows_a) * 4u ||
            yb_n < uint64_t(rows_b) * 4u || (weight_once && (x_n > UINT32_MAX || xs_n > UINT32_MAX ||
                                                           ya_n > UINT32_MAX || yb_n > UINT32_MAX)))
            return false;
        vjdensetile::VerifyDenseTileArgs da{};
        da.w = w_a; da.ws = ws_a; da.x = x_b; da.xs = xs_b; da.y = ya_b;
        da.rows = rows_a; da.cols = cols; da.format = flags ? flags : vjdensetile::kQ8; da.M = M;
        da.x_tok_bytes = x_n; da.xs_tok_bytes = xs_n; da.y_tok_bytes = ya_n;
        vjdensetile::VerifyDenseTileArgs db = da;
        db.w = w_b; db.ws = ws_b; db.y = yb_b; db.rows = rows_b; db.y_tok_bytes = yb_n;
        if ((v3 || v4) && switches.qkv_dual &&
            (da.format == vjdensev3::kQ8 || da.format == vjdensev3::kW4A8)) {
            vjdensev3::DualArgs du{};
            du.w_a = w_a; du.ws_a = ws_a; du.w_b = w_b; du.ws_b = ws_b;
            du.x = x_b; du.xs = xs_b; du.y_a = ya_b; du.y_b = yb_b;
            du.rows_a = rows_a; du.rows_b = rows_b; du.cols = cols; du.format = da.format;
            du.flags = 0u; du.M = M;
            du.x_tok_bytes = static_cast<uint32_t>(x_n);
            du.xs_tok_bytes = static_cast<uint32_t>(xs_n);
            du.y_a_tok_bytes = static_cast<uint32_t>(ya_n);
            du.y_b_tok_bytes = static_cast<uint32_t>(yb_n);
            if (vjdensev3::dual_compatible(du, vjburst::width) && push_sol(du)) return true;
            if (M > 6) return false;
            const bool dual_v4 = v4 && (rows_a + rows_b >= 2560u);
            const uint64_t dko = kernel(dual_v4 ? vjdensev4::dual_symbol(M) : vjdensev3::dual_symbol(M));
            if (dko && vjdensev3::dual_compatible(du)) {
                vmling::VerifyStep st;
                st.kind = vmling::VerifyStep::Kind::Kernel;
                st.grid_y = 1u;
                st.barrier = true;
                st.kernel_object = dko;
                st.wg_x = dual_v4 ? vjdensev4::threads(rows_a + rows_b) : vjdensev3::kThreads;
                st.grid_x = (dual_v4 ? vjdensev4::dual_grid(rows_a, rows_b) : vjdensev3::dual_grid(rows_a, rows_b)) * st.wg_x;
                st.args.assign(reinterpret_cast<const uint8_t*>(&du),
                               reinterpret_cast<const uint8_t*>(&du) + sizeof du);
                out->push_back(std::move(st));
                return true;
            }
        }
        const size_t prev = out->size();
        if (push_step(da) && push_step(db)) return true;
        out->resize(prev);
        return false;
    }
    // kTagTrunkGemv: TrunkGemvBArgs (64 B) or TrunkGemvSplitArgs (80 B). The dense tile always runs the full rows
    // in one weight-once M-token pass; split-K is an M=1 occupancy device only.
    if (tmpl.size() != 64u && tmpl.size() != 80u) return false;
    const uint64_t w = u64(0), ws = u64(8), x = u64(16), xs = u64(24), y = u64(32);
    const uint32_t rows = u32(40), cols = u32(44), fmt = u32(48), flags = u32(52);
    if (!rows || !cols || (cols & 31u) || cols > vjdensetile::kMaxCols || fmt > vjdensetile::kW4A8) return false;
    const bool fuse_q = (flags & 1u) != 0u;
    if (flags & ~1u) return false;
    const uint32_t nb = cols >> 5;
    uint64_t x_b = 0, x_n = 0, xs_b = 0, xs_n = 0, y_b = 0, y_n = 0;
    if (!ds41_batch_base(plan, s, launch_li, x, &x_b, &x_n, "dense tile x", why)) return false;
    if (!fuse_q) {
        if (!ds41_batch_base(plan, s, launch_li, xs, &xs_b, &xs_n, "dense tile xs", why)) return false;
        const uint64_t x_exp = (fmt == vjdensetile::kW4A4) ? uint64_t(cols) / 2u : uint64_t(cols);
        const uint64_t xs_exp = (fmt == vjdensetile::kW4A4) ? uint64_t(nb) * 8u : uint64_t(nb) * 4u;
        if (x_n < x_exp || xs_n < xs_exp) return false;
    } else {
        if (x_n < 4ull * cols) return false;
        xs_b = 0; xs_n = 0;
    }
    if (!ds41_batch_base(plan, s, launch_li, y, &y_b, &y_n, "dense tile y", why)) return false;
    if (y_n < uint64_t(rows) * 4u || (weight_once && (x_n > UINT32_MAX || xs_n > UINT32_MAX || y_n > UINT32_MAX))) return false;
    vjdensetile::VerifyDenseTileArgs dt{};
    dt.w = w; dt.ws = ws; dt.x = x_b; dt.xs = xs_b; dt.y = y_b;
    dt.rows = rows; dt.cols = cols; dt.format = fmt;
    dt.flags = fuse_q ? vjdensetile::kFlagFuseQ : 0u;
    dt.M = M;
    dt.x_tok_bytes = x_n; dt.xs_tok_bytes = xs_n; dt.y_tok_bytes = y_n;
    return push_step(dt);
}

namespace {
#pragma pack(push, 1)
struct SlotFp4Args { uint64_t src, dst; uint32_t rows, dim, mode, dst_stride; };
struct SlotPoolArgs { uint64_t value, gate, norm_w, pool, lat; uint32_t pos, ratio, dim; float eps; };
struct SlotScoreArgs { uint64_t iq, ikey, iw, score; uint32_t n, heads, dim; };
struct SlotSelectArgs { uint64_t score, sel, cand_mask; uint32_t n, flags, block_size, topk_blocks; };
#pragma pack(pop)
static_assert(sizeof(SlotFp4Args) == 32 && sizeof(SlotPoolArgs) == 56 &&
              sizeof(SlotScoreArgs) == 44 && sizeof(SlotSelectArgs) == 40, "slot idx scalar ABIs");

template <class T> bool slot_load(const std::vector<uint8_t>& b, T& t) {
    if (b.size() != sizeof(T)) return false;
    std::memcpy(&t, b.data(), sizeof t);
    return true;
}
// v = base + side * stride, solved exactly from two distinct slot ids.
bool slot_solve(uint64_t v0, uint32_t s0, uint64_t v1, uint32_t s1, uint64_t* base, uint64_t* stride) {
    if (s0 == s1 || !base || !stride) return false;
    const __int128 ds = static_cast<int64_t>(s1) - static_cast<int64_t>(s0);
    const __int128 dv = static_cast<__int128>(v1) - static_cast<__int128>(v0);
    if (dv % ds != 0) return false;
    const __int128 st = dv / ds;
    const __int128 bs = static_cast<__int128>(v0) - static_cast<__int128>(s0) * st;
    if (st < 0 || bs < 0 || st > static_cast<__int128>(UINT64_MAX) || bs > static_cast<__int128>(UINT64_MAX)) return false;
    *base = static_cast<uint64_t>(bs);
    *stride = static_cast<uint64_t>(st);
    return true;
}
// Packed token rows are linear: row m = base + m * stride.
bool slot_linear(uint64_t v0, uint64_t v1, uint64_t* base, uint64_t* stride) {
    if (v1 < v0 || !base || !stride) return false;
    *base = v0;
    *stride = v1 - v0;
    return true;
}
bool slot_linear_u32(uint64_t v0, uint64_t v1, uint64_t* base, uint32_t* stride) {
    uint64_t st = 0;
    if (!slot_linear(v0, v1, base, &st) || st > UINT32_MAX) return false;
    *stride = static_cast<uint32_t>(st);
    return true;
}
}  // namespace

bool ds41_slot_batch_steps(const vmplan::TokenPlan& plan, RankState& s, uint32_t launch_li, size_t sa_idx,
                           const ds41slots::DecodeBatchPlan& b, std::vector<BatchDispatch>* out,
                           std::string* why) {
    using namespace vjslot;
    if (!out || launch_li >= plan.launches.size() || sa_idx >= s.standalone.size()) {
        if (why) *why = "slot batch: launch index out of range";
        return false;
    }
    const auto& l = plan.launches[launch_li];
    const auto& sd = s.standalone[sa_idx];
    const auto fail = [&](const char* m) { if (why) *why = m; return false; };
    if (sd.launch != launch_li || !sd.kernel_object) return fail("slot batch: standalone mismatch");
    if (l.attrs.count("draft_only")) return fail("slot batch: draft-only launch");
    const uint32_t M = b.M;
    if (M < 2u || M > kMaxRows || M != b.planned_M ||
        M > std::min({s.batch_M, s.hybrid_verify_rows, s.max_batch_slots}))
        return fail("slot batch: root batch exceeds bound workspace");
    uint32_t slot_mask = 0u;
    uint32_t max_pos = 0u;
    const uint32_t sid0 = b.slot_ids[0], sid1 = b.slot_ids[1];
    for (uint32_t m = 0; m < M; ++m) {
        if (b.parent_row[m] != ds41slots::DecodeBatchPlan::root) return fail("slot batch: non-root row");
        const uint32_t sid = b.slot_ids[m];
        if (sid >= s.max_batch_slots || sid >= 16u || (slot_mask & (1u << sid)))
            return fail("slot batch: duplicate or invalid slot id");
        slot_mask |= 1u << sid;
        if (b.rows[m].slot != sid || b.rows[m].pos != b.slot_pos[m]) return fail("slot batch: row/slot mismatch");
        if (b.slot_pos[m] > max_pos) max_pos = b.slot_pos[m];
    }
    if (sid0 == sid1) return fail("slot batch: duplicate slot");
    // Two probes reconstruct every packed-row stride and persistent slot stride.
    std::vector<uint8_t> r0, r1;
    uint64_t r0_ko = 0, r1_ko = 0;
    uint32_t r0_gx = 0, r1_gx = 0, r0_gy = 0, r1_gy = 0, r0_wg = 0, r1_wg = 0;
    {
        std::vector<vmling::VerifyStep> one;
        if (!ds41_single_token_step(plan, s, launch_li, sa_idx, 0u, b.slot_pos[0], &one, nullptr, true, sid0, 0u) ||
            one.size() != 1u) return fail("slot batch: row 0 probe failed");
        r0 = std::move(one[0].args);
        r0_ko = one[0].kernel_object; r0_gx = one[0].grid_x; r0_gy = one[0].grid_y; r0_wg = one[0].wg_x;
        one.clear();
        if (!ds41_single_token_step(plan, s, launch_li, sa_idx, 1u, b.slot_pos[1], &one, nullptr, true, sid1, 0u) ||
            one.size() != 1u) return fail("slot batch: row 1 probe failed");
        r1 = std::move(one[0].args);
        r1_ko = one[0].kernel_object; r1_gx = one[0].grid_x; r1_gy = one[0].grid_y; r1_wg = one[0].wg_x;
    }
    const uint32_t wg = sd.wg_x ? sd.wg_x : 256u;
    const auto ko = [&](const char* sym) -> uint64_t {
        const auto it = s.ds41_verify_k.find(sym);
        return it == s.ds41_verify_k.end() ? 0u : it->second;
    };
    std::vector<BatchDispatch> built;
    const uint32_t pos0 = b.slot_pos[0], pos1 = b.slot_pos[1];
    // ---- rope/ring slot batch ----
    if (l.tag == vmds41::kTagCsaRopeRingFused && sd.symbol == "vj_ds41_rope_ring_fused") {
        vjds41spec::RopeRingFusedArgs a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || a0.m != 1u || a0.rope.n == 0u ||
            a0.rope.n > vjds41spec::kRopeMultiMax || a0.ring_task >= a0.rope.n ||
            sd.grid_y != 1u || wg != 256u) return fail("slot batch: invalid rope ABI");
        const uint64_t k = ko(kSlotRopeSymbol);
        if (!k) return fail("slot batch: missing slot rope kernel");
        SlotRopeArgs o{};
        if (!slot_solve(a0.ring_dst, sid0, a1.ring_dst, sid1, &o.ring_dst_base, &o.ring_dst_stride))
            return fail("slot batch: rope ring slot solve");
        o.n = a0.rope.n; o.ring_task = a0.ring_task; o.ring_slots = a0.ring_slots;
        o.D = a0.D; o.fmt = a0.fmt; o.M = M;
        for (uint32_t t = 0; t < a0.rope.n; ++t) {
            uint64_t base = 0; uint32_t xs = 0;
            if (!slot_linear_u32(a0.rope.x[t], a1.rope.x[t], &base, &xs)) return fail("slot batch: rope x stride");
            const int64_t d0 = static_cast<int64_t>(a0.rope.pos[t]) - static_cast<int64_t>(a0.start_pos);
            const int64_t d1 = static_cast<int64_t>(a1.rope.pos[t]) - static_cast<int64_t>(a1.start_pos);
            if (d0 != d1 || d0 < INT32_MIN || d0 > INT32_MAX || a0.rope.table[t] != a1.rope.table[t] ||
                a0.rope.rows[t] != a1.rope.rows[t] || a0.rope.dim[t] != a1.rope.dim[t] ||
                a0.rope.sign[t] != a1.rope.sign[t]) return fail("slot batch: rope task constants differ across rows");
            o.x[t] = base; o.table[t] = a0.rope.table[t]; o.rows[t] = a0.rope.rows[t];
            o.dim[t] = a0.rope.dim[t]; o.x_stride[t] = xs; o.pos_delta[t] = static_cast<int32_t>(d0);
            o.sign[t] = a0.rope.sign[t];
        }
        uint64_t packed = 0;
        for (uint32_t m = 0; m < M; ++m) { packed |= uint64_t(b.slot_ids[m] & 15u) << (4u * m); o.pos[m] = b.slot_pos[m]; }
        o.slot_packed = packed;
        BatchDispatch bd{};
        bd.kernel_object = k; bd.grid_x = sd.grid_x; bd.grid_y = M; bd.grid_z = 1u; bd.wg_x = wg;
        bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else if (l.tag == vmds41::kTagCsaAttn) {
        const auto base_it = s.ds41_verify_k.find("vj_ds41_csa_attn");
        if (base_it == s.ds41_verify_k.end() || !base_it->second ||
            r0_ko != base_it->second || r1_ko != base_it->second)
            return fail("slot batch: scalar CSA is not the baseline single-WG kernel");
        vjds41spec::MlaLatentArgs a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || wg != 256u) return fail("slot batch: invalid csa ABI");
        SlotCsaArgs o{};
        o.attn.csa = a0;
        uint64_t wb = 0, ws = 0, cb = 0, cs = 0;
        if (!slot_solve(a0.win, sid0, a1.win, sid1, &wb, &ws) ||
            ((a0.pad > 0u) && !slot_solve(a0.cmp, sid0, a1.cmp, sid1, &cb, &cs)))
            return fail("slot batch: csa slot base solve");
        if (a0.pad == 0u) { cb = a0.cmp; cs = 0; }
        o.attn.csa.win = wb; o.attn.csa.cmp = cb; o.attn.csa.pos = 0u;
        o.attn.csa.qh = a0.qh; o.attn.csa.oq = a0.oq; o.attn.csa.sel = a0.sel;
        if (!slot_linear_u32(a0.qh, a1.qh, &o.attn.csa.qh, &o.attn.q_stride) ||
            !slot_linear_u32(a0.oq, a1.oq, &o.attn.csa.oq, &o.attn.out_stride) ||
            !slot_linear_u32(a0.sel, a1.sel, &o.attn.csa.sel, &o.attn.sel_stride))
            return fail("slot batch: csa row strides");
        o.win_stride = ws; o.cmp_stride = cs; o.attn.undo = 0ull; o.attn.ultra_short = 0u;
        for (uint32_t m = 0; m < M; ++m) { o.slot[m] = b.slot_ids[m]; o.pos[m] = b.slot_pos[m]; }
        uint32_t lh = (a0.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
        if (!lh) lh = a0.heads;
        if (!lh || lh > 64u || (o.attn.q_stride & 15u) || (o.attn.out_stride & 15u))
            return fail("slot batch: invalid local head geometry");
        if (a0.flags != a1.flags || a0.heads != a1.heads || a0.n_sel != a1.n_sel ||
            a0.win_stride != a1.win_stride || a0.cmp_stride != a1.cmp_stride ||
            a0.pad != a1.pad || a0.rope != a1.rope || a0.sink != a1.sink ||
            a0.status != a1.status) return fail("slot batch: csa row constants differ");
        if (r0_gx != r1_gx || r0_gy != 1u || r1_gy != 1u || r0_wg != wg || r1_wg != wg ||
            r0_gx % (lh * wg) != 0u)
            return fail("slot batch: scalar CSA grid geometry mismatch");
        const uint32_t wph = r0_gx / (lh * wg);
        if (wph < 1u || wph > vjds41verifyattn::kMaxWph)
            return fail("slot batch: scalar CSA wph out of range");
        if (wph > 1u && !s.ds41_slot_csa_ws) return fail("slot batch: missing slot Split-KV workspace");
        o.wph = wph;
        o.attn.csa.os = wph > 1u ? s.ds41_slot_csa_ws : 0ull;
        const uint64_t k = ko(kSlotCsaAttnSymbol);
        if (!k) return fail("slot batch: missing slot csa kernel");
        BatchDispatch bd{};
        bd.kernel_object = k; bd.grid_x = lh * wph * wg; bd.grid_y = 1u; bd.grid_z = M;
        bd.wg_x = wg; bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else if (l.tag == vmds41::kTagCsaPool && sd.symbol == "vj_ds41_pool") {
        SlotPoolArgs a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || sd.grid_y != 1u) return fail("slot batch: invalid pool ABI");
        const uint64_t k = ko(kSlotPoolSymbol);
        if (!k) return fail("slot batch: missing slot pool kernel");
        SlotIdxArgs o{};
        if (!slot_linear(a0.value, a1.value, &o.rows.base[0], &o.rows.stride[0])) return fail("slot batch: pool value stride");
        if (a0.gate && a1.gate) {
            if (!slot_linear(a0.gate, a1.gate, &o.rows.base[1], &o.rows.stride[1])) return fail("slot batch: pool gate stride");
        }
        o.rows.base[2] = a0.norm_w;
        if (!slot_solve(a0.pool, sid0, a1.pool, sid1, &o.rows.base[3], &o.slot_stride[3]))
            return fail("slot batch: pool state slot solve");
        if (!slot_linear(a0.lat, a1.lat, &o.rows.base[4], &o.rows.stride[4])) return fail("slot batch: pool lat stride");
        o.rows.param[0] = a0.dim; o.rows.param[1] = a0.ratio;
        std::memcpy(&o.rows.param[2], &a0.eps, 4);
        if (a0.ratio != a1.ratio || a0.dim != a1.dim || a0.norm_w != a1.norm_w) return fail("slot batch: pool constants differ");
        for (uint32_t m = 0; m < M; ++m) { o.slot[m] = b.slot_ids[m]; o.pos[m] = b.slot_pos[m]; }
        BatchDispatch bd{};
        bd.kernel_object = k; bd.grid_x = sd.grid_x; bd.grid_y = M; bd.grid_z = 1u; bd.wg_x = wg;
        bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else if ((l.tag == vmds41::kTagCsaFp4 &&
                (sd.symbol == "vj_ds41_fp4_row_fast" || sd.symbol == "vj_ds41_ikey_mx4_write"))) {
        SlotFp4Args a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || sd.grid_y != 1u) return fail("slot batch: invalid fp4 ABI");
        const bool mx4 = sd.symbol == "vj_ds41_ikey_mx4_write";
        const uint64_t k = ko(mx4 ? kSlotIkeyMx4WriteSymbol : kSlotFp4Symbol);
        if (!k) return fail("slot batch: missing slot fp4 kernel");
        SlotIdxArgs o{};
        if (!slot_linear(a0.src, a1.src, &o.rows.base[0], &o.rows.stride[0])) return fail("slot batch: fp4 src stride");
        bool persistent = false; uint32_t ratio = 0; uint64_t row_stride = 0;
        for (const auto& pp : s.pos_patches)
            if (pp.arg == sa_idx && pp.kind == 3 && pp.offset == 8u) { persistent = true; ratio = pp.div; row_stride = pp.stride; break; }
        if (persistent) {
            if (!ratio || !row_stride || a0.dst_stride != a1.dst_stride) return fail("slot batch: fp4 destination patch");
            const uint64_t off0 = uint64_t(pos0 / ratio) * row_stride;
            const uint64_t off1 = uint64_t(pos1 / ratio) * row_stride;
            if (a0.dst < off0 || a1.dst < off1) return fail("slot batch: fp4 destination underflow");
            if (!slot_solve(a0.dst - off0, sid0, a1.dst - off1, sid1, &o.rows.base[1], &o.slot_stride[1]))
                return fail("slot batch: fp4 destination slot solve");
            o.rows.stride[1] = row_stride; o.rows.ratio = ratio;
        } else {
            if (!slot_linear(a0.dst, a1.dst, &o.rows.base[1], &o.rows.stride[1])) return fail("slot batch: fp4 dst stride");
            o.rows.ratio = 0u;
        }
        o.rows.param[0] = a0.rows; o.rows.param[1] = a0.dim; o.rows.param[2] = a0.mode; o.rows.param[3] = a0.dst_stride;
        if (a0.rows != a1.rows || a0.dim != a1.dim || a0.mode != a1.mode || a0.dst_stride != a1.dst_stride)
            return fail("slot batch: fp4 constants differ");
        for (uint32_t m = 0; m < M; ++m) { o.slot[m] = b.slot_ids[m]; o.pos[m] = b.slot_pos[m]; }
        BatchDispatch bd{};
        bd.kernel_object = k; bd.grid_x = sd.grid_x; bd.grid_y = M; bd.grid_z = 1u; bd.wg_x = wg;
        bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else if (l.tag == vmds41::kTagCsaScore &&
               (sd.symbol == "vj_ds41_idx_score" || sd.symbol == "vj_ds41_idx_score_mx4")) {
        SlotScoreArgs a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || sd.grid_y != 1u) return fail("slot batch: invalid score ABI");
        const bool mx4 = sd.symbol == "vj_ds41_idx_score_mx4";
        const uint64_t k = ko(mx4 ? kSlotIdxScoreMx4Symbol : kSlotIdxScoreSymbol);
        if (!k) return fail("slot batch: missing slot score kernel");
        uint32_t ratio = 0;
        for (const auto& pp : s.pos_patches)
            if (pp.arg == sa_idx && pp.kind == 1 && pp.offset == 32u) ratio = pp.div;
        if (!ratio || a0.n != (pos0 + 1u) / ratio || a1.n != (pos1 + 1u) / ratio)
            return fail("slot batch: score visible ratio mismatch");
        SlotIdxArgs o{};
        if (!slot_linear(a0.iq, a1.iq, &o.rows.base[0], &o.rows.stride[0]) ||
            !slot_solve(a0.ikey, sid0, a1.ikey, sid1, &o.rows.base[1], &o.slot_stride[1]) ||
            !slot_linear(a0.iw, a1.iw, &o.rows.base[2], &o.rows.stride[2]) ||
            !slot_linear(a0.score, a1.score, &o.rows.base[3], &o.rows.stride[3]))
            return fail("slot batch: score row/slot solve");
        if (a0.heads != a1.heads || a0.dim != a1.dim) return fail("slot batch: score constants differ");
        o.rows.param[0] = a0.heads; o.rows.param[1] = a0.dim; o.rows.ratio = ratio;
        for (uint32_t m = 0; m < M; ++m) { o.slot[m] = b.slot_ids[m]; o.pos[m] = b.slot_pos[m]; }
        BatchDispatch bd{};
        bd.kernel_object = k;
        bd.grid_x = vjidx::score_grid(sd.grid_x, max_pos, 1u, ratio);
        bd.grid_y = M; bd.grid_z = 1u; bd.wg_x = wg;
        bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else if (l.tag == vmds41::kTagCsaSelect && sd.symbol == "vj_ds41_idx_select_fast") {
        SlotSelectArgs a0{}, a1{};
        if (!slot_load(r0, a0) || !slot_load(r1, a1) || sd.grid_y != 1u) return fail("slot batch: invalid select ABI");
        const uint64_t k = ko(kSlotIdxSelectSymbol);
        if (!k) return fail("slot batch: missing slot select kernel");
        uint32_t ratio = 0;
        for (const auto& pp : s.pos_patches)
            if (pp.arg == sa_idx && pp.kind == 1 && pp.offset == 24u) ratio = pp.div;
        if (!ratio || a0.n != (pos0 + 1u) / ratio || a1.n != (pos1 + 1u) / ratio)
            return fail("slot batch: select visible ratio mismatch");
        SlotIdxArgs o{};
        if (!slot_linear(a0.score, a1.score, &o.rows.base[0], &o.rows.stride[0]) ||
            !slot_linear(a0.sel, a1.sel, &o.rows.base[1], &o.rows.stride[1]))
            return fail("slot batch: select row strides");
        if (a0.cand_mask && a1.cand_mask) {
            if (!slot_linear(a0.cand_mask, a1.cand_mask, &o.rows.base[2], &o.rows.stride[2]))
                return fail("slot batch: select mask stride");
        } else if (a0.cand_mask || a1.cand_mask) return fail("slot batch: partial select mask");
        if (a0.flags != a1.flags || a0.block_size != a1.block_size || a0.topk_blocks != a1.topk_blocks)
            return fail("slot batch: select constants differ");
        o.rows.param[1] = a0.flags; o.rows.param[2] = a0.block_size; o.rows.param[3] = a0.topk_blocks;
        o.rows.ratio = ratio;
        for (uint32_t m = 0; m < M; ++m) { o.slot[m] = b.slot_ids[m]; o.pos[m] = b.slot_pos[m]; }
        BatchDispatch bd{};
        bd.kernel_object = k; bd.grid_x = sd.grid_x; bd.grid_y = M; bd.grid_z = 1u; bd.wg_x = wg;
        bd.kernarg_bytes = sizeof o; std::memcpy(bd.kernarg, &o, sizeof o);
        built.push_back(std::move(bd));
    } else {
        return fail("slot batch: unsupported launch");
    }
    for (auto& bd : built) {
        if (bd.kernarg_bytes > sizeof bd.kernarg || !bd.kernel_object || !bd.grid_x ||
            !bd.grid_y || !bd.grid_z || !bd.wg_x || bd.grid_x % bd.wg_x)
            return fail("slot batch: malformed dispatch");
        out->push_back(std::move(bd));
    }
    return true;
}

}  // namespace vegajet::vmengine::ds41hot
