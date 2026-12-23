// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 hot dispatch / toggle / staging helpers extracted from core/vm_engine.cpp.
// Pure structural split: the definitions live in core/ds41_dispatch_hot.cpp in
// namespace vegajet::vmengine::ds41hot so DS4.1 dispatch edits rebuild one small TU.
#pragma once

#include "core/vm_engine.hpp"
#include "core/ds41_verify_host_zero.hpp"

#include <array>
#include <cstdint>
#include <list>
#include <map>
#include <string>
#include <vector>

namespace vjverify { namespace v3 { struct WoABaseArgs; } }

namespace vegajet::vmengine {

struct Ds41VerifyTemplateCache {
    struct Patch {
        // Bar0Same: writes the current epoch (no advance) so a split publish/consume packet pair shares
        // one epoch; mirror_epoch still updates d.bar0_epoch. Never set on an advance-only cache path.
        enum Kind { Position, Bar0, Handoff, UndoSrc, Coprune, TreeRing, Bar0Same } kind;
        size_t packet;
        uint32_t offset = 0, token = 0;
        bool mirror_epoch = false;
        RankState::Ds41PosPatch position{};
        ds41rows::CircularWrite undo{};
        int32_t layer = -1;
        uint32_t experts = 0, topk = 0;
        size_t down_packet = 0;
    };
    struct Run {
        uint32_t op_end = 0;
        std::vector<BatchDispatch> packets;
        std::vector<Patch> patches;
    };
    struct Key {
        const vmplan::TokenPlan* plan;
        uint32_t M, op_end;
        bool fast, batch_boundary, batch_router, ar_post_split, batch_attn, batch_attn_short, batch_attn_long;
        bool router_v2, router_v3, router_onepass, qkv_dual, gu_compact, gu_v6, gu_v5, gu_v4, gu_woa_v3, woa_csa_v2, down_v3, down_v4;
        vmds41::VerifyAr ar_version;
        bool head_batch, micro, hc_fused, idx_batch, template_cache, hc_super, sol_v2, zero_host, macro, macro_gu, pmc_kill;
        bool skip_idx_short;  // W72 VJ_DS41_SKIP_IDX_SHORT at pos0+M-1 < 512: indexer query chain omitted
        // Per-site token masks, including windows crossing a cut in the middle.
        std::vector<uint16_t> csa_regime, undo_shape;
        bool mla_fused = false;  // VJ_DS41_MLA_DECODE_FUSED=1 fused MLA attention/merge packet layout
        bool bar0_ar_overlap = false;  // VJ_DS41_BAR0_AR_OVERLAP=1 (split-publish AR packets)
        bool compact_seed = false, combine_v5 = false, ar_opt = false, combine_rq = false;
        bool bar0_int8 = false; // VJ_DS41_VERIFY_BAR0_INT8=1 (default OFF): 144 B INT8 wire
        bool batch_engram = false;
        bool collapse = false;  // VJ_DS41_VERIFY_LAUNCH_COLLAPSE: fenced (spin-free static only)
        bool ultra = false, short_verify = false, m2_sol = false;
        unsigned fold_bits = 0; // vjsm::fold_bits()
        bool router_tiled = false, router_groups = false, trunk_sol = false, trunk_mega = false, trunk_mega_no_pre = false;
        bool macro_fused = false;  // VJ_DS41_VERIFY_MACRO_FUSED: fused HC boundary + router, v2 PMC/router
        bool tile_fuse = false; // VJ_DS41_VERIFY_DENSE_TILE_FUSE: quant-in-dense + independent tile merge (M = 2..6)
        bool moe_prep = false;
        uint64_t tree_anc = 0;  // baked into tree twins and scalar patch depths; zero is linear
        bool fitq_prune = false;
        uint32_t moe_live_rows = 0; // copy offsets and packet count are baked into both caches
        bool m6_turbo = false;
        bool moe_ep3 = false;  // VJ_DS41_MOE_EP3=1: Hybrid TP3-Attn/EP3-MoE replicated-input route
        bool wob_moe_fuse = false, ar_v6 = false, ar_v7 = false, mega_fuse = false;
        bool dense_trunk_fused = false; // VJ_DS41_DENSE_TRUNK_FUSED=1: M12 dense+rms and WoA+quant fusion
        uint32_t score_end = 0;
        bool fitq_g37 = false;
        uint64_t fitq_g37_generation = UINT64_MAX;
        bool fitq_shared = false;
        bool head_shortlist = false, ttft_zero_copy = false, restore_coalesce = false;
        bool deep_prefetch = false, phrase_slots = false, multislot_batch = false;
        bool operator==(const Key& k) const {
            if (score_end != k.score_end || fitq_g37 != k.fitq_g37 ||
                fitq_g37_generation != k.fitq_g37_generation || fitq_shared != k.fitq_shared) return false;
            return m6_turbo == k.m6_turbo && moe_ep3 == k.moe_ep3 && fitq_prune == k.fitq_prune && moe_live_rows == k.moe_live_rows && tree_anc == k.tree_anc &&
                   plan == k.plan && M == k.M && op_end == k.op_end && fast == k.fast &&
                   batch_boundary == k.batch_boundary && batch_router == k.batch_router && ar_post_split == k.ar_post_split &&
                   batch_attn == k.batch_attn && batch_attn_short == k.batch_attn_short &&
                   batch_attn_long == k.batch_attn_long && router_v2 == k.router_v2 && router_v3 == k.router_v3 &&
                   router_onepass == k.router_onepass && qkv_dual == k.qkv_dual &&
                   gu_compact == k.gu_compact && gu_v6 == k.gu_v6 && gu_v5 == k.gu_v5 && gu_v4 == k.gu_v4 && gu_woa_v3 == k.gu_woa_v3 && woa_csa_v2 == k.woa_csa_v2 && down_v3 == k.down_v3 &&
                   down_v4 == k.down_v4 && ar_version == k.ar_version && head_batch == k.head_batch && micro == k.micro &&
                   hc_fused == k.hc_fused && idx_batch == k.idx_batch && template_cache == k.template_cache && hc_super == k.hc_super &&
                   sol_v2 == k.sol_v2 && zero_host == k.zero_host && macro == k.macro && macro_gu == k.macro_gu && pmc_kill == k.pmc_kill &&
                   batch_engram == k.batch_engram && compact_seed == k.compact_seed &&
                   combine_v5 == k.combine_v5 && ar_opt == k.ar_opt &&
                   bar0_int8 == k.bar0_int8 &&
                   tile_fuse == k.tile_fuse && moe_prep == k.moe_prep && combine_rq == k.combine_rq &&
                   ultra == k.ultra && short_verify == k.short_verify && m2_sol == k.m2_sol &&
                   router_tiled == k.router_tiled && router_groups == k.router_groups && fold_bits == k.fold_bits && trunk_sol == k.trunk_sol &&
                   trunk_mega == k.trunk_mega && trunk_mega_no_pre == k.trunk_mega_no_pre && wob_moe_fuse == k.wob_moe_fuse &&
                   ar_v6 == k.ar_v6 && ar_v7 == k.ar_v7 && mega_fuse == k.mega_fuse && dense_trunk_fused == k.dense_trunk_fused &&
                   collapse == k.collapse && macro_fused == k.macro_fused &&
                   skip_idx_short == k.skip_idx_short && mla_fused == k.mla_fused &&
                   csa_regime == k.csa_regime && undo_shape == k.undo_shape &&
                   bar0_ar_overlap == k.bar0_ar_overlap && head_shortlist == k.head_shortlist &&
                   ttft_zero_copy == k.ttft_zero_copy && restore_coalesce == k.restore_coalesce &&
                   deep_prefetch == k.deep_prefetch && phrase_slots == k.phrase_slots &&
                   multislot_batch == k.multislot_batch;
        }
    };
    struct Entry {
        Key key;
        std::map<uint32_t, Run> runs; // standalone run start -> immutable expansion
        size_t reserve_packets = 0;
    };
    // Full-batch expansion template: same Key per rank (op_end can differ on
    // unsharded head ranks), immutable once built; later steps patch only position/epoch/undo/coprune words
    // in place instead of rebuilding every per-dispatch vector.
    struct Word {
        enum Op : uint8_t { AddPosition, Epoch, Handoff, General, EpochSame };
        Op op;
        bool mirror;
        uint16_t offset;
        uint32_t packet, bias;
    };
    struct FullEntry {
        std::vector<Key> keys;
        std::vector<std::vector<Word>> words;
        std::vector<std::vector<BatchDispatch>> packets;
        std::vector<std::vector<Patch>> patches;
        std::vector<uint32_t> engram_cuts;
        std::vector<uint32_t> ar_setup_epochs;
        std::shared_ptr<const hostzero::Replay> replay;
        size_t hit_units = 0;
        bool valid = false;
    };
    // Mixed VM/standalone plans still emit VM descriptors fresh. Cache only the standalone runs,
    // with an independent budget per rank; one replica never reuses another replica's VAs.
    std::vector<std::list<Entry>> ranks;
    std::list<FullEntry> full;
    // One resident image per physical layer, NOT per template or width.
    std::vector<hostzero::RawImage> raw_images;
};

namespace ds41hot {
inline void register_selection_rows(RankState& s, int32_t layer, uint64_t sel, uint64_t sel_bytes,
                                    uint64_t mask, uint64_t mask_bytes) {
    s.ds41_tok_state[sel] = {layer, sel_bytes};
    if (mask) s.ds41_tok_state[mask] = {layer, mask_bytes};
}

// TokenLaunch::chain_wait of a by-value (direct_kernarg) launch that needs no packet barrier. Such a launch is never
// part of a C2 chain, so the field is otherwise unused there, and no done line has this address.
inline constexpr uint64_t kDirectNoBarrier = ~0ull;
// DS41 mHC identity pre-mix (model.py make_identity_pre_mix), the seed of every block chain.
inline constexpr float kPremixOneHot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
// TokenLaunch::chain_done of the first launch of a by-value submission that keeps every packet's agent-scope fences
// under VJ_AQL_NO_FENCE=1: the batched kernels rely on them, as they do in submit_batch_dispatches.
inline constexpr uint64_t kDirectKeepFences = ~1ull;

// ---- DS4.1 dispatch toggles / symbol selection -------------------------------------------------
bool ds41_verify_env_on(const char* name);
// VJ_DS41_ATTN_DPP: attention kernels with DPP lane moves in place of LDS shuffles, same results.
// Bit 1 sol_dual (needs VJ_DS41_SOL_DUAL_V2=1), bit 2 sol_chain, bit 4 raw_woa. Returns 8 for a malformed value.
unsigned ds41_attn_dpp();
// Extra exports in vjsol::stream_objects[1]; standard v5 grid, NOT stream_grid.
inline constexpr const char* kM6TurboDense[] = {"vj_verify_dense_turbo_m6_q8", "vj_verify_dense_turbo_m6_w4a8"};
bool ds41_m6_turbo(uint32_t M);
bool ds41_router_tiled(uint32_t M);
void ds41_promote_m6_dense(const RankState& s, std::vector<BatchDispatch>& ds, uint32_t M);
bool ds41_dspark_mri_on();
bool ds41_csa_splitkv_on();
bool ds41_scratch_alias_on();
uint32_t ds41_verify_rows(const vmplan::TokenPlan& plan);
uint64_t verify_rx_bytes(uint32_t M);
bool ds41_verify_dedup_on();
bool ds41_fast_verify_on();
bool ds41_verify_batch_boundary_on();
bool ds41_verify_batch_router_on();
bool ds41_verify_router_v2_on();
bool ds41_macro_on();
bool ds41_verify_macro_fused_on();
// VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1: original ticket-chained dense fusion is fenced off.
// Collapse is now restricted to spin-free static packet rewrites only (currently none exist).
// VJ_DS41_VERIFY_DENSE_TILE_FUSE=1 (opt-in): absorb raw-FP32 quantization into the
// v5 dense consumer prologue and merge adjacent independent dense tiles (M = 2..6).
bool ds41_verify_dense_tile_fuse_on();
bool ds41_verify_collapse_on();
// VJ_DS41_VERIFY_AR_OPT=1 (default OFF): use the quad-mapped V5 attention AR and fused
// combine+AR epilogue kernels (same 40 tiles / 256 threads / 128 B ArArgs, same 80 ARs).
bool ds41_verify_ar_opt_on();
// VJ_DS41_VERIFY_BAR0_INT8=1 (default OFF): symmetric per-128-col FP16-scaled INT8 BAR0 wire.
bool ds41_verify_bar0_int8_on();
// VJ_DS41_VERIFY_PREBUILT_PACKETS=1 (default OFF, also armed by VJ_DS41_VERIFY_AR_OPT):
// cache each rank's per-M AQL launch-spec list across warm verify submissions.
bool ds41_verify_prebuilt_packets_on();
bool ds41_verify_router_onepass_on();
bool ds41_verify_qkv_dual_on();
bool verify_template_cache_on();
struct VerifyWindow { uint32_t pos, width; };
std::vector<VerifyWindow> ds41_prewarm_windows(const Replica& r, uint32_t ctx);
bool hc_super_on();
bool hc_fused_on();
bool idx_batch_on();
bool ds41_skip_idx_short_on();
bool ds41_skip_idx_short_pos(uint32_t pos0, uint32_t M);
// The launches that write the selection may be dropped only when the attention of this pass does not read it: the batched
// kernels and the tree twins use the identity while every compressed row is visible, the scalar CSA reads the list.
inline bool ds41_skip_idx_short_allowed(bool requested, uint32_t pos0, uint32_t M, bool tree, bool batch_attn) {
    return requested && (tree || batch_attn) && ds41_skip_idx_short_pos(pos0, M);
}
bool ds41_skip_idx_short_launch(const vmplan::TokenPlan& plan, uint32_t li);
bool ds41_verify_ar_post_split_on();
const char* ds41_dense_symbol(uint32_t M, bool fast);
bool ds41_verify_reg_tile_on();
const char* ds41_verify_gu_symbol(uint32_t M);
const char* ds41_verify_down_symbol(uint32_t M, bool down_v3);

// ---- DS4.1 verify / raw hot step building -----------------------------------------------------
bool ds41_value_row(const RankState& s, size_t li, uint64_t p, uint32_t m, uint64_t* out,
                    uint64_t* bytes = nullptr, bool exact_base = false);
bool ds41_router_keff_safe(const RankState& s, const vmplan::Launch& l, uint32_t li, size_t si, uint32_t M);
bool ds41_batch_engram_on();
bool ds41_batch_engram_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                            size_t rank, uint32_t li, size_t si, uint32_t M, BatchDispatch& d);
enum class VerifyRouterPair { None, V2, V3 };
bool ds41_verify_batch_boundary_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                                     size_t rank, uint32_t li, size_t si, uint32_t M, BatchDispatch& d,
                                     std::array<BatchDispatch, 2>* split_tail,
                                     VerifyRouterPair router = VerifyRouterPair::None);
bool ds41_verify_router_onepass_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                                     size_t rank, uint32_t li, uint32_t li_top, size_t si, size_t si_top,
                                     uint32_t M, BatchDispatch& d);
bool ds41_stateless_verify_step(const vmplan::TokenPlan& plan, const RankState& s, uint32_t li, size_t si,
                                uint32_t M, BatchDispatch& d, bool micro, bool fast);
std::vector<kfd::RawWordSet> ds41_verify_mutable_words(
    const std::vector<Ds41VerifyTemplateCache::Patch>& patches, const std::vector<BatchDispatch>& ds);
std::vector<Ds41VerifyTemplateCache::Word> ds41_compile_words(
    const std::vector<Ds41VerifyTemplateCache::Patch>& patches, const std::vector<BatchDispatch>& ds);
void ds41_replay_full(const std::vector<Ds41VerifyTemplateCache::Word>& words,
                      const std::vector<Ds41VerifyTemplateCache::Patch>& patches, std::vector<BatchDispatch>& ds,
                      const vmplan::TokenPlan& plan, RankState& s, uint32_t M, uint32_t pos0, Ds41VerifyPass* pass);
void ds41_apply_patch(const Ds41VerifyTemplateCache::Patch& p, std::vector<BatchDispatch>& ds, size_t base,
                      const vmplan::TokenPlan& plan, RankState& s, uint32_t M, uint32_t pos0,
                      Ds41VerifyPass* pass);
void ds41_replay_run(const Ds41VerifyTemplateCache::Run& run, const vmplan::TokenPlan& plan,
                     RankState& s, uint32_t M, uint32_t pos0, Ds41VerifyPass* pass,
                     std::vector<BatchDispatch>& ds,
                     std::vector<Ds41VerifyTemplateCache::Patch>* translated = nullptr);
Ds41VerifyTemplateCache::Key ds41_template_key(const vmplan::TokenPlan& plan, const RankState& s,
                                                uint32_t M, uint32_t pos0, uint32_t op_end, bool fast,
                                                bool batch_boundary, bool batch_router, bool ar_post_split,
                                                bool batch_attn, bool batch_attn_long, bool router_v2, bool router_v3,
                                                bool router_onepass, bool qkv_dual, bool down_v3, bool head_batch,
                                                bool macro_gu, bool fold_long = false, uint64_t tree_anc = 0,
                                                uint32_t moe_live_rows = 0, bool fitq_prune = false);
// Refresh every rank-dependent field when reusing the same pass's options for another TP rank.
void ds41_bind_template_rank(Ds41VerifyTemplateCache::Key& key, const RankState& s,
                             uint32_t pos0, uint32_t op_end, bool fold_long);
Ds41VerifyTemplateCache::Entry& ds41_template_entry(std::list<Ds41VerifyTemplateCache::Entry>& entries,
                                                      const vmplan::TokenPlan& plan, const RankState& s,
                                                      uint32_t M, uint32_t pos0, uint32_t op_end, bool fast,
                                                      bool batch_boundary, bool batch_router, bool ar_post_split,
                                                      bool batch_attn, bool batch_attn_long, bool router_v2, bool router_v3,
                                                      bool router_onepass, bool qkv_dual, bool down_v3, bool head_batch, bool macro_gu,
                                                      uint64_t tree_anc = 0, uint32_t moe_live_rows = 0, bool fitq_prune = false);
Ds41VerifyTemplateCache::FullEntry* ds41_full_find(Ds41VerifyTemplateCache& cache,
                                                   const std::vector<Ds41VerifyTemplateCache::Key>& keys);
Ds41VerifyTemplateCache::FullEntry* ds41_full_rebind(Ds41VerifyTemplateCache& cache,
                                                     const std::vector<Ds41VerifyTemplateCache::Key>& keys,
                                                     const std::vector<RankState>& st);
Ds41VerifyTemplateCache::FullEntry& ds41_full_entry(Ds41VerifyTemplateCache& cache,
                                                    std::vector<Ds41VerifyTemplateCache::Key> keys);
void ds41_select_csa_ultra(const RankState& s, const RankState::StandaloneDispatch& sd, uint32_t pos,
                           uint64_t& ko, uint32_t& gx);
bool ds41_single_token_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t launch_li, size_t sa_idx,
                            uint32_t token_m, uint32_t pos, std::vector<vmling::VerifyStep>* out, std::string* why,
                            bool probe, uint32_t sid = UINT32_MAX, uint32_t score_slack = 0);
bool ds41_verify_idx_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t li, size_t si,
                          uint32_t M, uint32_t pos0, BatchDispatch& d, uint32_t score_slack = 0);
// VJ_DS41_MULTISLOT_BATCH_OPT=1: one slot-aware batched decode packet
// for a committed multi-slot batch whose rows are independent roots on distinct slots.
bool ds41_slot_batch_steps(const vmplan::TokenPlan& plan, RankState& s, uint32_t launch_li, size_t sa_idx,
                           const ds41slots::DecodeBatchPlan& b, std::vector<BatchDispatch>* out,
                           std::string* why);
bool ds41_verify_attn_pair(const RankState& s, size_t ri, size_t ci, uint32_t pos0, uint32_t M, bool long_attn,
                           BatchDispatch& rope, BatchDispatch& csa, BatchDispatch& reduce);
// W88 tree verify (VJ_DS41_VERIFY_TREE=1): the same validated bindings as ds41_verify_attn_pair /
// ds41_verify_idx_step, packed for the vjds41tree tree twins. The physical rows are a token tree `anc`; branch rows
// write their state to RankState::ds41_tree scratch. False = this launch cannot run as a tree twin.
bool ds41_tree_attn_pair(const RankState& s, size_t ri, size_t ci, uint32_t pos0, uint32_t M, uint64_t anc,
                         BatchDispatch& rope, BatchDispatch& csa, BatchDispatch& reduce);
bool ds41_tree_idx_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t li, size_t si,
                        uint32_t M, uint32_t pos0, uint64_t anc, BatchDispatch& d, uint32_t score_slack = 0);
// Winning-path commit over every tree-redirected live cache of the rank (one WG per CommitEntry).
bool ds41_tree_commit_dispatch(const RankState& s, uint32_t pos0, const ds41tree::Acceptance& acc, BatchDispatch& d);
bool ds41_woa_w4_step(const RankState& s, size_t sa, uint32_t M,
                      vmling::VerifyStep* step, bool verify_layout = false);
uint64_t ds41_woa_v3_bytes(const vjverify::v3::WoABaseArgs& a, uint32_t groups, uint32_t M);
bool ds41_woa_w4_steps(const RankState& s, size_t sa, uint32_t M, std::vector<vmling::VerifyStep>* out);
bool ds41_k7_batch_steps(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks, RankState& s,
                         uint32_t sa_gu, uint32_t sa_down, uint32_t M, bool down_v3,
                         std::vector<vmling::VerifyStep>* out, std::string* why, bool probe, Ds41VerifyPass* pass = nullptr,
                         bool ep3 = false);
bool ds41_head_batch_steps(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks,
                           size_t rank, uint32_t li, uint32_t M, std::vector<vmling::VerifyStep>& steps);
bool ds41_head_screen_batch_steps(const vmplan::TokenPlan& plan, RankState& s, uint32_t sa_screen, uint32_t sa_head,
                                  uint32_t M, std::vector<vmling::VerifyStep>* out, std::string* why, bool probe);
bool ds41_k7_gu_step(const vmplan::TokenPlan& plan, RankState& s, uint32_t sa_gu, uint32_t M,
                     std::vector<vmling::VerifyStep>* out, std::string* why, bool probe);
bool ds41_k7_down_step(const vmplan::TokenPlan& plan, const std::vector<RankState>& ranks, RankState& s,
                       uint32_t sa_down, uint32_t M, bool down_v3, std::vector<vmling::VerifyStep>* out,
                       std::string* why, bool probe);
// Capture once per width/pass, never across requests or environment changes.
struct DenseSwitches {
    bool pair_stream, sol, ultra, lean_m2, tile_fuse, dense_v6, qkv_dual, mega;
};
DenseSwitches ds41_dense_switches(uint32_t M);
bool ds41_dense_trunk_steps(const vmplan::TokenPlan& plan, const RankState& s, uint32_t launch_li, size_t sa_idx,
                            uint32_t M, std::vector<vmling::VerifyStep>* out, std::string* why, bool fast,
                            const DenseSwitches& switches);

}  // namespace ds41hot
}  // namespace vegajet::vmengine
