// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU test for VJ_DS41_DSPARK_FAST_DRAFT=1 (default OFF):
//   (a) 0 host roundtrips between DSpark draft stages 0..2 (one pre-baked AQL replay);
//   (b) AGENT fence on same-GPU packets vs SYSTEM fence only on cross-GPU BAR0 AllReduce / head-mailbox packets;
//   (c) preflight AQL/BAR0 safety (dispatches < 1536, VA != 0, monotonic non-zero epochs, ar_tiles <= 64,
//       system_collective placement, lean <=40 VGPR 6-wave W4/Q3 kernel paths, no bytecode fallback);
//   (d) CPU numerical parity of the fast path against the standard DSpark path (relL2 < 1e-5),
//       plus lowering integration (mtp.0/1/2 markers, 10944/10944/10880 striped 32K FR-Spec head).
#include "core/ds41_dspark_fast_draft.hpp"
#include "core/vm_lower_ds41.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::ds41_dspark_fast_draft;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

bool has(const std::string& why, const char* needle) { return why.find(needle) != std::string::npos; }

Ds41Spec fake_spec() {
    Ds41Spec S;
    S.toggles.dspark = true;
    S.toggles.dspark_fast_draft = true;
    S.cfg.n_layers = 3;
    S.cfg.n_mtp_layers = 3;
    S.cfg.dspark_block_size = 5;
    S.cfg.window_size = 128;
    S.cfg.rope_theta = 10000;
    S.cfg.rope_factor = 16;
    S.cfg.original_seq_len = 65536;
    S.cfg.beta_fast = 32;
    S.cfg.beta_slow = 1;
    S.cfg.swiglu_limit = 10.0;
    S.cfg.route_scale = 1.5;
    S.cfg.norm_eps = 1e-20;
    S.hidden = 5120; S.heads = 64; S.head_dim = 512; S.rope = 64;
    S.q_lora = 1280; S.o_lora = 1024; S.o_groups = 8; S.window = 128;
    S.hc = 4; S.hc_iters = 20; S.hc_eps = 1e-6f;
    S.top_k = 6; S.n_experts = 384; S.mtp_top_k = 3; S.mtp_n_experts = 128;
    S.norm_topk_prob = true; S.swiglu_limit = 10.0f; S.route_scale = 1.5f;
    S.vocab = 129280; S.dspark_markov_rank = 256; S.dspark_noise_token_id = 128799;
    S.dspark_target_layer_ids = {0, 1, 2};
    S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L; L.id = id; L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_backbone.push_back(id);
    }
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L; L.id = id; L.mtp = true; L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_mtp.push_back(id);
    }
    return S;
}

void test_env_toggle() {
    static const char* val = nullptr;
    const auto gv = [](const char* n) -> const char* {
        return std::strcmp(n, kEnvVar) == 0 ? val : nullptr;
    };
    val = nullptr;
    CHECK(!env_on(gv));
    for (const char* off : {"", "0", "off", "false", "no"}) { val = off; CHECK(!env_on(gv)); }
    for (const char* on : {"1", "on", "true", "yes"}) { val = on; CHECK(env_on(gv)); }
    // Lowering toggles mirror the env spelling and default OFF.
    val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).dspark_fast_draft);
    val = "1";
    CHECK(ds41_toggles_from_env(gv).dspark_fast_draft);
    val = "0";
    CHECK(!ds41_toggles_from_env(gv).dspark_fast_draft);
}

void test_plan_and_fences(const ReplayPlan& plan) {
    CHECK(plan.enabled && plan.prebaked && plan.single_submission);
    CHECK(plan.stages == kStages);
    CHECK(plan.host_roundtrips_between_stages == 0u);
    CHECK(plan.zero_host_waits_between_stages);
    CHECK(plan.dispatch_count() < kMaxSingleSubmissionDispatches);
    CHECK(plan.shortlist_rank_rows == std::vector<uint32_t>({10944u, 10944u, 10880u}));
    CHECK(plan.stage_ranges.size() == kStages);

    // (a) stages 0..2 are contiguous with no host wait between them.
    size_t expect = 0;
    for (uint32_t s = 0; s < kStages; ++s) {
        CHECK(plan.stage_ranges[s].first == expect);
        CHECK(plan.stage_ranges[s].second > plan.stage_ranges[s].first);
        expect = plan.stage_ranges[s].second;
        for (size_t i = plan.stage_ranges[s].first; i < plan.stage_ranges[s].second; ++i)
            CHECK(plan.packets[i].stage == s && !plan.packets[i].host_wait_before);
    }
    CHECK(plan.fixup_begin == expect);
    CHECK(plan.fixup_end > plan.fixup_begin);
    CHECK(plan.head_begin == plan.fixup_end);
    CHECK(plan.head_end == plan.packets.size());
    for (size_t i = 0; i < plan.packets.size(); ++i) CHECK(!plan.packets[i].host_wait_before);

    // (b) AGENT vs SYSTEM fence placement and system_collective scope.
    uint32_t same = 0, ar = 0, mail = 0;
    for (const Packet& pk : plan.packets) {
        if (pk.kind == PacketKind::SameGpu) {
            ++same;
            CHECK(!pk.system_collective);
            CHECK(pk.acquire == FenceScope::Agent && pk.release == FenceScope::Agent);
            CHECK(!pk.bar0_push && !pk.direct_push_3);
            CHECK(pk.ar_tiles == 0u && pk.epoch == 0u);
        } else {
            CHECK(pk.system_collective);
            CHECK(pk.acquire == FenceScope::System && pk.release == FenceScope::System);
            CHECK(pk.bar0_push);
            CHECK(pk.ar_tiles >= 1u && pk.ar_tiles <= kBar0FlagTiles);
            CHECK(pk.epoch != 0u);
            if (pk.kind == PacketKind::CrossGpuAllReduce) {
                ++ar;
                CHECK(pk.direct_push_3);
                CHECK(pk.ar_tiles <= kBar0FlagTiles);
            } else {
                ++mail;
                CHECK(pk.kind == PacketKind::CrossGpuHeadMailbox);
                CHECK(!pk.direct_push_3);
                CHECK(pk.ar_tiles == 1u);
            }
        }
    }
    CHECK(same > 0u);
    CHECK(ar == kStages);       // one direct_push_3() BAR0 AllReduce per DSpark draft stage
    CHECK(mail == kDraftRows);  // 5-step Markov head tropical mailbox
    CHECK(preflight_replay(plan).ok);

    // Lean <=40 VGPR 6-wave W4/Q3 kernel paths with no slow bytecode fallback.
    uint32_t mask = 0;
    for (const StageKernelPath& k : plan.kernels) {
        mask |= (1u << k.stage);
        CHECK(k.w4_q3 && k.vgpr_max <= kMaxVgpr && k.waves >= kTargetWaves);
        CHECK(!k.bytecode_fallback && k.direct_push_3);
    }
    CHECK(mask == 7u && plan.kernels.size() >= 6u);
}

void test_preflight_negative_controls(const ReplayPlan& good) {
    std::string why;
    // (c1) dispatches must stay strictly below 1536.
    {
        ReplayPlan p = good;
        while (p.packets.size() < kMaxSingleSubmissionDispatches) p.packets.push_back(good.packets[0]);
        const auto r = preflight_replay(p);
        CHECK(!r.ok && (has(r.why, "1536") || has(r.why, ">= 1536")));
    }
    // (c2) VA / kernel_object must be non-zero.
    {
        ReplayPlan p = good; p.packets[0].va = 0;
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "VA == 0"));
        p = good; p.packets[0].kernel_object = 0;
        const auto r2 = preflight_replay(p); CHECK(!r2.ok && has(r2.why, "kernel_object"));
    }
    // (c3) BAR0 epochs: non-zero, strictly monotonic per stream, and monotonic across replays.
    size_t first_cross = 0, second_cross = 0;
    for (size_t i = 0; i < good.packets.size(); ++i)
        if (good.packets[i].kind == PacketKind::CrossGpuAllReduce) {
            if (!first_cross) first_cross = i;
            else if (!second_cross) { second_cross = i; break; }
        }
    CHECK(first_cross != 0u && second_cross != 0u);
    {
        ReplayPlan p = good; p.packets[first_cross].epoch = 0;
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "epoch == 0"));
        p = good; p.packets[second_cross].epoch = p.packets[first_cross].epoch;
        const auto r2 = preflight_replay(p); CHECK(!r2.ok && has(r2.why, "epoch"));
        const auto r3 = preflight_replay(good, /*prev0=*/uint64_t(good.packets[first_cross].epoch));
        CHECK(!r3.ok && has(r3.why, "epoch"));
    }
    // (c4) ar_tiles > 64 (64-slot BAR0 flag ring) and ar_tiles == 0 fail closed.
    {
        ReplayPlan p = good; p.packets[first_cross].ar_tiles = 65;
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "ar_tiles"));
        p = good; p.packets[first_cross].ar_tiles = 0;
        const auto r2 = preflight_replay(p); CHECK(!r2.ok && has(r2.why, "ar_tiles"));
    }
    // (c5) system_collective=1 ONLY on cross-GPU BAR0 packets; AGENT fences on same-GPU packets.
    {
        size_t same = 0;
        for (size_t i = 0; i < good.packets.size(); ++i)
            if (good.packets[i].kind == PacketKind::SameGpu) { same = i; break; }
        CHECK(same != 0u || good.packets[0].kind == PacketKind::SameGpu);
        ReplayPlan p = good;
        for (Packet& pk : p.packets) if (pk.kind == PacketKind::SameGpu) { pk.system_collective = true; break; }
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "system_collective"));
        p = good; p.packets[first_cross].system_collective = false;
        const auto r2 = preflight_replay(p); CHECK(!r2.ok && has(r2.why, "system_collective"));
        p = good;
        for (Packet& pk : p.packets) if (pk.kind == PacketKind::SameGpu) { pk.acquire = FenceScope::System; break; }
        const auto r3 = preflight_replay(p); CHECK(!r3.ok && has(r3.why, "AGENT"));
        p = good; p.packets[first_cross].release = FenceScope::Agent;
        const auto r4 = preflight_replay(p); CHECK(!r4.ok && has(r4.why, "SYSTEM"));
        p = good; p.packets[first_cross].direct_push_3 = false;
        const auto r5 = preflight_replay(p); CHECK(!r5.ok && has(r5.why, "direct_push_3"));
    }
    // (c6) no host wait inside the replay.
    {
        ReplayPlan p = good; p.packets[0].host_wait_before = true;
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "host wait"));
    }
    // (c7) head stripe must be the balanced 10944/10944/10880 split.
    {
        ReplayPlan p = good; p.shortlist_rank_rows = {10923u, 10923u, 10922u};
        const auto r = preflight_replay(p); CHECK(!r.ok && has(r.why, "10944/10944/10880"));
    }
    // (c8) lean <=40 VGPR 6-wave W4/Q3 paths, no bytecode fallback.
    {
        ReplayPlan p = good; p.kernels[0].vgpr_max = 48;
        CHECK(!preflight_replay(p).ok);
        p = good; p.kernels[0].waves = 4;
        CHECK(!preflight_replay(p).ok);
        p = good; p.kernels[0].w4_q3 = false;
        CHECK(!preflight_replay(p).ok);
        p = good; p.kernels[0].bytecode_fallback = true;
        CHECK(!preflight_replay(p).ok);
        p = good; p.kernels.resize(2);
        CHECK(!preflight_replay(p).ok);
    }
    // (c9) disabled / non-prebaked / multi-submission plans fail closed.
    {
        ReplayPlan p = good; p.enabled = false; CHECK(!preflight_replay(p).ok);
        p = good; p.prebaked = false; CHECK(!preflight_replay(p).ok);
        p = good; p.single_submission = false; CHECK(!preflight_replay(p).ok);
        p = good; p.zero_host_waits_between_stages = false; CHECK(!preflight_replay(p).ok);
        p = good; p.host_roundtrips_between_stages = 1u; CHECK(!preflight_replay(p).ok);
    }
    (void)why;
}

void test_lowering_integration() {
    // Fast-draft markers + balanced striped shortlist head on the real DSpark lowering.
    const TokenPlan fp = lower_ds41(fake_spec(), Ds41Recipe::DTrunkW4, 3);
    std::map<std::string, uint32_t> tags;
    for (const Launch& l : fp.launches) ++tags[l.tag];
    CHECK(fp.missing.empty());
    CHECK(tags["mtp_attn_m6"] == 6u);
    CHECK(tags["mtp_ffn_m6"] == 3u);
    CHECK(tags["mtp_markov_shortlist_tp"] == 5u);
    CHECK(tags["mtp_markov_full_tp"] == 0u);
    uint32_t marked = 0;
    for (const Launch& l : fp.launches) {
        if (l.tag.rfind("mtp_", 0) != 0 || l.tag == "mtp_main_tap") continue;
        ++marked;
        CHECK(l.attrs.count("fast_draft") && l.attrs.at("fast_draft") == 1.0);
        CHECK(l.attrs.count("fast_draft_prebaked") && l.attrs.at("fast_draft_prebaked") == 1.0);
        CHECK(l.attrs.count("fast_draft_single_replay") && l.attrs.at("fast_draft_single_replay") == 1.0);
        CHECK(l.attrs.count("fast_draft_host_waits") && l.attrs.at("fast_draft_host_waits") == 0.0);
        CHECK(l.attrs.count("fast_draft_vgpr_max") && l.attrs.at("fast_draft_vgpr_max") <= 40.0);
        CHECK(l.attrs.count("fast_draft_waves") && l.attrs.at("fast_draft_waves") >= 6.0);
        CHECK(l.attrs.count("fast_draft_w4q3") && l.attrs.at("fast_draft_w4q3") == 1.0);
        CHECK(l.attrs.count("fast_draft_bytecode_fallback") && l.attrs.at("fast_draft_bytecode_fallback") == 0.0);
        CHECK(l.attrs.count("fast_draft_direct_push_3") && l.attrs.at("fast_draft_direct_push_3") == 1.0);
        CHECK(l.attrs.count("shortlist_rank_rows0") && l.attrs.at("shortlist_rank_rows0") == 10944.0);
        CHECK(l.attrs.count("shortlist_rank_rows1") && l.attrs.at("shortlist_rank_rows1") == 10944.0);
        CHECK(l.attrs.count("shortlist_rank_rows2") && l.attrs.at("shortlist_rank_rows2") == 10880.0);
    }
    CHECK(marked > 0u);
    std::string why;
    CHECK(validate_lowered_plan(fp, &why));

    // Standard DSpark lowering (fast toggle off) has no fast-draft markers and is refused by the validator.
    Ds41Spec stds = fake_spec();
    stds.toggles.dspark_fast_draft = false;
    ::unsetenv("VJ_DS41_DSPARK_SHORTLIST");
    ::unsetenv("VEGAJET_DSPARK_SHORTLIST");
    const TokenPlan sp = lower_ds41(stds, Ds41Recipe::DTrunkW4, 3);
    bool any_fast = false;
    for (const Launch& l : sp.launches) any_fast = any_fast || l.attrs.count("fast_draft") > 0;
    CHECK(!any_fast);
    CHECK(!validate_lowered_plan(sp, &why));

    // Missing / wrong-shaped plans fail validation.
    TokenPlan empty;
    CHECK(!validate_lowered_plan(empty, &why));
}

void test_cpu_parity() {
    ReplayConfig cfg;
    cfg.dim = 16u;
    cfg.inter = 8u;
    cfg.experts = 8u;
    cfg.top_k = 3u;
    cfg.draft_rows = 5u;
    cfg.shortlist_rows = 32768u;
    const DsparkCpuModel m = make_cpu_model(cfg, 0x1234abcdULL);
    DsparkCpuInput in;
    in.hidden.resize(size_t(m.draft_rows) * m.dim);
    uint64_t s = 0x55aa55aa12345678ull;
    for (float& x : in.hidden) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        x = (static_cast<float>((s >> 32) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
    const DsparkCpuOutput ref = standard_draft_cpu(m, in);
    const DsparkCpuOutput fast = fast_draft_cpu(m, in);
    CHECK(ref.stages == kStages && fast.stages == kStages);
    CHECK(ref.host_roundtrips_between_stages > 0u);       // legacy: one host roundtrip per stage
    CHECK(fast.host_roundtrips_between_stages == 0u);     // fast: zero host waits between stages 0..2
    CHECK(fast.used_prebaked_single_replay);
    CHECK(!ref.used_prebaked_single_replay);
    CHECK(fast.head_shard_rows[0] == 10944u && fast.head_shard_rows[1] == 10944u &&
          fast.head_shard_rows[2] == 10880u);
    CHECK(ref.head_shard_rows[0] == 32768u && ref.head_shard_rows[1] == 0u && ref.head_shard_rows[2] == 0u);
    const double hrel = rel_l2(fast.hidden, ref.hidden);
    const double lrel = rel_l2(fast.logits, ref.logits);
    const double crel = rel_l2(fast.confidence, ref.confidence);
    CHECK(hrel < 1e-5);
    CHECK(lrel < 1e-5);
    CHECK(crel < 1e-5);
    CHECK(fast.tokens == ref.tokens);
    CHECK(fast.tokens.size() == m.draft_rows);
    for (int32_t t : fast.tokens) CHECK(t >= 0 && static_cast<uint32_t>(t) < m.vocab);
    std::printf("[ds41_dspark_fast_draft] CPU parity: hidden relL2=%.3e logits relL2=%.3e conf relL2=%.3e tokens=%zu\n",
                hrel, lrel, crel, fast.tokens.size());
}

}  // namespace

int main() {
    test_env_toggle();
    ReplayConfig cfg;
    std::string why;
    const ReplayPlan plan = build_replay(cfg, &why);
    CHECK(plan.enabled);
    if (!plan.enabled) std::printf("build_replay failed: %s\n", why.c_str());
    test_plan_and_fences(plan);
    test_preflight_negative_controls(plan);
    test_lowering_integration();
    test_cpu_parity();
    if (fails) {
        std::printf("test_ds41_dspark_fast_draft: %d FAIL\n", fails);
        return 1;
    }
    std::puts("test_ds41_dspark_fast_draft: PASS");
    return 0;
}
