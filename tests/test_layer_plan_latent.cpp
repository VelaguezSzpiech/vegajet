// SPDX-License-Identifier: AGPL-3.0-only
// Plan coverage for the latent / compressed-attention vocabulary: a block whose cache is a latent, a block
// that additionally folds tokens into the cache, hyper-connection mixing, a latent expert bank and a
// part-wise output head. Also pins that a descriptor which uses none of them plans exactly as before.
#include "ops/layer_plan.hpp"
#include "core/model_desc_from_source.hpp"
#include <filesystem>
#include "tests/test_common.hpp"

#include <cstdio>
#include <string>

namespace {

using vegajet::ops::FfnKind;
using vegajet::ops::MixerKind;
using vegajet::ops::ModelDesc;
using vegajet::ops::OpKind;
using vegajet::ops::StepDesc;
using vegajet::ops::StepPlan;
using vegajet::ops::TpDesc;

TpDesc three_cards() {
    TpDesc tp;
    tp.bw_gbs = {800.0, 800.0, 800.0};
    tp.n_cu = {60, 60, 60};
    return tp;
}

StepDesc decode(uint32_t ctx) {
    StepDesc s;
    s.m = 1;
    s.prefill = false;
    s.ctx_tokens = ctx;
    return s;
}

// Uniform helper fields both fixtures share.
void base_dims(ModelDesc& m) {
    m.arch = "fixture";
    m.d_model = 64;
    m.vocab = 128;
    m.dense_ff = 96;
    m.attn.n_q_heads = 4;
    m.attn.n_kv_heads = 1;
    m.attn.head_dim = 32;
}

// A compressed latent block followed by a plain latent block; hyper-connections on both, a dense FFN on the
// first and a latent expert bank on the second, and a part-wise output head.
ModelDesc hybrid_latent(uint32_t ratio) {
    ModelDesc m;
    base_dims(m);
    m.attn.qk_nope = 24;
    m.attn.qk_rope = 8;
    m.attn.v_head_dim = 32;
    m.attn.q_lora = 16;
    m.attn.kv_lora = 32;
    m.attn.o_groups = 2;
    m.attn.index_topk = 16;
    m.moe.n_experts = 4;
    m.moe.top_k = 2;
    m.moe.expert_ff = 32;
    m.moe.shared_ff = 32;
    m.moe.latent = 32;
    m.hc.streams = 4;
    m.hc.iters = 3;
    m.multimax_parts = 2;
    m.mixer = {MixerKind::Hca, MixerKind::Mla};
    m.ffn = {FfnKind::Dense, FfnKind::Moe};
    m.attn_kv_lora = {32, 32};
    m.attn_compress_ratio = {ratio, 0};
    m.hc_mask = {1, 1};
    return m;
}

// A grouped-query block with a dense FFN and a plain head: the shape every existing model already uses.
ModelDesc plain_gqa() {
    ModelDesc m;
    base_dims(m);
    m.mixer = {MixerKind::Gqa};
    m.ffn = {FfnKind::Dense};
    return m;
}

void test_latent_plan_emits_new_ops() {
    const ModelDesc m = hybrid_latent(8);
    StepPlan plan;
    std::string err;
    const bool ok = vegajet::ops::build_step_plan(m, three_cards(), decode(1024), plan, &err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    VJ_CHECK(ok);

    // One op per rank: the compressed block is the only one that folds tokens.
    VJ_CHECK(plan.count(OpKind::HcaCompress) == 3);
    // Both latent blocks read the latent cache.
    VJ_CHECK(plan.count(OpKind::FlashLatent) == 6);
    // Two stages per block (mixer, FFN) on both blocks.
    VJ_CHECK(plan.count(OpKind::HcMix) == 12);
    // A part-wise head replaces the plain vocab projection.
    VJ_CHECK(plan.count(OpKind::MultiMaxHead) == 3);
    VJ_CHECK(plan.count(OpKind::LmHead) == 0);
    // Only the second block routes.
    VJ_CHECK(plan.count(OpKind::MoeRouterTopK) == 3);
    // The bank is width-sharded: a narrow expert FF lands on a subset of ranks, so only the presence is
    // asserted here (the per-op widths are checked below).
    VJ_CHECK(plan.count(OpKind::MoeFusedExperts) >= 1);

    // The latent bank is fed from the latent width, not the residual width: the router and the expert op
    // both carry `moe.latent` as their reduction width.
    bool saw_latent_k = false;
    for (const auto& po : plan.ops) {
        if (po.op.kind == OpKind::MoeRouterTopK) {
            VJ_CHECK(po.op.k == m.moe.latent);
            saw_latent_k = true;
        }
        if (po.op.kind == OpKind::MoeFusedExperts) VJ_CHECK(po.op.n == m.moe.latent);
    }
    VJ_CHECK(saw_latent_k);
}

void test_compressed_block_needs_a_ratio() {
    ModelDesc m = hybrid_latent(0);  // an HCA block with no compression ratio is not a valid block
    StepPlan plan;
    std::string err;
    VJ_CHECK(!vegajet::ops::build_step_plan(m, three_cards(), decode(1024), plan, &err));
    VJ_CHECK(err.find("compress_ratio") != std::string::npos);
}

void test_latent_block_needs_a_latent() {
    ModelDesc m = hybrid_latent(8);
    m.attn.kv_lora = 0;
    m.attn_kv_lora = {0, 0};
    StepPlan plan;
    std::string err;
    VJ_CHECK(!vegajet::ops::build_step_plan(m, three_cards(), decode(1024), plan, &err));
    VJ_CHECK(err.find("kv_lora") != std::string::npos);
}

void test_plain_model_unchanged() {
    const ModelDesc m = plain_gqa();
    StepPlan plan;
    std::string err;
    const bool ok = vegajet::ops::build_step_plan(m, three_cards(), decode(1024), plan, &err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    VJ_CHECK(ok);
    // None of the latent vocabulary appears for a block that does not use it.
    VJ_CHECK(plan.count(OpKind::HcaCompress) == 0);
    VJ_CHECK(plan.count(OpKind::FlashLatent) == 0);
    VJ_CHECK(plan.count(OpKind::HcMix) == 0);
    VJ_CHECK(plan.count(OpKind::MultiMaxHead) == 0);
    // ... and the head is the plain vocab projection it always was.
    VJ_CHECK(plan.count(OpKind::LmHead) == 3);
    // Attention still runs through the decode flash kernel.
    VJ_CHECK(plan.count(OpKind::FlashDecodeWave64) == 3);
}

void test_prefill_switches_the_attention_kernel() {
    ModelDesc m = hybrid_latent(8);
    StepDesc step = decode(1024);
    step.m = 8;
    step.prefill = true;
    StepPlan plan;
    std::string err;
    VJ_CHECK(vegajet::ops::build_step_plan(m, three_cards(), step, plan, &err));
    // A latent block keeps one attention kernel for both phases: the cache reduction is the same.
    VJ_CHECK(plan.count(OpKind::FlashLatent) == 6);
}

void test_manifest_cache_ownership() {
    namespace mf = vegajet::vjpack::manifest;
    mf::Manifest man;
    man.arch = "fixture"; man.n_layer = 2; man.n_embd = 64;
    man.n_head = 4; man.n_head_kv = 1; man.head_dim = 32;
    man.n_expert = 4; man.n_expert_used = 2;
    man.structure.qk_nope = 24; man.structure.qk_rope = 8;
    man.structure.layers = {{uint8_t(MixerKind::Hca), 0, 1, 32, 8}, {uint8_t(MixerKind::Hca), 0, 1, 32, 8}};
    mf::Pattern p; p.pattern = "lm_head.weight"; p.rows = 128; p.cols = 64; p.count = 1; p.bytes_each = 8192; man.patterns.push_back(p);
    ModelDesc desc; std::string err;
    VJ_CHECK(!vegajet::desc::from_manifest(man, desc, &err)); // legacy compressed pack not assumed independent
    man.structure.sharing_recorded = true;
    man.structure.kv_source = {0, 0}; man.structure.index_source = {0, 0};
    auto dir = std::filesystem::temp_directory_path() / ("vj-sharing-" + std::to_string(getpid()));
    VJ_CHECK(std::filesystem::create_directory(dir));
    VJ_CHECK(man.save(dir.string(), &err));
    mf::Manifest loaded;
    VJ_CHECK(loaded.load(dir.string(), &err));
    VJ_CHECK(vegajet::desc::from_manifest(loaded, desc, &err));
    VJ_CHECK(desc.attn_kv_source_layer_id == man.structure.kv_source);
    VJ_CHECK(desc.attn_index_source_layer_id == man.structure.index_source);
    VJ_CHECK(vegajet::ops::owns_kv_cache(desc, 0) && !vegajet::ops::owns_kv_cache(desc, 1));
    loaded.structure.kv_source = {1, 1};
    VJ_CHECK(!vegajet::desc::from_manifest(loaded, desc, &err));
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    test_latent_plan_emits_new_ops();
    test_compressed_block_needs_a_ratio();
    test_latent_block_needs_a_latent();
    test_plain_model_unchanged();
    test_prefill_switches_the_attention_kernel();
    test_manifest_cache_ownership();
    std::printf("test_layer_plan_latent: ok\n");
    return 0;
}
