// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201 planner metadata: hybrid GDN+attention, MLA latent-KV and plain GQA KV budgets from GGUF
// metadata alone. Every fixture is synthetic; numbers are derived from the same metadata the model
// loaders read, and the hybrid recurrent-state formula matches core/rig_planner.cpp.
#include "core/plan_report.hpp"
#include "tests/test_common.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace v = vegajet;
using v::Plan;
using v::planning::ModelBudget;
using v::planning::Options;

namespace {

bool close(double a, double b) {
    const double d = a > b ? a - b : b - a;
    return d <= 1e-9 * (a > b ? a : b) || d < 1e-9;
}

// Minimal F32 tensor table: the planner only reads names, dims and types. Routed experts need a
// third dimension equal to expert_count so the active-parameter split is recognized.
std::string write_model(vjtest::GgufWriter& w, const char* tag) { return vjtest::write_temp(w.build(), tag); }

ModelBudget budget_of(const std::string& path) {
    v::GgufFile f;
    VJ_CHECK(f.open(path));
    return v::planreport::model_budget(f);
}

void expect_refused(vjtest::GgufWriter& w, const char* needle) {
    const auto path = write_model(w, "GGUF");
    v::GgufFile f;
    VJ_CHECK(f.open(path));
    bool threw = false;
    try {
        (void)v::planreport::model_budget(f);
    } catch (const v::Error& e) {
        threw = true;
        VJ_CHECK(e.code() == v::ErrorCode::Config);
        VJ_CHECK(std::string(e.what()).find(needle) != std::string::npos);
    }
    VJ_CHECK(threw);
    std::remove(path.c_str());
}

// ---- hybrid GDN + attention (Ornith-122B-AD-D4 geometry: 48 layers, full_attention_interval 4)
void hybrid_ornith() {
    vjtest::GgufWriter w;
    const std::string a = "qwen35moe";
    w.kv_str("general.architecture", a);
    w.kv_u32(a + ".block_count", 48);
    w.kv_u32(a + ".embedding_length", 2048);
    w.kv_u32(a + ".attention.head_count", 32);
    w.kv_u32(a + ".attention.head_count_kv", 2);
    w.kv_u32(a + ".attention.key_length", 256);
    w.kv_u32(a + ".attention.value_length", 256);
    w.kv_u32(a + ".expert_count", 128);
    w.kv_u32(a + ".expert_used_count", 8);
    w.kv_u32(a + ".ssm.group_count", 16);
    w.kv_u32(a + ".ssm.time_step_rank", 64);
    w.kv_u32(a + ".ssm.state_size", 128);
    w.kv_u32(a + ".ssm.inner_size", 6144);
    w.kv_u32(a + ".ssm.conv_kernel", 4);
    w.kv_u32(a + ".full_attention_interval", 4);
    w.tensor("token_embd.weight", {2048, 256}, 0, std::vector<uint8_t>(2048 * 256 * 4));
    w.tensor("blk.0.ffn_gate_exps.weight", {2048, 512, 128}, 0, std::vector<uint8_t>(2048u * 512u * 128u * 4u));
    const auto path = write_model(w, "GGUF");
    const ModelBudget m = budget_of(path);

    // 12 full-attention layers of 48 (every 4th) at 2 KV heads x (256 K + 256 V) x 2 B.
    const double kv_layers = 48.0 / 4.0;
    VJ_CHECK(close(m.kv_kib_per_token, kv_layers * 2.0 * (256.0 + 256.0) * 2.0 / 1024.0));
    VJ_CHECK(close(m.kv_kib_per_token, 24.0));  // 12 * 2 * 512 * 2 B = 24576 B = 24 KiB
    // 36 GDN layers: inner*state F32 state matrix + (conv_kernel-1) taps of (inner + 2*groups*state) F32
    // conv ring, per sequence.
    const double gdn_layers = 48.0 - kv_layers;
    const double conv_dim = 6144.0 + 2.0 * 16.0 * 128.0;
    const double per_layer = 6144.0 * 128.0 * 4.0 + 3.0 * conv_dim * 4.0;
    VJ_CHECK(close(m.fixed_state_kib, gdn_layers * per_layer / 1024.0));
    VJ_CHECK(close(m.fixed_state_kib, 36.0 * 3268608.0 / 1024.0));  // 114,912 KiB
    // Two sequences cost two full states (nothing is amortized by the token count).
    VJ_CHECK(close(2.0 * m.fixed_state_kib, 229824.0));
    VJ_CHECK(m.experts == 128 && m.topk == 8);

    // Recurrent state is per sequence, not per token: a 4x context does not grow it.
    v::HwProfile hw;
    VJ_CHECK(!v::planning::inventory("mi50-32", hw));
    Options o;
    o.context_tokens = 8192;
    const auto p8 = v::planning::solve(m, hw, o);
    o.context_tokens = 32768;
    const auto p32 = v::planning::solve(m, hw, o);
    VJ_CHECK(p8.prediction.has_value() && p32.prediction.has_value());
    const double expect8 = m.kv_kib_per_token * 8192.0 / 1024.0 / 1024.0 * .53;
    const double expect32 = m.kv_kib_per_token * 32768.0 / 1024.0 / 1024.0 * .53;
    VJ_CHECK(close(p8.prediction->kv_gb, expect8));
    VJ_CHECK(close(p32.prediction->kv_gb, expect32));
    std::printf("hybrid: kv=%.4f KiB/tok fixed_state=%.4f KiB kv_gb(8k)=%.6f kv_gb(32k)=%.6f\n",
                m.kv_kib_per_token, m.fixed_state_kib, p8.prediction->kv_gb, p32.prediction->kv_gb);
    std::remove(path.c_str());
}

// Recurrent-layer counts from an explicit attention.recurrent_layers array beat the interval
// shortcut when both are present (last layer always attends: L+1 % interval == 0).
void hybrid_recurrent_array() {
    vjtest::GgufWriter w;
    const std::string a = "qwen35moe";
    w.kv_str("general.architecture", a);
    w.kv_u32(a + ".block_count", 6);
    w.kv_u32(a + ".embedding_length", 128);
    w.kv_u32(a + ".attention.head_count", 4);
    w.kv_u32(a + ".attention.head_count_kv", 2);
    w.kv_u32(a + ".ssm.state_size", 64);
    w.kv_u32(a + ".ssm.inner_size", 512);
    w.kv_u32(a + ".ssm.group_count", 2);
    w.kv_u32(a + ".ssm.time_step_rank", 4);
    w.kv_u32(a + ".full_attention_interval", 4);
    w.kv_arr_i32(a + ".attention.recurrent_layers", {1, 1, 0, 1, 1, 0});  // 2 attention layers
    w.tensor("blk.0.ffn_up.weight", {128, 128}, 0, std::vector<uint8_t>(128 * 128 * 4));
    const auto path = write_model(w, "GGUF");
    const ModelBudget m = budget_of(path);
    VJ_CHECK(close(m.kv_kib_per_token, 2.0 * 2.0 * (32.0 + 32.0) * 2.0 / 1024.0));
    // No conv_kernel: state matrix only, 4 recurrent layers.
    VJ_CHECK(close(m.fixed_state_kib, 4.0 * 512.0 * 64.0 * 4.0 / 1024.0));
    std::printf("hybrid-array: kv=%.6f KiB/tok fixed_state=%.4f KiB\n", m.kv_kib_per_token, m.fixed_state_kib);
    std::remove(path.c_str());
}

// ---- MLA latent attention (hy4): kv_lora_rank (F16 latent) + rope.dimension_count (F16 key)
void mla() {
    vjtest::GgufWriter w;
    const std::string a = "hy4";
    w.kv_str("general.architecture", a);
    w.kv_u32(a + ".block_count", 8);
    w.kv_u32(a + ".embedding_length", 256);
    w.kv_u32(a + ".attention.head_count", 8);
    // Latent KV is one compressed slot per layer and token: no head_count_kv, or exactly 1.
    w.kv_u32(a + ".attention.kv_lora_rank", 64);
    w.kv_u32(a + ".rope.dimension_count", 32);
    w.kv_u32(a + ".attention.key_length", 96);
    w.kv_u32(a + ".attention.value_length", 64);
    w.kv_u32(a + ".expert_count", 16);
    w.kv_u32(a + ".expert_used_count", 4);
    w.tensor("token_embd.weight", {256, 64}, 0, std::vector<uint8_t>(256 * 64 * 4));
    w.tensor("blk.0.ffn_gate_exps.weight", {256, 64, 16}, 0, std::vector<uint8_t>(256u * 64u * 16u * 4u));
    const auto path = write_model(w, "GGUF");
    const ModelBudget m = budget_of(path);
    // One latent slot + one rope key per layer and token, F16: 8 * (64 + 32) * 2 B.
    VJ_CHECK(close(m.kv_kib_per_token, 8.0 * (64.0 + 32.0) * 2.0 / 1024.0));
    VJ_CHECK(close(m.kv_kib_per_token, 1.5));  // 1536 B = 1.5 KiB, independent of head_count
    VJ_CHECK(m.fixed_state_kib == 0.0);
    std::printf("mla: kv=%.4f KiB/tok fixed_state=%.1f KiB\n", m.kv_kib_per_token, m.fixed_state_kib);
    std::remove(path.c_str());
}

// ---- recurrent state is budgeted by the solver, not only reported
// Ornith-122B-AD-D4 geometry: 36 GDN layers hold 114,912 KiB (112.2 MiB) of recurrent state per
// sequence, independent of the token count. Three 32 GiB cards with planted weights put the workload
// on the edge of the plan, where 112.2 MiB decides whether a plan exists at all.
void recurrent_state_is_budgeted() {
    v::HwProfile hw;
    VJ_CHECK(!v::planning::inventory("mi50-32:3", hw));
    VJ_CHECK(hw.gpus.size() == 3);
    Options o;
    o.context_tokens = 32768;
    o.speed_floor = 1e-6; // memory only: the planted weight total is far off the speed curve

    const double fixed_kib = 36.0 * 3268608.0 / 1024.0; // 114,912 KiB
    const double fixed_gb = fixed_kib / 1024.0 / 1024.0;
    VJ_CHECK(std::abs(fixed_gb - 0.109588623046875) < 1e-9);

    // 97% routed experts at the 4.5 bpw the VJ_Q4_DOT8 plan uses: 391.3B parameters is about the
    // largest total that plans on this inventory.
    ModelBudget plain;
    plain.name = "recurrent-budget-probe";
    plain.total_billion = 391.3;
    plain.active_billion = 10.0;
    plain.experts = 128;
    plain.topk = 8;
    plain.expert_fraction = 0.97;
    plain.layers = 32;
    plain.kv_kib_per_token = 24.0;
    plain.source_max_bpw = 4.5;
    ModelBudget hybrid = plain;
    hybrid.fixed_state_kib = fixed_kib;

    const Plan plain_plan = v::planning::solve(plain, hw, o);
    const Plan hybrid_plan = v::planning::solve(hybrid, hw, o);
    VJ_CHECK(plain_plan.prediction.has_value() && plain_plan.meets_estimated_targets());
    VJ_CHECK(plain_plan.prediction->quant == "VJ_Q4_DOT8");
    VJ_CHECK(close(plain_plan.usable_vram_gb, 3.0 * (32.0 - 1.6) -
                                                  double(v::planning::compute_runtime_headroom_bytes(hw, o)) / 1e9));
    // The same weights with one sequence of recurrent state no longer plan.
    VJ_CHECK(!hybrid_plan.meets_estimated_targets());
    VJ_CHECK(hybrid_plan.error.code == v::status::ErrorCode::NoPlan);
    std::printf("recurrent-budget: plain %s fits at vram_used=%.4f, hybrid %s\n",
                plain_plan.prediction->quant.c_str(), plain_plan.prediction->vram_used,
                hybrid_plan.error ? "no plan" : "has a plan");

    // 1% fewer weights (2.8B parameters) keep the same plan with the state charged, so the state is
    // what turned the larger total into no plan.
    ModelBudget roomy = plain;
    roomy.total_billion = 381.4;
    ModelBudget roomy_hybrid = roomy;
    roomy_hybrid.fixed_state_kib = fixed_kib;
    const Plan a = v::planning::solve(roomy, hw, o);
    const Plan b = v::planning::solve(roomy_hybrid, hw, o);
    VJ_CHECK(a.prediction.has_value() && b.prediction.has_value());
    VJ_CHECK(a.meets_estimated_targets() && b.meets_estimated_targets());
    const auto& pa = *a.prediction;
    const auto& pb = *b.prediction;
    // Same weights and quant: the only difference is the space the state takes out of HBM.
    VJ_CHECK(pa.quant == pb.quant && pa.bpw == pb.bpw && pa.prune == pb.prune && pa.quality == pb.quality &&
             pa.size == pb.size && pa.kv_gb == pb.kv_gb);
    VJ_CHECK(std::abs((pa.vram_used - pb.vram_used) - fixed_gb) < 1e-9);
    std::printf("recurrent-budget: worked workload vram_used %.4f -> %.4f at %s, offload %.4f -> %.4f\n", pa.vram_used,
                pb.vram_used, pa.quant.c_str(), pa.offload, pb.offload);

    // The charge scales with what is held: 46 sequences' worth still plan, 47 do not.
    ModelBudget many = roomy;
    many.fixed_state_kib = 46.0 * fixed_kib;
    VJ_CHECK(v::planning::solve(many, hw, o).meets_estimated_targets());
    many.fixed_state_kib = 47.0 * fixed_kib;
    VJ_CHECK(!v::planning::solve(many, hw, o).meets_estimated_targets());

    // Plain-attention GQA (fixed_state_kib == 0) plans byte-identically to before the subtraction.
    ModelBudget gqa = roomy;
    gqa.fixed_state_kib = 0.0;
    const Plan gqa_plan = v::planning::solve(gqa, hw, o);
    VJ_CHECK(gqa_plan.prediction.has_value());
    const auto& pg = *gqa_plan.prediction;
    VJ_CHECK(pg.quant == pa.quant && pg.bpw == pa.bpw && pg.prune == pa.prune && pg.quality == pa.quality &&
             pg.size == pa.size && pg.vram_used == pa.vram_used && pg.offload == pa.offload &&
             pg.miss == pa.miss && pg.tok_s == pa.tok_s && pg.speed == pa.speed && pg.kv_gb == pa.kv_gb);
    VJ_CHECK(gqa_plan.usable_vram_gb == a.usable_vram_gb && gqa_plan.aggregate_bw_gbs == a.aggregate_bw_gbs &&
             gqa_plan.runtime_headroom_bytes == a.runtime_headroom_bytes && gqa_plan.rank_share == a.rank_share &&
             gqa_plan.explain() == a.explain());
    std::printf("recurrent-budget: plain GQA plan byte-identical (vram_used=%.17g)\n", pg.vram_used);
}

// ---- plain GQA stays exactly where it was
void plain_gqa() {
    vjtest::GgufWriter w;
    const std::string a = "llama";
    w.kv_str("general.architecture", a);
    w.kv_u32(a + ".block_count", 32);
    w.kv_u32(a + ".embedding_length", 4096);
    w.kv_u32(a + ".attention.head_count", 32);
    w.kv_u32(a + ".attention.head_count_kv", 8);
    w.tensor("token_embd.weight", {4096, 64}, 0, std::vector<uint8_t>(4096 * 64 * 4));
    const auto path = write_model(w, "GGUF");
    const ModelBudget m = budget_of(path);
    VJ_CHECK(close(m.kv_kib_per_token, 32.0 * 8.0 * (128.0 + 128.0) * 2.0 / 1024.0));
    VJ_CHECK(close(m.kv_kib_per_token, 128.0));
    VJ_CHECK(m.fixed_state_kib == 0.0);
    std::printf("gqa: kv=%.4f KiB/tok fixed_state=%.1f KiB\n", m.kv_kib_per_token, m.fixed_state_kib);
    std::remove(path.c_str());
}

// ---- refusals that stay refusals
void refusals() {
    {   // ssm.* without the state/inner sizes the recurrent budget needs.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "qwen35moe");
        w.kv_u32("qwen35moe.block_count", 2);
        w.kv_u32("qwen35moe.embedding_length", 64);
        w.kv_u32("qwen35moe.attention.head_count", 4);
        w.kv_u32("qwen35moe.ssm.state_size", 32);
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "missing/invalid ssm.inner_size");
    }
    {   // GDN and full-attention mixers with no interval and no per-layer array.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "qwen35moe");
        w.kv_u32("qwen35moe.block_count", 2);
        w.kv_u32("qwen35moe.embedding_length", 64);
        w.kv_u32("qwen35moe.attention.head_count", 4);
        w.kv_u32("qwen35moe.ssm.state_size", 32);
        w.kv_u32("qwen35moe.ssm.inner_size", 128);
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "missing/invalid full_attention_interval");
    }
    {   // Interval that does not divide the depth.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "qwen35moe");
        w.kv_u32("qwen35moe.block_count", 6);
        w.kv_u32("qwen35moe.embedding_length", 64);
        w.kv_u32("qwen35moe.attention.head_count", 4);
        w.kv_u32("qwen35moe.ssm.state_size", 32);
        w.kv_u32("qwen35moe.ssm.inner_size", 128);
        w.kv_u32("qwen35moe.full_attention_interval", 4);
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "full_attention_interval does not divide block_count");
    }
    {   // MLA with a zero latent rank.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "hy4");
        w.kv_u32("hy4.block_count", 2);
        w.kv_u32("hy4.embedding_length", 64);
        w.kv_u32("hy4.attention.head_count", 4);
        w.kv_u32("hy4.attention.kv_lora_rank", 0);
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "out-of-range attention.kv_lora_rank");
    }
    {   // Latent attention keeps one KV head; a head_count_kv > 1 contradicts it.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "hy4");
        w.kv_u32("hy4.block_count", 2);
        w.kv_u32("hy4.embedding_length", 64);
        w.kv_u32("hy4.attention.head_count", 4);
        w.kv_u32("hy4.attention.head_count_kv", 2);
        w.kv_u32("hy4.attention.kv_lora_rank", 16);
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "latent attention has one KV head");
    }
    {   // Recurrent layer flags whose length is not the depth.
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "qwen35moe");
        w.kv_u32("qwen35moe.block_count", 4);
        w.kv_u32("qwen35moe.embedding_length", 64);
        w.kv_u32("qwen35moe.attention.head_count", 4);
        w.kv_u32("qwen35moe.ssm.state_size", 32);
        w.kv_u32("qwen35moe.ssm.inner_size", 128);
        w.kv_arr_i32("qwen35moe.attention.recurrent_layers", {1, 0});
        w.tensor("blk.0.ffn_up.weight", {64, 64}, 0, std::vector<uint8_t>(64 * 64 * 4));
        expect_refused(w, "attention.recurrent_layers length");
    }
    std::printf("refusals: 6/6 refused with the expected message\n");
}

// A quantized MoE source shaped like the reference model: routed experts in IQ3_XXS (18) and IQ2_S (22),
// attention in Q8_0/F32. The planner must accept the IQ family with its real bits-per-weight ceiling. The tensor
// payload is never read, so a zero block of the right size stands in for every tensor (the geometry is metadata).
std::vector<uint8_t> zero_block(uint32_t type, uint64_t elems) {
    const auto traits = v::ggml_type_traits(type);
    return std::vector<uint8_t>(static_cast<size_t>(elems / traits.block_elems * traits.block_bytes), 0);
}
void iq_source_plans() {
    vjtest::GgufWriter w;
    const std::string a = "qwen35moe";
    w.kv_str("general.architecture", a);
    w.kv_u32(a + ".block_count", 4);
    w.kv_u32(a + ".embedding_length", 1024);
    w.kv_u32(a + ".attention.head_count", 8);
    w.kv_u32(a + ".attention.head_count_kv", 2);
    w.kv_u32(a + ".expert_feed_forward_length", 4096);
    w.kv_u32(a + ".expert_count", 64);
    w.kv_u32(a + ".expert_used_count", 4);
    w.kv_u32(a + ".full_attention_interval", 2);
    w.tensor("token_embd.weight", {1024, 2048}, 8, zero_block(8, 1024ull * 2048));
    for (int il = 0; il < 4; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        w.tensor(b + "attn_q.weight", {1024, 1024}, 8, zero_block(8, 1024ull * 1024));
        w.tensor(b + "ffn_gate_exps.weight", {1024, 4096, 64}, 18, zero_block(18, 1024ull * 4096 * 64));
        w.tensor(b + "ffn_down_exps.weight", {4096, 1024, 64}, 22, zero_block(22, 4096ull * 1024 * 64));
        w.tensor(b + "ffn_up_exps.weight", {1024, 4096, 64}, 18, zero_block(18, 1024ull * 4096 * 64));
    }
    const auto path = write_model(w, "GGUF");
    const ModelBudget m = budget_of(path);
    // The ceiling is the smallest real bpw in the table: IQ3_XXS 98*8/256 = 3.0625, IQ2_S 82*8/256 = 2.5625.
    VJ_CHECK(close(m.source_max_bpw, 2.5625));
    VJ_CHECK(m.experts == 64 && m.topk == 4);
    VJ_CHECK(m.total_billion > 0 && m.active_billion > 0 && m.active_billion < m.total_billion);
    VJ_CHECK(m.experts && m.expert_fraction > 0.9);
    // And the solver consumes it: three Mi50-32 cards at a small context, the reference rig shape.
    v::HwProfile hw;
    VJ_CHECK(!v::planning::inventory("mi50-32:3", hw));
    v::planning::Options o;
    o.context_tokens = 4096;
    o.quality_floor = .5;  // an IQ3_XXS source (3.0625 bpw) caps the re-quant at VJQ3_DOT8; accept any of it
    const v::Plan plan = v::planning::solve(m, hw, o);
    VJ_CHECK(plan.prediction.has_value());
    VJ_CHECK(!plan.quality_measured);  // an IQ estimate is never a measured quality
    VJ_CHECK(plan.prediction->bpw <= m.source_max_bpw + .3);  // never re-quantized above the source ceiling
    std::remove(path.c_str());

    // The integer auxiliaries and the removed ids are still refused, naming the type.
    vjtest::GgufWriter bad;
    bad.kv_str("general.architecture", "llama");
    bad.kv_u32("llama.block_count", 2);
    bad.kv_u32("llama.embedding_length", 64);
    bad.kv_u32("llama.attention.head_count", 4);
    bad.tensor("blk.0.attn_q.weight", {64, 64}, 1, zero_block(1, 64 * 64));
    bad.tensor("blk.0.aux.index", {64}, 26, zero_block(26, 64));  // I32
    expect_refused(bad, "source type I32 has no calibrated reference quality ceiling");

    // An id with no ggml traits at all (4, removed from ggml) is refused when the header is parsed.
    vjtest::GgufWriter id4;
    id4.kv_str("general.architecture", "llama");
    id4.kv_u32("llama.block_count", 2);
    id4.kv_u32("llama.embedding_length", 64);
    id4.kv_u32("llama.attention.head_count", 4);
    id4.tensor("blk.0.attn_q.weight", {64, 64}, 4, std::vector<uint8_t>(64 * 64 * 4));
    const auto id4_path = write_model(id4, "GGUF");
    v::GgufFile id4_file;
    VJ_CHECK(!id4_file.open(id4_path) && id4_file.error().find("unknown ggml type 4") != std::string::npos);
    std::remove(id4_path.c_str());
    std::printf("IQ source: plannable with bpw %.4f, I32 and removed id 4 refused\n", m.source_max_bpw);
}

} // namespace

int main() {
    hybrid_ornith();
    hybrid_recurrent_array();
    recurrent_state_is_budgeted();
    mla();
    plain_gqa();
    refusals();
    iq_source_plans();
    std::printf("test_plan_hybrid_kv: PASS\n");
    return 0;
}
