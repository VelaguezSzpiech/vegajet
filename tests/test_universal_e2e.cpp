// SPDX-License-Identifier: AGPL-3.0-only
// Five-family end-to-end CPU test of the universal path, through the same entry `vegajet run` and `serve` use:
//   real GGUF bytes -> universal::open_executor (metadata -> blueprint -> ops::ModelDesc)
//                   -> role classification -> choose_formats (Q8 / Q4 / Q3 / Q2 / IQ tiers, measured bpw)
//                   -> tp3::plan_placement (N=1, asymmetric TP=3 from measured bandwidth, DP=3)
//                   -> speculation policy and the shared host Engram footprint.
// No model name is branched on anywhere in that path; a family is accepted because its metadata lowers, or
// refused by architecture before anything is sized or allocated.
//
// Coverage is reported as it is, not as planned. Of the five families, three have a blueprint in this tree:
//   1. dense GQA          (general.architecture qwen3)      -> accepted
//   2. standard MoE       (qwen3moe; Mixtral, Ling)         -> no blueprint: refused by architecture
//   3. hybrid GDN + MoE   (qwen3next; Flash-Next, Qwen4)    -> accepted
//   4. MLA + SWA + LatentMoE + Engram (hy4; HY4-Flash)      -> accepted, lowering approximations noted
//   5. ultra-sparse MoE + MLA/DSA (deepseek2 / ernie)       -> no blueprint: refused by architecture
// Families 2 and 5 flip to accepted the day a blueprint exists; the refusal assertions then fail on purpose
// and must be replaced, not deleted.
#include "core/ggml_types.hpp"
#include "core/hw_profile.hpp"
#include "core/server.hpp"
#include "core/tp3_plan.hpp"
#include "core/universal_executor.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

using vegajet::quant::NativeFormat;

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string pct(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f%%", 100.0 * v);
    return b;
}

constexpr uint32_t kF32 = 0, kF16 = 1, kQ4_0 = 2, kQ8_0 = 8, kIQ2_XXS = 16;
constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

// ---- fixture writer: every tensor is written with its true byte size, so the parser's bounds checks apply.
struct Model {
    vjtest::GgufWriter w;
    std::string arch;
    struct Weight {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type;
    };
    std::vector<Weight> weights;  // every tensor >= 2-D, for the expected-footprint arithmetic

    explicit Model(const std::string& a) : arch(a) { w.kv_str("general.architecture", a); }
    void u32(const std::string& k, uint32_t v) { w.kv_u32(arch + "." + k, v); }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type) {
        uint64_t rows = 1;
        for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
        const uint64_t bytes = vegajet::ggml_row_bytes(type, ne[0]) * rows;
        if (ne.size() >= 2) weights.push_back({name, ne, type});
        w.tensor(name, std::move(ne), type, std::vector<uint8_t>(bytes, 0));
    }
    std::string write(const std::string& tag) const { return vjtest::write_temp(w.build(), tag); }
};

// Expected per-format footprint of the 2-D+ weights, with a 3-D expert tensor counted as ne1 * ne2 rows.
struct Expected {
    uint64_t dense = 0, q4 = 0, q3 = 0, q2 = 0, iq = 0;
    uint64_t experts_rows = 0;
};

Expected expected(const Model& m) {
    Expected e;
    for (const auto& t : m.weights) {
        const auto role = vegajet::universal::classify_tensor(t.name);
        if (role == vegajet::quant::TensorRole::Other) continue;
        uint64_t rows = 1;
        for (size_t i = 1; i < t.ne.size(); ++i) rows *= t.ne[i];
        if (role == vegajet::quant::TensorRole::RoutedMoE) {
            e.q4 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q4_DOT8, t.type, rows, t.ne[0]);
            e.q3 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q3_DOT8, t.type, rows, t.ne[0]);
            e.q2 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q2_DOT8, t.type, rows, t.ne[0]);
            e.iq += vegajet::universal::tensor_bytes(NativeFormat::VJ_IQ_PACKED, t.type, rows, t.ne[0]);
            e.experts_rows += rows;
        } else {
            e.dense += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q8_DP4A, t.type, rows, t.ne[0]);
        }
    }
    return e;
}

// ---- the five families. Dimensions are small but structurally complete: 64-aligned rows, 256-aligned
// blocks, a per-layer pattern, and 3-D routed-expert tensors exactly as llama.cpp stores them.
constexpr uint64_t D = 512, V = 1024;

void globals(Model& m) {
    m.tensor("token_embd.weight", {D, V}, kQ8_0);
    m.tensor("output_norm.weight", {D}, kF32);
    m.tensor("output.weight", {D, V}, kQ8_0);
}

Model dense_gqa() {  // family 1
    Model m("qwen3");
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.key_length", 64);
    m.u32("feed_forward_length", 1024);
    globals(m);
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.tensor(p + "attn_norm.weight", {D}, kF32);
        m.tensor(p + "ffn_norm.weight", {D}, kF32);
        m.tensor(p + "attn_q.weight", {D, 512}, kQ8_0);
        m.tensor(p + "attn_k.weight", {D, 128}, kQ8_0);
        m.tensor(p + "attn_v.weight", {D, 128}, kQ8_0);
        m.tensor(p + "attn_output.weight", {512, D}, kQ8_0);
        m.tensor(p + "attn_q_norm.weight", {64}, kF32);
        m.tensor(p + "attn_k_norm.weight", {64}, kF32);
        m.tensor(p + "ffn_gate.weight", {D, 1024}, kQ8_0);
        m.tensor(p + "ffn_up.weight", {D, 1024}, kQ8_0);
        m.tensor(p + "ffn_down.weight", {1024, D}, kQ8_0);
    }
    return m;
}

void routed(Model& m, const std::string& p, uint64_t width, uint64_t ff, uint64_t experts, uint32_t ty = kQ4_0) {
    m.tensor(p + "ffn_gate_inp.weight", {D, experts}, kF32);
    m.tensor(p + "ffn_gate_exps.weight", {width, ff, experts}, ty);
    m.tensor(p + "ffn_up_exps.weight", {width, ff, experts}, ty);
    m.tensor(p + "ffn_down_exps.weight", {ff, width, experts}, ty);
}

Model standard_moe() {  // family 2: no blueprint in this tree
    Model m("qwen3moe");
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("expert_count", 16);
    m.u32("expert_used_count", 4);
    m.u32("expert_feed_forward_length", 256);
    globals(m);
    routed(m, "blk.0.", D, 256, 16);
    return m;
}

// expert_ff / shared_ff of 1024 = 32 row units of 32: the TP planner splits FFN rows in those units, so a
// narrower FFN cannot be balanced within tolerance across three cards and would test the fixture, not the plan.
constexpr uint64_t kHybridExperts = 8, kHybridLayers = 2, kFf = 1024;

Model hybrid_gdn() {  // family 3
    Model m("qwen3next");
    m.u32("embedding_length", D);
    m.u32("block_count", kHybridLayers);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.key_length", 64);
    m.u32("ssm.group_count", 2);
    m.u32("ssm.time_step_rank", 4);
    m.u32("ssm.state_size", 64);
    m.u32("ssm.inner_size", 256);
    m.u32("ssm.conv_kernel", 4);
    m.u32("expert_count", kHybridExperts);
    m.u32("expert_used_count", 4);
    m.u32("expert_feed_forward_length", kFf);
    m.u32("expert_shared_feed_forward_length", kFf);
    m.u32("full_attention_interval", 2);  // layer 0 GDN, layer 1 gated GQA
    globals(m);
    for (uint64_t L = 0; L < kHybridLayers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.tensor(p + "attn_norm.weight", {D}, kF32);
        m.tensor(p + "post_attention_norm.weight", {D}, kF32);
        if ((L + 1) % 2 != 0) {
            m.tensor(p + "attn_qkv.weight", {D, 2 * 2 * 64 + 256}, kQ8_0);
            m.tensor(p + "attn_gate.weight", {D, 256}, kQ8_0);
            m.tensor(p + "ssm_out.weight", {256, D}, kQ8_0);
            m.tensor(p + "ssm_a", {4}, kF32);
        } else {
            m.tensor(p + "attn_q.weight", {D, 1024}, kQ8_0);
            m.tensor(p + "attn_k.weight", {D, 128}, kQ8_0);
            m.tensor(p + "attn_v.weight", {D, 128}, kQ8_0);
            m.tensor(p + "attn_output.weight", {512, D}, kQ8_0);
        }
        routed(m, p, D, kFf, kHybridExperts, kIQ2_XXS);  // native 2-bit source: every tier is an up-pack
        m.tensor(p + "ffn_gate_shexp.weight", {D, kFf}, kQ8_0);
        m.tensor(p + "ffn_up_shexp.weight", {D, kFf}, kQ8_0);
        m.tensor(p + "ffn_down_shexp.weight", {kFf, D}, kQ8_0);
    }
    return m;
}

constexpr uint64_t kEngramRows = 4096, kEngramDim = 256;

Model latent_mla() {  // family 4
    Model m("hy4");
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.kv_lora_rank", 128);
    m.u32("rope.dimension_count", 32);
    m.u32("attention.key_length", 96);
    m.u32("attention.value_length", 64);
    m.u32("attention.key_length_swa", 64);
    m.u32("attention.sliding_window", 128);
    m.u32("expert_count", 16);
    m.u32("expert_used_count", 4);
    m.u32("expert_feed_forward_length", kFf);
    m.u32("moe_latent_size", 256);
    m.u32("engram.rows", kEngramRows);
    m.u32("engram.dim", kEngramDim);
    m.w.kv_arr_i32("hy4.attention.sliding_window_pattern", {0, 1});  // layer 0 MLA, layer 1 SWA
    globals(m);
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.tensor(p + "attn_norm.weight", {D}, kF32);
        m.tensor(p + "ffn_norm.weight", {D}, kF32);
        if (L == 0) {
            m.tensor(p + "attn_q.weight", {D, 8 * 96}, kQ8_0);
            m.tensor(p + "attn_kv_a_mqa.weight", {D, 128 + 32}, kQ8_0);
            m.tensor(p + "attn_kv_a_norm.weight", {128}, kF32);
            m.tensor(p + "attn_kv_b.weight", {128, 8 * (64 + 64)}, kQ8_0);
            m.tensor(p + "attn_output.weight", {8 * 64, D}, kQ8_0);
        } else {
            m.tensor(p + "attn_q.weight", {D, 512}, kQ8_0);
            m.tensor(p + "attn_k.weight", {D, 128}, kQ8_0);
            m.tensor(p + "attn_v.weight", {D, 128}, kQ8_0);
            m.tensor(p + "attn_output.weight", {512, D}, kQ8_0);
        }
        m.tensor(p + "ffn_latent_down.weight", {D, 256}, kQ8_0);
        m.tensor(p + "ffn_latent_up.weight", {256, D}, kQ8_0);
        routed(m, p, 256, kFf, 16);
    }
    m.tensor("engram_embd.weight", {kEngramDim, kEngramRows}, kF16);
    return m;
}

Model ultra_sparse(const std::string& arch) {  // family 5: no blueprint in this tree
    Model m(arch);
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.kv_lora_rank", 128);
    m.u32("expert_count", 64);
    m.u32("expert_used_count", 8);
    m.u32("expert_feed_forward_length", 256);
    globals(m);
    routed(m, "blk.0.", D, 256, 64);
    return m;
}

// ---- hardware fixture: the rig's measured profile (bandwidth 840 / 745 / 842 GB/s, 32 GiB, 175 W per card).
const char* kProfileJson = R"json({
  "schema": 1, "arch": "gfx906", "source": "mock", "generated_at": "", "measured": true, "host_ram_gb": 67.289,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 1, "id": "gpu1", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1000, "mclk_mhz": 1000, "sclk_ghz": 1.725, "bw_gbs": 745.105, "bw_hbm_gbs": 745.105,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 2, "id": "gpu2", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 841.528, "bw_hbm_gbs": 841.528,
     "power_cap_w": 175, "eta": 0.55}
  ]
})json";

bool load_profile(vegajet::hw::Profile* prof) {
    const std::string path = "./test_universal_e2e.profile.tmp.json";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << kProfileJson;
    }
    std::string err;
    const bool ok = vegajet::hw::load(path, *prof, &err);
    std::remove(path.c_str());
    check(ok, "the rig profile fixture loads", err);
    return ok;
}

std::unique_ptr<vegajet::universal::Executor> open(const std::string& path, uint64_t budget, uint32_t tp,
                                                   std::string* err, bool allow_lossy = false) {
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = budget;
    o.tp = tp;
    o.policy.allow_lossy_requant = allow_lossy;
    return vegajet::universal::open_executor(o, err);
}

// ---- accepted families: formats, the 3-D expert accounting, the tier walk, placement.
void accepted_family(const char* tag, const Model& m, uint32_t layers, bool moe, uint64_t engram_bytes,
                     const vegajet::hw::Profile& prof) {
    const std::string path = m.write(tag);
    const Expected want = expected(m);
    std::string err;

    // 1. Generous budget: Q8 dense, Q4 experts, nothing downgraded.
    auto ex = open(path, 30 * kGiB, 1, &err);
    check(ex != nullptr, tag, "open_executor: " + err);
    if (!ex) return;
    check(ex->ok(), tag, "refused: " + ex->refusal().describe());
    check(ex->model().n_layers() == layers, "every layer lowers from metadata", tag);
    check(ex->formats().dense == NativeFormat::VJ_Q8_DP4A, "dense projections take VJ_Q8_DP4A", tag);
    check(ex->formats().dense_bytes == want.dense, "dense footprint equals the tensor-by-tensor sum",
          std::string(tag) + " got " + std::to_string(ex->formats().dense_bytes) + " want " + std::to_string(want.dense));
    if (moe) {
        check(ex->formats().expert == NativeFormat::VJ_Q4_DOT8, "routed experts take VJ_Q4_DOT8 when they fit", tag);
        // A 3-D expert tensor [width, ff, n_experts] holds n_experts matrices: all of them must be priced.
        check(ex->formats().expert_bytes == want.q4, "every expert of a 3-D tensor is priced, not just the first",
              std::string(tag) + " got " + std::to_string(ex->formats().expert_bytes) + " want " +
                  std::to_string(want.q4));
        check(ex->formats().expert_note.empty(), "no downgrade note when Q4 fits", ex->formats().expert_note);

        // 2. The tier walk through the real entry. A source narrower than a tier (IQ2_XXS) up-packs down the
        // whole chain and lands on lossless IQ_PACKED below Q2. A wider source (Q4_0) makes Q3/Q2 lossy: by
        // default they are skipped and, since IQ_PACKED is as large as Q4, the set is refused naming the
        // opt-in; with allow_lossy_requant the same budgets take Q3 then Q2.
        const bool lossy_src = want.q3 < want.iq - want.iq / 16;
        auto q3 = open(path, want.dense + want.q4 - 1, 1, &err, lossy_src);
        check(q3 && q3->ok() && q3->formats().expert == NativeFormat::VJ_Q3_DOT8,
              "one byte short of Q4 settles on VJ_Q3_DOT8", q3 ? q3->formats().expert_note + q3->refusal().describe() : err);
        auto q2 = open(path, want.dense + want.q3 - 1, 1, &err, lossy_src);
        check(q2 && q2->ok() && q2->formats().expert == NativeFormat::VJ_Q2_DOT8,
              "one byte short of Q3 settles on VJ_Q2_DOT8", q2 ? q2->formats().expert_note + q2->refusal().describe() : err);
        if (lossy_src) {
            auto def = open(path, want.dense + want.q4 - 1, 1, &err);
            check(def && !def->ok(), "a lossy-only fit is refused under the default policy", tag);
            if (def && !def->ok())
                check(contains(def->refusal().reason, "allow_lossy_requant is off"), "the refusal names the opt-in",
                      def->refusal().reason);
            auto none = open(path, want.dense + want.q2 - 1, 1, &err, true);
            check(none && !none->ok(), "below every tier the artifact is refused before allocation", tag);
            if (none && !none->ok()) {
                const auto& r = none->refusal();
                check(!r.tensor.empty() && !r.op.empty(), "the refusal names a tensor and an op", r.describe());
                check(contains(r.reason, "VJ_Q3_DOT8 needs") && contains(r.reason, "VJ_Q2_DOT8 needs"),
                      "the refusal lists the tiers it tried", r.reason);
            }
        } else {
            auto iq = open(path, want.dense + want.q2 - 1, 1, &err);
            check(iq && iq->ok() && iq->formats().expert == NativeFormat::VJ_IQ_PACKED,
                  "below Q2 a 2-bit source keeps its lossless IQ_PACKED layout",
                  iq ? iq->formats().expert_note + iq->refusal().describe() : err);
            auto none = open(path, want.dense + want.iq - 1, 1, &err);
            check(none && !none->ok(), "below IQ_PACKED the artifact is refused before allocation", tag);
        }
    }

    // 3. Placement from the measured profile: N=1, asymmetric TP=3, DP=3.
    for (auto mode : {vegajet::tp3::Mode::Tp, vegajet::tp3::Mode::Dp}) {
        vegajet::tp3::PlacementRequest req;
        check(vegajet::tp3::placement_request_from_profile(prof, mode, &req, &err), "placement request from profile", err);
        req.engram_bytes = engram_bytes;
        const auto plan = vegajet::tp3::plan_placement(ex->model(), req);
        check(plan.ok, "the placement is accepted", std::string(tag) + " " + plan.summary());
        check(plan.shared_host_bytes == engram_bytes, "the host Engram is mapped once for the whole plan",
              std::string(tag) + " " + std::to_string(plan.shared_host_bytes));
        if (mode == vegajet::tp3::Mode::Tp) {
            check(plan.tp_degree == 3 && plan.allreduce, "TP=3 splits one model and pays an AllReduce", tag);
            check(plan.gpu.size() == 3, "TP=3 plans three ranks", tag);
            if (plan.gpu.size() == 3) {
                // Shares follow measured bandwidth: the 745 GB/s card carries the smallest slice.
                const auto bw = vegajet::tp3::shares_from_bandwidth(req.gpus);
                const double want1 = 745.105 / (839.772 + 745.105 + 841.528);
                check(std::fabs(bw[1] - want1) < 1e-9, "the slow card's share is its bandwidth fraction",
                      pct(bw[0]) + " / " + pct(bw[1]) + " / " + pct(bw[2]));
                check(plan.gpu[1].share < plan.gpu[0].share && plan.gpu[1].share < plan.gpu[2].share,
                      "the slower card carries the smaller slice",
                      pct(plan.gpu[0].share) + " / " + pct(plan.gpu[1].share) + " / " + pct(plan.gpu[2].share));
            }
        } else {
            check(plan.dp_replicas == 3 && !plan.allreduce, "DP=3 runs three replicas with no AllReduce", tag);
            check(std::fabs(plan.duplication - 3.0) < 1e-9, "DP=3 duplicates the weights, not the Engram", tag);
        }
    }
    // N=1: the whole model on one card.
    {
        vegajet::tp3::PlacementRequest req;
        placement_request_from_profile(prof, vegajet::tp3::Mode::Dp, &req, &err);
        req.replicas = 1;
        const auto plan = vegajet::tp3::plan_placement(ex->model(), req);
        check(plan.ok && plan.dp_replicas == 1 && !plan.allreduce, "N=1 is one replica with no AllReduce",
              std::string(tag) + " " + plan.summary());
    }
    std::remove(path.c_str());
}

void refused_family(const char* tag, const Model& m) {
    const std::string path = m.write(tag);
    std::string err;
    auto ex = open(path, 30 * kGiB, 1, &err);
    check(ex == nullptr, "an architecture with no blueprint is not opened", tag);
    check(contains(err, "no blueprint for architecture '" + m.arch + "'"), "the refusal names the architecture",
          std::string(tag) + ": " + err);
    std::remove(path.c_str());
}

void measured_density() {
    // The bpw the tiers are budgeted at, measured from the planner rather than restated: 8.5 / 4.5 / 3.5 / 2.5.
    const uint64_t rows = 1024, cols = 4096, elems = rows * cols;
    const auto bpw = [&](NativeFormat f) {
        return 8.0 * double(vegajet::universal::tensor_bytes(f, kQ8_0, rows, cols)) / double(elems);
    };
    check(std::fabs(bpw(NativeFormat::VJ_Q8_DP4A) - 8.5) < 1e-9, "VJ_Q8_DP4A is 8.5 bpw");
    check(std::fabs(bpw(NativeFormat::VJ_Q4_DOT8) - 4.5) < 1e-9, "VJ_Q4_DOT8 is 4.5 bpw (fp16 scale per 32)");
    check(std::fabs(bpw(NativeFormat::VJ_Q3_DOT8) - 3.5) < 1e-4, "VJ_Q3_DOT8 is 3.5 bpw (+16 guard bytes)");
    check(std::fabs(bpw(NativeFormat::VJ_Q2_DOT8) - 2.5) < 1e-4, "VJ_Q2_DOT8 is 2.5 bpw (+16 guard bytes)");
}

void speculation_policy() {
    // MTP / draft heads are used for narrow batches only and never against a request's own opt-out.
    using vegajet::serve::speculation_allowed;
    check(speculation_allowed(false, 1) && speculation_allowed(false, 2), "B = 1, 2 may draft");
    check(!speculation_allowed(false, 3) && !speculation_allowed(false, 8), "B >= 3 never drafts");
    check(!speculation_allowed(true, 1), "a request's opt-out wins at every width");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vegajet::hw::Profile prof;
    if (!load_profile(&prof)) return 1;

    measured_density();
    speculation_policy();
    accepted_family("e2e_dense_gqa", dense_gqa(), 2, false, 0, prof);
    refused_family("e2e_standard_moe", standard_moe());
    accepted_family("e2e_hybrid_gdn", hybrid_gdn(), kHybridLayers, true, 0, prof);
    accepted_family("e2e_latent_mla", latent_mla(), 2, true, kEngramRows * kEngramDim * 2, prof);
    refused_family("e2e_ultra_sparse_deepseek2", ultra_sparse("deepseek2"));
    refused_family("e2e_ultra_sparse_ernie", ultra_sparse("ernie4_5-moe"));

    if (failures != 0) {
        std::printf("test_universal_e2e: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_e2e: all checks passed (3 families accepted, 2 refused by architecture)\n");
    return 0;
}
