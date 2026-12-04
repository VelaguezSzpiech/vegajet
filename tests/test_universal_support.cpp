// SPDX-License-Identifier: AGPL-3.0-only
// Locks the pre-allocation support gate: two distinct model families lower to one format decision,
// and an artifact the build cannot run is refused by name before anything is allocated.
#include "ops/universal_support.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using vegajet::quant::NativeFormat;
using vegajet::quant::TensorRole;
using vegajet::universal::FormatDecision;
using vegajet::universal::Refusal;
using vegajet::universal::TensorSpec;

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

// Dense GQA family (llama / qwen2 shape): no experts, no GDN.
vegajet::ops::ModelDesc dense_family() {
    vegajet::ops::ModelDesc m;
    m.arch = "qwen2";
    m.d_model = 4096;
    m.vocab = 32000;
    m.dense_ff = 14336;
    m.attn.n_q_heads = 32;
    m.attn.n_kv_heads = 8;
    m.attn.head_dim = 128;
    for (int i = 0; i < 4; ++i) {
        m.mixer.push_back(vegajet::ops::MixerKind::Gqa);
        m.ffn.push_back(vegajet::ops::FfnKind::Dense);
    }
    return m;
}

// Hybrid GDN + gated GQA + routed MoE with a shared expert (qwen3next / qwen4exp shape).
vegajet::ops::ModelDesc hybrid_family() {
    vegajet::ops::ModelDesc m;
    m.arch = "qwen4exp";
    m.d_model = 2560;
    m.vocab = 151936;
    m.dense_ff = 0;
    m.attn.n_q_heads = 16;
    m.attn.n_kv_heads = 2;
    m.attn.head_dim = 128;
    m.gdn.n_k_groups = 4;
    m.gdn.n_v_heads = 16;
    m.gdn.head_k_dim = 128;
    m.gdn.head_v_dim = 128;
    m.gdn.conv_kernel = 4;
    m.moe.n_experts = 64;
    m.moe.top_k = 8;
    m.moe.expert_ff = 512;
    m.moe.shared_ff = 512;
    for (int i = 0; i < 8; ++i) {
        m.mixer.push_back(i % 2 == 0 ? vegajet::ops::MixerKind::Gdn : vegajet::ops::MixerKind::Gqa);
        m.ffn.push_back(vegajet::ops::FfnKind::Moe);
    }
    return m;
}

std::vector<TensorSpec> dense_tensors() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {4096, 32000}, 8, true});
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {4096, 4096}, 12, true});
    t.push_back(TensorSpec{"blk.0.ffn_down.weight", TensorRole::DenseProj, {14336, 4096}, 12, true});
    t.push_back(TensorSpec{"blk.0.attn_norm.weight", TensorRole::Other, {4096}, 0, true});
    return t;
}

std::vector<TensorSpec> hybrid_tensors() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {2560, 151936}, 8, true});
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {2560, 3584}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_gate.weight", TensorRole::Other, {2560, 64}, 0, true});
    t.push_back(TensorSpec{"blk.0.moe_shared_down.weight", TensorRole::SharedExpert, {2560, 512}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.0.down.weight", TensorRole::RoutedMoE, {512, 2560}, 21, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.1.down.weight", TensorRole::RoutedMoE, {512, 2560}, 21, true});
    return t;
}

void test_dense_family() {
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), dense_tensors(), 24ull * kGiB, 0.341, &d, &r);
    check(ok, "dense family is supported", r.describe());
    if (!ok) return;
    check(d.dense == NativeFormat::VJ_Q8_DP4A, "dense projections take VJ_Q8_DP4A");
    check(d.expert_bytes == 0, "dense family has no routed-expert bytes");
    check(d.n_tensors == 3, "F32 norm is not counted as a projection", std::to_string(d.n_tensors));
    check(d.total_bytes > 0 && d.total_bytes <= d.budget_bytes, "dense family fits its budget");
    check(std::string(vegajet::universal::role_op(TensorRole::VocabHead, NativeFormat::VJ_Q8_DP4A)) == "LmHead",
          "LM head binds to LmHead");
}

void test_hybrid_family_prefers_dot8() {
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(hybrid_family(), hybrid_tensors(), 24ull * kGiB, 0.341, &d, &r);
    check(ok, "hybrid GDN+MoE family is supported", r.describe());
    if (!ok) return;
    check(d.expert == NativeFormat::VJ_Q4_DOT8, "routed experts take VJ_Q4_DOT8 when they fit");
    check(d.expert_bytes > 0, "routed-expert bytes are accounted");
    check(d.dense_bytes > 0, "dense bytes are accounted separately");
    check(std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, NativeFormat::VJ_Q4_DOT8)) == "GemvQ4Dot8",
          "routed expert binds to GemvQ4Dot8");
}

void test_hybrid_family_falls_back_to_iq() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {256, 256}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.0.down.weight", TensorRole::RoutedMoE, {4096, 2048}, 21, true});
    const uint64_t dense = vegajet::universal::tensor_bytes(NativeFormat::VJ_Q8_DP4A, 12, 256, 256);
    const uint64_t iq = vegajet::universal::tensor_bytes(NativeFormat::VJ_IQ_PACKED, 21, 2048, 4096);
    const uint64_t dot8 = vegajet::universal::tensor_bytes(NativeFormat::VJ_Q4_DOT8, 21, 2048, 4096);
    check(dot8 > iq, "DOT8 experts are larger than the IQ_PACKED packing",
          std::to_string(dot8) + " vs " + std::to_string(iq));

    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(hybrid_family(), t, dense + iq, 1.0, &d, &r);
    check(ok, "IQ_PACKED fallback fits the tight budget", r.describe());
    if (!ok) return;
    check(d.expert == NativeFormat::VJ_IQ_PACKED, "routed experts fall back to VJ_IQ_PACKED");
    check(d.total_bytes <= d.budget_bytes, "fallback decision respects the budget");
    check(std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, NativeFormat::VJ_IQ_PACKED)) == "GemvIqPacked",
          "routed expert fallback binds to GemvIqPacked");
}

void test_unsupported_disk_quant_refuses() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {256, 256}, 250, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 24ull * kGiB, 1.0, &d, &r);
    check(!ok, "an unsupported disk quant is refused");
    check(r.tensor == "blk.0.attn_qkv.weight", "refusal names the tensor", r.tensor);
    check(contains(r.describe(), "[256, 256]"), "refusal prints the shape", r.describe());
    check(contains(r.describe(), "unsupported GGML disk type 250"), "refusal states the reason", r.describe());
    check(contains(r.describe(), "GemvQ8Dp4a"), "refusal names the op that could not bind", r.describe());
}

void test_budget_overrun_refuses() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {4096, 4096}, 12, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 1024, 1.0, &d, &r);
    check(!ok, "an over-budget tensor is refused before allocation");
    check(contains(r.describe(), "cumulative weights reach"), "refusal reports the cumulative total", r.describe());
    check(r.tensor == "blk.0.attn_qkv.weight", "over-budget refusal names the tensor", r.tensor);
}

void test_missing_tensor_refuses() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {256, 256}, 12, false});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 24ull * kGiB, 1.0, &d, &r);
    check(!ok, "a tensor missing from the artifact is refused");
    check(contains(r.describe(), "missing from the artifact"), "refusal states the tensor is missing", r.describe());
}

void test_incomplete_descriptor_refuses() {
    vegajet::ops::ModelDesc m;
    FormatDecision d;
    Refusal r;
    check(!vegajet::universal::choose_formats(m, std::vector<TensorSpec>(), 24ull * kGiB, 1.0, &d, &r),
          "an empty descriptor is refused");
    check(contains(r.describe(), "descriptor has no layers"), "refusal states why the descriptor is unusable",
          r.describe());

    vegajet::ops::ModelDesc moe = hybrid_family();
    moe.moe.n_experts = 0;
    Refusal r2;
    check(!vegajet::universal::choose_formats(moe, std::vector<TensorSpec>(), 24ull * kGiB, 1.0, &d, &r2),
          "a MoE layer without experts is refused");
    check(contains(r2.describe(), "has no experts"), "refusal names the MoE layer problem", r2.describe());
}

} // namespace

int main() {
    test_dense_family();
    test_hybrid_family_prefers_dot8();
    test_hybrid_family_falls_back_to_iq();
    test_unsupported_disk_quant_refuses();
    test_budget_overrun_refuses();
    test_missing_tensor_refuses();
    test_incomplete_descriptor_refuses();
    if (failures != 0) {
        std::printf("test_universal_support: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_support: all checks passed\n");
    return 0;
}
