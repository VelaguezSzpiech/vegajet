// SPDX-License-Identifier: AGPL-3.0-only
// Locks the pre-allocation support gate: two distinct model families lower to one format decision,
// and an artifact the build cannot run is refused by name before anything is allocated.
#include "ops/universal_support.hpp"

#include <cmath>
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

// Routed experts in Q3_K (a uniform grid VJ_Q4_DOT8 holds exactly): IQ-typed experts keep VJ_IQ_PACKED instead.
std::vector<TensorSpec> hybrid_tensors() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {2560, 151936}, 8, true});
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {2560, 3584}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_gate.weight", TensorRole::Other, {2560, 64}, 0, true});
    t.push_back(TensorSpec{"blk.0.moe_shared_down.weight", TensorRole::SharedExpert, {2560, 512}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.0.down.weight", TensorRole::RoutedMoE, {512, 2560}, 11, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.1.down.weight", TensorRole::RoutedMoE, {512, 2560}, 11, true});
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
    // A calibrated profile that measures the Q4 kernel well ahead of the packed decode: the crossover law then
    // takes VJ_Q4_DOT8 whenever it fits.
    vegajet::universal::FormatPolicy fast_q4;
    fast_q4.format_bw_gbs = {{"VJ_Q4_DOT8", 4000.0}};
    const bool ok = vegajet::universal::choose_formats(hybrid_family(), hybrid_tensors(), 24ull * kGiB, 0.341, fast_q4, &d, &r);
    check(ok, "hybrid GDN+MoE family is supported", r.describe());
    if (!ok) return;
    check(d.expert == NativeFormat::VJ_Q4_DOT8, "routed experts take VJ_Q4_DOT8 when they fit and it is fastest");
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
    // Closed policy: the original Q4 -> IQ_PACKED fallback, unchanged.
    vegajet::universal::FormatPolicy closed;
    closed.admit_sub4 = false;
    const bool ok = vegajet::universal::choose_formats(hybrid_family(), t, dense + iq, 1.0, closed, &d, &r);
    check(ok, "IQ_PACKED fallback fits the tight budget", r.describe());
    if (!ok) return;
    check(d.expert == NativeFormat::VJ_IQ_PACKED, "routed experts fall back to VJ_IQ_PACKED");
    check(d.total_bytes <= d.budget_bytes, "fallback decision respects the budget");
    check(std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, NativeFormat::VJ_IQ_PACKED)) == "GemvIqPacked",
          "routed expert fallback binds to GemvIqPacked");

    // Default policy, lossless-first: at a budget below Q3 but where the IQ3_S IQ_PACKED layout (~3.44 bpw)
    // fits, the 2.5 bpw Q2 requant is lossy and must not outrank it, even with allow_lossy_requant set.
    for (const bool allow : {false, true}) {
        vegajet::universal::FormatPolicy p;
        p.allow_lossy_requant = allow;
        FormatDecision o;
        Refusal ro;
        const bool ok_open = vegajet::universal::choose_formats(hybrid_family(), t, dense + iq, 1.0, p, &o, &ro);
        check(ok_open, "the open chain fits the same budget", ro.describe());
        check(o.expert == NativeFormat::VJ_IQ_PACKED, "a fitting lossless IQ_PACKED outranks the lossy Q2 requant",
              o.expert_note);
        check(o.expert_note.find("VJ_Q2_DOT8 fits at") != std::string::npos &&
                  o.expert_note.find("lossy (") != std::string::npos,
              "the note says Q2 fits but is lossy", o.expert_note);
    }
    // One byte below IQ_PACKED nothing lossless fits: only the opt-in takes the lossy Q2 tier.
    {
        FormatDecision o;
        Refusal ro;
        check(!vegajet::universal::choose_formats(hybrid_family(), t, dense + iq - 1, 1.0, &o, &ro),
              "without the opt-in, a set that only fits lossily is refused");
        check(ro.reason.find("allow_lossy_requant is off") != std::string::npos,
              "the refusal names the opt-in", ro.reason);
        vegajet::universal::FormatPolicy p;
        p.allow_lossy_requant = true;
        const bool ok = vegajet::universal::choose_formats(hybrid_family(), t, dense + iq - 1, 1.0, p, &o, &ro);
        check(ok && o.expert == NativeFormat::VJ_Q2_DOT8, "with the opt-in, Q2 is taken when IQ_PACKED does not fit",
              ok ? o.expert_note : ro.describe());
    }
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


// ---- regressions for the defects an independent review found by probing this gate. Each case below
// reproduces the reviewer's trigger, so the fix is locked rather than described.

// A K-quant row must be a whole number of the disk type's blocks: the loader aborts (signal 6, via
// VJ_CHECK in repack_to_vj_q8) when DecoderRegistry::row_bytes() is 0, so the gate approving such a
// tensor was worse than useless -- it turned a clean refusal into a process abort mid-load.
void test_kquant_row_misalignment_refuses() {
    vegajet::ops::ModelDesc m = dense_family();
    m.d_model = 2880;
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {2880, 128}, 12, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(m, t, 24ull * kGiB, 1.0, &d, &r);
    check(!ok, "a Q4_K row of 2880 values (not a whole number of 256-value blocks) is refused");
    check(r.tensor == "blk.0.attn_q.weight", "misalignment refusal names the tensor", r.tensor);
    check(contains(r.describe(), "whole number of"), "refusal explains the block misalignment", r.describe());

    // Control: the aligned width must still pass, or the check is just refusing everything.
    std::vector<TensorSpec> ctl;
    ctl.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {2560, 128}, 12, true});
    FormatDecision d2;
    Refusal r2;
    check(vegajet::universal::choose_formats(m, ctl, 24ull * kGiB, 1.0, &d2, &r2),
          "the same tensor at an aligned width is still accepted", r2.describe());
}

// rows*cols is computed in uint64 without a check inside estimate_bytes, so an overflowing shape wrapped
// to zero bytes and the artifact was approved against a 4 KiB budget.
void test_shape_overflow_refuses() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj,
                           {uint64_t(1) << 32, uint64_t(1) << 32}, 12, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 4096, 1.0, &d, &r);
    check(!ok, "a shape whose element count overflows 64 bits is refused");
    check(contains(r.describe(), "64-bit element count"), "refusal names the overflow", r.describe());
}

// A tied embedding / output weight enumerated under one name was counted twice.
void test_duplicate_tensor_refuses() {
    std::vector<TensorSpec> t;
    const TensorSpec one{"token_embd.weight", TensorRole::VocabHead, {2048, 8192}, 8, true};
    t.push_back(one);
    t.push_back(one);
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 8 * 17825792ull, 1.0, &d, &r);
    check(!ok, "a tensor listed twice is refused rather than counted twice");
    check(contains(r.describe(), "listed twice"), "refusal says the tensor is duplicated", r.describe());
}

// shard_fraction was clamped, so NaN became 0 (priced as one row per tensor) and 34.1 became 1.
void test_bad_shard_fraction_refuses() {
    for (double bad : {-0.5, 34.1, std::nan("")}) {
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(dense_family(), dense_tensors(), 24ull * kGiB, bad, &d, &r);
        check(!ok, "an out-of-range or non-finite shard_fraction is refused",
              std::to_string(bad) + " -> " + r.describe());
        check(contains(r.describe(), "shard_fraction"), "refusal names shard_fraction", r.describe());
    }
}

// An enumeration that produced nothing is a caller failure, not an empty artifact.
void test_empty_enumeration_refuses() {
    FormatDecision d;
    Refusal r;
    check(!vegajet::universal::choose_formats(dense_family(), std::vector<TensorSpec>(), 24ull * kGiB, 1.0, &d, &r),
          "an enumeration with no projection tensors is refused");
    check(contains(r.describe(), "no projection tensors"), "refusal says the enumeration is empty", r.describe());
}

// Mixed typed/untyped experts: VJ_IQ_PACKED cannot be sized without a disk type, and pricing the untyped
// member as neutral F16 made the reported footprint contradict the gate's own numbers.
void test_untyped_expert_refuses_iq_fallback() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {2048, 2048}, 12, true});
    t.push_back(TensorSpec{"blk.0.exps.0.down.weight", TensorRole::RoutedMoE, {2048, 2048}, 18, true});
    t.push_back(TensorSpec{"blk.0.exps.1.down.weight", TensorRole::RoutedMoE, {2048, 2048},
                           vegajet::universal::kDiskUnspecified, true});
    const uint64_t dot8 = vegajet::universal::tensor_bytes(NativeFormat::VJ_Q4_DOT8, 18, 2048, 2048) +
                          vegajet::universal::tensor_bytes(NativeFormat::VJ_Q4_DOT8, vegajet::universal::kDiskUnspecified,
                                                           2048, 2048);
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(hybrid_family(), t, dot8 - 1, 1.0, &d, &r);
    check(!ok, "an untyped expert cannot be repriced to VJ_IQ_PACKED to make an artifact fit");
    check(r.tensor == "blk.0.exps.1.down.weight", "the refusal names the untyped tensor, not the model", r.tensor);
    check(contains(r.describe(), "carries no GGML disk type"), "refusal explains why IQ cannot be sized", r.describe());
}

// A refused call must not leave the previous artifact's numbers readable.
void test_out_is_cleared_on_refusal() {
    FormatDecision d;
    Refusal r;
    check(vegajet::universal::choose_formats(hybrid_family(), hybrid_tensors(), 24ull * kGiB, 0.341, &d, &r),
          "first call is accepted", r.describe());
    const uint64_t before = d.total_bytes;
    Refusal r2;
    check(!vegajet::universal::choose_formats(dense_family(), std::vector<TensorSpec>(), 24ull * kGiB, 1.0, &d, &r2),
          "second call is refused");
    check(d.total_bytes == 0 && d.n_tensors == 0,
          "a refused call clears the decision instead of leaving the previous artifact readable",
          std::to_string(before) + " B was readable before the refusal");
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
    test_kquant_row_misalignment_refuses();
    test_shape_overflow_refuses();
    test_duplicate_tensor_refuses();
    test_bad_shard_fraction_refuses();
    test_empty_enumeration_refuses();
    test_untyped_expert_refuses_iq_fallback();
    test_out_is_cleared_on_refusal();
    if (failures != 0) {
        std::printf("test_universal_support: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_support: all checks passed\n");
    return 0;
}
