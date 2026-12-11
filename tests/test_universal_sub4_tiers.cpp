// SPDX-License-Identifier: AGPL-3.0-only
// The routed-expert decision of ops::choose_formats: lossless first (exact bits-per-weight comparison), then the
// crossover law (the fastest lossless format that fits; a wider one only when bw_new / bw_old > bpw_new / bpw_old).
// The chain tests pin measured bandwidths that make Q4 > Q3 > Q2 > IQ_PACKED in speed, so the walk is
//   VJ_Q4_DOT8 -> VJ_Q3_DOT8 (3.5 bpw) -> VJ_Q2_DOT8 (2.5 bpw) -> VJ_IQ_PACKED
// and every budget is DERIVED from tensor_bytes() so each case lands exactly on the boundary it names.
#include "ops/universal_support.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using vegajet::quant::NativeFormat;
using vegajet::quant::TensorRole;
using vegajet::universal::FormatDecision;
using vegajet::universal::FormatPolicy;
using vegajet::universal::Refusal;
using vegajet::universal::TensorSpec;

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

constexpr uint32_t kQ8_0 = 8, kQ2_K = 10, kIQ2_XXS = 16;
constexpr uint64_t kCols = 2560, kRows = 1536;  // expert down-projection: 2560 inputs, 64-aligned
constexpr int kExperts = 8;

vegajet::ops::ModelDesc moe_model() {
    vegajet::ops::ModelDesc m;
    m.arch = "fixture-moe";
    m.d_model = 2560;
    m.vocab = 1024;
    m.attn.n_q_heads = 16;
    m.attn.n_kv_heads = 2;
    m.attn.head_dim = 128;
    m.moe.n_experts = kExperts;
    m.moe.top_k = 2;
    m.moe.expert_ff = 1536;
    for (int i = 0; i < 2; ++i) {
        m.mixer.push_back(vegajet::ops::MixerKind::Gqa);
        m.ffn.push_back(vegajet::ops::FfnKind::Moe);
    }
    return m;
}

// A small dense part plus kExperts routed experts of one disk type and row width.
std::vector<TensorSpec> moe_tensors(uint32_t expert_disk, uint64_t expert_cols = kCols) {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {2560, 1024}, kQ8_0, true});
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {2560, 512}, kQ8_0, true});
    for (int e = 0; e < kExperts; ++e)
        t.push_back(TensorSpec{"blk.0.ffn_down_exps." + std::to_string(e) + ".weight", TensorRole::RoutedMoE,
                               {expert_cols, kRows}, expert_disk, true});
    return t;
}

struct Footprint {
    uint64_t dense = 0, q4 = 0, q3 = 0, q2 = 0, iq = 0;
};

Footprint footprint(const std::vector<TensorSpec>& ts) {
    Footprint f;
    for (const auto& t : ts) {
        if (t.role == TensorRole::Other) continue;
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        if (t.role == TensorRole::RoutedMoE) {
            f.q4 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q4_DOT8, t.disk_type, rows, cols);
            f.q3 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q3_DOT8, t.disk_type, rows, cols);
            f.q2 += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q2_DOT8, t.disk_type, rows, cols);
            f.iq += vegajet::universal::tensor_bytes(NativeFormat::VJ_IQ_PACKED, t.disk_type, rows, cols);
        } else {
            f.dense += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q8_DP4A, t.disk_type, rows, cols);
        }
    }
    return f;
}

FormatPolicy chain_policy(bool admit) {
    FormatPolicy p;
    p.admit_sub4 = admit;
    // Measured-style overrides (GB/s of stored bytes): Q4 fastest per weight, IQ_PACKED slowest.
    p.format_bw_gbs = {{"VJ_Q4_DOT8", 4000.0}, {"VJ_Q3_DOT8", 2000.0}, {"VJ_Q2_DOT8", 1000.0},
                       {"VJ_IQ_PACKED/16", 100.0}, {"VJ_IQ_PACKED/8", 100.0}};
    return p;
}
const FormatPolicy kOpen = chain_policy(true);
const FormatPolicy kClosed = chain_policy(false);

void test_footprints_order() {
    const Footprint f = footprint(moe_tensors(kIQ2_XXS));
    // The chain only makes sense if each tier is strictly smaller than the one before it.
    check(f.q4 > f.q3 && f.q3 > f.q2 && f.q2 > f.iq, "Q4 > Q3 > Q2 > IQ2_XXS-packed for the fixture",
          std::to_string(f.q4) + " " + std::to_string(f.q3) + " " + std::to_string(f.q2) + " " + std::to_string(f.iq));
    // Measured density, metadata included: 3.5 and 2.5 bpw (plus the 16-byte guard per tensor).
    const uint64_t elems = kCols * kRows * kExperts;
    check(f.q3 == elems * 7 / 16 + 16ull * kExperts, "Q3 is exactly 3.5 bpw + guard words", std::to_string(f.q3));
    check(f.q2 == elems * 5 / 16 + 16ull * kExperts, "Q2 is exactly 2.5 bpw + guard words", std::to_string(f.q2));
}

void expect_tier(const char* what, uint64_t budget, const FormatPolicy& pol, NativeFormat want,
                 const std::vector<std::string>& note_has, uint32_t disk = kIQ2_XXS) {
    const auto ts = moe_tensors(disk);
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(moe_model(), ts, budget, 1.0, pol, &d, &r);
    check(ok, what, ok ? std::string() : r.describe());
    if (!ok) return;
    check(d.expert == want, what, "expert op " + std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, d.expert)));
    check(d.dense == NativeFormat::VJ_Q8_DP4A, "dense stays VJ_Q8_DP4A on every tier");
    check(d.total_bytes <= budget, "the accepted total fits the budget", std::to_string(d.total_bytes));
    for (const auto& s : note_has) check(contains(d.expert_note, s), what, "note lacks '" + s + "': " + d.expert_note);
}

void test_chain() {
    const Footprint f = footprint(moe_tensors(kIQ2_XXS));
    // The Q4 -> Q3 -> Q2 budget chain runs on a uniform 2-bit source (Q2_K, 2.625 bpw: Q4 and Q3 hold it exactly,
    // Q2 by the native 2-bit ruling). An IQ source never walks it while its bit-exact VJ_IQ_PACKED fits: a uniform
    // tier is not an exact image of a non-uniform grid (IQ3_XXS -> VJ_Q4_DOT8 measured 9-11 %).
    const Footprint u = footprint(moe_tensors(kQ2_K));
    expect_tier("Q4 fits: no downgrade and no note", u.dense + u.q4, kOpen, NativeFormat::VJ_Q4_DOT8, {}, kQ2_K);
    {
        FormatDecision d;
        Refusal r;
        vegajet::universal::choose_formats(moe_model(), moe_tensors(kQ2_K), u.dense + u.q4, 1.0, kOpen, &d, &r);
        check(d.expert_note.empty(), "a decision that keeps a lossless Q4 carries an empty note", d.expert_note);
    }
    expect_tier("one byte short of Q4 takes Q3", u.dense + u.q4 - 1, kOpen, NativeFormat::VJ_Q3_DOT8,
                {"VJ_Q4_DOT8 needs", "chose VJ_Q3_DOT8"}, kQ2_K);
    expect_tier("Q3 exactly at the budget takes Q3", u.dense + u.q3, kOpen, NativeFormat::VJ_Q3_DOT8,
                {"chose VJ_Q3_DOT8"}, kQ2_K);
    expect_tier("one byte short of Q3 takes Q2", u.dense + u.q3 - 1, kOpen, NativeFormat::VJ_Q2_DOT8,
                {"VJ_Q3_DOT8 needs", "chose VJ_Q2_DOT8"}, kQ2_K);
    expect_tier("IQ2_XXS experts keep the bit-exact IQ_PACKED even when Q4 fits", f.dense + f.q4, kOpen,
                NativeFormat::VJ_IQ_PACKED, {"chose VJ_IQ_PACKED"});
    expect_tier("one byte short of Q2 falls to IQ_PACKED", f.dense + f.q2 - 1, kOpen, NativeFormat::VJ_IQ_PACKED,
                {"VJ_Q3_DOT8 needs", "VJ_Q2_DOT8 needs", "chose VJ_IQ_PACKED"});

    // The defect this chain exposed: the experts alone fit at Q4 but dense + Q4 does not. Keyed on the expert
    // set alone, the gate kept Q4 and then refused a model Q3 admits.
    check(u.q4 < u.dense + u.q3, "fixture: the experts alone fit at Q4 inside the Q3 budget");
    expect_tier("experts fitting alone at Q4 still move to Q3 when dense + Q4 overruns", u.dense + u.q3, kOpen,
                NativeFormat::VJ_Q3_DOT8, {"chose VJ_Q3_DOT8"}, kQ2_K);

    // Below every tier: a refusal that names the cumulative overrun, never a silent default.
    FormatDecision d;
    Refusal r;
    const bool ok =
        vegajet::universal::choose_formats(moe_model(), moe_tensors(kIQ2_XXS), f.dense + f.iq - 1, 1.0, kOpen, &d, &r);
    check(!ok, "a budget below every tier is refused");
    check(!r.tensor.empty() && !r.op.empty(), "the refusal names a tensor and an op", r.describe());
    check(contains(r.reason, "VJ_Q2_DOT8 needs") && contains(r.reason, "VJ_IQ_PACKED needs"),
          "the refusal carries every tier that was tried", r.reason);
    check(d.expert_note.empty() && d.total_bytes == 0, "a refusal leaves no decision readable");

    // A dense part that overruns on its own must not move the routed format: the refusal names a dense tensor.
    Refusal rd;
    const bool okd =
        vegajet::universal::choose_formats(moe_model(), moe_tensors(kIQ2_XXS), f.dense - 1, 1.0, kOpen, &d, &rd);
    check(!okd, "a dense-only overrun is refused");
    check(rd.op != "GemvQ3Dot8" && rd.op != "GemvQ2Dot8" && rd.op != "GemvIqPacked",
          "a dense-only overrun is not blamed on an expert tier", rd.describe());
}

void test_closed_policy() {
    const Footprint f = footprint(moe_tensors(kIQ2_XXS));
    // Between Q3 and Q4: open takes Q3, closed must skip both sub-4-bit tiers and say so.
    expect_tier("closed policy never chooses a sub-4-bit tier", f.dense + f.q3, kClosed, NativeFormat::VJ_IQ_PACKED,
                {"sub-4-bit tiers not admitted", "chose VJ_IQ_PACKED"});
    check(FormatPolicy{}.admit_sub4 == vegajet::universal::kSub4ExpertTiersAdmitted,
          "the default policy follows kSub4ExpertTiersAdmitted");
    check(vegajet::universal::kSub4ExpertTiersAdmitted, "the sub-4-bit tiers are admitted by default");
    // The policy-less overload is the default policy, byte for byte.
    FormatDecision a, b;
    Refusal ra, rb;
    const bool oa =
        vegajet::universal::choose_formats(moe_model(), moe_tensors(kIQ2_XXS), f.dense + f.q4 - 1, 1.0, &a, &ra);
    const bool ob = vegajet::universal::choose_formats(moe_model(), moe_tensors(kIQ2_XXS), f.dense + f.q4 - 1, 1.0,
                                                       FormatPolicy{}, &b, &rb);
    check(oa == ob && a.expert == b.expert && a.total_bytes == b.total_bytes && a.expert_note == b.expert_note,
          "the default overload equals FormatPolicy{}");
}

void test_blockers() {
    // A row that is not 64-aligned (2528 = 79 x 32) cannot be grouped by 64: both sub-4-bit tiers are skipped
    // with the tensor named, and the set falls to IQ_PACKED (Q8_0 here, so it is larger and is refused).
    {
        const auto ts = moe_tensors(kQ8_0, 2528);
        const Footprint f = footprint(ts);
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4 - 1, 1.0, kOpen, &d, &r);
        check(!ok, "a misaligned expert set too big for IQ_PACKED is refused");
        check(contains(r.reason, "not a multiple of 64") && contains(r.reason, "ffn_down_exps.0"),
              "the refusal says which tensor blocked the sub-4-bit tiers", r.reason);
    }
    // An expert with no disk type cannot be repacked, and IQ_PACKED cannot be sized for it either.
    {
        auto ts = moe_tensors(kIQ2_XXS);
        ts.back().disk_type = vegajet::universal::kDiskUnspecified;
        const Footprint f = footprint(moe_tensors(kIQ2_XXS));
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4 - 1, 1.0, kOpen, &d, &r);
        check(!ok, "an untyped expert blocks the sub-4-bit tiers and IQ_PACKED");
        check(contains(r.reason, "no GGML disk type"), "the refusal explains the untyped tensor", r.reason);
    }
    // role_op binds each tier to its own op.
    check(std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, NativeFormat::VJ_Q3_DOT8)) == "GemvQ3Dot8",
          "VJ_Q3_DOT8 binds GemvQ3Dot8");
    check(std::string(vegajet::universal::role_op(TensorRole::RoutedMoE, NativeFormat::VJ_Q2_DOT8)) == "GemvQ2Dot8",
          "VJ_Q2_DOT8 binds GemvQ2Dot8");
}

// The crossover law with no measured bandwidth (roofline defaults, I* 4.25) and the exact lossy test.
void test_crossover_and_lossy() {
    constexpr uint32_t kIQ2_S = 22, kQ4_0 = 2;
    // IQ2_S experts, everything fits: IQ2_S stored at 2.5625 bpw decodes at 7.4 inst/B (1.74x over I*), i.e.
    // ~4.46 bpw-equivalent of streaming time; VJ_Q4_DOT8 costs 4.5. The wider format is not faster, so the set
    // stays packed (the "do not widen IQ2_S at M=1" rule).
    {
        const auto ts = moe_tensors(kIQ2_S);
        const Footprint f = footprint(ts);
        FormatPolicy p;
        p.admit_sub4 = false;  // compare Q4 against IQ_PACKED alone
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4 + 1024, 1.0, p, &d, &r);
        check(ok && d.expert == NativeFormat::VJ_IQ_PACKED, "IQ2_S is not widened to VJ_Q4_DOT8 at M=1 by default",
              ok ? d.expert_note : r.describe());
        // A calibrated profile that measures the Q4 kernel well above the IQ2_S kernel no longer flips the decision:
        // VJ_Q4_DOT8 is not an exact image of the non-uniform IQ2_S grid, so speed alone cannot buy it.
        p.format_bw_gbs = {{"VJ_Q4_DOT8", 820.0}, {"VJ_IQ_PACKED/22", 300.0}};
        const bool ok2 = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4 + 1024, 1.0, p, &d, &r);
        check(ok2 && d.expert == NativeFormat::VJ_IQ_PACKED && contains(d.expert_note, "VJ_Q4_DOT8 fits") &&
                  contains(d.expert_note, "lossy"),
              "a measured faster Q4 (bw ratio 2.73 > 1.76) does not displace bit-exact IQ_PACKED; the note names Q4 lossy",
              ok2 ? d.expert_note : r.describe());
        check(vegajet::universal::format_bw_gbs(p, NativeFormat::VJ_IQ_PACKED, kIQ2_S) == 300.0,
              "a measured per-format bandwidth replaces the roofline estimate");
        FormatPolicy q;
        q.hbm_gbs = 800.0;
        q.i_star = 4.25;
        const double est = vegajet::universal::format_bw_gbs(q, NativeFormat::VJ_IQ_PACKED, kIQ2_S);
        check(est > 459.0 && est < 460.0, "roofline estimate: 800 / (7.4 / 4.25) GB/s for IQ2_S", std::to_string(est));
    }
    // Exact lossy test: Q8_0 experts (8.5 bpw) make VJ_Q4_DOT8 (4.5) lossy. With room for the Q8_0 bytes the set
    // stays lossless; with room only for Q4 it is refused unless the caller opts in.
    {
        const auto ts = moe_tensors(kQ8_0);
        const Footprint f = footprint(ts);
        FormatDecision d;
        Refusal r;
        bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.iq, 1.0, FormatPolicy{}, &d, &r);
        // the law keeps the disk bytes; routed experts run expert-indexed, so the same-size lossless VJ_Q8_DP4A
        check(ok && d.expert == NativeFormat::VJ_Q8_DP4A && contains(d.expert_note, "VJ_Q4_DOT8 fits at") &&
                  contains(d.expert_note, "lossy"),
              "Q8_0 experts are not cut to 4.5 bpw while their own bytes fit", ok ? d.expert_note : r.describe());
        ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4, 1.0, FormatPolicy{}, &d, &r);
        check(!ok && contains(r.reason, "allow_lossy_requant is off"), "a lossy-only fit is refused by default", r.reason);
        FormatPolicy lossy;
        lossy.allow_lossy_requant = true;
        ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4, 1.0, lossy, &d, &r);
        check(ok && d.expert == NativeFormat::VJ_Q4_DOT8 && contains(d.expert_note, "opted in"),
              "with the opt-in the widest lossy tier that fits is taken", ok ? d.expert_note : r.describe());
    }
    // Q4_0 experts: VJ_Q4_DOT8 is the same 4.5 bpw (not lossy) and no faster at I* 4.25, so the tie keeps the disk
    // bytes; VJ_Q3_DOT8 (3.5 < 4.5) is lossy.
    {
        const auto ts = moe_tensors(kQ4_0);
        const Footprint f = footprint(ts);
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q4, 1.0, FormatPolicy{}, &d, &r);
        // the law keeps the disk bytes; expert-indexed execution takes the same-size lossless VJ_Q4_DOT8 (4.5 bpw)
        check(ok && d.expert == NativeFormat::VJ_Q4_DOT8, "a 4.5 bpw source stays 4.5 bpw (Q4_0 -> same-size VJ_Q4_DOT8)",
              ok ? d.expert_note : r.describe());
    }
}

}  // namespace

// Owner ruling: native 2-bit sources (IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, Q2_0) take VJ_Q2_DOT8 without the lossy
// opt-in; a >= 3-bit source (IQ3_XXS here) still needs allow_lossy_requant to drop to it.
void test_native_two_bit_tier() {
    constexpr uint32_t kIQ2_S = 22, kIQ3_XXS = 18;
    {
        const auto ts = moe_tensors(kIQ2_S);
        const Footprint f = footprint(ts);
        check(f.q2 < f.iq, "IQ2_S (2.5625 bpw) is larger than VJ_Q2_DOT8 (2.5) for the fixture");
        FormatDecision d;
        Refusal r;
        const bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q2, 1.0, FormatPolicy{}, &d, &r);
        check(ok && d.expert == NativeFormat::VJ_Q2_DOT8 && !contains(d.expert_note, "lossy, opted in"),
              "IQ2_S experts take VJ_Q2_DOT8 by default when only it fits", ok ? d.expert_note : r.describe());
    }
    {
        const auto ts = moe_tensors(kIQ3_XXS);
        const Footprint f = footprint(ts);
        FormatDecision d;
        Refusal r;
        bool ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q2, 1.0, FormatPolicy{}, &d, &r);
        check(!ok && contains(r.reason, "allow_lossy_requant is off"), "IQ3_XXS experts never drop to Q2 by default",
              ok ? d.expert_note : r.reason);
        FormatPolicy lossy;
        lossy.allow_lossy_requant = true;
        ok = vegajet::universal::choose_formats(moe_model(), ts, f.dense + f.q2, 1.0, lossy, &d, &r);
        check(ok && d.expert == NativeFormat::VJ_Q2_DOT8, "with the opt-in IQ3_XXS takes Q2", ok ? d.expert_note : r.describe());
    }
}

// Lossless first in fast DOT8 mode too: IQ-typed experts keep VJ_IQ_PACKED whenever it fits; the uniform sub4
// requant is an explicit opt-in (VEGAJET_FORCE_Q2_DOT8=1).
void test_fast_dot8_keeps_iq_packed() {
    constexpr uint32_t kIQ2_XXS = 16;
    const auto ts = moe_tensors(kIQ2_XXS);
    const Footprint f = footprint(ts);
    const uint64_t roomy = (f.dense + std::max(f.iq, f.q2)) * 2;
    ::setenv("VEGAJET_FAST_DOT8", "1", 1);
    ::unsetenv("VEGAJET_FORCE_Q2_DOT8");
    FormatDecision d;
    Refusal r;
    bool ok = vegajet::universal::choose_formats(moe_model(), ts, roomy, 1.0, FormatPolicy{}, &d, &r);
    check(ok && d.expert == NativeFormat::VJ_IQ_PACKED, "fast DOT8: IQ2_XXS experts keep VJ_IQ_PACKED when it fits",
          ok ? d.expert_note : r.describe());
    ::setenv("VEGAJET_FORCE_Q2_DOT8", "1", 1);
    ok = vegajet::universal::choose_formats(moe_model(), ts, roomy, 1.0, FormatPolicy{}, &d, &r);
    check(ok && d.expert == NativeFormat::VJ_Q2_DOT8, "VEGAJET_FORCE_Q2_DOT8=1 opts in to the lossy sub4 tier",
          ok ? d.expert_note : r.describe());
    ::unsetenv("VEGAJET_FORCE_Q2_DOT8");
    ::unsetenv("VEGAJET_FAST_DOT8");
}

int main() {
    test_native_two_bit_tier();
    test_fast_dot8_keeps_iq_packed();
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_footprints_order();
    test_chain();
    test_closed_policy();
    test_blockers();
    test_crossover_and_lossy();
    if (failures != 0) {
        std::printf("test_universal_sub4_tiers: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_sub4_tiers: all checks passed\n");
    return 0;
}
