// SPDX-License-Identifier: AGPL-3.0-only
// The unified executor's two settled behaviours: role classification is name-driven and model-agnostic, and
// an artifact that cannot be read or lowered yields nullptr plus a message rather than a half-built Executor.
// The accepted-artifact path needs a real GGUF whose metadata describes a supported architecture; it is not
// fabricated here, and the refusal path it would exercise is locked by test_universal_support instead.
#include "core/universal_executor.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace {

using vegajet::quant::TensorRole;
using vegajet::universal::classify_tensor;

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

void expect_role(const char* name, TensorRole want) {
    const TensorRole got = classify_tensor(name);
    check(got == want, "role classification", std::string(name) + " -> " + std::to_string(int(got)) +
                                                   " expected " + std::to_string(int(want)));
}

void test_classification() {
    // Routed experts win over the plain FFN they are part of.
    expect_role("blk.0.ffn_gate_exps.weight", TensorRole::RoutedMoE);
    expect_role("blk.12.mlp.experts.7.down_proj.weight", TensorRole::RoutedMoE);
    // Shared expert before the generic projection test.
    expect_role("blk.3.ffn_gate_shexp.weight", TensorRole::SharedExpert);
    expect_role("blk.3.moe_shared_expert_down.weight", TensorRole::SharedExpert);
    // Draft heads before everything else.
    expect_role("blk.40.mtp.fc.weight", TensorRole::MtpDraft);
    expect_role("blk.48.nextn.eh_proj.weight", TensorRole::MtpDraft);
    // Embedding and LM head are the vocab head, whatever the file calls them.
    expect_role("token_embd.weight", TensorRole::VocabHead);
    expect_role("output.weight", TensorRole::VocabHead);
    // Dense families: attention, GDN/SSM and dense FFN.
    expect_role("blk.1.attn_q.weight", TensorRole::DenseProj);
    expect_role("blk.1.ffn_down.weight", TensorRole::DenseProj);
    expect_role("blk.2.linear_attn_qkv.weight", TensorRole::DenseProj);
    // Vectors carry no projection format.
    expect_role("blk.1.attn_norm.weight", TensorRole::Other);
    expect_role("blk.1.attn_q.bias", TensorRole::Other);
}

void test_unreadable_artifacts() {
    std::string err;
    vegajet::universal::ExecutorOptions opt;
    const auto none = vegajet::universal::open_executor(opt, &err);
    check(!none, "an empty artifact path yields no executor");
    check(err.find("no artifact") != std::string::npos, "the error says the path is missing", err);

    opt.artifact = "/nonexistent/path/model.GGUF";
    err.clear();
    const auto missing = vegajet::universal::open_executor(opt, &err);
    check(!missing, "an unreadable artifact yields no executor");
    check(err.find("cannot read") != std::string::npos, "the error says it cannot be read", err);

    // A file that exists but is not a GGUF must be refused as unreadable, not half-parsed.
    const std::string junk = "./test_universal_executor_not_a_gguf.tmp";
    { std::ofstream f(junk, std::ios::binary | std::ios::trunc); f << "this is not a gguf file\n"; }
    vegajet::universal::ExecutorOptions o2;
    o2.artifact = junk;
    err.clear();
    const auto bad = vegajet::universal::open_executor(o2, &err);
    check(!bad, "a non-GGUF file yields no executor");
    check(!err.empty(), "a non-GGUF file reports why", err);
    std::remove(junk.c_str());
}

}  // namespace

int main() {
    test_classification();
    test_unreadable_artifacts();
    if (failures != 0) {
        std::printf("test_universal_executor: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_executor: all checks passed\n");
    return 0;
}
