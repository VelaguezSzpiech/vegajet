// SPDX-License-Identifier: AGPL-3.0-only
// core/vm_layer_program: the per-token launch plan of the universal VM.
//   1. The opcode set the host believes each VM kernel runs is read back out of ops/kernels/vj_universal_vm.hip, so
//      the plan can never claim an op the kernel does not dispatch.
//   2. A dense GQA model and a standard MoE with VJ_Q4_DOT8 experts plan completely in 2 * L + 2 launches, within
//      2.5 * L, with a GridBarrier between every pair of dependent phases and none at either end.
//   3. Capabilities with no opcode are reported by name and layer, never hidden: hyper-connections, sparse indexer,
//      sliding window, GDN conv, VJ_IQ_PACKED experts.
#include "core/vm_layer_program.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>

#ifndef VEGAJET_SOURCE_DIR
#define VEGAJET_SOURCE_DIR "."
#endif

namespace {

using namespace vegajet;
namespace bp = vegajet::blueprint;

int failures = 0;
void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

const std::map<std::string, vm::Opcode>& opcode_names() {
    static const std::map<std::string, vm::Opcode> m = {
        {"ArResRmsQ8", vm::ArResRmsQ8},       {"GemvQ4A8", vm::GemvQ4A8},           {"GemvQ8Dp4a", vm::GemvQ8Dp4a},
        {"QkNormRopeKv", vm::QkNormRopeKv},   {"FlashDecodeGqa", vm::FlashDecodeGqa}, {"GridBarrier", vm::GridBarrier},
        {"GemvQ4Dot8", vm::GemvQ4Dot8},       {"MoeRouterTopK", vm::MoeRouterTopK}, {"ActMulQ8", vm::ActMulQ8},
        {"MoeExpertCombine", vm::MoeExpertCombine}, {"RmsF32", vm::RmsF32},       {"PagedKvStore", vm::PagedKvStore},
        {"GatedDelta", vm::GatedDelta},       {"LatentAttention", vm::LatentAttention}, {"ResidualAddF32", vm::ResidualAddF32},
        {"QuantizeF32", vm::QuantizeF32},     {"GemvF32", vm::GemvF32},             {"ActMulF32", vm::ActMulF32},
        {"MoeGateUpF32", vm::MoeGateUpF32},   {"MoeDownF32", vm::MoeDownF32},       {"ConvertF32ToF16", vm::ConvertF32ToF16},
        {"GemvQ3Dot8", vm::GemvQ3Dot8},       {"GemvQ2Dot8", vm::GemvQ2Dot8}};
    return m;
}

// Opcodes compared against `op.opcode` inside one kernel's body in the .hip source.
std::set<vm::Opcode> source_opcodes(const std::string& src, const std::string& kernel) {
    std::set<vm::Opcode> out;
    const size_t at = src.find("void " + kernel + "(");
    if (at == std::string::npos) return out;
    const size_t end = src.find("extern \"C\"", at);
    const std::string body = src.substr(at, end == std::string::npos ? std::string::npos : end - at);
    const std::regex re("op\\.opcode==([A-Za-z0-9]+)");
    for (std::sregex_iterator it(body.begin(), body.end(), re), e; it != e; ++it) {
        const auto f = opcode_names().find((*it)[1].str());
        if (f != opcode_names().end()) out.insert(f->second);
    }
    return out;
}

void kernels_match_source() {
    std::ifstream in(std::string(VEGAJET_SOURCE_DIR) + "/ops/kernels/vj_universal_vm.hip");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    check(!src.empty(), "the VM kernel source is readable");
    for (auto k : {vmplan::Kernel::Attn, vmplan::Kernel::Ffn, vmplan::Kernel::Aux}) {
        const auto& host = vmplan::kernel_opcodes(k);
        const std::set<vm::Opcode> want(host.begin(), host.end());
        const auto got = source_opcodes(src, vmplan::kernel_name(k));
        check(got == want, "the host opcode set matches the kernel source", vmplan::kernel_name(k));
    }
    check(src.find("kSpinCap") != std::string::npos && src.find("__builtin_amdgcn_s_sleep(1)") != std::string::npos,
          "the in-kernel grid barrier is bounded and sleeps between polls");
}

bp::Description base(uint32_t layers) {
    bp::Description d;
    d.dims.n_layers = layers;
    d.dims.d_model = 2048;
    d.dims.n_q_heads = 16;
    d.dims.n_kv_heads = 4;
    d.dims.head_dim = 128;
    return d;
}

void well_formed(const vmplan::TokenPlan& p, const char* tag) {
    for (const auto& l : p.launches) {
        check(!l.ops.empty() && l.ops.front() != vm::GridBarrier && l.ops.back() != vm::GridBarrier,
              "no launch starts or ends on a barrier", tag);
        for (size_t i = 1; i < l.ops.size(); ++i)
            check(!(l.ops[i] == vm::GridBarrier && l.ops[i - 1] == vm::GridBarrier), "no empty phase", tag);
    }
}

void dense_and_moe_are_complete() {
    {
        auto d = base(32);
        d.mixer.assign(32, bp::Mixer::Gqa);
        d.ffn.assign(32, bp::Ffn::Dense);
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        check(p.complete(), "dense GQA plans completely", p.summary());
        check(p.dispatches() == 2 * 32 + 2 && p.within_budget(), "dense GQA: 2 L + 2 launches", p.summary());
        check(p.launches[1].kernel == vmplan::Kernel::Attn && p.launches[2].kernel == vmplan::Kernel::Ffn,
              "each layer is one attention launch then one FFN launch");
        check(p.launches[1].barriers() == 5 && p.launches[2].barriers() == 3,
              "attention: 6 phases / 5 barriers; dense FFN: 4 phases / 3 barriers");
        well_formed(p, "dense");
        std::printf("dense 32L: %s\n", p.summary().c_str());
    }
    {
        auto d = base(48);
        d.mixer.assign(48, bp::Mixer::Gqa);
        d.ffn.assign(48, bp::Ffn::Moe);
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        check(p.complete() && p.dispatches() == 98 && p.within_budget(), "qwen3moe-style 48L plans in 98 launches",
              p.summary());
        well_formed(p, "moe");
        std::printf("moe 48L (Q4_DOT8 experts): %s\n", p.summary().c_str());
        const auto iq = vmplan::build_token_plan(d, quant::NativeFormat::VJ_IQ_PACKED);
        check(!iq.complete() && iq.missing.size() == 1 && iq.missing[0].layers.size() == 48,
              "VJ_IQ_PACKED experts are named as the gap on every MoE layer", iq.summary());
    }
}

void gaps_are_named() {
    auto d = base(8);
    for (uint32_t L = 0; L < 8; ++L) {
        d.mixer.push_back((L + 1) % 4 ? bp::Mixer::Gdn : bp::Mixer::Gqa);
        d.ffn.push_back(bp::Ffn::Moe);
        d.sparse_indexer.push_back((L + 1) % 4 == 0);
        d.sliding.push_back(false);
    }
    d.dims.hc_streams = 4;
    d.table_layers = {1};
    const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
    check(p.dispatches() == 18 && p.within_budget(), "launch count is independent of the gaps", p.summary());
    std::set<std::string> caps;
    for (const auto& m : p.missing) caps.insert(m.capability.substr(0, 18));
    check(!p.complete() && p.missing.size() == 4, "four named gaps: HC mix, GDN conv, indexer, n-gram table", p.summary());
    for (const auto& m : p.missing)
        if (m.capability.find("indexer") != std::string::npos)
            check(m.layers == std::vector<uint32_t>({3, 7}), "the indexer gap names layers 3 and 7");
    std::printf("hybrid 8L: %s\n", p.summary().c_str());
}

}  // namespace

int main() {
    kernels_match_source();
    dense_and_moe_are_complete();
    gaps_are_named();
    if (failures) {
        std::printf("test_vm_layer_program: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_vm_layer_program: all checks passed\n");
    return 0;
}
