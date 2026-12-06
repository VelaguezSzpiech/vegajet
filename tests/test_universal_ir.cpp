// SPDX-License-Identifier: AGPL-3.0-only
// Locking the universal IR lowering: two families with different expert structure reach the same
// pre-allocation decision path and bind to distinct VM opcodes, and an artifact the native formats
// cannot represent is refused before anything is sized for allocation.
//
// The format decision itself is locked by test_universal_support; this test covers what happens
// after it: the opcode a (role, format) pair binds to, the descriptor ABI those opcodes travel in,
// and the refusal path leaving no decision behind.
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/universal_support.hpp"

#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using vegajet::ops::FfnKind;
using vegajet::ops::MixerKind;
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

// Dense GQA family: no experts, no recurrence. The whole layer is GemvQ8Dp4a plus attention.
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
        m.mixer.push_back(MixerKind::Gqa);
        m.ffn.push_back(FfnKind::Dense);
    }
    return m;
}

// Hybrid family: interleaved GDN and GQA layers over routed experts (qwen4exp shape).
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
        m.mixer.push_back(i % 2 == 0 ? MixerKind::Gdn : MixerKind::Gqa);
        m.ffn.push_back(FfnKind::Moe);
    }
    return m;
}

std::vector<TensorSpec> dense_tensors() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {4096, 32000}, 8, true});
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {4096, 4096}, 12, true});
    t.push_back(TensorSpec{"blk.0.ffn_down.weight", TensorRole::DenseProj, {14336, 4096}, 12, true});
    return t;
}

// Routed experts in Q3_K (a uniform grid VJ_Q4_DOT8 holds exactly): IQ-typed experts keep VJ_IQ_PACKED instead.
std::vector<TensorSpec> hybrid_tensors() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"token_embd.weight", TensorRole::VocabHead, {2560, 151936}, 8, true});
    t.push_back(TensorSpec{"blk.0.attn_qkv.weight", TensorRole::DenseProj, {2560, 3584}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_shared_down.weight", TensorRole::SharedExpert, {2560, 512}, 12, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.0.down.weight", TensorRole::RoutedMoE, {512, 2560}, 11, true});
    t.push_back(TensorSpec{"blk.0.moe_exps.1.down.weight", TensorRole::RoutedMoE, {512, 2560}, 11, true});
    return t;
}

// Every opcode the lowering may name, so a binding can be checked without hardcoding numbers.
bool opcode_known(uint32_t op) {
    return op >= vegajet::vm::ArResRmsQ8 && op <= vegajet::vm::ConvertF32ToF16;
}

void test_dense_family_lowers_to_dp4a() {
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), dense_tensors(), 24ull * kGiB, 0.341, &d, &r);
    check(ok, "dense family lowers", r.describe());
    if (!ok) return;
    check(d.expert_bytes == 0, "dense family reaches the expert path with zero expert bytes");
    check(d.dense == NativeFormat::VJ_Q8_DP4A, "dense family binds every projection to VJ_Q8_DP4A");
    const std::string op = vegajet::universal::role_op(TensorRole::DenseProj, d.dense);
    check(op == "GemvQ8Dp4a", "dense projection binds to the GemvQ8Dp4a opcode", op);
    check(opcode_known(vegajet::vm::GemvQ8Dp4a), "GemvQ8Dp4a is a VM opcode");
    // The lm head is a projection too, but its role name is not an opcode: the same GEMV serves it.
    check(std::string(vegajet::universal::role_op(TensorRole::VocabHead, d.dense)) == "LmHead",
          "the LM head keeps its own role name and reuses the DP4A GEMV");
}

void test_hybrid_family_lowers_to_dot8() {
    FormatDecision d;
    Refusal r;
    // Pin the crossover law with a measured Q4 bandwidth so the routed half lands on the DOT8 GEMV.
    vegajet::universal::FormatPolicy fast_q4;
    fast_q4.format_bw_gbs = {{"VJ_Q4_DOT8", 4000.0}};
    const bool ok =
        vegajet::universal::choose_formats(hybrid_family(), hybrid_tensors(), 24ull * kGiB, 0.341, fast_q4, &d, &r);
    check(ok, "hybrid family lowers", r.describe());
    if (!ok) return;
    check(d.expert == NativeFormat::VJ_Q4_DOT8, "routed experts bind to VJ_Q4_DOT8");
    const std::string dense_op = vegajet::universal::role_op(TensorRole::DenseProj, d.dense);
    const std::string expert_op = vegajet::universal::role_op(TensorRole::RoutedMoE, d.expert);
    check(dense_op == "GemvQ8Dp4a", "the dense half of the hybrid family keeps the DP4A GEMV", dense_op);
    check(expert_op == "GemvQ4Dot8", "the routed half binds to the DOT8 GEMV", expert_op);
    check(dense_op != expert_op, "the two families do not collapse onto one opcode");
    check(opcode_known(vegajet::vm::GemvQ4Dot8) && vegajet::vm::GemvQ4Dot8 != vegajet::vm::GemvQ8Dp4a,
          "GemvQ4Dot8 is a distinct VM opcode");
    check(std::string(vegajet::universal::role_op(TensorRole::MtpDraft, d.dense)) == "GemvQ8Dp4a",
          "the MTP draft projection reuses the DP4A GEMV");
}

void test_descriptor_abi() {
    // The header asserts this at compile time; repeating it here keeps the ABI a test failure, not a
    // build error, if a device-side change ever lands without the host side following.
    check(sizeof(vegajet::vm::VjVmOpDesc) == 64, "VjVmOpDesc is 64 B");
    check(alignof(vegajet::vm::VjVmOpDesc) == 64, "VjVmOpDesc is 64 B aligned");
    check(offsetof(vegajet::vm::VjVmOpDesc, ptr0) == 16, "ptr0 sits at offset 16");
    check(offsetof(vegajet::vm::VjVmOpDesc, aux0) == 56, "aux0 sits at offset 56");
    check(std::is_standard_layout<vegajet::vm::VjVmOpDesc>::value, "VjVmOpDesc is standard layout");
    check(sizeof(vegajet::vm::VjVmLaunchDesc) == 16, "VjVmLaunchDesc is 16 B");
    check(vegajet::vm::BarrierAfter != vegajet::vm::NonTemporalWeights, "flags are distinct bits");
}

void test_unsupported_disk_quant_refuses_before_allocation() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.attn_q.weight", TensorRole::DenseProj, {4096, 4096}, 250, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 24ull * kGiB, 1.0, &d, &r);
    check(!ok, "an artifact with an unknown disk quant is refused");
    check(r.tensor == "blk.0.attn_q.weight", "the refusal names the tensor", r.tensor);
    // A dense projection always binds the DP4A GEMV; the disk quant is what cannot be decoded for it.
    check(r.op == "GemvQ8Dp4a", "the refusal names the op it could not bind", r.op);
    check(contains(r.describe(), "[4096, 4096]"), "the refusal prints the shape", r.describe());
    check(contains(r.describe(), "unsupported GGML disk type 250"), "the refusal states the reason", r.describe());
    // Nothing was sized: the decision object still holds its defaults, so no allocation can follow.
    check(d.n_tensors == 0 && d.total_bytes == 0 && d.budget_bytes == 0,
          "no format decision is produced, so nothing is sized for allocation");
}

void test_shape_outside_the_block_refuses() {
    std::vector<TensorSpec> t;
    t.push_back(TensorSpec{"blk.0.ffn_down.weight", TensorRole::DenseProj, {4090, 512}, 12, true});
    FormatDecision d;
    Refusal r;
    const bool ok = vegajet::universal::choose_formats(dense_family(), t, 24ull * kGiB, 1.0, &d, &r);
    check(!ok, "a column count off the 32-value block is refused");
    check(contains(r.describe(), "not a multiple of the 32-value quant block"), "the refusal names the block rule",
          r.describe());
    check(d.total_bytes == 0, "the refused artifact contributes no footprint");
}

void test_incomplete_descriptor_refuses() {
    vegajet::ops::ModelDesc empty;
    FormatDecision d;
    Refusal r;
    check(!vegajet::universal::choose_formats(empty, std::vector<TensorSpec>(), 24ull * kGiB, 1.0, &d, &r),
          "an empty descriptor is refused before any tensor is examined");
    check(r.op == "model", "a descriptor-level refusal names the model, not a tensor", r.op);
    check(contains(r.describe(), "descriptor has no layers"), "the refusal states the descriptor problem",
          r.describe());
}

} // namespace

int main() {
    test_dense_family_lowers_to_dp4a();
    test_hybrid_family_lowers_to_dot8();
    test_descriptor_abi();
    test_unsupported_disk_quant_refuses_before_allocation();
    test_shape_outside_the_block_refuses();
    test_incomplete_descriptor_refuses();
    if (failures != 0) {
        std::printf("test_universal_ir: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_ir: all checks passed\n");
    return 0;
}
