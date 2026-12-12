// CPU-only activation-layout contract tests.
#include "core/vm_activation_layout.hpp"
#include "tests/test_common.hpp"

using namespace vegajet::vmplan;
namespace bp = vegajet::blueprint;
namespace q = vegajet::quant;
namespace vm = vegajet::vm;

static bool expert_gemv(vm::Opcode op) {
    return op == vm::GemvQ8Dp4a || op == vm::GemvQ4Dot8 || op == vm::GemvQ4A8 ||
           op == vm::GemvQ3Dot8 || op == vm::GemvQ2Dot8 || op == vm::GemvIqPacked;
}

static void check_accessors() {
    Launch l;
    l.ops = {vm::GemvIqPacked, vm::GemvIqPacked};
    l.activation_layout = {ActivationLayout::Shared}; // malformed: too short
    VJ_CHECK(activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 1) == ActivationLayout::Unknown);
    l.activation_layout = {ActivationLayout::Shared, ActivationLayout::SelectedSlot, ActivationLayout::Shared};
    VJ_CHECK(activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown); // too long
    l.activation_layout.clear();
    VJ_CHECK(!activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 2) == ActivationLayout::Unknown);
    Launch empty;
    VJ_CHECK(!activation_layout_malformed(empty));
    VJ_CHECK(activation_layout_at(empty, 0) == ActivationLayout::Unknown);
    l.activation_layout = {static_cast<ActivationLayout>(255), ActivationLayout::SelectedSlot};
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 2) == ActivationLayout::Unknown);
    VJ_CHECK(split_activation(ActivationLayout::Unknown, true));
    VJ_CHECK(!split_activation(ActivationLayout::Unknown, false));
    VJ_CHECK(!split_activation(ActivationLayout::Shared, true));
    VJ_CHECK(split_activation(ActivationLayout::SelectedSlot, false));
    VJ_CHECK(split_activation(static_cast<ActivationLayout>(255), true));
    VJ_CHECK(!split_activation(static_cast<ActivationLayout>(255), false));

    l.ops = {vm::GemvIqPacked};
    l.roles = {"misleading_down_exps.weight"};
    l.activation_layout = {ActivationLayout::Shared};
    VJ_CHECK(!split_activation(activation_layout_at(l, 0), true));
    l.roles[0] = "renamed_arbitrary";
    VJ_CHECK(!split_activation(activation_layout_at(l, 0), true));
    l.activation_layout[0] = ActivationLayout::SelectedSlot;
    VJ_CHECK(split_activation(activation_layout_at(l, 0), false));
    l.roles[0] = "ffn_gate_exps.weight";
    VJ_CHECK(split_activation(activation_layout_at(l, 0), false));
}

static void verify(const TokenPlan& p, bool unknown) {
    TokenPlan copied = p;
    VJ_CHECK(copied.launches.size() == p.launches.size());
    unsigned gate = 0, up = 0, down = 0;
    for (size_t li = 0; li < p.launches.size(); ++li) {
        const auto& l = p.launches[li];
        VJ_CHECK(copied.launches[li].activation_layout == l.activation_layout);
        VJ_CHECK(l.activation_layout.size() == l.ops.size());
        VJ_CHECK(l.roles.size() == l.ops.size());
        for (size_t i = 0; i < l.ops.size(); ++i) {
            const auto layout = activation_layout_at(l, i);
            const auto& role = l.roles[i];
            const bool is_gate = role == "ffn_gate_exps.weight";
            const bool is_up = role == "ffn_up_exps.weight";
            const bool is_down = role == "ffn_down_exps.weight";
            const bool expert = is_gate || is_up || is_down;
            if (is_gate) ++gate;
            if (is_up) ++up;
            if (is_down) ++down;
            if (expert) {
                VJ_CHECK(expert_gemv(l.ops[i]));
                VJ_CHECK(layout == (unknown ? ActivationLayout::Unknown :
                                    (is_down ? ActivationLayout::SelectedSlot : ActivationLayout::Shared)));
            } else {
                // No other op, including barriers and shared-expert GEMVs, may be annotated.
                VJ_CHECK(layout == ActivationLayout::Unknown);
                VJ_CHECK(l.activation_layout[i] == ActivationLayout::Unknown);
            }
            if (layout != ActivationLayout::Unknown) {
                VJ_CHECK(expert_gemv(l.ops[i]));
                VJ_CHECK(role.find("_exps.weight") != std::string::npos);
                VJ_CHECK(expert);
            }
        }
    }
    VJ_CHECK(gate == 1 && up == 1 && down == 1);
}

int main() {
    check_accessors();
    bp::Description d;
    d.dims.n_layers = 1; d.dims.d_model = 256;
    d.dims.n_q_heads = 4; d.dims.n_kv_heads = 1; d.dims.head_dim = 64;
    d.mixer = {bp::Mixer::Gqa}; d.ffn = {bp::Ffn::Moe};
    d.sliding = {false}; d.sparse_indexer = {false};
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), true);
    d.dims.hc_streams = 4; d.dims.hc_rank = 32;
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
    d.dims.hc_rank = 0; d.dims.q_lora = 32;
    d.mixer = {bp::Mixer::Mla}; d.ffn = {bp::Ffn::LatentMoe};
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
}
