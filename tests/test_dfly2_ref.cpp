// SPDX-License-Identifier: AGPL-3.0-only
// core/dfly2_drafter (the HF HY4DFlyDraftModel contract) without a device and without the model: the config parser,
// the 88-tensor shape table and the Q8_0 row codec.
//
// VJ_DFLY2 / VJ_DFLY2_PATH (or DFLY2_TEST_DIR) naming a tencent/hy4-flash-DFly2-B6 directory additionally opens the
// real model.safetensors and validates every tensor. That half is skipped when no directory is present, so the test
// is a build-and-ctest citizen on a machine without the weights instead of a silent no-op.
#include "core/dfly2_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace d2 = vegajet::dfly2;

int failures = 0, checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

// config.json of tencent/hy4-flash-DFly2-B6, verbatim (the parser is meant to read exactly this file).
const char* kConfig = R"({
  "architectures": ["HY4DFlyDraftModel"], "model_type": "hy4_angelspec_draft", "dtype": "bfloat16",
  "block_size": 6, "sample_from_anchor": false, "vocab_size": 120832, "hidden_size": 3072,
  "num_hidden_layers": 3, "num_attention_heads": 32, "rms_norm_eps": 1e-05, "hidden_act": "silu",
  "max_position_embeddings": 1048576, "intermediate_size": 14336, "q_lora_rank": 1024, "kv_lora_rank": 512,
  "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256, "gated_mla": true,
  "gating_type": "elementwise", "learnable_sink": true, "attn_post_proj_norm": true, "draft_mlp_type": "moe",
  "num_experts": 128, "num_experts_per_tok": 3, "moe_intermediate_size": 1536,
  "routed_expert_hidden_size": 1536, "num_shared_experts": 1, "route_norm": true, "router_scaling_factor": 3.998,
  "swiglu_limit": 10.0, "sandwich_norm": true, "num_target_layers": 3, "target_hidden_size": 3072,
  "target_num_hidden_layers": 42, "target_layer_ids": [32, 36, 40], "mask_token_id": 120009,
  "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
  "rope_parameters": {"mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000000.0,
                      "rope_type": "default"},
  "mtp_fusion": "slot0", "enable_hidden_correction": true, "hidden_correction_intermediate_size": 3072,
  "target_kv_layers": [33, 37, 41], "target_index_layer": [33, 37, 41], "target_index_topk": 2048,
  "attentive_correction": true, "attentive_correction_source_layer": -1, "attentive_correction_block_keys": true,
  "attentive_correction_block_mode": "gated", "attentive_correction_block_kv_in": "hidden_embed"
})";

void config_parser() {
    d2::Config c;
    std::string why;
    check(d2::parse_config(kConfig, &c, &why), why.empty() ? "parse_config" : why.c_str());
    check(c.block == 6 && c.hidden == 3072 && c.layers == 3 && c.heads == 32, "geometry");
    check(c.q_lora == 1024 && c.kv_lora == 512 && c.nope == 192 && c.rope == 64 && c.vdim == 256, "MLA ranks");
    check(c.experts == 128 && c.topk == 3 && c.moe_inter == 1536 && c.latent == 1536 && c.shared == 1, "MoE");
    check(c.hc_inter == 3072 && c.vocab == 120832 && c.mask_token == 120009, "correction / vocab");
    check(c.eps > 9.9e-6f && c.eps < 1.01e-5f && c.theta == 1e7f, "eps / rope theta");
    check(c.router_scale > 3.997f && c.router_scale < 3.999f && c.swiglu_limit == 10.0f, "router scale / swiglu limit");
    check(c.kv_layers[0] == 33 && c.kv_layers[1] == 37 && c.kv_layers[2] == 41, "target_kv_layers");
    check(c.hc_source == -1 && c.hc_kv_layer() == 41, "hidden-correction source layer = last");
    check(c.route_norm, "route_norm");
    // A variant this implementation does not cover must be refused, never half-accepted.
    d2::Config bad;
    std::string s(kConfig);
    const size_t at = s.find("\"block_size\": 6");
    s.replace(at, 15, "\"block_size\": 9");
    check(!d2::parse_config(s, &bad, &why), "block_size 9 refused");
    std::string s2(kConfig);
    const size_t mt = s2.find("\"mtp_fusion\": \"slot0\"");
    s2.replace(mt, 21, "\"mtp_fusion\": \"none\"");
    check(!d2::parse_config(s2, &bad, &why), "mtp_fusion none refused");
}

void shape_table() {
    d2::Config c;
    std::string why;
    if (!d2::parse_config(kConfig, &c, &why)) return;
    const auto e = d2::expected_shapes(c);
    check(e.size() == 88, "88 tensors");
    const auto at = [&](const char* n) { auto it = e.find(n); return it == e.end() ? std::vector<uint64_t>{} : it->second; };
    check(at("model.mtp_fusion.eh_proj.weight") == std::vector<uint64_t>({3072, 6144}), "eh_proj [H][2H]");
    check(at("model.norm.weight") == std::vector<uint64_t>({3072}), "model.norm");
    check(at("model.layers.2.self_attn.kv_b_proj.weight") == std::vector<uint64_t>({32ull * 448, 512}), "kv_b_proj");
    check(at("model.layers.0.mlp.experts.gate_up_proj") == std::vector<uint64_t>({128, 3072, 1536}), "expert gate_up");
    check(at("model.hidden_correction.attention.block_gate.weight") == std::vector<uint64_t>({32, 6144}), "block_gate");
    check(at("model.hidden_correction.attention.block_gate_bias") == std::vector<uint64_t>({32, 16}), "block_gate_bias");
}

// Q8_0 rows are 34-byte blocks: fp16 scale + 32 int8 codes. One synthesized block must decode to scale * code.
void q8_rows() {
    uint8_t row[34];
    const uint16_t one = 0x3c00;  // half 1.0
    std::memcpy(row, &one, 2);
    for (int i = 0; i < 32; ++i) row[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    const d2::Q8Rows q{row, 1, 32};
    float out[32];
    q.row_f32(0, out);
    bool ok = true;
    for (int i = 0; i < 32; ++i) ok = ok && std::fabs(out[i] - static_cast<float>(i - 16)) < 1e-6f;
    check(ok, "Q8_0 row decode");
}

// Real weights, only when the operator points at them: the drafter refuses a model whose tensors are not the 88 the
// config implies, so this is the check that keeps the table honest against the shipped file.
void real_model() {
    const char* dir = std::getenv("DFLY2_TEST_DIR");
    if (!dir || !*dir) dir = d2::env_dir();
    if (!dir || !*dir) {
        std::printf("test_dfly2_ref: no DFLY2_TEST_DIR / VJ_DFLY2[_PATH]: skipping the 88-tensor validation\n");
        return;
    }
    d2::HostModel m;
    std::string why;
    check(m.load(dir, &why), why.empty() ? "HostModel::load" : why.c_str());
    check(m.st().tensors().size() == 88, "safetensors holds 88 tensors");
    std::printf("test_dfly2_ref: validated %s (%zu tensors)\n", dir, m.st().tensors().size());
}

}  // namespace

int main() {
    config_parser();
    shape_table();
    q8_rows();
    real_model();
    if (failures) {
        std::printf("test_dfly2_ref: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("test_dfly2_ref: all %d checks passed (config parser, 88-tensor table, Q8_0 row codec)\n", checks);
    return 0;
}
