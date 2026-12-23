// SPDX-License-Identifier: AGPL-3.0-only
// CPU dry-check of the converted-pack -> VmEngine binder on the real mini13 pack (metadata / upload images only,
// no device is opened). Skips with rc 77 when the pack is absent.
#include "core/ds41_bringup.hpp"
#include "core/fp8_block_bf16.hpp"
#include "core/subwave_upload.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/universal_executor.hpp"
#include "models/ds41_names.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    const char* default_pack = "";  // no baked-in path: pass the pack dir as argv[1] or VJ_DS41_PACK
    std::string pack = argc > 1 && argv[1] && argv[1][0] ? argv[1]
                       : (std::getenv("VJ_DS41_PACK") && std::getenv("VJ_DS41_PACK")[0] ? std::getenv("VJ_DS41_PACK") : default_pack);
    if (pack.empty() || !bringup::is_pack_dir(pack)) {
        std::printf("test_ds41_pack_binder: pack %s absent, skipped\n", pack.c_str());
        return 77;
    }
    ::setenv("VJ_DS41_DSPARK", "0", 1);
    bringup::Options bo;
    bo.tp = 3;
    bo.layers = "all";
    bo.mtp = "none";
    bringup::Result r;
    std::string err;
    CHECK(bringup::open_and_plan(pack, bo, &r, &err));
    if (fails || !r.ok()) {
        std::printf("open_and_plan: ok=%d err=%s errors=%llu missing=%zu\n", int(r.ok()), err.c_str(),
                    static_cast<unsigned long long>(r.wc.error_count), r.plan.missing.size());
        for (const auto& e : r.wc.errors) std::printf("  %s\n", e.c_str());
        return 1;
    }
    std::vector<bringup::SourceTensor> overrides;
    CHECK(bringup::resolve_source_overrides(r, &overrides, &err));
    // Recipe B mini13 needs the 18 truncated hc_* overrides; the Recipe D packs carry every hc_* tensor at full extent.
    const bool recipe_d = r.recipe == vmplan::Ds41Recipe::DTrunkW4;
    if (!recipe_d) CHECK(overrides.size() == 18);
    else CHECK(overrides.empty());
    const quant::NativeFormat gu_fmt = recipe_d ? quant::NativeFormat::VJ_Q3_DOT8 : quant::NativeFormat::VJ_Q2_DOT8;
    // planar -> row-interleaved bytes per row for the expert gate/up format over K values
    const auto gu_row_bytes = [&](uint64_t K) -> uint64_t {
        return recipe_d ? K / 32 * 3 * 4 + K / 64 * 4 : K / 4 + K / 64 * 4;
    };
    // 1. universal::Executor + TensorSpec list + FormatDecision + blueprint::Description from the pack.
    auto ex = bringup::build_executor(r, overrides, &err);
    CHECK(ex != nullptr);
    if (!ex) { std::printf("build_executor: %s\n", err.c_str()); return 1; }
    CHECK(ex->ok());
    CHECK(ex->artifact() == pack);
    const universal::TensorSpec* qa = nullptr;
    const universal::TensorSpec* oa = nullptr;
    const universal::TensorSpec* gate_exps = nullptr;
    const universal::TensorSpec* gate2_exps = nullptr;
    const universal::TensorSpec* hcb = nullptr;
    const universal::TensorSpec* tok = nullptr;
    for (const auto& t : ex->tensors()) {
        if (t.name == "blk.0.attn_q_a.weight") qa = &t;
        if (t.name == "blk.0.attn_o_a.weight") oa = &t;
        if (t.name == "blk.0.ffn_gate_exps.weight") gate_exps = &t;
        if (t.name == "blk.2.ffn_gate_exps.weight") gate2_exps = &t;
        if (t.name == "blk.0.hc_attn_base.weight") hcb = &t;
        if (t.name == "token_embd.weight") tok = &t;
    }
    CHECK(qa && qa->shape.size() == 2 && qa->shape[0] == 5120 && qa->shape[1] == 1280);
    CHECK(qa && qa->scale_name == "layers.0.attn.wq_a.scale" && qa->scale_block_rows == 32 && qa->scale_block_cols == 32);
    CHECK(oa && oa->fp8_native_weight && !oa->bf16_weight_image && oa->scale_name == "layers.0.attn.wo_a.scale");
    CHECK(gate_exps && gate_exps->role == quant::TensorRole::RoutedMoE && gate_exps->experts > 0 &&
          gate_exps->shape.size() == 2 && gate_exps->shape[0] == 5120 &&
          gate_exps->shape[1] == uint64_t(2304) * gate_exps->experts);
    if (!recipe_d) CHECK(gate_exps && gate_exps->experts == 10);
    if (ex->description().dims.n_layers > 2)
        CHECK(gate2_exps && gate2_exps->shape[1] == uint64_t(2304) * gate2_exps->experts && gate2_exps->experts > 0);
    const uint64_t nexp = gate_exps ? gate_exps->experts : 0;
    if (!nexp) return 1;
    CHECK(hcb && hcb->shape.size() == 1 && hcb->shape[0] == 24);  // full checkpoint extent, not the 10-float pack slice
    CHECK(tok && tok->role == quant::TensorRole::VocabHead && tok->shape.size() == 2 && tok->shape[0] == 5120 && tok->shape[1] == 129280);
    CHECK(ex->formats().dense == quant::NativeFormat::VJ_Q8_DP4A);
    CHECK(ex->formats().expert == gu_fmt);
    const size_t nl = ex->description().dims.n_layers;
    CHECK(ex->description().dims.d_model == 5120 && nl >= 2);
    CHECK(ex->description().mixer.size() == nl && ex->description().sparse_indexer.size() == nl);
    if (nl == 10) CHECK(ex->description().sparse_indexer[2] && ex->description().sparse_indexer[8]);
    bool host_embed = false;
    for (const auto& tb : ex->description().tables) host_embed |= tb.tensor == "token_embd.weight";
    CHECK(host_embed);
    if (!overrides.empty()) CHECK(overrides[0].name.find("hc_") != std::string::npos);
    // 2. WeightStreamer alias lookup + override buffers + FP8-block + converted Q4 image paths.
    vmengine::WeightStreamer ws;
    CHECK(ws.open(pack, &err) && ws.pack_mode());
    std::vector<std::pair<std::string, std::vector<uint8_t>>> ovp;
    for (const auto& t : overrides) ovp.emplace_back(t.name, t.bytes);
    ws.set_source_overrides(ovp);
    const GgufTensorInfo* alias_info = ws.find("blk.0.attn_q_a.weight");
    CHECK(alias_info != nullptr && alias_info->ne[0] == 5120 && alias_info->ne[1] == 1280);
    CHECK(ws.find("token_embd.weight") != nullptr && ws.find("token_embd.weight")->ne[1] == 129280);
    {
        quant::NativeFormat f = quant::NativeFormat::VJ_Q8_DP4A;
        CHECK(ws.pack_converted("blk.0.attn_q_b.weight") && ws.pack_format("blk.0.attn_q_b.weight", &f) &&
              f == quant::NativeFormat::VJ_Q4_DOT8);
        CHECK(ws.pack_converted("blk.0.ffn_gate_exps.weight") && ws.pack_format("blk.0.ffn_gate_exps.weight", &f) &&
              f == gu_fmt);
        CHECK(ws.pack_converted("blk.0.ffn_down_exps.weight") && ws.pack_format("blk.0.ffn_down_exps.weight", &f) &&
              f == quant::NativeFormat::VJ_Q3_DOT8);
    }
    {
        const GgufTensorInfo* hi = ws.find("blk.0.hc_attn_base.weight");
        CHECK(hi && hi->ne[1] == 24);
        vmengine::TensorImage img;
        CHECK(ws.image("blk.0.hc_attn_base.weight", quant::NativeFormat::VJ_Q8_DP4A, false, 0, 24, &img, &err));
        CHECK(img.bytes.size() == 96);
        if (!overrides.empty()) {
            size_t at = 0;
            for (const auto& o : overrides) if (o.name == "layers.0.hc_attn_base") at = &o - overrides.data();
            CHECK(img.bytes.size() == overrides[at].bytes.size() &&
                  std::memcmp(img.bytes.data(), overrides[at].bytes.data(), 96) == 0);
        }
        vmengine::TensorImage img_hf;
        CHECK(ws.image("layers.0.hc_attn_base", quant::NativeFormat::VJ_Q8_DP4A, false, 0, 24, &img_hf, &err));
        CHECK(img_hf.bytes == img.bytes);
    }
    {
        vmengine::TensorImage a, b;
        CHECK(ws.image("blk.0.attn_q_a.weight", quant::NativeFormat::VJ_Q8_DP4A, true, 0, 32, &a, &err));
        CHECK(ws.image("layers.0.attn.wq_a.weight", quant::NativeFormat::VJ_Q8_DP4A, true, 0, 32, &b, &err));
        CHECK(a.bytes.size() == 32 * (5120 + 5120 / 32 * 2) && a.plane_off.size() == 2 &&
              a.plane_off[1] == 32 * 5120);
        CHECK(a.bytes == b.bytes);
        vmengine::TensorImage w;
        CHECK(ws.image("blk.0.attn_kv.weight", quant::NativeFormat::VJ_Q8_DP4A, true, 0, 16, &w, &err));
        CHECK(w.bytes.size() == 16 * (5120 + 5120 / 32 * 2));
        vmengine::TensorImage q4;
        CHECK(ws.image("blk.0.attn_q_b.weight", quant::NativeFormat::VJ_Q4_DOT8, true, 0, 16, &q4, &err));
        CHECK(q4.bytes.size() == 16 * (1280 / 2 + 1280 / 32 * 2) && q4.plane_off.size() == 2 &&
              q4.plane_off[1] == 16 * 640);
    }
    {
        std::string sn;
        CHECK(ws.pack_scale_name("blk.0.attn_o_a.weight", &sn) && sn == "layers.0.attn.wo_a.scale");
        vmengine::TensorImage bf;
        CHECK(ws.fp8_block_bf16("blk.0.attn_o_a.weight", sn, 32, 32, 0, 64, &bf, &err));
        CHECK(bf.bytes.size() == 64 * 4096 * 2 && bf.plane_off.size() == 1);
        const auto* u = reinterpret_cast<const uint16_t*>(bf.bytes.data());
        bool fin = true;
        for (size_t i = 0; i < bf.bytes.size() / 2; ++i) fin &= std::isfinite(fp8bf16::bf16_to_f32(u[i]));
        CHECK(fin);
        vmengine::TensorImage q8;
        CHECK(ws.fp8_block_image("blk.0.attn_o_a.weight", sn, 32, 32, quant::NativeFormat::VJ_Q8_DP4A, 0, 16, 0, 0,
                                 &q8, &err));
        CHECK(q8.bytes.size() == 16 * (4096 + 4096 / 32 * 2));
    }
    // 3. Per-expert 3D gather into image_experts layout (+ column slice for the TP=3 down projection).
    {
        vmengine::TensorImage got;
        vmengine::TensorImage down;
        CHECK(ws.image_experts("blk.0.ffn_down_exps.weight", quant::NativeFormat::VJ_Q3_DOT8, nexp, 5120, 0, 4, &down,
                               &err, 4, 0, 768));
        CHECK(down.plane_off.size() == 2 && down.bytes.size() == nexp * 4 * (768 / 32 * 3 * 4 + 768 / 64 * 4));
        vmengine::TensorImage down_whole;
        CHECK(ws.image_experts("blk.0.ffn_down_exps.weight", quant::NativeFormat::VJ_Q3_DOT8, nexp, 5120, 0, 4, &down_whole,
                               &err, 4));
        CHECK(down_whole.bytes.size() == nexp * 4 * (2304 / 32 * 3 * 4 + 2304 / 64 * 4));
    }
    // 4. w20 planar -> row-interleaved upload repack for Q2 / Q3 / Q4.
    {
        vmengine::TensorImage q2;
        CHECK(ws.image(vegajet::ds41::hf_name_of("layers.0.", "ffn_gate_exps.weight", 0), gu_fmt, true,
                       0, 2304, &q2, &err));
        std::vector<uint8_t> rows;
        uint32_t nr = 0;
        CHECK(subwave::planar_to_row_interleaved(gu_fmt, q2.bytes, q2.plane_off[1], 5120, &rows,
                                                 &nr, &err));
        CHECK(nr == 2304 && rows.size() == 2304ull * gu_row_bytes(5120));
        vmengine::TensorImage q3;
        CHECK(ws.image(vegajet::ds41::hf_name_of("layers.0.", "ffn_down_exps.weight", 0), quant::NativeFormat::VJ_Q3_DOT8, true,
                       0, 5120, &q3, &err));
        CHECK(subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q3_DOT8, q3.bytes, q3.plane_off[1], 2304, &rows,
                                                 &nr, &err));
        CHECK(nr == 5120 && rows.size() == 5120ull * (2304 / 32 * 3 * 4 + 2304 / 64 * 4));
        vmengine::TensorImage q4;
        CHECK(ws.image("blk.0.attn_q_b.weight", quant::NativeFormat::VJ_Q4_DOT8, true, 0, 64, &q4, &err));
        CHECK(subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q4_DOT8, q4.bytes, q4.plane_off[1], 1280, &rows,
                                                 &nr, &err));
        CHECK(nr == 64 && rows.size() == 64ull * (1280 / 2 + 1280 / 32 * 2));
        vmengine::TensorImage down_bank;
        CHECK(ws.image_experts("blk.0.ffn_down_exps.weight", quant::NativeFormat::VJ_Q3_DOT8, nexp, 5120, 0, 4, &down_bank,
                               &err, 4, 0, 768));
        vmengine::TensorImage bank;
        CHECK(subwave::planar_bank_to_row_interleaved(quant::NativeFormat::VJ_Q3_DOT8, down_bank.bytes,
                                                      down_bank.plane_off[1], 768, nexp, 4, &rows, &err));
        CHECK(rows.size() == nexp * 4 * (768 / 32 * 3 * 4 + 768 / 64 * 4));
    }

    if (fails) { std::printf("test_ds41_pack_binder: FAILED %d\n", fails); return 1; }
    std::puts("test_ds41_pack_binder: OK");
    return 0;
}
