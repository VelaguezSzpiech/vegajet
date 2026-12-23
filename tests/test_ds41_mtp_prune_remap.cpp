// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU unit test: Recipe D prunes mtp.0/1/2 (blk.40/41/42) to 44 of 128 experts while keeping the original
// non-contiguous expert ids. The pack router still carries 128 rows. This checks the load-time remap:
//   * pack_expert_ids() returns the sorted kept source ids,
//   * WeightStreamer synthesizes a dense 0..43 expert bank alias (each dense slab is its source-id slab) and prunes
//     router weight / bias rows to the kept ids (no pack rebuild),
//   * lower_ds41() carries the effective 44-expert count into the DSpark router and MoE launch attributes.
#include "core/ds41_bringup.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/vjpack_manifest.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
namespace mf = vegajet::vjpack::manifest;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static const uint32_t kKept[] = {
    3, 7, 9, 10, 13, 14, 15, 17, 19, 22, 24, 25, 26, 34, 35, 38, 40, 47, 50, 52, 55,
    61, 62, 69, 74, 75, 79, 81, 82, 86, 92, 96, 102, 104, 105, 106, 112, 121, 122, 126,
    128, 131, 134, 135};

static std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

static void test_pack_expert_ids_and_remap() {
    // Build a minimal converted-pack directory: one MTP block (mtp.0 -> blk.40) with 44 non-contiguous expert
    // entries and full 128-row router tensors, all verbatim F32 so row selection is directly observable.
    char tmpl[] = "/tmp/vj_mtp_prune_XXXXXX";
    char* dirp = ::mkdtemp(tmpl);
    CHECK(dirp != nullptr);
    if (!dirp) return;
    const std::string dir = dirp;
    mf::Index idx;
    std::vector<uint8_t> payload;
    auto add = [&](const std::string& name, uint64_t rows, uint64_t cols, uint32_t type, const std::vector<float>& vals) {
        mf::IndexEntry e;
        e.name = name; e.offset = payload.size(); e.rows = rows; e.cols = cols; e.group = 0;
        e.format = mf::kIndexVerbatimFormat; e.disk_type = type; e.converted = false; e.drafter = false;
        e.bytes = vals.size() * sizeof(float);
        const auto b = f32_bytes(vals);
        payload.insert(payload.end(), b.begin(), b.end());
        idx.entries.push_back(std::move(e));
    };
    // router weight: row r holds r*10 + column; bias / bias_vl: row r holds r
    std::vector<float> rw(128 * 4), rb(128), rbv(128);
    for (uint32_t r = 0; r < 128; ++r) {
        for (uint32_t c = 0; c < 4; ++c) rw[r * 4 + c] = float(r * 10 + c);
        rb[r] = float(r);
        rbv[r] = float(1000 + r);
    }
    add("mtp.0.ffn.gate.weight", 128, 4, 0 /*F32*/, rw);
    add("mtp.0.ffn.gate.bias", 128, 1, 0, rb);
    add("mtp.0.ffn.gate.bias_vl", 128, 1, 0, rbv);
    // one routed-expert bank role (w1) with unique values per source expert id
    for (uint32_t id : kKept) {
        std::vector<float> ev(4 * 64);
        for (uint32_t r = 0; r < 4; ++r)
            for (uint32_t c = 0; c < 64; ++c) ev[r * 64 + c] = float(id * 10000 + r * 100 + c);
        add("mtp.0.ffn.experts." + std::to_string(id) + ".w1.weight", 4, 64, 0, ev);
    }
    idx.data_bytes = payload.size();
    {
        mf::Manifest man;
        man.arch = "ds41-mtp-prune-test";
        man.n_layer = 40;
        man.n_embd = 4;
        man.data_shards = {"pack-0000.vjdata"};
        man.data_bytes = payload.size();
        mf::LayerKeep lk;
        lk.layer = 0;
        lk.ids.resize(136);
        uint32_t next_out = 128;
        for (size_t pos = 0; pos < lk.ids.size(); ++pos) {
            uint32_t write_src = 0;
            bool kept_pos = false;
            for (size_t j = 0; j < std::size(kKept); ++j)
                if (kKept[j] == pos) { kept_pos = true; write_src = static_cast<uint32_t>((j * 29 + 5) % 128); }
            lk.ids[pos] = kept_pos ? write_src : next_out++;
        }
        man.prune.src_experts = 384;
        man.prune.kept_experts = 136;
        man.prune.layers.push_back(lk);
        mf::Pattern pat;
        pat.pattern = "mtp.N.ffn.gate.weight"; pat.role = "router"; pat.src_dtype = "F32";
        pat.format = "F32"; pat.rows = 128; pat.cols = 4; pat.count = 1; pat.bytes_each = rw.size() * 4;
        man.patterns.push_back(pat);
        std::string e;
        CHECK(man.save(dir, &e));
        CHECK(idx.save(dir, &e));
    }
    {
        std::ofstream f(dir + "/pack-0000.vjdata", std::ios::binary);
        f.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    }

    std::vector<uint32_t> want(kKept, kKept + sizeof(kKept) / sizeof(kKept[0]));
    CHECK(bringup::pack_expert_ids(idx, true, 0) == want);
    CHECK(bringup::pack_expert_ids(idx, false, 0).empty());
    // source router rows recovered through the layer-0 keep list (real-pack >127 slot case); dense k is pack id
    // kKept[k] in ascending order, so its router row is the kept-list source id at that stored slot.
    std::vector<uint32_t> src_row(std::size(kKept));
    for (size_t qi = 0; qi < std::size(kKept); ++qi) src_row[qi] = static_cast<uint32_t>((qi * 29 + 5) % 128);

    vmengine::WeightStreamer ws;
    std::string err;
    CHECK(ws.open(dir, &err));
    if (!err.empty() && !ws.pack_mode()) std::printf("open: %s\n", err.c_str());
    const GgufTensorInfo* ri = ws.find("blk.40.ffn_gate_inp.weight");
    CHECK(ri && ri->ne[0] == 4 && ri->ne[1] == 44);  // router row count pruned to the 44 kept experts
    vmengine::TensorImage img;
    CHECK(ws.image("blk.40.ffn_gate_inp.weight", quant::NativeFormat::VJ_Q8_DP4A, false, 0, 44, &img, &err));
    CHECK(img.bytes.size() == 44 * 4 * sizeof(float));
    if (img.bytes.size() == 44 * 4 * sizeof(float)) {
        const float* f = reinterpret_cast<const float*>(img.bytes.data());
        bool ok = true;
        for (uint32_t k = 0; k < 44; ++k)
            for (uint32_t c = 0; c < 4; ++c) ok &= f[k * 4 + c] == float(src_row[k] * 10 + c);
        CHECK(ok);
    }
    // bias rows use the same kept-id selection
    CHECK(ws.image("blk.40.exp_probs_b.bias", quant::NativeFormat::VJ_Q8_DP4A, false, 0, 44, &img, &err));
    CHECK(img.bytes.size() == 44 * sizeof(float));
    if (img.bytes.size() == 44 * sizeof(float)) {
        const float* f = reinterpret_cast<const float*>(img.bytes.data());
        bool ok = true;
        for (uint32_t k = 0; k < 44; ++k) ok &= f[k] == float(src_row[k]);
        CHECK(ok);
    }
    // dense expert bank alias: 44 slabs in ascending source-id order; dense k equals original source-id slab k
    const GgufTensorInfo* ei = ws.find("blk.40.ffn_gate_exps.weight");
    CHECK(ei && ei->ne[0] == 64 && ei->ne[1] == 4 && ei->ne[2] == 44);
    vmengine::TensorImage bank;
    CHECK(ws.image_experts("blk.40.ffn_gate_exps.weight", quant::NativeFormat::VJ_Q8_DP4A, 44, 4, 0, 4, &bank,
                           &err, 1));
    CHECK(bank.plane_off.size() == 2 && bank.bytes.size() > bank.plane_off[1]);
    for (uint32_t dense : {0u, 1u, 43u}) {
        vmengine::TensorImage one;
        const std::string src = "mtp.0.ffn.experts." + std::to_string(want[dense]) + ".w1.weight";
        CHECK(ws.image(src, quant::NativeFormat::VJ_Q8_DP4A, true, 0, 4, &one, &err));
        if (one.plane_off.size() != 2 || bank.plane_off.size() != 2) { CHECK(false); continue; }
        const uint64_t q0 = one.plane_off[1], q1 = one.bytes.size() - q0;
        const uint64_t bq1 = (bank.bytes.size() - bank.plane_off[1]) / 44;
        CHECK(bank.plane_off[1] == q0 * 44);
        CHECK(bq1 == q1);
        bool eq = true;
        if (dense * q0 + q0 <= bank.bytes.size() && bank.plane_off[1] + dense * bq1 + q1 <= bank.bytes.size()) {
            eq = std::memcmp(bank.bytes.data() + dense * q0, one.bytes.data(), q0) == 0 &&
                 std::memcmp(bank.bytes.data() + bank.plane_off[1] + dense * bq1, one.bytes.data() + q0, q1) == 0;
        } else eq = false;
        CHECK(eq);
    }
    // cleanup
    ::unlink((dir + "/pack.json").c_str());
    ::unlink((dir + "/pack.idx").c_str());
    ::unlink((dir + "/pack-0000.vjdata").c_str());
    ::rmdir(dir.c_str());
}

static void test_lowered_mtp_n_experts() {
    vmplan::Ds41Spec S;
    S.toggles.dspark = true;
    S.cfg.n_layers = 1; S.cfg.n_mtp_layers = 1; S.cfg.dspark_block_size = 5; S.cfg.window_size = 128;
    S.cfg.swiglu_limit = 10.0; S.cfg.route_scale = 1.5; S.cfg.norm_eps = 1e-20;
    S.hidden = 5120; S.heads = 64; S.head_dim = 512; S.rope = 64;
    S.q_lora = 1280; S.o_lora = 1024; S.o_groups = 8; S.window = 128;
    S.hc = 4; S.hc_iters = 20; S.hc_eps = 1e-6f;
    S.top_k = 6; S.n_experts = 384; S.mtp_top_k = 3; S.mtp_n_experts = 44;  // effective pruned count
    S.norm_topk_prob = true; S.swiglu_limit = 10.0f; S.route_scale = 1.5f;
    S.vocab = 129280; S.dspark_markov_rank = 256; S.dspark_noise_token_id = 128799;
    S.dspark_target_layer_ids = {0};
    S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
    for (int id = 0; id < 1; ++id) {
        vmplan::Ds41LayerSpec L; L.id = id; L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_backbone.push_back(id);
    }
    for (int id = 0; id < 1; ++id) {
        vmplan::Ds41LayerSpec L; L.id = id; L.mtp = true; L.t["attn_norm.weight"] = {};
        S.layers.push_back(L); S.selection_mtp.push_back(id);
    }
    const vmplan::TokenPlan p = vmplan::lower_ds41(S, vmplan::Ds41Recipe::DTrunkW4, 3);
    CHECK(p.missing.empty());
    uint32_t mtp_routers = 0, mtp_ffns = 0;
    for (const auto& l : p.launches) {
        if (l.layer == 1 && l.tag == "router") {
            ++mtp_routers;
            CHECK(l.attrs.at("n_experts") == 44.0);
            CHECK(l.attrs.at("top_k") == 3.0);
        }
        if (l.layer == 1 && (l.tag == "mtp_ffn_m6" || l.tag == "mtp_ffn_m4")) {
            ++mtp_ffns;
            CHECK(l.attrs.at("n_experts") == 44.0);
        }
        if (l.layer == 0 && l.tag == "router") CHECK(l.attrs.at("n_experts") == 384.0);
    }
    CHECK(mtp_routers == 1 && mtp_ffns == 1);
}

int main() {
    test_pack_expert_ids_and_remap();
    test_lowered_mtp_n_experts();
    if (fails) { std::printf("test_ds41_mtp_prune_remap: FAILED %d\n", fails); return 1; }
    std::puts("test_ds41_mtp_prune_remap: OK");
    return 0;
}
