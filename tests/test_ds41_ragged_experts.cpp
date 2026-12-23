// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU unit test for Phase 2a ragged per-layer kept_experts[L]:
//   * WeightStreamer remaps a backbone full-size router/bias to the per-layer manifest keep list
//     (stored dense order) while leaving an already-sliced router untouched, and sizes each expert bank;
//   * lower_ds41 carries each layer's effective n_experts into router / K7 / fast-prefill attrs;
//   * non-136 layers never select the hardcoded-136 fast router variants;
//   * analyze_ds41 reports per-layer kept_experts and router bytes from that layer's count.
#include "core/ds41_bringup.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/vjpack_manifest.hpp"
#include "tests/ds41_plan_fixture.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace vegajet;
namespace mf = vegajet::vjpack::manifest;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

static void test_ragged_pack_router_remap() {
    char tmpl[] = "/tmp/vj_ragged_pack_XXXXXX";
    char* dirp = ::mkdtemp(tmpl);
    CHECK(dirp != nullptr);
    if (!dirp) return;
    const std::string dir = dirp;
    const uint32_t kLayer0 = 120, kLayer1 = 160;
    auto keep_ids = [](uint32_t n, uint32_t stride, uint32_t add) {
        std::vector<uint32_t> ids;
        std::set<uint32_t> seen;
        for (uint32_t i = 0; i < 384u && ids.size() < n; ++i) {
            const uint32_t v = (i * stride + add) % 384u;
            if (seen.insert(v).second) ids.push_back(v);
        }
        return ids;
    };
    const std::vector<uint32_t> keep0 = keep_ids(kLayer0, 7, 5), keep1 = keep_ids(kLayer1, 11, 3);

    mf::Index idx;
    std::vector<uint8_t> payload;
    auto add = [&](const std::string& name, uint64_t rows, uint64_t cols, const std::vector<float>& vals) {
        mf::IndexEntry e;
        e.name = name; e.offset = payload.size(); e.rows = rows; e.cols = cols; e.group = 0;
        e.format = mf::kIndexVerbatimFormat; e.disk_type = 0; e.converted = false; e.drafter = false;
        e.bytes = vals.size() * sizeof(float);
        const auto b = f32_bytes(vals);
        payload.insert(payload.end(), b.begin(), b.end());
        idx.entries.push_back(std::move(e));
    };
    // Layer 0: full 384-row router/bias + 120-expert dense bank (load-time row selection needed).
    std::vector<float> rw0(384 * 4), rb0(384), rbv0(384);
    for (uint32_t r = 0; r < 384; ++r) {
        for (uint32_t c = 0; c < 4; ++c) rw0[r * 4 + c] = float(r * 10 + c);
        rb0[r] = float(r);
        rbv0[r] = float(1000 + r);
    }
    add("layers.0.ffn.gate.weight", 384, 4, rw0);
    add("layers.0.ffn.gate.bias", 384, 1, rb0);
    add("layers.0.ffn.gate.bias_vl", 384, 1, rbv0);
    for (uint32_t d = 0; d < kLayer0; ++d) {
        std::vector<float> ev(4 * 64);
        for (uint32_t r = 0; r < 4; ++r)
            for (uint32_t c = 0; c < 64; ++c) ev[r * 64 + c] = float(keep0[d] * 10000 + r * 100 + c);
        add("layers.0.ffn.experts." + std::to_string(d) + ".w1.weight", 4, 64, ev);
    }
    // Layer 1: the packer already sliced the router/bias to 160 kept rows; expert bank is dense 0..159.
    std::vector<float> rw1(kLayer1 * 4), rb1(kLayer1), rbv1(kLayer1);
    for (uint32_t r = 0; r < kLayer1; ++r) {
        for (uint32_t c = 0; c < 4; ++c) rw1[r * 4 + c] = float(5000 + r * 10 + c);
        rb1[r] = float(5000 + r);
        rbv1[r] = float(9000 + r);
    }
    add("layers.1.ffn.gate.weight", kLayer1, 4, rw1);
    add("layers.1.ffn.gate.bias", kLayer1, 1, rb1);
    add("layers.1.ffn.gate.bias_vl", kLayer1, 1, rbv1);
    for (uint32_t d = 0; d < kLayer1; ++d) {
        std::vector<float> ev(4 * 64);
        for (uint32_t r = 0; r < 4; ++r)
            for (uint32_t c = 0; c < 64; ++c) ev[r * 64 + c] = float(d * 10000 + r * 100 + c);
        add("layers.1.ffn.experts." + std::to_string(d) + ".w1.weight", 4, 64, ev);
    }
    idx.data_bytes = payload.size();
    {
        mf::Manifest man;
        man.arch = "ds41-ragged-test";
        man.n_layer = 2;
        man.n_embd = 4;
        man.data_shards = {"pack-0000.vjdata"};
        man.data_bytes = payload.size();
        mf::LayerKeep l0, l1;
        l0.layer = 0; l0.ids = keep0;
        l1.layer = 1; l1.ids = keep1;
        man.prune.src_experts = 384;
        man.prune.kept_experts = kLayer1;  // max across layers (as the packer writes)
        man.prune.layers = {l0, l1};
        mf::Pattern pat;
        pat.pattern = "layers.N.ffn.gate.weight"; pat.role = "router"; pat.src_dtype = "F32";
        pat.format = "F32"; pat.rows = 384; pat.cols = 4; pat.count = 1; pat.bytes_each = rw0.size() * 4;
        man.patterns.push_back(pat);
        std::string e;
        CHECK(man.save(dir, &e));
        CHECK(idx.save(dir, &e));
    }
    {
        std::ofstream f(dir + "/pack-0000.vjdata", std::ios::binary);
        f.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    }
    vmengine::WeightStreamer ws;
    std::string err;
    const bool opened = ws.open(dir, &err);
    if (!opened) std::printf("WeightStreamer::open(%s): %s\n", dir.c_str(), err.c_str());
    CHECK(opened);
    // per-layer expert bank sizes
    const GgufTensorInfo* e0 = ws.find("blk.0.ffn_gate_exps.weight");
    const GgufTensorInfo* e1 = ws.find("blk.1.ffn_gate_exps.weight");
    CHECK(e0 && e0->ne[2] == kLayer0);
    CHECK(e1 && e1->ne[2] == kLayer1);
    // layer 0 full 384-row router is remapped to the 120 kept rows in keep-list order
    const GgufTensorInfo* r0 = ws.find("blk.0.ffn_gate_inp.weight");
    const GgufTensorInfo* r1 = ws.find("blk.1.ffn_gate_inp.weight");
    CHECK(r0 && r0->ne[1] == kLayer0 && r0->ne[0] == 4);
    CHECK(r1 && r1->ne[1] == kLayer1 && r1->ne[0] == 4);
    vmengine::TensorImage img;
    CHECK(ws.image("blk.0.ffn_gate_inp.weight", quant::NativeFormat::VJ_Q8_DP4A, false, 0, kLayer0, &img, &err));
    CHECK(img.bytes.size() == size_t(kLayer0) * 4 * sizeof(float));
    if (img.bytes.size() == size_t(kLayer0) * 4 * sizeof(float)) {
        const float* f = reinterpret_cast<const float*>(img.bytes.data());
        bool ok = true;
        for (uint32_t k = 0; k < kLayer0; ++k)
            for (uint32_t c = 0; c < 4; ++c) ok &= f[k * 4 + c] == float(keep0[k] * 10 + c);
        CHECK(ok);
    }
    CHECK(ws.image("blk.0.exp_probs_b.bias", quant::NativeFormat::VJ_Q8_DP4A, false, 0, kLayer0, &img, &err));
    CHECK(img.bytes.size() == size_t(kLayer0) * sizeof(float));
    if (img.bytes.size() == size_t(kLayer0) * sizeof(float)) {
        const float* f = reinterpret_cast<const float*>(img.bytes.data());
        bool ok = true;
        for (uint32_t k = 0; k < kLayer0; ++k) ok &= f[k] == float(keep0[k]);
        CHECK(ok);
    }
    // layer 1 router already sliced by the packer: returned verbatim in pack order
    CHECK(ws.image("blk.1.ffn_gate_inp.weight", quant::NativeFormat::VJ_Q8_DP4A, false, 0, kLayer1, &img, &err));
    CHECK(img.bytes.size() == size_t(kLayer1) * 4 * sizeof(float));
    if (img.bytes.size() == size_t(kLayer1) * 4 * sizeof(float)) {
        const float* f = reinterpret_cast<const float*>(img.bytes.data());
        bool ok = true;
        for (uint32_t k = 0; k < kLayer1; ++k)
            for (uint32_t c = 0; c < 4; ++c) ok &= f[k * 4 + c] == float(5000 + k * 10 + c);
        CHECK(ok);
    }
    ::unlink((dir + "/pack.json").c_str());
    ::unlink((dir + "/pack.idx").c_str());
    ::unlink((dir + "/pack-0000.vjdata").c_str());
    ::rmdir(dir.c_str());
}

static void test_ragged_lowering_and_report() {
    using namespace vegajet::vmplan;
    Ds41Spec S = ds41_plan_test::fixture();
    // Non-uniform Recipe E shape: shift from redundant L39/L01/L38/L02 to worst-mass L19/L23/L05/L20/L21.
    std::map<int, uint32_t> counts;
    for (int id = 0; id < 40; ++id) counts[id] = 136;
    counts[19] = 160; counts[23] = 152; counts[5] = 144; counts[20] = 144; counts[21] = 144; counts[7] = 144;
    counts[39] = 112; counts[1] = 120; counts[38] = 120; counts[2] = 120;
    uint64_t total = 0;
    for (auto& kv : counts) { total += kv.second; S.layers[kv.first].packed_router_rows = kv.second; }
    CHECK(total == 5440);
    S.toggles.fast_prefill = false;
    const TokenPlan p = lower_ds41(S, Ds41Recipe::DTrunkW4, 3);
    CHECK(p.missing.empty());
    uint32_t router_launches = 0;
    for (const auto& l : p.launches) {
        if (l.layer < 0 || l.layer >= 40) continue;
        if (l.tag == "router") {
            ++router_launches;
            CHECK(l.attrs.count("n_experts"));
            CHECK(l.attrs.at("n_experts") == double(counts[l.layer]));
        }
        if (l.tag == "router_onepass" || l.tag == "router_super" || l.tag == "router_logits_136_ultra") {
            CHECK(counts[l.layer] == 136);  // 136-only variants never selected for ragged layers
        }
        if (l.kernel == Kernel::Ffn && l.attrs.count("moe_experts"))
            CHECK(l.attrs.at("moe_experts") == double(counts[l.layer]));
    }
    CHECK(router_launches == 40);
    const Ds41Report rep = analyze_ds41(S, p, Ds41Recipe::DTrunkW4, 3, 160);
    CHECK(rep.lowered_all() && rep.bad_descriptors == 0);
    CHECK(rep.layers.size() == 40);
    for (const auto& r : rep.layers) {
        CHECK(r.kept_experts == counts[r.layer]);
        if (r.layer == 19) CHECK(r.b_router > 0);
    }
    const Ds41LayerReport* l19 = nullptr;
    const Ds41LayerReport* l39 = nullptr;
    const Ds41LayerReport* l23 = nullptr;
    for (const auto& r : rep.layers) {
        if (r.layer == 19) l19 = &r;
        if (r.layer == 39) l39 = &r;
        if (r.layer == 23) l23 = &r;
    }
    CHECK(l19 && l39 && l23);
    if (l19 && l39) CHECK(l19->b_router > l39->b_router);  // 160 vs 112 router rows
    if (l23 && l19) CHECK(l23->b_router < l19->b_router);
    const std::string js = report_json(rep);
    CHECK(js.find("\"layer\":19") != std::string::npos && js.find("\"kept_experts\":160") != std::string::npos);
    CHECK(js.find("\"kept_experts\":112") != std::string::npos);
}

int main() {
    test_ragged_pack_router_remap();
    test_ragged_lowering_and_report();
    if (fails) { std::printf("test_ds41_ragged_experts: FAILED %d\n", fails); return 1; }
    std::puts("test_ds41_ragged_experts: OK");
    return 0;
}
