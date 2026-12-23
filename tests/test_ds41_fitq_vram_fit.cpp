// SPDX-License-Identifier: AGPL-3.0-only
// Metadata-only TP3 proof. Generate a sparse FITQ pack from a 40L Recipe D index;
// never requantize the Q3 payload or execute the sizing-only K7 descriptors.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include "models/ds41_names.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace vegajet;
namespace mf = vjpack::manifest;
namespace ve = vmengine;
namespace fs = std::filesystem;
namespace {
constexpr uint64_t GiB = 1ull << 30, ceiling = 299 * GiB / 10;
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + ": " + why); } while (0)
std::string why;

struct SizeBackend : ve::MockBackend {
    explicit SizeBackend(uint64_t cap) : MockBackend(3, cap, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32);
        *flag = *rx + bytes;
        return true;
    }
};

struct TempPack {
    char path[32] = "./fitq-sizing-XXXXXX";
    TempPack() { REQUIRE(::mkdtemp(path)); }
    ~TempPack() { std::error_code ec; fs::remove_all(path, ec); }
};

uint32_t codec(int layer, bool mixed) {
    return !mixed || layer >= 18 ? mf::VJ_FMT_FITQ_T2 : layer < 6 ? mf::VJ_FMT_FITQ_T3 : mf::VJ_FMT_FITQ_T25;
}

// Keep all non-routed shapes, the original MTP slot mapping and the three Q3
// draft banks. Grow both backbone bias vectors AND the BF16 router with E.
void fixture(const std::string& base, const std::string& dir, unsigned experts, bool mixed) {
    mf::Manifest man;
    mf::Index old, idx;
    REQUIRE(man.load(base, &why) && old.load(base, &why));
    REQUIRE(man.n_layer == 40 && man.prune.layers.size() == 40 && man.prune.kept_experts == 136);
    man.prune.kept_experts = experts;
    for (auto& layer : man.prune.layers) {
        for (unsigned id = 0; id < man.n_expert && layer.ids.size() < experts; ++id)
            if (std::find(layer.ids.begin(), layer.ids.end(), id) == layer.ids.end()) layer.ids.push_back(id);
        REQUIRE(layer.ids.size() == experts);
    }
    auto append = [&](mf::IndexEntry e) {
        e.offset = idx.data_bytes;
        idx.data_bytes += e.bytes;
        idx.entries.push_back(std::move(e));
    };
    for (auto e : old.entries) {
        vegajet::ds41::Name n;
        if (vegajet::ds41::classify(e.name, n) && n.layer >= 0 && n.mtp < 0) {
            if (n.expert >= 0) {
                if (n.expert) continue;
                e.format = codec(n.layer, mixed);
                e.group = mf::kFitqFwhtH128;
                e.disk_type = 0x3c800000; // positive test unit, not inferred from codec
                e.bytes = ve::fitq_image_bytes(e.format, e.rows, e.cols);
                for (unsigned id = 0; id < experts; ++id) {
                    e.name = vegajet::ds41::hf_name_of("layers." + std::to_string(n.layer) + ".", n.role, id);
                    append(e);
                }
                continue;
            }
            if (n.group == vegajet::ds41::Group::Router) {
                e.bytes = e.bytes / e.rows * experts;
                e.rows = experts;
            }
        }
        append(e);
    }
    const auto patterns = man.patterns;
    man.patterns.clear();
    man.formats.clear();
    std::map<std::string, mf::FormatTotal> totals;
    auto record = [&](const mf::Pattern& p) {
        man.patterns.push_back(p);
        auto& f = totals[p.format];
        f.format = p.format; f.group = p.group; f.bytes += p.bytes_each * p.count; f.tensors += p.count;
    };
    for (auto p : patterns) {
        if (p.pattern == "layers.N.ffn.experts.N.wN.weight") {
            std::map<unsigned, unsigned> layers;
            for (int l = 0; l < 40; ++l) ++layers[codec(l, mixed)];
            for (auto [fmt, count] : layers) {
                p.format = mf::fitq_name(fmt); p.group = mf::kFitqFwhtH128;
                p.bytes_each = ve::fitq_image_bytes(fmt, p.rows, p.cols);
                p.count = experts * count * (p.rows == 2304 ? 2 : 1);
                record(p);
            }
        } else {
            if (p.pattern.rfind("layers.N.ffn.gate.", 0) == 0) {
                p.bytes_each = p.bytes_each / p.rows * experts;
                p.rows = experts;
            }
            record(p);
        }
    }
    for (auto& t : totals) man.formats.push_back(t.second);
    man.data_bytes = idx.data_bytes;
    man.data_shards = {"sparse.vjdata"};
    REQUIRE(man.weights_bytes() == idx.data_bytes && man.tensors() == idx.entries.size());
    REQUIRE(man.save(dir, &why) && idx.save(dir, &why));
    const auto file = dir + "/sparse.vjdata";
    std::ofstream(file, std::ios::binary).close();
    fs::resize_file(file, idx.data_bytes);
}

void image_probe(const std::string& dir) {
    ve::WeightStreamer ws;
    REQUIRE(ws.open(dir, &why));
    std::fstream f(dir + "/sparse.vjdata", std::ios::binary | std::ios::in | std::ios::out);
    for (int layer : {0, 6, 18}) for (bool down : {false, true}) {
        const auto name = "layers." + std::to_string(layer) + ".ffn.experts.0." + (down ? "w2" : "w1") + ".weight";
        const auto* e = ws.pack_entry(name);
        REQUIRE(e && e->format == codec(layer, true));
        const auto tile = mf::fitq_tile_bytes(e->format);
        const unsigned r = down ? 0 : 768, c = down ? 768 : 0;
        const unsigned n = down ? 5120 : 768, k = down ? 768 : 5120;
        ve::TensorImage img;
        float unit = 0;
        REQUIRE(!ws.fitq_image(name, r, r+n, c, c+k, &img, &unit, &why)); // zero s_row
        std::vector<uint16_t> scales(e->rows, 0x3c00);
        scales[r] = 0x3555;
        f.seekp(e->offset + e->bytes - 2*e->rows);
        f.write(reinterpret_cast<const char*>(scales.data()), 2*e->rows);
        f.seekp(e->offset + ((r/16+1)*(e->cols/16) + c/16)*tile);
        f.put('X'); f.flush();
        REQUIRE(ws.fitq_image(name, r, r+n, c, c+k, &img, &unit, &why));
        REQUIRE(unit == 0.015625f && img.bytes[k/16*tile] == 'X');
        REQUIRE(img.plane_off.size() == 2 && img.plane_off[1] == img.bytes.size()-2*n && img.bytes[img.plane_off[1]] == 0x55);
        REQUIRE(!ws.fitq_image(name, r, r+n, c+16, c+k, &img, &unit, &why));
        vmling::Dispatch d;
        vmds41::FitqGemvArgs a{0x1000, 0x1000+img.plane_off[1], 0x400000, 0x500000, n, k, 1, unit, -1, 0};
        REQUIRE(vmds41::pack_fitq_gemv(e->format, a, img.bytes.size(), &d, &why));
        REQUIRE(d.kernarg_bytes == 56 && d.grid_x == 240*256 && d.wg_x == 256);
        REQUIRE(d.symbol == std::string("vj_ds41_fitq_") + (layer == 0 ? "t3" : layer == 6 ? "t2p5" : "t2") + "_gemv");
        REQUIRE(!vmds41::pack_fitq_gemv(e->format, a, img.bytes.size()-1, &d, &why));
        REQUIRE(vmds41::pack_fitq_fwht({0x1000, 0x2000, 0x3000, k/128, 0}, &d, &why) && d.kernarg_bytes == 32);
    }
    // A bad H128 marker must fail at open, not be interpreted as a DOT8 group.
    auto index = ws.pack_index();
    const auto pos = index.index_of("layers.0.ffn.experts.0.w1.weight");
    REQUIRE(pos < index.entries.size());
    index.entries[pos].group = 64;
    REQUIRE(index.save(dir, &why));
    ve::WeightStreamer invalid;
    REQUIRE(!invalid.open(dir, &why) && why.find("FITQ") != std::string::npos);
    REQUIRE(ws.pack_index().save(dir, &why));
    why.clear();
}

uint64_t measure(const std::string& base, unsigned experts, bool mixed, bool admit) {
    TempPack tmp;
    fixture(base, tmp.path, experts, mixed);
    bringup::Options bo;
    bo.tp = 3; bo.layers = bo.mtp = "all"; bo.probe_payload = false;
    bringup::Result r;
    if (experts == 204) {
        image_probe(tmp.path);
        REQUIRE(!bringup::open_and_plan(tmp.path, bo, &r, &why) && why.find("FITQ") != std::string::npos);
        bo.sizing_only = true;
        ::unsetenv("VJ_DS41_FITQ");
        REQUIRE(!bringup::open_and_plan(tmp.path, bo, &r, &why) && why.find("FITQ") != std::string::npos);
        ::setenv("VJ_DS41_FITQ", "1", 1);
        why.clear();
    }
    bo.sizing_only = true;
    REQUIRE(bringup::open_and_plan(tmp.path, bo, &r, &why));
    for (const auto& error : r.wc.errors) std::fprintf(stderr, "%s\n", error.c_str());
    REQUIRE(r.ok() && r.source_overrides.empty() && r.mtp_experts.size() == 3);
    for (const auto& e : r.mtp_experts) REQUIRE(e.second.size() == 44);
    auto ex = bringup::build_executor(r, {}, &why);
    REQUIRE(ex);
    // Stock arena for candidates. Measure overflow controls in a roomy arena
    // so the automatic verifier-width cap cannot turn a miss into a pass.
    auto be = std::make_shared<SizeBackend>(admit ? 61*GiB/2 : 36*GiB);
    ve::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 1048576; vo.max_batch_slots = 1; vo.upload_weights = false;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto engine = ve::VmEngine::create(*ex, be, vo, &why);
    REQUIRE(engine && engine->replicas()[0]->st.size() == 3);
    uint64_t peak = 0;
    for (unsigned rank = 0; rank < 3; ++rank) {
        const auto& s = engine->replicas()[0]->st[rank];
        REQUIRE(s.ds41_verify && s.hybrid_verify_rows == 12 && s.batch_M == 12 && s.ds41_verify_v3_scratch);
        REQUIRE(s.ds41_verify_boundary_rx && s.ds41_verify_split_scratch && s.ds41_head_batch_activation);
        REQUIRE(s.ds41_verify_layout.bytes_per_token && s.ds41_verify_layout.bytes_per_token < 8*1024*1024 && s.scratch_alias);
        unsigned keys = 0, banks = 0, drafts = 0;
        uint64_t routed = 0, gate = 0, draft = 0;
        for (const auto& kv : s.prefix_kv_regions) if (kv.kind == 2) { REQUIRE(kv.row_stride == 68); ++keys; }
        for (const auto& w : s.weights) {
            if (w.layer >= 0 && w.layer < 40 && w.name.find(".ffn_gate_inp.weight") != std::string::npos) gate += w.bytes;
            if (w.name.find("_exps.") == std::string::npos) continue;
            if (w.layer >= 40) { REQUIRE(w.experts == 44); ++drafts; draft += w.bytes; continue; }
            REQUIRE(!w.row_il && w.experts == experts && w.rows/experts*w.cols == 768*5120);
            REQUIRE(w.expert_w_stride * experts == w.bytes);
            ++banks;
            routed += w.bytes;
        }
        REQUIRE(keys == 4 && banks == 120 && drafts == 9 && draft == 9ull*((1720336*44+255)/256*256));
        REQUIRE(gate == 40ull*experts*5120*2);
        REQUIRE(routed == experts * (mixed ? 6ull*4436992 + 12ull*3699712 + 22ull*2962432 : 40ull*2962432));
        const uint64_t used = be->arena(rank).used();
        peak = std::max(peak, used);
        std::printf("%s E=%u rank=%u M=12 ctx=1048576 routed=%llu draft=%llu gate=%llu weights=%llu used=%llu (%.8f GiB)\n",
                    mixed ? "mixed" : "t2", experts, rank, (unsigned long long)routed, (unsigned long long)draft,
                    (unsigned long long)gate, (unsigned long long)s.weight_bytes, (unsigned long long)used, double(used)/GiB);
    }
    return peak;
}
} // namespace

int main(int argc, char** argv) try {
    const char* base = argc > 1 && *argv[1] ? argv[1] : std::getenv("VJ_DS41_PACK");
    if (!base || !bringup::is_pack_dir(base)) { std::puts("40L Recipe D pack absent"); return 77; }
    ::unsetenv("VEGAJET_MTP_OVERLAY");
    ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
    ::setenv("VEGAJET_DSPARK_SHORTLIST", "0", 1);  // no auto-discovered side table
    ::setenv("VJ_DS41_DSPARK_Q2_EXPERTS", "0", 1);
    ::setenv("VEGAJET_PREFIX_CACHE_SPILL", "0", 1);
    for (auto k : {"VJ_DS41_FITQ", "VJ_DS41_DSPARK", "VJ_DS41_IKEY_MXFP4", "VEGAJET_GENESIS_BF16_ROUTER",
                   "VJ_DS41_COMPACT_VERIFY_ARENA", "VJ_DS41_TIGHT_ROUTER"}) ::setenv(k, "1", 1);
    apply_ds41_promoted_defaults();
    REQUIRE(measure(base, 204, true, true) <= ceiling);
    REQUIRE(measure(base, 205, true, false) > ceiling);
    REQUIRE(measure(base, 234, false, true) <= ceiling);
    REQUIRE(measure(base, 235, false, true) <= ceiling);
    REQUIRE(measure(base, 236, false, false) > ceiling);
    std::puts("test_ds41_fitq_vram_fit PASS");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
