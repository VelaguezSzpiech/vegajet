// SPDX-License-Identifier: AGPL-3.0-only
// CPU integration test: test_mtp_overlay RECIPE_D NEW_FIXTURE_DIR [--plan [SIDE_METADATA_DIR]]
// Two sparse test shards. No model payload is copied; never use the fixture for inference.
#include "core/ds41_bringup.hpp"
#include "core/vm_weight_upload.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace vegajet;
namespace mf = vjpack::manifest;
namespace fs = std::filesystem;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::cerr << __LINE__ << ": " #x ": " << err << '\n';                                                      \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::string err, base = argv[1], dir = argv[2];
    CHECK(fs::create_directory(dir));
    unsetenv("VEGAJET_MTP_OVERLAY");
    vmengine::WeightStreamer original;
    CHECK(original.open(base, &err));
    const auto& idx = original.pack_index();
    mf::Manifest man;
    CHECK(man.load(base, &err));
    man.prune = {};
    man.external.clear();
    man.data_shards = {"a", "b"};
    mf::Index side;
    for (unsigned m = 0; m < 3; ++m) {
        CHECK(bringup::pack_expert_ids(idx, true, m).size() == 44);
        const auto pre = "mtp." + std::to_string(m) + ".ffn.experts.";
        for (int id = 127; id >= 0; --id)
            for (int w = 1; w <= 3; ++w) {
                auto suf = ".w" + std::to_string(w) + ".weight";
                const auto* sample = idx.find(pre + "10" + suf);
                CHECK(sample);
                auto e = *sample;
                e.name = pre + std::to_string(id) + suf;
                e.offset = side.data_bytes;
                side.data_bytes += e.bytes;
                side.entries.push_back(e);
            }
    }
    man.data_bytes = side.data_bytes;
    const auto half = side.data_bytes / 2;
    for (auto file : man.data_shards) {
        std::ofstream(dir + "/" + file).put(file[0]);
        fs::resize_file(dir + "/" + file, half);
    }
    CHECK(man.save(dir, &err) && side.save(dir, &err));
    setenv("VEGAJET_MTP_OVERLAY", dir.c_str(), 1);
    vmengine::WeightStreamer ws;
    CHECK(ws.open(base, &err));
    const auto& merged = ws.pack_index();
    CHECK(merged.entries.size() == idx.entries.size() + 756);
    for (const auto& e : idx.entries) {
        if (e.name.rfind("mtp.", 0) == 0 && e.name.find(".ffn.experts.") != std::string::npos) continue;
        const auto* got = merged.find(e.name);
        CHECK(got && got->offset == e.offset && got->bytes == e.bytes);
    }
    for (const auto& e : side.entries) {
        std::string path;
        uint64_t off;
        CHECK(ws.locate(e.name, &path, &off));
        CHECK(off == e.offset % half && path == dir + (e.offset < half ? "/a" : "/b"));
    }
    for (unsigned m = 0; m < 3; ++m) {
        auto ids = bringup::pack_expert_ids(merged, true, m);
        CHECK(ids.size() == 128);
        for (unsigned id = 0; id < 128; ++id)
            CHECK(ids[id] == id);
        auto blk = "blk." + std::to_string(40 + m) + ".ffn_";
        CHECK(ws.find(blk + "gate_inp.weight")->ne[1] == 128);
        for (auto role : {"gate", "up", "down"})
            CHECK(ws.find(blk + role + "_exps.weight")->ne[2] == 128);
    }
    // The test stores experts in reverse ID order. Read the correct slab and both
    // Q3 planes through the canonical bank alias at the start of each side shard.
    for (unsigned m : {0u, 2u}) {
        const auto& e = side.entries[384 * m];
        std::fstream f(dir + (m ? "/b" : "/a"), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(e.offset % half).put(char(21 + m));
        f.seekp(e.offset % half + e.rows * e.cols / 32 * 12 + 16).put(char(42 + m));
        f.close();
        CHECK(f.good());
        vmengine::TensorImage img;
        const auto row = 127 * e.rows;
        CHECK(ws.image("blk." + std::to_string(40 + m) + ".ffn_gate_exps.weight",
                       quant::NativeFormat::VJ_Q3_DOT8, true, row, row + 1, &img, &err));
        CHECK(img.plane_off.size() == 2 && img.bytes[0] == 21 + m && img.bytes[img.plane_off[1]] == 42 + m);
    }
    std::cout << "OK: 44 -> 128 x3, nine aliases, base offsets, 1152 side locations, Q3 plane reads\n";
    if (argc >= 4 && std::string(argv[3]) == "--plan") {
        if (argc == 5) {
            // Use the packer's actual prefix-filtered metadata, including .scale companions.
            mf::Manifest actual;
            mf::Index real;
            CHECK(actual.load(argv[4], &err) && real.load(argv[4], &err));
            actual.data_shards = {"metadata_only"};
            std::ofstream(dir + "/metadata_only").put(0);
            fs::resize_file(dir + "/metadata_only", actual.data_bytes);
            CHECK(actual.save(dir, &err) && real.save(dir, &err));
            std::cout << "Using prefix index: " << real.entries.size() << " tensors\n";
        }
        setenv("VJ_DS41_DSPARK", "1", 1);
        bringup::Options opts;
        opts.probe_payload = false;
        bringup::Result result;
        CHECK(bringup::open_and_plan(base, opts, &result, &err));
        for (auto& s : result.wc.errors)
            std::cerr << s << '\n';
        std::cout << "plan experts=" << result.spec.mtp_n_experts << " missing=" << result.plan.missing.size()
                  << " errors=" << result.wc.error_count << '\n';
        CHECK(result.spec.mtp_n_experts == 128 && result.plan.missing.empty() && !result.wc.error_count);
        CHECK(man.save(dir, &err));
    }
    auto reject = [&]() {
        err.clear();
        vmengine::WeightStreamer bad;
        if (!side.save(dir, &err) || bad.open(base, &err)) return false;
        std::cout << "rejected: " << err << '\n';
        return err.rfind("VEGAJET_MTP_OVERLAY:", 0) == 0;
    };
    auto& e = side.entries.front();
    auto good = e;
    e.group = 128;
    CHECK(reject());
    e = good;
    e.name = side.entries.back().name;
    CHECK(reject());
    e = good;
    e.name = "layers.0.ffn.gate.weight";
    CHECK(reject());
    e = good;
    e.offset++;
    CHECK(reject());
    e = good;
    side.entries.pop_back();
    CHECK(reject());
    fs::remove_all(dir);
    std::cout << "PASS\n";
}
