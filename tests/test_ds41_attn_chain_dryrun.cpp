// SPDX-License-Identifier: AGPL-3.0-only
// Recipe D 40L pack metadata dry-run. No device, weight upload, or execution.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/vm_ds41_dispatch.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
using namespace vegajet;

bool arm(const std::string& path, bool enabled, bool sharded, bringup::Result& r) {
    ::setenv("VJ_DS41_FUSE_ATTN_CHAIN", enabled ? "1" : "0", 1);
    ::setenv("VJ_DS41_SHARD_ATTN_TP3", sharded ? "1" : "0", 1);
    ::setenv("VJ_DS41_WOA_TP3", sharded ? "0" : "1", 1);
    bringup::Options bo;
    bo.tp = 3; bo.mtp = "none"; bo.sizing_only = true; bo.probe_payload = false;
    std::string why;
    if (!bringup::open_and_plan(path, bo, &r, &why) || !r.ok()) {
        std::fprintf(stderr, "dry plan rejected: %s\n", why.c_str());
        for (const auto& e : r.wc.errors) std::fprintf(stderr, "%s\n", e.c_str());
        for (const auto& g : r.plan.missing) std::fprintf(stderr, "%s\n", g.capability.c_str());
        return false;
    }
    if (r.recipe != vmplan::Ds41Recipe::DTrunkW4 || r.report.layers.size() != 40 ||
        r.report.bad_descriptors || r.report.generic_fallbacks || r.report.launches != r.plan.launches.size()) return false;
    if (!sharded && std::getenv("VJ_ATTN_CHAIN_AUDIT")) {
        for (const auto& l : r.plan.launches) {
            std::printf("%s\t%d\t%s", enabled ? "on" : "off", l.layer, l.tag.c_str());
            for (size_t k = 0; k < l.io.size(); ++k)
                if (l.ops[k] != vm::GridBarrier) std::printf("\t%s:%s", l.roles[k].c_str(), l.io[k].c_str());
            for (const auto& [key, val] : l.attrs) std::printf("\t%s=%g", key.c_str(), val);
            std::puts("");
        }
    }
    return true;
}

bool exact_diff(const vmplan::TokenPlan& before, const vmplan::TokenPlan& after) {
    using namespace vmds41;
    if (before.launches.size() != after.launches.size() + 40u) return false;
    std::array<bool, 40> fused{};
    size_t i = 0;
    for (const auto& a : after.launches) {
        if (i == before.launches.size()) return false;
        const auto& b = before.launches[i++];
        if (a.tag == kTagAttnChain) {
            if (a.layer < 0 || a.layer >= 40 || fused[a.layer] || b.layer != a.layer || b.tag != kTagTrunkGemv ||
                b.roles.size() != 1 || b.roles[0] != "attn_q_b.weight" || b.ops[0] != vm::GemvQ4Dot8 ||
                a.ops.empty() || a.ops[0] != b.ops[0] || a.io[0] != b.io[0] || a.roles[0] != b.roles[0] ||
                i == before.launches.size()) return false;
            const auto& rope = before.launches[i++];
            if (rope.tag != kTagCsaRopeRingFused || rope.layer != a.layer ||
                a.attrs.at("ntasks") + 1 != rope.attrs.at("ntasks") ||
                a.attrs.at("ring_task") + 1 != rope.attrs.at("ring_task") ||
                a.io.size() != rope.io.size() || a.io.back() != "<kvn") return false;
            fused[a.layer] = true;
        } else if (a.layer != b.layer || a.kernel != b.kernel || a.tag != b.tag || a.roles != b.roles ||
                   a.io != b.io || a.ops != b.ops || a.attrs != b.attrs || a.flags != b.flags ||
                   a.activation_layout != b.activation_layout) return false;
    }
    for (bool b : fused) if (!b) return false;
    return i == before.launches.size();
}
} // namespace

int main(int argc, char** argv) {
    const bool raw = argc == 3 && std::string(argv[2]) == "--raw-mega";
    if ((!raw && argc != 2) || !bringup::is_pack_dir(argv[1])) return 77;
    vjpack::manifest::Manifest manifest;
    if (!manifest.load(argv[1])) return 1;
    if (manifest.n_layer != 40 || manifest.prune.kept_experts != 136) return 77;
    if (raw) {
        ::setenv("VEGAJET_DS41_VERIFY", "0", 1);
        ::setenv("VJ_DS41_FAST_PREFILL", "0", 1);
        ::setenv("VJ_DS41_DSPARK", "0", 1);
        apply_ds41_promoted_defaults();
        std::array<size_t, 3> sizes{};
        for (unsigned mode = 0; mode < 3; ++mode) {
            ::setenv("VJ_DS41_ROUTER_SUPER", mode == 1 ? "1" : "0", 1);
            ::setenv("VJ_DS41_FUSE_QKV_RMS", mode == 1 ? "1" : "0", 1);
            ::setenv("VJ_DS41_RAW_MEGA_FUSE", mode == 2 ? "1" : "0", 1);
            bringup::Result r;
            if (!arm(argv[1], false, true, r)) return 1;
            sizes[mode] = r.plan.launches.size();
            unsigned chain = 0, mega = 0;
            for (const auto& l : r.plan.launches) {
                chain += l.tag == vmds41::kTagAttnChain;
                if (!l.attrs.count("raw_mega")) continue;
                if (l.ops.size() != 19 || l.ops[0] != vm::GemvQ4Dot8 || l.ops[2] != vm::ArTile ||
                    l.ops.back() != vm::MoeRouterTopK || l.attrs.at("tile_rows") != 128) return 1;
                ++mega;
            }
            std::printf("raw arm %u: %zu launches, %u chain, %u mega, 0 bad descriptors\n", mode, sizes[mode], chain, mega);
            if (mode == 2 && (chain != 40 || mega != 40)) return 1;
        }
        return sizes[0] == sizes[1] + 80 && sizes[1] == sizes[2] + 120 && sizes[2] <= 397 ? 0 : 1;
    }
    for (const char* k : {"VJ_DS41_ZERO_VM_BLOCKS", "VJ_DS41_FUSE_BOUNDARY", "VJ_DS41_FUSE_QKV",
                          "VJ_DS41_FUSE_ROPE_RING", "VJ_DS41_FUSE_ATTN_PRE", "VJ_DS41_RMS_QUANT", "VJ_DS41_K7_MOE",
                          "VJ_DS41_K7_FUSE_Q", "VJ_DS41_K7_HC_POST", "VJ_DS41_FUSE_WO_Q", "VJ_DS41_CSA_SPLITKV",
                          "VJ_DS41_FAST_MISC", "VJ_DS41_ENGRAM", "VJ_DS41_WOA_FP8", "VJ_DS41_TRUNK_ALL_W4"})
        ::setenv(k, "1", 1);
    for (const char* k : {"VJ_DS41_DSPARK", "VJ_DS41_ROUTER_GEMV", "VJ_DS41_FAST_PREFILL",
                          "VJ_DS41_ROUTER_DPP", "VJ_DS41_WOA_37V", "VJ_DS41_HEAD_Q2_SCREEN",
                          "VJ_DS41_ROUTER_136_ULTRA", "VJ_DS41_HC_MEGA_V2"})
        ::setenv(k, "0", 1);
    for (bool sharded : {false, true}) {
        bringup::Result before, after;
        if (!arm(argv[1], false, sharded, before) || !arm(argv[1], true, sharded, after) ||
            !exact_diff(before.plan, after.plan)) {
            std::fprintf(stderr, "dry plan mismatch (sharded=%d)\n", sharded);
            return 1;
        }
        std::printf("%s: %zu -> %zu launches/token, 40/40 layers -1, 0 bad descriptors\n",
                    sharded ? "sharded heads" : "replicated heads", before.plan.launches.size(), after.plan.launches.size());
    }
    return 0;
}
