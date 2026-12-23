// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/gpu_select.hpp"
#include "core/pack_tokenizer.hpp"
#include <cstdio>
#include <filesystem>

namespace vegajet::cli {

// Both pack adapters enter here once, after identifying the architecture but
// before bringup reads any planning toggles. Explicit TP dry runs are offline.
inline bool configure_ds41_pack(const std::string& path, const gpusel::Selection& gpus, bool dry,
                                Ds41PackOptions opt, Ds41PackPolicy& policy) {
    opt.selected = static_cast<uint32_t>(gpus.indices.size());
    if (!dry || (!opt.tp && !std::getenv("VEGAJET_TP"))) {
        const auto devices = gpusel::scan_topology(gpusel::sysfs_root());
        if (!devices.empty()) {
            std::vector<size_t> picked;
            std::string err;
            if (!gpusel::pick(gpus, devices.size(), picked, &err)) {
                std::fprintf(stderr, "[vegajet] %s\n", err.c_str());
                return false;
            }
            opt.selected = static_cast<uint32_t>(picked.size());
        }
    }
    policy = resolve_ds41_pack_options(path, opt);
    if (!policy.error.empty()) {
        std::fprintf(stderr, "[vegajet] DS4.1 policy: %s\n", policy.error.c_str());
        return false;
    }
    std::fprintf(stderr, "[vegajet] %s\n", policy.summary.c_str());
    return true;
}

inline bool load_ds41_tokenizer(const bringup::Result& r, bpe::Tokenizer& tok, std::string& dir, std::string& err) {
    dir = std::filesystem::exists(r.pack_dir + "/tokenizer.json") ? r.pack_dir : r.source_dir;
    if (!bpe::load_pack_tokenizer(dir, r.manifest.arch, tok, &err)) return false;
    if (tok.bos() < 0 || tok.eos() < 0 || !tok.add_bos() || tok.vocab_size() > r.dims.vocab) {
        err = "missing BOS/EOS or vocabulary exceeds model";
        return false;
    }
    for (const char* marker : {"<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"}) {
        if (tok.token_id(marker) < 0 || tok.token_bytes(tok.token_id(marker)) != marker) {
            err = std::string("missing DS4.1 marker ") + marker;
            return false;
        }
    }
    return true;
}

} // namespace vegajet::cli
