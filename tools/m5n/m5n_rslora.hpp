// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/gguf_reader.hpp"
#include <array>
#include <cstdio>
#include <memory>
#include <openssl/evp.h>
#include <set>
#include <stdexcept>
#include <string>

namespace vegajet::m5n {
// CPU-only overlay at the existing GGUF -> native TP upload boundary. No
// factors or second weight bank on the GPUs. No changes to layer scheduling.
class NanoRsLoRA {
    GgufFile file_;
    bool active_ = false;
    std::string arm_ = "off";

    struct Hash {
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(), EVP_MD_CTX_free};
        Hash() { if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr)) throw std::runtime_error("SHA init"); }
        void add(const void* p, size_t n) {
            if (!EVP_DigestUpdate(ctx.get(), p, n)) throw std::runtime_error("SHA update");
        }
        std::string finish() {
            unsigned char digest[EVP_MAX_MD_SIZE]; unsigned n = 0;
            if (!EVP_DigestFinal_ex(ctx.get(), digest, &n) || n != 32) throw std::runtime_error("SHA final");
            char hex[65]{};
            for (unsigned i = 0; i < n; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
            return hex;
        }
    };
    std::string value(const char* key) const {
        std::string text;
        if (!file_.get_str(key, text)) throw std::runtime_error(std::string("missing metadata ") + key);
        return text;
    }

public:
    static auto targets() {
        std::set<std::string> names;
        auto add = [&](int block, const char* projection) {
            names.insert("blk." + std::to_string(block) + "." + projection + ".weight");
        };
        for (int i : {32, 33, 34, 36, 37})
            for (auto k : {"ffn_up_shexp", "ffn_down_shexp", "ffn_latent_down", "ffn_latent_up"}) add(i, k);
        for (int i : {32, 36}) for (auto k : {"attn_q", "attn_v"}) add(i, k);
        for (int i : {33, 34, 35, 37}) add(i, "attn_output");
        add(38, "ffn_down");
        return names;
    }
    void open(GgufFile& base, const std::string& path) {
        active_ = false;
        arm_ = "off";
        if (!file_.open(path)) throw std::runtime_error(file_.error());
        const auto scale = value("nano.scale");
        const auto fold = value("nano.fold");
        constexpr auto targets_digest = "ff681271314112ac71971c9d2fdf256d9eac90e2c43608949840a9dc924d3b09";
        const auto names = targets();
        if (file_.architecture() != "vegajet.nano.r5d-q8-v1" || file_.split_count() != 1 ||
            (fold != "nearest" && fold != "subspace") || file_.tensors().size() != names.size() || (scale != "0.85" && scale != "1.0") ||
            value("nano.source_targets") != targets_digest ||
            value("nano.base") != "a350a65a5acf517b4cc999f956be6dec166e7642bdacb0c6abbf4dfd2e675193" ||
            value("nano.adapter") != "b5c48829f90e85743700ea4ac3ef678355935dca20f6565669281e5466f10d9b" ||
            base.architecture() != "nemochonk" || base.file_size() != 55182847168ull)
            throw std::runtime_error("wrong Nano base, adapter, scale or target set");
        Hash original, folded;
        uint64_t expected_offset = 0;
        // Canonical sorted order, no overlaps, no missing/extra data.
        for (const auto& name : names) {
            const auto* t = file_.tensor(name); const auto* b = base.tensor(name);
            if (!t || !b || t->offset != expected_offset || t->type != 8 || b->type != 8 ||
                b->n_dims != 2 || t->n_dims != 2 || t->ne[0] != b->ne[0] || t->ne[1] != b->ne[1] || !t->n_bytes())
                throw std::runtime_error("bad overlay target: " + name);
            auto bytes = t->n_bytes(); expected_offset += bytes;
            auto* p = base.tensor_data(*b); auto* q = file_.tensor_data(*t);
            if (!p || !q) throw std::runtime_error("cannot read overlay pair: " + name);
            original.add(p, bytes); folded.add(q, bytes); base.release(p, bytes); file_.release(q, bytes);
        }
        const auto verified_payload = folded.finish();
        if (expected_offset != 247332864 || file_.data_offset() + expected_offset != file_.file_size() ||
            original.finish() != targets_digest || verified_payload != value("nano.folded_targets"))
            throw std::runtime_error("Nano base target or overlay payload fingerprint mismatch");
        // All three components were validated above; expose only this identity, never a path.
        arm_ = scale + ":" + fold + ":" + verified_payload;
        active_ = true;
        std::fprintf(stderr, "Nano R5d: verified 29 native Q8 replacements (scale %s, fold %s)\n",
                     scale.c_str(), fold.c_str());
    }
    const std::string& arm() const { return arm_; }
    GgufFile& source(GgufFile& base, const std::string& name) {
        return active_ && file_.tensor(name) ? file_ : base;
    }
};
} // namespace vegajet::m5n
