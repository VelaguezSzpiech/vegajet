// SPDX-License-Identifier: AGPL-3.0-only
// Offline VJ_Q2G64 overlay builder for VJ_DS41_Q2_ROUTED_OVERLAY (BOUNDED-QUALITY).
//
//   vj_q2_overlay --pack PACK_DIR --out FILE|DIR [--layers a-b,c] [--threads N] [--dry-run]
//
// Reads the signed FITQ T3 routed banks of a converted pack (read-only; never writes into the
// pack directory) and writes one VJQ2OVL1 file holding, for every selected layer, bank (gate,
// up, down) and TP3 rank, the exact device image VJ_DS41_Q2_REPACK_AT_LOAD=1 would build: the
// same WeightStreamer::fitq_bank slice transcoded by ds41q2::transcode_bank. The engine checks
// each entry's slice, expert count, source fingerprint and checksum at load and fails closed.
#include "core/ds41_q2_routed.hpp"
#include "core/vm_weight_upload.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/stat.h>

using namespace vegajet::vmengine;
namespace {
int usage() {
    std::fprintf(stderr, "usage: vj_q2_overlay --pack PACK_DIR --out FILE|DIR [--layers a-b,c] [--threads N] [--dry-run]\n");
    return 64;
}
} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::string pack, out;
    const char* layers = nullptr;
    const char* threads = nullptr;
    bool dry = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dry-run") dry = true;
        else if (i + 1 < argc && a == "--pack") pack = argv[++i];
        else if (i + 1 < argc && a == "--out") out = argv[++i];
        else if (i + 1 < argc && a == "--layers") layers = argv[++i];
        else if (i + 1 < argc && a == "--threads") threads = argv[++i];
        else return usage();
    }
    if (pack.empty() || out.empty()) return usage();
    // Reuse the engine's own parser for --layers / --threads (same grammar as VJ_DS41_Q2_LAYERS).
    const auto cfg = ds41q2::parse(nullptr, "1", layers, threads);
    if (!cfg.error.empty()) { std::fprintf(stderr, "vj_q2_overlay: %s\n", cfg.error.c_str()); return 64; }
    std::error_code ec;
    if (fs::is_directory(out, ec)) out = (fs::path(out) / ds41q2::kOverlayFile).string();
    const auto pack_abs = fs::weakly_canonical(pack, ec), out_abs = fs::weakly_canonical(fs::path(out).parent_path(), ec);
    const auto rel = out_abs.lexically_relative(pack_abs);
    if (!rel.empty() && rel.native()[0] != '.') {
        std::fprintf(stderr, "vj_q2_overlay: refusing to write inside the pack directory %s\n", pack_abs.c_str());
        return 65;
    }
    WeightStreamer s;
    std::string why;
    if (!s.open_pack(pack, &why) || !s.fitq_signed()) {
        std::fprintf(stderr, "vj_q2_overlay: %s\n", why.empty() ? "not a signed FITQ pack" : why.c_str());
        return 66;
    }
    std::vector<int> sel;
    for (const auto& [layer, format] : s.fitq_layers())
        if (format == vegajet::vjpack::manifest::VJ_FMT_FITQ_T3 && cfg.layer_on(layer)) sel.push_back(layer);
    if (sel.empty()) { std::fprintf(stderr, "vj_q2_overlay: no signed T3 layer selected\n"); return 66; }
    const char* kinds[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    uint64_t q2_total = 0, t3_total = 0;
    for (int layer : sel)
        for (ds41q2::U kind = 0; kind < 3; ++kind) {
            uint64_t n = 0, fp = 0;
            const std::string name = "blk." + std::to_string(layer) + "." + kinds[kind];
            if (!s.fitq_bank_source(name, &n, &fp, false, &why)) { std::fprintf(stderr, "vj_q2_overlay: %s\n", why.c_str()); return 66; }
            q2_total += 3 * ds41q2::q2_bank_bytes(kind, n);
            t3_total += 3 * (n * ds41q2::t3_expert_bytes(kind) + (kind == ds41q2::kDown ? ds41q2::kSignTail : 0));
        }
    std::fprintf(stderr, "vj_q2_overlay: %zu layers, device T3 %.2f GiB -> Q2 %.2f GiB (saves %.2f GiB over 3 ranks)\n",
                 sel.size(), double(t3_total) / (1ull << 30), double(q2_total) / (1ull << 30),
                 double(t3_total - q2_total) / (1ull << 30));
    if (dry) {
        std::printf("{\"layers\":%zu,\"t3_device_bytes\":%llu,\"q2_device_bytes\":%llu}\n", sel.size(),
                    (unsigned long long)t3_total, (unsigned long long)q2_total);
        return 0;
    }
    ds41q2::OverlayWriter wr;
    if (!wr.open(out, ds41q2::U(sel.size() * 9), &why)) { std::fprintf(stderr, "vj_q2_overlay: %s\n", why.c_str()); return 73; }
    const auto t0 = std::chrono::steady_clock::now();
    for (int layer : sel)
        for (ds41q2::U kind = 0; kind < 3; ++kind) {
            const std::string name = "blk." + std::to_string(layer) + "." + kinds[kind];
            uint64_t n = 0, fp = 0;
            if (!s.fitq_bank_source(name, &n, &fp, true, &why)) { std::fprintf(stderr, "vj_q2_overlay: %s\n", why.c_str()); return 66; }
            for (ds41q2::U rank = 0; rank < 3; ++rank) {
                uint64_t r0, r1, c0, c1;
                ds41q2::rank_slice(kind, rank, &r0, &r1, &c0, &c1);
                TensorImage t3;
                std::vector<uint8_t> q2;
                if (!s.fitq_bank(name, n, r0, r1, c0, c1, &t3, &why) ||
                    !ds41q2::transcode_bank(t3.bytes, kind, n, &q2, cfg.threads, &why)) {
                    std::fprintf(stderr, "vj_q2_overlay: %s rank %u: %s\n", name.c_str(), rank, why.c_str());
                    return 70;
                }
                ds41q2::OverlayEntry e{};
                std::snprintf(e.name, sizeof e.name, "%s", name.c_str());
                e.layer = layer; e.rank = rank; e.kind = kind; e.experts = ds41q2::U(n);
                e.r0 = ds41q2::U(r0); e.r1 = ds41q2::U(r1); e.c0 = ds41q2::U(c0); e.c1 = ds41q2::U(c1);
                e.source_fp = fp;
                e.bytes = q2.size();
                if (!wr.add(e, q2, &why)) { std::fprintf(stderr, "vj_q2_overlay: %s\n", why.c_str()); return 74; }
            }
        }
    if (!wr.finish(&why)) { std::fprintf(stderr, "vj_q2_overlay: %s\n", why.c_str()); return 74; }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("{\"overlay\":\"%s\",\"layers\":%zu,\"entries\":%zu,\"q2_device_bytes\":%llu,\"seconds\":%.1f}\n",
                out.c_str(), sel.size(), sel.size() * 9, (unsigned long long)q2_total, sec);
    return 0;
}
