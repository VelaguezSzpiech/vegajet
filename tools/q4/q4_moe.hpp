// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdlib>
#include "tools/m5n/m5n_hsa.hpp"
#include "ops/kernels/q4/q4_abi_moe.hpp"

namespace vegajet::q4 {
struct Moe8Kernels {
    vjhsa::Kernel plan, up4, up5, dn5, dn6;
    vjhsa::Kernel tail, reduce_tail;
    vjhsa::Kernel plan64;  // 33 to 64 rows in one window: every expert is read once
    bool wide_loaded = false;
    vjhsa::Kernel epi4, epi5, quant, packed5, packed6;
    vjhsa::Kernel stride4, stride5, stride_down5;
    vjhsa::Kernel stream4, stream5, stream_down6;
    bool stream_loaded = false;
    vjhsa::Kernel six_plan, six5, six6;
    bool six_loaded = false;
    vjhsa::Kernel pair4, pair5;
    bool pair_loaded = false;
    bool loaded = false, tail_loaded = false, tile_loaded = false, stride_loaded = false;

    template<class Load> void load(Load& L) {
        // '0' at startup preloads for switching within a benchmark plan.
        if (std::getenv("VJ_Q4_TOPK_TAIL")) {
            tail = L("vj_q4_moe_l", "vj_q4_moe_tail");
            reduce_tail = L("vj_q4_moe_l", "vj_q4_reduce_tail");
            tail_loaded = true;
        }
        if (std::getenv("VJ_Q4_MOE_TILE")) {
            epi4 = L("vj_q4_moe_l", "vj_q4_epi_lds4");
            epi5 = L("vj_q4_moe_l", "vj_q4_epi_lds5");
            quant = L("vj_q4_moe_l", "vj_q4_moe8_quant");
            packed5 = L("vj_q4_moe_l", "vj_q4_pack8_256_dn5");
            packed6 = L("vj_q4_moe_l", "vj_q4_pack8_256_dn6");
            tile_loaded = true;
            if (std::getenv("VJ_Q4_MOE_STRIDE")) {
                stride4 = L("vj_q4_moe_l", "vj_q4_stride_up4");
                stride5 = L("vj_q4_moe_l", "vj_q4_stride_up5");
                stride_down5 = L("vj_q4_moe_l", "vj_q4_stride_dn5");
                stride_loaded = true;
                if (std::getenv("VJ_Q4_MOE_STREAM")) {
                    stream4 = L("vj_q4_moe_l", "vj_q4_stream_up4");
                    stream5 = L("vj_q4_moe_l", "vj_q4_stream_up5");
                    stream_down6 = L("vj_q4_moe_l", "vj_q4_stream_dn6");
                    stream_loaded = true;
                    const bool pair_requested = std::getenv("VJ_Q4_MOE_PAIR") != nullptr;
                    if (pair_requested || std::getenv("VJ_Q4_MOE_SIX"))
                        six_plan = L("vj_q4_moe_l", "vj_q4_six_plan");
                    if (pair_requested) {
                        pair4 = L("vj_q4_moe_l", "vj_q4_pair16_up4");
                        pair5 = L("vj_q4_moe_l", "vj_q4_pair16_up5");
                        pair_loaded = true;
                    }
                    if (std::getenv("VJ_Q4_MOE_SIX")) {
                        six5 = L("vj_q4_moe_l", "vj_q4_six_dn5");
                        six6 = L("vj_q4_moe_l", "vj_q4_six_dn6");
                        six_loaded = true;
                    }
                }
            }
        }
        if (!tile_loaded && !std::getenv("VJ_Q4_MOE8")) return;
        plan = L("vj_q4_moe_l", "vj_q4_plan8");
        if (stream_loaded && std::getenv("VJ_Q4_MOE_WIDE")) plan64 = L("vj_q4_moe_l", "vj_q4_plan64"), wide_loaded = true;
        up4 = L("vj_q4_moe_l", "vj_q4_moe8_up4");
        up5 = L("vj_q4_moe_l", "vj_q4_moe8_up5");
        dn5 = L("vj_q4_moe_l", "vj_q4_moe8_dn5");
        dn6 = L("vj_q4_moe_l", "vj_q4_moe8_dn6");
        loaded = true;
    }

    float threshold(const MoePlanKA& a) const {
        if (!tail_loaded || a.M < 9 || a.M > 64 || a.n_experts != 256 || a.top_k != 8) return 0;
        const char* text = std::getenv("VJ_Q4_TOPK_TAIL");
        if (!text) return 0;
        char* end = nullptr;
        float t = std::strtof(text, &end);
        return !*end && t > 0 && t <= 1 ? t : 0;
    }

    // VJ_Q4_TOPK_KEEP: most experts per row (lossy, needs VJ_Q4_TOPK_TAIL at startup). 8 = all.
    unsigned keep(const MoePlanKA& a) const {
        const char* text = tail_loaded && a.M >= 9 && a.M <= 64 && a.n_experts == 256 && a.top_k == 8 ? std::getenv("VJ_Q4_TOPK_KEEP") : nullptr;
        const int k = text ? std::atoi(text) : 8;
        return k >= 1 && k < 8 ? unsigned(k) : 8u;
    }

    unsigned stride(unsigned rows) const {
        const char* text = stride_loaded ? std::getenv("VJ_Q4_MOE_STRIDE") : nullptr;
        return text && (*text == '2' || *text == '3') && !text[1] ? (*text - '0') * rows : 0u;
    }

    bool stream() const {
        const char* text = stream_loaded ? std::getenv("VJ_Q4_MOE_STREAM") : nullptr;
        return text && text[0] == '1' && !text[1];
    }

    // Rows per window. VJ_Q4_MOE_WIDE: loaded at startup, 1 = on.
    bool wide() const {
        const char* text = wide_loaded && stream() && tiled() && stride(1) && !six() && !paired() ? std::getenv("VJ_Q4_MOE_WIDE") : nullptr;
        return text && std::atoi(text) == 1;
    }

    bool paired() const {
        const char* text = pair_loaded ? std::getenv("VJ_Q4_MOE_PAIR") : nullptr;
        return text && text[0] == '1' && !text[1];
    }

    bool six() const {
        const char* text = six_loaded ? std::getenv("VJ_Q4_MOE_SIX") : nullptr;
        return text && text[0] == '1' && !text[1];
    }

    bool tiled() const {
        const char* mode = tile_loaded ? std::getenv("VJ_Q4_MOE_TILE") : nullptr;
        return mode && mode[0] == '1';
    }

    template<class Layer> bool use(const Layer& L, const MoePlanKA& a, unsigned ff, bool tile) const {
        if (!loaded || a.M < 9 || a.M > (wide() ? 64 : 32) || a.n_experts != 256 || a.top_k != 8 ||
            (ff != 160 && ff != 192)) return false;
        const char* mode = std::getenv("VJ_Q4_MOE8");
        return (tile || (mode && mode[0] == '1')) && L.sh_gate_up.fmt == kWFmtQ8 && L.sh_down.fmt == kWFmtQ8 &&
            (L.exp_gate_up.fmt == kWFmtQ4K || L.exp_gate_up.fmt == kWFmtQ5K) &&
            (L.exp_down.fmt == kWFmtQ5K || L.exp_down.fmt == kWFmtQ6K);
    }
};
} // namespace vegajet::q4
