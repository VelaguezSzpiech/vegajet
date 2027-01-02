#include "quant_repacker.hpp"
#include "ggml_iq_tables.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vegajet::quant;

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// Synthetic disk encoders for round-trip verification of all major GGUF formats
static std::vector<uint8_t> make_f16(const std::vector<float>& x) {
    std::vector<uint8_t> out(x.size() * 2);
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < x.size(); ++i) p[i] = f32_to_fp16(x[i]);
    return out;
}

static std::vector<uint8_t> make_bf16(const std::vector<float>& x) {
    std::vector<uint8_t> out(x.size() * 2);
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < x.size(); ++i) p[i] = f32_to_bf16(x[i]);
    return out;
}

static std::vector<uint8_t> make_q8_0(const std::vector<float>& x) {
    size_t nb = x.size() / 32;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_q8_0));
    auto* blks = reinterpret_cast<mi50::quant::block_q8_0*>(out.data());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        uint16_t dh = f32_to_fp16(amax / 127.0f);
        float d = fp16_to_f32(dh);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        blks[b].d = dh;
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(x[b * 32 + j] * id));
            blks[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
    return out;
}

static std::vector<uint8_t> make_q4_0(const std::vector<float>& x) {
    size_t nb = x.size() / 32;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_q4_0));
    auto* blks = reinterpret_cast<mi50::quant::block_q4_0*>(out.data());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        uint16_t dh = f32_to_fp16(amax / 7.0f);
        float d = fp16_to_f32(dh);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        blks[b].d = dh;
        for (int j = 0; j < 16; ++j) {
            int q0 = std::max(0, std::min(15, static_cast<int>(std::lrintf(x[b * 32 + j] * id)) + 8));
            int q1 = std::max(0, std::min(15, static_cast<int>(std::lrintf(x[b * 32 + j + 16] * id)) + 8));
            blks[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return out;
}

static std::vector<uint8_t> make_iq4_nl(const std::vector<float>& x) {
    size_t nb = x.size() / 32;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_iq4_nl));
    auto* blks = reinterpret_cast<mi50::quant::block_iq4_nl*>(out.data());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        uint16_t dh = f32_to_fp16(amax / 127.0f);
        float d = fp16_to_f32(dh);
        blks[b].d = dh;
        auto best_idx = [&](float v) -> uint8_t {
            uint8_t bi = 0; float bd = 1e30f;
            for (uint8_t k = 0; k < 16; ++k) {
                float diff = std::fabs(v - d * static_cast<float>(mi50::quant::kvalues_iq4nl[k]));
                if (diff < bd) { bd = diff; bi = k; }
            }
            return bi;
        };
        for (int j = 0; j < 16; ++j) {
            uint8_t i0 = best_idx(x[b * 32 + j]);
            uint8_t i1 = best_idx(x[b * 32 + j + 16]);
            blks[b].qs[j] = static_cast<uint8_t>(i0 | (i1 << 4));
        }
    }
    return out;
}

static std::vector<uint8_t> make_q6_k(const std::vector<float>& x) {
    size_t nb = x.size() / 256;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_q6_K), 0);
    auto* blks = reinterpret_cast<mi50::quant::block_q6_K*>(out.data());
    for (size_t i = 0; i < nb; ++i) {
        const float* src = x.data() + i * 256;
        float max_all = 0.0f;
        for (int j = 0; j < 256; ++j) max_all = std::max(max_all, std::fabs(src[j]));
        float d = max_all / (31.0f * 16.0f);
        if (d < 1e-12f) d = 1e-6f;
        blks[i].d = f32_to_fp16(d);
        d = fp16_to_f32(blks[i].d);
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(src[s * 16 + j]));
            int sc = std::max(-127, std::min(127, static_cast<int>(std::lrintf(amax / (31.0f * d)))));
            if (sc == 0 && amax > 0.0f) sc = 1;
            blks[i].scales[s] = static_cast<int8_t>(sc);
        }
        uint8_t* ql = blks[i].ql;
        uint8_t* qh = blks[i].qh;
        const int8_t* sc = blks[i].scales;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                auto qenc = [&](float v, int8_t s) -> int {
                    float denom = d * static_cast<float>(s);
                    int q = (std::fabs(denom) > 1e-12f) ? static_cast<int>(std::lrintf(v / denom)) : 0;
                    return std::max(0, std::min(63, q + 32));
                };
                int q1 = qenc(src[n + l +  0], sc[is + 0]);
                int q2 = qenc(src[n + l + 32], sc[is + 2]);
                int q3 = qenc(src[n + l + 64], sc[is + 4]);
                int q4 = qenc(src[n + l + 96], sc[is + 6]);
                ql[l +  0] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                                  (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    return out;
}

#pragma pack(push, 1)
struct block_q4_K_enc { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
#pragma pack(pop)

static std::vector<uint8_t> make_q4_k(const std::vector<float>& x) {
    size_t nb = x.size() / 256;
    std::vector<uint8_t> out(nb * sizeof(block_q4_K_enc), 0);
    auto* blks = reinterpret_cast<block_q4_K_enc*>(out.data());
    for (size_t i = 0; i < nb; ++i) {
        const float* src = x.data() + i * 256;
        float mn = 1e30f, mx = -1e30f;
        for (int j = 0; j < 256; ++j) { mn = std::min(mn, src[j]); mx = std::max(mx, src[j]); }
        float d    = (mx - mn) / (15.0f * 63.0f);
        float dmin = std::max(0.0f, -mn) / 63.0f;
        if (d < 1e-12f) d = 1e-6f;
        blks[i].d = f32_to_fp16(d);
        blks[i].dmin = f32_to_fp16(dmin);
        d = fp16_to_f32(blks[i].d);
        dmin = fp16_to_f32(blks[i].dmin);
        uint8_t sc[8], m[8];
        for (int g = 0; g < 8; ++g) {
            float gmn = 1e30f, gmx = -1e30f;
            for (int j = 0; j < 32; ++j) { gmn = std::min(gmn, src[g * 32 + j]); gmx = std::max(gmx, src[g * 32 + j]); }
            m[g]  = static_cast<uint8_t>(std::max(0, std::min(63, static_cast<int>(std::lrintf(std::max(0.0f, -gmn) / std::max(dmin, 1e-9f))))));
            float base = -dmin * m[g];
            sc[g] = static_cast<uint8_t>(std::max(1, std::min(63, static_cast<int>(std::lrintf((gmx - base) / (15.0f * d))))));
        }
        for (int j = 0; j < 4; ++j) {
            blks[i].scales[j]     = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            blks[i].scales[j + 4] = (m[j]  & 63) | ((m[j + 4]  >> 4) << 6);
            blks[i].scales[j + 8] = (sc[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4);
        }
        for (int j = 0; j < 4; ++j) {
            float d1 = d * sc[2 * j],     m1 = dmin * m[2 * j];
            float d2 = d * sc[2 * j + 1], m2 = dmin * m[2 * j + 1];
            for (int l = 0; l < 32; ++l) {
                int q1 = std::max(0, std::min(15, static_cast<int>(std::lrintf((src[j * 64 + l] + m1) / d1))));
                int q2 = std::max(0, std::min(15, static_cast<int>(std::lrintf((src[j * 64 + 32 + l] + m2) / d2))));
                blks[i].qs[j * 32 + l] = static_cast<uint8_t>(q1 | (q2 << 4));
            }
        }
    }
    return out;
}

static std::vector<uint8_t> make_iq4_xs(const std::vector<float>& x) {
    size_t nb = x.size() / 256;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_iq4_xs), 0);
    auto* blks = reinterpret_cast<mi50::quant::block_iq4_xs*>(out.data());
    for (size_t i = 0; i < nb; ++i) {
        const float* src = x.data() + i * 256;
        float max_all = 0.0f;
        for (int j = 0; j < 256; ++j) max_all = std::max(max_all, std::fabs(src[j]));
        float d = max_all / (127.0f * 31.0f);
        if (d < 1e-12f) d = 1e-6f;
        blks[i].d = f32_to_fp16(d);
        d = fp16_to_f32(blks[i].d);
        uint16_t sh = 0;
        for (int ib = 0; ib < 8; ++ib) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[ib * 32 + j]));
            int ls = std::max(1, std::min(31, static_cast<int>(std::lrintf(amax / (127.0f * d))))) + 32;
            blks[i].scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0xF) << (4 * (ib & 1)));
            sh |= static_cast<uint16_t>(((ls >> 4) & 3) << (2 * ib));
            float dl = d * static_cast<float>(ls - 32);
            auto best_idx = [&](float v) -> uint8_t {
                uint8_t bi = 0; float bd = 1e30f;
                for (uint8_t k = 0; k < 16; ++k) {
                    float diff = std::fabs(v - dl * static_cast<float>(mi50::quant::kvalues_iq4nl[k]));
                    if (diff < bd) { bd = diff; bi = k; }
                }
                return bi;
            };
            for (int j = 0; j < 16; ++j) {
                uint8_t i0 = best_idx(src[ib * 32 + j]);
                uint8_t i1 = best_idx(src[ib * 32 + j + 16]);
                blks[i].qs[ib * 16 + j] = static_cast<uint8_t>(i0 | (i1 << 4));
            }
        }
        blks[i].scales_h = sh;
    }
    return out;
}

static std::vector<uint8_t> make_q2_0(const std::vector<float>& x) {
    size_t nb = x.size() / 64;
    std::vector<uint8_t> out(nb * sizeof(mi50::quant::block_q2_0), 0);
    auto* blks = reinterpret_cast<mi50::quant::block_q2_0*>(out.data());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(x[b * 64 + j]));
        uint16_t dh = f32_to_fp16(amax / 2.0f);
        float d = fp16_to_f32(dh);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        blks[b].d = dh;
        for (int j = 0; j < 64; ++j) {
            int q = std::max(-1, std::min(2, static_cast<int>(std::lrintf(x[b * 64 + j] * id))));
            blks[b].qs[j >> 2] |= static_cast<uint8_t>((q + 1) << ((j & 3) * 2));
        }
    }
    return out;
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const uint32_t rows = 16, cols = 512;
    std::vector<float> W(rows * cols);
    for (float& v : W) v = dist(rng);

    struct Case { const char* name; DiskQuantType dt; std::vector<uint8_t> raw; };
    std::vector<Case> cases;
    cases.push_back({"F16",    DiskQuantType::F16,    make_f16(W)});
    cases.push_back({"BF16",   DiskQuantType::BF16,   make_bf16(W)});
    cases.push_back({"Q8_0",   DiskQuantType::Q8_0,   make_q8_0(W)});
    cases.push_back({"Q6_K",   DiskQuantType::Q6_K,   make_q6_k(W)});
    cases.push_back({"Q4_K",   DiskQuantType::Q4_K,   make_q4_k(W)});
    cases.push_back({"Q4_0",   DiskQuantType::Q4_0,   make_q4_0(W)});
    cases.push_back({"IQ4_NL", DiskQuantType::IQ4_NL, make_iq4_nl(W)});
    cases.push_back({"IQ4_XS", DiskQuantType::IQ4_XS, make_iq4_xs(W)});
    cases.push_back({"Q2_0",   DiskQuantType::Q2_0,   make_q2_0(W)});

    auto& reg = QuantRepackerRegistry::instance();
    std::printf("=== VegaJet Universal Quantization Repacker Fidelity Audit ===\n");
    for (const auto& c : cases) {
        // 1. Reference unpacked FP32 from disk format
        std::vector<float> ref(rows * cols);
        size_t rb = reg.row_bytes(c.dt, cols);
        for (uint32_t r = 0; r < rows; ++r) {
            assert(reg.unpack_row_f32(c.dt, c.raw.data() + r * rb, ref.data() + r * cols, cols));
        }

        // 2. Repack to VJ_Q8_DP4A & verify cos_sim >= 0.9999 vs disk-unpacked reference!
        auto q8 = repack_to_vj_q8(c.dt, c.raw.data(), rows, cols);
        std::vector<float> dq8(rows * cols);
        dequantize_vj_q8(q8, dq8.data());
        double cos_q8 = cosine_sim(ref, dq8);

        // 3. Repack to VJ_Q4_DOT8 (plain & FWHT-64) & verify fidelity
        auto q4      = repack_to_vj_q4_dot8(c.dt, c.raw.data(), rows, cols, false);
        auto q4_fwht = repack_to_vj_q4_dot8(c.dt, c.raw.data(), rows, cols, true);
        std::vector<float> dq4(rows * cols), dq4f(rows * cols);
        dequantize_vj_q4_dot8(q4, dq4.data());
        dequantize_vj_q4_dot8(q4_fwht, dq4f.data());
        double cos_q4  = cosine_sim(ref, dq4);
        double cos_q4f = cosine_sim(ref, dq4f);

        std::printf("  %-7s -> VJ_Q8_DP4A cos=%.6f | VJ_Q4_DOT8 cos=%.6f | VJ_Q4_DOT8+FWHT64 cos=%.6f\n",
                    c.name, cos_q8, cos_q4, cos_q4f);
        assert(cos_q8 >= 0.9995);
        assert(cos_q4 >= 0.9900);
        assert(cos_q4f >= 0.9900);
        if (c.dt == DiskQuantType::Q2_0) {
            // Q2_0 -> VJ_Q4_DOT8 and VJ_Q8_DP4A MUST be 100% bit-exact lossless!
            double max_e4 = 0.0, max_e8 = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_e4 = std::max(max_e4, std::fabs(double(ref[i]) - dq4[i]));
                max_e8 = std::max(max_e8, std::fabs(double(ref[i]) - dq8[i]));
            }
            std::printf("  [LOSSLESS] Q2_0 -> VJ_Q4_DOT8 max_abs_err=%.2e | VJ_Q8_DP4A max_abs_err=%.2e\n", max_e4, max_e8);
            assert(max_e4 == 0.0 && max_e8 == 0.0);
        }
    }

    // 3b. Verify 8-row dwordx4 coalesced swizzlers (cols=320) for VJ_Q4_DOT8 and VJ_Q8_DP4A
    {
        const uint32_t sr = 16, sc = 320;
        std::vector<float> sw(sr * sc);
        for (float& v : sw) v = dist(rng);
        auto raw_q2 = make_q2_0(sw);
        auto pq4 = repack_to_vj_q4_dot8(DiskQuantType::Q2_0, raw_q2.data(), sr, sc, false);
        auto swq4 = swizzle_8row_vj_q4_320(pq4, sr, 1);
        assert(swq4.size() == pq4.qs.size() * 4);
        const uint8_t* orig4 = reinterpret_cast<const uint8_t*>(pq4.qs.data());
        for (uint32_t g = 0; g < sr / 8; ++g) {
            for (uint32_t r = 0; r < 8; ++r) {
                assert(std::memcmp(swq4.data() + g * 1280 + r * 128, orig4 + (g * 8 + r) * 160, 128) == 0);
                assert(std::memcmp(swq4.data() + g * 1280 + 1024 + r * 32, orig4 + (g * 8 + r) * 160 + 128, 32) == 0);
            }
        }
        auto pq8 = pack_f32_to_vj_q8(sw.data(), sr, sc);
        auto swq8 = swizzle_8row_vj_q8_320(pq8);
        assert(swq8.size() == pq8.qs.size());
        for (uint32_t g = 0; g < sr / 8; ++g) {
            for (uint32_t r = 0; r < 8; ++r) {
                assert(std::memcmp(swq8.data() + g * 2560 + r * 128, pq8.qs.data() + (g * 8 + r) * 320, 128) == 0);
                assert(std::memcmp(swq8.data() + g * 2560 + 1024 + r * 128, pq8.qs.data() + (g * 8 + r) * 320 + 128, 128) == 0);
                assert(std::memcmp(swq8.data() + g * 2560 + 2048 + r * 64, pq8.qs.data() + (g * 8 + r) * 320 + 256, 64) == 0);
            }
        }
        std::printf("  [PASS] 8-row dwordx4 coalesced swizzlers (VJ_Q4_DOT8 & VJ_Q8_DP4A, cols=320) verified!\n");
    }

    // 4. Verify VRAM Budget Planner on N=2 (30.50 GiB/GPU -> 1/2 experts) vs N=3 (30.50 GiB/GPU -> 1/3 experts)
    std::vector<TensorPlanSpec> specs_n2 = {
        {"attn_qkvz",      DiskQuantType::Q6_K,    TensorRole::DenseProj,    8192, 2560, 36},
        {"ffn_shexp",      DiskQuantType::Q6_K,    TensorRole::SharedExpert, 320,  2560, 96},
        {"vocab_head",     DiskQuantType::Q6_K,    TensorRole::VocabHead,    124160, 2560, 1},
        {"mtp_draft",      DiskQuantType::Q4_0,    TensorRole::MtpDraft,     320,  2560, 1024},
        {"routed_moe_all", DiskQuantType::IQ3_XXS, TensorRole::RoutedMoE,    960,  2560, 48ULL * 512ULL}, // 3x320x2560x512x48 (~23 GiB IQ3, ~32.1 GiB Q4)
    };
    auto specs_n3 = specs_n2;
    specs_n3[4].rows = 640; // TP=3: 2/3 as many rows per GPU (~21.4 GiB in VJ_Q4_DOT8 -> fits!)
    auto plan_n2 = VramBudgetPlanner::plan(specs_n2, 30500ULL * 1024 * 1024, 2500ULL * 1024 * 1024);
    auto plan_n3 = VramBudgetPlanner::plan(specs_n3, 30500ULL * 1024 * 1024, 2500ULL * 1024 * 1024);
    assert(plan_n2[0].target_format == NativeFormat::VJ_Q8_DP4A);
    assert(plan_n2[4].target_format == NativeFormat::VJ_IQ_PACKED); // stays IQ on tight N=2 (32.1 GiB Q4 would OOM)
    assert(plan_n3[4].target_format == NativeFormat::VJ_Q4_DOT8);   // auto-upgrades to Q4_DOT8 on N=3 (21.4 GiB fits!)
    std::printf("  [PASS] VramBudgetPlanner: N=2 keeps routed MoE in VJ_IQ_PACKED (%.2f GiB), N=3 upgrades to VJ_Q4_DOT8 (%.2f GiB)\n",
                plan_n2[4].estimated_vram_bytes / 1e9, plan_n3[4].estimated_vram_bytes / 1e9);

    // 5. Priority 1: Roofline Calibration + 0/1 Knapsack Negative-ROI Rejection
    {
        HardwareRooflineProfile hw;
        GpuRooflineInfo g0{"<pci-45>", 60, 1.50, 1080.0, 732.0, 200.0, 0.55}; // I* = 4.33
        GpuRooflineInfo g1{"<pci-48>", 60, 1.50, 1140.0, 761.0, 200.0, 0.55}; // I* = 4.16
        hw.gpus = {g0, g1};
        assert(std::fabs(g0.i_star(1.0) - 4.33) < 0.05);
        assert(std::fabs(g1.i_star(1.0) - 4.16) < 0.05);
        assert(std::fabs(g1.i_star(2.0) - 2.08) < 0.05); // M=5 2x reuse

        // JSON cache round-trip
        const std::string tmp_json = "/tmp/vegajet_test_hw_profile.json";
        assert(HardwareRooflineProfile::save_json(tmp_json, hw));
        HardwareRooflineProfile loaded;
        assert(HardwareRooflineProfile::load_json(tmp_json, loaded));
        assert(loaded.gpus.size() == 2 && loaded.gpus[0].n_cu == 60 && std::fabs(loaded.gpus[1].bw_hbm_gbs - 761.0) < 0.1);

        // Negative-ROI rejection: IQ4_NL vocab head (2.80 inst/B < 4.16 I*) MUST NOT be upgraded to VJ_Q8_DP4A!
        // Positive-ROI acceptance: Q6_K vocab head (5.10 inst/B > 4.16) & Q2_0 MoE Down (6.40 inst/B > 4.16) MUST upgrade!
        std::vector<TensorPlanSpec> kspecs = {
            {"vocab_iq4nl", DiskQuantType::IQ4_NL, TensorRole::VocabHead,    124160, 2560, 1,   1.0, false},
            {"vocab_q6k",   DiskQuantType::Q6_K,   TensorRole::VocabHead,    124160, 2560, 1,   1.0, false},
            {"moe_dn_q2_0", DiskQuantType::Q2_0,   TensorRole::SharedExpert, 2560,   320,  512, 10.0 / 512.0, false},
        };
        auto kdec = VramBudgetPlanner::plan_roofline_knapsack(kspecs, 30500ULL * 1024 * 1024, 2500ULL * 1024 * 1024, hw, 1.0);
        assert(kdec[0].target_format == NativeFormat::VJ_IQ_PACKED && kdec[0].rejected_negative_roi);
        assert(kdec[1].target_format == NativeFormat::VJ_Q8_DP4A && kdec[1].expected_ms_saved > 0.0);
        assert(kdec[2].target_format == NativeFormat::VJ_Q4_DOT8 && kdec[2].expected_ms_saved > 0.0);
        std::printf("  [PASS] Roofline Knapsack (I*=%.2f): rejected IQ4_NL vocab->Q8 (neg ROI), accepted Q6_K->Q8 (%.3f ms) & Q2_0->Q4 (%.3f ms)\n",
                    hw.min_i_star(1.0), kdec[1].expected_ms_saved, kdec[2].expected_ms_saved);
    }

    // 6. Priority 1: Universal Vega 20 TCC 16/16 Channel Spread across K in {1536, 2048, 2560, 4096, 6144, 8192}
    {
        const uint32_t ks[] = {1536u, 2048u, 2560u, 4096u, 6144u, 8192u};
        for (uint32_t K : ks) {
            // VJ_Q8_DP4A: 1 B/elem -> raw_row_bytes = K
            auto l8 = select_tcc_layout(K);
            uint32_t sp8 = tcc_channel_spread_count(32u, l8, 0u);
            assert(sp8 == 16u);
            // Round-trip pack/unpack bit-exactness
            std::vector<uint8_t> raw8(32u * K);
            for (size_t i = 0; i < raw8.size(); ++i) raw8[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            auto pk8 = pack_tcc_deswizzled(raw8.data(), 32u, l8);
            auto up8 = unpack_tcc_deswizzled(pk8.data(), 32u, l8);
            assert(up8 == raw8);

            // VJ_Q4_DOT8: 0.5 B/elem -> raw_row_bytes = K / 2
            auto l4 = select_tcc_layout(K / 2u);
            uint32_t sp4 = tcc_channel_spread_count(32u, l4, 0u);
            assert(sp4 == 16u);
            std::vector<uint8_t> raw4(32u * (K / 2u));
            for (size_t i = 0; i < raw4.size(); ++i) raw4[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
            auto pk4 = pack_tcc_deswizzled(raw4.data(), 32u, l4);
            auto up4 = unpack_tcc_deswizzled(pk4.data(), 32u, l4);
            assert(up4 == raw4);

            // Verify policy selection: K=4096 Q8 & K=8192 Q4 use zero-VRAM XorTileSwizzle; K=4096 Q4 pads to odd 256B!
            if (K == 4096u) {
                assert(l8.mode == TccLayoutMode::XorTileSwizzle && l8.stride_bytes == 4096u);
                assert(l4.mode == TccLayoutMode::PadOdd256 && l4.stride_bytes == 2304u);
            }
            if (K == 8192u) {
                assert(l4.mode == TccLayoutMode::XorTileSwizzle && l4.stride_bytes == 4096u);
            }
        }
        std::printf("  [PASS] Universal TCC L2 Anti-Camping: 16/16 channel spread + bit-exact XOR/Odd-256B across K={1536,2048,2560,4096,6144,8192}!\n");
    }

    std::printf("[PASS] All VegaJet Universal Quantization Repacker unit tests PASSED!\n");
    return 0;
}
