// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_trunk_gemv_b.hip.
//
// The kernel source is compiled for the host with VJ_DS41_TRUNK_GEMV_B_CPU_EMU, so the same per-lane
// row-dot template and half-wave butterfly that run on gfx906 are exercised here. Weight images come from
// the real repacker entry points:
//   * W4 (VJ_Q4_DOT8)  : quant::pack_f32_to_vj_q4_dot8
//   * Q8 (VJ_Q8_DP4A)  : quant::pack_f32_to_vj_q8
// Activation planes follow the VM producer contracts:
//   * W4A4: packed signed int4 codes + float2{scale, scale*sum} per 32 (Sub4Activation)
//   * Q8/W4A8: signed int8 codes + float scale per 32
// The reference is the double-precision dot of the dequantised packed weight and dequantised activation.
// Requirement: relL2 <= 1e-6 on every covered DS41 trunk shape (wq_b/wo_b W4, wq_a/wkv Q8, head W4).
#include "core/quant_repacker.hpp"

#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace qt = vegajet::quant;
using vjds41trunk_b::TrunkGemvBArgs;
using vjds41trunk_b::TrunkGemvDualArgs;
using vjds41trunk_b::kW4A4;
using vjds41trunk_b::kQ8;
using vjds41trunk_b::kW4A8;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// gfx906 __float2int_rn / quant_block rounding (nearest even, ties to even).
static int32_t rne(float v) { return static_cast<int32_t>(std::nearbyint(v)); }

struct ActImage {
    std::vector<uint8_t> x;  // packed int4 (W4A4) or int8 (Q8/W4A8)
    std::vector<uint8_t> xs; // float2 (W4A4) or float (Q8/W4A8), kept as byte vectors for exact layout
};

static ActImage quant_act(const std::vector<float>& x, uint32_t cols, uint32_t format) {
    ActImage out;
    const uint32_t nb = cols / 32;
    if (format == kW4A4) {
        out.x.assign(cols / 2, 0);
        out.xs.resize(static_cast<size_t>(nb) * 2 * 4);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
            const float d = amax * (1.0f / 7.0f);
            const float id = amax > 0.0f ? 7.0f / amax : 0.0f;
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32; ++j) {
                int32_t c = amax > 0.0f ? rne(x[b * 32 + j] * id) : 0;
                c = std::max(-8, std::min(7, c));
                sum += c;
                const uint8_t nib = static_cast<uint8_t>(c) & 0xFu;
                uint8_t& dst = out.x[b * 16 + (j >> 1)];
                if ((j & 1u) == 0u) dst = nib;
                else dst = static_cast<uint8_t>(dst | (nib << 4));
            }
            const float s0 = d, s1 = d * static_cast<float>(sum);
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 8, &s0, 4);
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 8 + 4, &s1, 4);
        }
    } else {
        out.x.resize(cols);
        out.xs.resize(static_cast<size_t>(nb) * 4);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (uint32_t j = 0; j < 32; ++j) {
                int32_t c = amax > 0.0f ? rne(x[b * 32 + j] * id) : 0;
                c = std::max(-127, std::min(127, c));
                out.x[b * 32 + j] = static_cast<uint8_t>(static_cast<int8_t>(c));
            }
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 4, &d, 4);
        }
    }
    return out;
}

static double decode_act(const ActImage& a, uint32_t cols, uint32_t format, uint32_t c) {
    const uint32_t b = c >> 5;
    if (format == kW4A4) {
        float d;
        std::memcpy(&d, a.xs.data() + static_cast<size_t>(b) * 8, 4);
        const uint8_t byte = a.x[b * 16 + ((c & 31u) >> 1)];
        uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 0xFu);
        int32_t v = static_cast<int32_t>(nib);
        if (v & 8) v -= 16;
        return static_cast<double>(d) * static_cast<double>(v);
    }
    float d;
    std::memcpy(&d, a.xs.data() + static_cast<size_t>(b) * 4, 4);
    const int8_t q = static_cast<int8_t>(a.x[c]);
    return static_cast<double>(d) * static_cast<double>(q);
}

struct Case {
    const char* role;
    uint32_t rows;       // target shape rows
    uint32_t cols;
    uint32_t format;
    uint32_t run_rows;   // rows exercised in the default run
};

static double run_case(const Case& cs, uint32_t seed, bool full_rows) {
    const uint32_t rows = full_rows ? cs.rows : cs.run_rows;
    const uint32_t cols = cs.cols;
    const uint32_t nb = cols / 32;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W(static_cast<size_t>(rows) * cols);
    for (float& v : W) v = nd(rng);
    std::vector<float> x(cols);
    for (float& v : x) v = nd(rng) * 0.5f;

    std::vector<uint32_t> w4_words;
    std::vector<int8_t> w8_qs;
    std::vector<uint16_t> wds;

    if (cs.format == kQ8) {
        const qt::PackedVjQ8 p = qt::pack_f32_to_vj_q8(W.data(), rows, cols);
        w8_qs = p.qs;
        wds = p.ds;
    } else {
        const qt::PackedVjQ4Dot8 p = qt::pack_f32_to_vj_q4_dot8(W.data(), rows, cols);
        w4_words = p.qs;
        wds = p.ds;
    }
    const ActImage act = quant_act(x, cols, cs.format);

    std::vector<float> y(rows, 0.0f);
    TrunkGemvBArgs args{};
    args.w = cs.format == kQ8 ? reinterpret_cast<uint64_t>(w8_qs.data())
                              : reinterpret_cast<uint64_t>(w4_words.data());
    args.ws = reinterpret_cast<uint64_t>(wds.data());
    args.x = reinterpret_cast<uint64_t>(act.x.data());
    args.xs = reinterpret_cast<uint64_t>(act.xs.data());
    args.y = reinterpret_cast<uint64_t>(y.data());
    args.rows = rows;
    args.cols = cols;
    args.format = cs.format;
    args.flags = 0;
    args.reserved = 0;

    const uint32_t grid = vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows);
    vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(args, grid);

    // VJ_DS41_FUSE_WO_Q=1 parity: the same kernel with raw fp32 x and kFlagFuseQ must reproduce the pre-quantised
    // kernel bit for bit (its fused prologue applies the exact vj_ds41_quant_aux block rounding and scales).
    {
        std::vector<float> yf(rows, 0.0f);
        TrunkGemvBArgs af = args;
        af.x = reinterpret_cast<uint64_t>(x.data());
        af.xs = 0;
        af.y = reinterpret_cast<uint64_t>(yf.data());
        af.flags = vjds41trunk_b::kFlagFuseQ;
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(af, grid);
        double fn = 0.0, fd = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            const double d = static_cast<double>(yf[r]) - static_cast<double>(y[r]);
            fn += d * d;
            fd += static_cast<double>(y[r]) * static_cast<double>(y[r]);
        }
        const double fuse_rel = fd > 0.0 ? std::sqrt(fn / fd) : 0.0;
        CHECK(fuse_rel <= 1e-6);
        if (fuse_rel > 1e-6) std::printf("  fused-vs-prequant %s fmt=%u relL2=%.3g\n", cs.role, cs.format, fuse_rel);
    }

    // Double-precision reference over the dequantised packed weight and activation planes.
    double num = 0.0, den = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0.0;
        if (cs.format == kQ8) {
            for (uint32_t b = 0; b < nb; ++b) {
                const double wd = static_cast<double>(qt::fp16_to_f32(wds[static_cast<size_t>(r) * nb + b]));
                const int8_t* wr = w8_qs.data() + static_cast<size_t>(r) * cols + b * 32u;
                double block = 0.0;
                for (uint32_t j = 0; j < 32u; ++j)
                    block += static_cast<double>(wr[j]) * decode_act(act, cols, cs.format, b * 32u + j);
                ref += wd * block;
            }
        } else {
            const uint32_t nw = cols / 8;
            for (uint32_t b = 0; b < nb; ++b) {
                const double wd = static_cast<double>(qt::fp16_to_f32(wds[static_cast<size_t>(r) * nb + b]));
                const uint32_t* wr = w4_words.data() + static_cast<size_t>(r) * nw + b * 4u;
                double block = 0.0;
                for (uint32_t w = 0; w < 4u; ++w) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        uint32_t nib = (wr[w] >> (4u * k)) & 0xFu;
                        int32_t q = static_cast<int32_t>(nib);
                        if (q & 8) q -= 16;
                        const uint32_t c = b * 32u + w * 8u + k;
                        block += static_cast<double>(q) * decode_act(act, cols, cs.format, c);
                    }
                }
                ref += wd * block;
            }
        }
        const double got = static_cast<double>(y[r]);
        const double d = got - ref;
        num += d * d;
        den += ref * ref;
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;

    // Cross-check the on-the-fly dequantised weight decode against the real repacker dequantiser for a
    // one-row sub-image, so a layout drift in either helper cannot hide behind the same formula.
    if (rows > 0) {
        const uint32_t nb_row = cols / 32;
        std::vector<float> wd_row(cols);
        if (cs.format == kQ8) {
            qt::PackedVjQ8 p; p.rows = 1; p.cols = cols;
            p.qs.assign(w8_qs.begin(), w8_qs.begin() + cols);
            p.ds.assign(wds.begin(), wds.begin() + nb_row);
            qt::dequantize_vj_q8(p, wd_row.data());
        } else {
            const uint32_t nw = cols / 8;
            qt::PackedVjQ4Dot8 p; p.rows = 1; p.cols = cols;
            p.qs.assign(w4_words.begin(), w4_words.begin() + nw);
            p.ds.assign(wds.begin(), wds.begin() + nb_row);
            qt::dequantize_vj_q4_dot8(p, wd_row.data());
        }
        double ref0 = 0.0;
        for (uint32_t c = 0; c < cols; ++c)
            ref0 += static_cast<double>(wd_row[c]) * decode_act(act, cols, cs.format, c);
        const double got0 = static_cast<double>(y[0]);
        const double d0 = got0 - ref0;
        const double rel0 = std::fabs(ref0) > 1e-300 ? std::fabs(d0 / ref0) : 0.0;
        if (rel0 > 5e-5) {
            std::printf("  row0 vs dequantize helper: got=%.9g ref=%.9g rel=%.3g\n", got0, ref0, rel0);
            ++fails;
        }
    }

    std::printf("%-6s %6ux%-5u fmt=%u%s: relL2=%.3g\n", cs.role, cs.rows, cs.cols, cs.format,
                full_rows ? "" : (" (run " + std::to_string(rows) + " rows)").c_str(), rel);
    return rel;
}

// Fused dual-output parity: wq_a (rows_a) + wkv (rows_b) share one int8 activation image. The dual
// replay must produce the same fp32 outputs as two independent vj_ds41_trunk_gemv_b_cpu calls and agree
// with the double-precision dequantised reference on both outputs. fmt selects Q8 weight planes or
// (VJ_DS41_QKV_W4 / VJ_DS41_TRUNK_ALL_W4) the VJ_Q4_DOT8 W4A8 weight planes over the same activation.
static double run_dual_case(const char* role, uint32_t rows_a, uint32_t rows_b, uint32_t cols, uint32_t seed,
                            uint32_t fmt = kQ8) {
    const bool w4 = fmt == kW4A8;
    const uint32_t nb = cols / 32u;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Wa(static_cast<size_t>(rows_a) * cols), Wb(static_cast<size_t>(rows_b) * cols);
    for (float& v : Wa) v = nd(rng);
    for (float& v : Wb) v = nd(rng);
    std::vector<float> x(cols);
    for (float& v : x) v = nd(rng) * 0.5f;

    std::vector<uint32_t> w4a, w4b;
    std::vector<int8_t> q8a, q8b;
    std::vector<uint16_t> dsa, dsb;
    if (w4) {
        const qt::PackedVjQ4Dot8 pa = qt::pack_f32_to_vj_q4_dot8(Wa.data(), rows_a, cols);
        const qt::PackedVjQ4Dot8 pb = qt::pack_f32_to_vj_q4_dot8(Wb.data(), rows_b, cols);
        w4a = pa.qs; dsa = pa.ds; w4b = pb.qs; dsb = pb.ds;
    } else {
        const qt::PackedVjQ8 pa = qt::pack_f32_to_vj_q8(Wa.data(), rows_a, cols);
        const qt::PackedVjQ8 pb = qt::pack_f32_to_vj_q8(Wb.data(), rows_b, cols);
        q8a = pa.qs; dsa = pa.ds; q8b = pb.qs; dsb = pb.ds;
    }
    const ActImage act = quant_act(x, cols, fmt);

    std::vector<float> ya(rows_a, 0.0f), yb(rows_b, 0.0f);
    TrunkGemvDualArgs da{};
    da.w_a = w4 ? reinterpret_cast<uint64_t>(w4a.data()) : reinterpret_cast<uint64_t>(q8a.data());
    da.ws_a = reinterpret_cast<uint64_t>(dsa.data());
    da.w_b = w4 ? reinterpret_cast<uint64_t>(w4b.data()) : reinterpret_cast<uint64_t>(q8b.data());
    da.ws_b = reinterpret_cast<uint64_t>(dsb.data());
    da.x = reinterpret_cast<uint64_t>(act.x.data());
    da.xs = reinterpret_cast<uint64_t>(act.xs.data());
    da.y_a = reinterpret_cast<uint64_t>(ya.data());
    da.y_b = reinterpret_cast<uint64_t>(yb.data());
    da.rows_a = rows_a; da.rows_b = rows_b; da.cols = cols;
    da.grid_a = vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows_a);
    da.grid_b = vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows_b);
    da.flags = w4 ? kW4A8 : 0u;
    da.reserved = 0;
    vjds41trunk_b::vj_ds41_trunk_gemv_dual_cpu(da);

    // Same two planes through the single-output CPU replay: bit-identical on both outputs.
    std::vector<float> ya_ref(rows_a, 0.0f), yb_ref(rows_b, 0.0f);
    TrunkGemvBArgs sa{};
    sa.w = da.w_a; sa.ws = da.ws_a; sa.x = da.x; sa.xs = da.xs; sa.y = reinterpret_cast<uint64_t>(ya_ref.data());
    sa.rows = rows_a; sa.cols = cols; sa.format = fmt;
    vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(sa, da.grid_a);
    sa.w = da.w_b; sa.ws = da.ws_b; sa.y = reinterpret_cast<uint64_t>(yb_ref.data());
    sa.rows = rows_b;
    vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(sa, da.grid_b);
    bool exact = true;
    for (uint32_t r = 0; r < rows_a; ++r) exact &= std::memcmp(&ya[r], &ya_ref[r], 4) == 0;
    for (uint32_t r = 0; r < rows_b; ++r) exact &= std::memcmp(&yb[r], &yb_ref[r], 4) == 0;
    if (!exact) {
        std::printf("  %s dual replay differs from two single replays\n", role);
        ++fails;
    }

    double num = 0.0, den = 0.0;
    const auto accum = [&](uint32_t rows, const void* wdata, const std::vector<uint16_t>& ds,
                           const std::vector<float>& y) {
        for (uint32_t r = 0; r < rows; ++r) {
            double ref = 0.0;
            if (w4) {
                const uint32_t* q4 = static_cast<const uint32_t*>(wdata);
                const uint32_t nw = cols / 8u;
                for (uint32_t b = 0; b < nb; ++b) {
                    const double wd = static_cast<double>(qt::fp16_to_f32(ds[static_cast<size_t>(r) * nb + b]));
                    const uint32_t* wr = q4 + static_cast<size_t>(r) * nw + b * 4u;
                    double block = 0.0;
                    for (uint32_t w = 0; w < 4u; ++w) {
                        for (uint32_t k = 0; k < 8u; ++k) {
                            uint32_t nib = (wr[w] >> (4u * k)) & 0xFu;
                            int32_t q = static_cast<int32_t>(nib);
                            if (q & 8) q -= 16;
                            const uint32_t c = b * 32u + w * 8u + k;
                            block += static_cast<double>(q) * decode_act(act, cols, fmt, c);
                        }
                    }
                    ref += wd * block;
                }
            } else {
                const int8_t* q8 = static_cast<const int8_t*>(wdata);
                for (uint32_t b = 0; b < nb; ++b) {
                    const double wd = static_cast<double>(qt::fp16_to_f32(ds[static_cast<size_t>(r) * nb + b]));
                    const int8_t* wr = q8 + static_cast<size_t>(r) * cols + b * 32u;
                    double block = 0.0;
                    for (uint32_t j = 0; j < 32u; ++j)
                        block += static_cast<double>(wr[j]) * decode_act(act, cols, fmt, b * 32u + j);
                    ref += wd * block;
                }
            }
            const double d = static_cast<double>(y[r]) - ref;
            num += d * d;
            den += ref * ref;
        }
    };
    accum(rows_a, w4 ? static_cast<const void*>(w4a.data()) : static_cast<const void*>(q8a.data()), dsa, ya);
    accum(rows_b, w4 ? static_cast<const void*>(w4b.data()) : static_cast<const void*>(q8b.data()), dsb, yb);
    const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
    std::printf("%-7s %4ux%-4ux%-5u dual fmt=%u: relL2=%.3g\n", role, rows_a, rows_b, cols, fmt, rel);
    return rel;
}

}  // namespace

// CPU replay of the three prefill reductions in vj_vm_gemm.hip against
// the actual scalar trunk HIP emulator. Not a silicon or whole-model oracle.
static void prefill_reductions(uint32_t fmt) {
    constexpr unsigned M = 256, rows = 17;
    const unsigned cols = fmt == kW4A4 ? 3072 : 5120;
    const bool a4 = fmt == kW4A4, q8 = fmt == kQ8;
    std::mt19937 rng(7401 + fmt);
    std::uniform_real_distribution<float> rand(-1, 1);
    std::vector<float> w(rows*cols), x(cols), ref(rows), got(rows);
    for (auto& f : w) f = rand(rng);
    std::vector<uint32_t> w4;
    std::vector<int8_t> w8;
    std::vector<uint16_t> scales;
    if (q8) {
        auto p = qt::pack_f32_to_vj_q8(w.data(), rows, cols);
        w8 = p.qs; scales = p.ds;
    } else {
        auto p = qt::pack_f32_to_vj_q4_dot8(w.data(), rows, cols);
        w4 = p.qs; scales = p.ds;
    }
    const auto signed4 = [](unsigned n){ return int((n & 15u) ^ 8u) - 8; };
    double err = 0, norm = 0;
    unsigned mismatch = 0, changed = 0;
    for (unsigned m = 0; m < M; ++m) {
        for (auto& f : x) f = rand(rng);
        const auto a = quant_act(x, cols, fmt);
        TrunkGemvBArgs d{q8 ? uint64_t(w8.data()) : uint64_t(w4.data()), uint64_t(scales.data()),
                         a4 ? uint64_t(x.data()) : uint64_t(a.x.data()), a4 ? 0 : uint64_t(a.xs.data()),
                         uint64_t(ref.data()), rows, cols, fmt, a4 ? 1u : 0u, 0};
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(d, vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows));
        for (unsigned r = 0; r < rows; ++r) {
            float lane[32]{};
            const unsigned step = q8 ? 16 : 32;
            for (unsigned k = 0; k < cols; k += step) {
                int dot = 0;
                for (unsigned j = k; j < k + step; ++j) {
                    const unsigned i = r*cols + j;
                    const int weight = q8 ? w8[i] : signed4(w4[i/8] >> (4*(i%8)));
                    const int act = a4 ? signed4(a.x[j/2] >> (4*(j%2))) : int8_t(a.x[j]);
                    dot += weight * act;
                }
                float scale;
                std::memcpy(&scale, a.xs.data() + (a4 ? 8 : 4)*(k/32), 4);
                float& sum = lane[fmt == kW4A8 ? 0 : (k/step)%32];
                sum = std::fma(float(dot), scale * qt::fp16_to_f32(scales[(r*cols+k)/32]), sum);
            }
            for (unsigned h = 16; h; h /= 2)
                for (unsigned i = 0; i < h; ++i) lane[i] += lane[i+h];
            got[r] = lane[0];
            const double delta = double(got[r]) - ref[r];
            err += delta*delta; norm += double(ref[r])*ref[r]; changed += got[r] != ref[r];
        }
        const auto best = [](auto& v){ return std::max_element(v.begin(),v.end()) - v.begin(); };
        mismatch += best(ref) != best(got);
        if (m == 0) {
            got[(best(ref)+1)%rows] = 1e9f;
            CHECK(best(ref) != best(got));
        }
    }
    std::printf("prefill fmt=%u M=256 relL2=%.9g unequal=%u/%u row_argmax_mismatches=%u\n",
                fmt, std::sqrt(err/norm), changed, rows*M, mismatch);
    CHECK(norm > 0 && std::sqrt(err/norm) < 1e-6 && mismatch == 0);
}

int main() {
    for (auto fmt : {kW4A4, kW4A8, kQ8}) prefill_reductions(fmt);
    const bool full = std::getenv("VJ_TRUNK_B_FULL") && std::getenv("VJ_TRUNK_B_FULL")[0] != '0';
    CHECK(vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(0) == 1u);
    CHECK(vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(8) == 1u);
    CHECK(vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(9) == 2u);
    CHECK(vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(43104) == 360u);

    // Exact DS41 trunk column geometries. Small row counts include tail rows / blocks by default;
    // VJ_TRUNK_B_FULL=1 runs the full target row counts for every shape.
    const Case cases[] = {
        {"wq_b", 32768u, 1280u, kW4A4, 17u},
        {"wo_b",  5120u, 8192u, kW4A4, 11u},
        {"wq_a",  1280u, 5120u, kQ8,   13u},
        {"wkv",    512u, 5120u, kQ8,  512u},
        {"head", 43104u, 5120u, kW4A8,  9u},
        // Head is W4 in the pack; exercise both activation producers it can see.
        {"head4",   37u, 5120u, kW4A4, 37u},
        // Tiny row counts exercise the partial work-group / row-tail mapping.
        {"wq_b1",    1u, 1280u, kW4A4,  1u},
        {"wq_b7",    7u, 1280u, kW4A4,  7u},
        {"wq_a8",    8u, 5120u, kQ8,    8u},
        {"wq_a9",    9u, 5120u, kQ8,    9u},
        // Only lane zero has the extra block beyond one or two full half-wave passes.
        {"q8_pair", 9u, 33u * 32u, kQ8, 9u},
        {"q8_drain", 9u, 65u * 32u, kQ8, 9u},
        {"w4_drain", 9u, 65u * 32u, kW4A8, 9u},
    };
    double worst = 0.0;
    uint32_t seed = 0x51A7u;
    for (const Case& cs : cases) {
        const double rel = run_case(cs, seed++, full);
        worst = std::max(worst, rel);
        CHECK(std::isfinite(rel));
        CHECK(rel <= 1e-6);
    }

    // Fused dual-output path (VJ_DS41_FUSE_QKV=1): target wq_a + wkv geometry plus a partial-WG tail case,
    // for both the Q8 weight planes and the VJ_DS41_QKV_W4 W4A8 weight planes over the shared Q8 activation.
    {
        const double rel_full = run_dual_case("wq_a+wkv", 1280u, 576u, 5120u, 0xD00Du, kQ8);
        const double rel_tail = run_dual_case("dual_tail", 9u, 7u, 256u, 0xD011u, kQ8);
        const double rel_w4_full = run_dual_case("w4_a+wkv", 1280u, 512u, 5120u, 0xD00Eu, kW4A8);
        const double rel_w4_tail = run_dual_case("w4_tail", 9u, 7u, 256u, 0xD012u, kW4A8);
        CHECK(std::isfinite(rel_full) && std::isfinite(rel_tail));
        CHECK(std::isfinite(rel_w4_full) && std::isfinite(rel_w4_tail));
        CHECK(rel_full <= 1e-6 && rel_tail <= 1e-6 && rel_w4_full <= 1e-6 && rel_w4_tail <= 1e-6);
    }

    // Deliberate-corruption negative control: flip one packed weight nibble and prove the same relL2
    // metric rejects the corrupted output (no silent oracle that ignores the weight image).
    {
        const uint32_t cols = 64u, nb = cols / 32u;
        std::mt19937 rng(0xC0FFEEu);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W(cols * 2), x(cols);
        for (float& v : W) v = nd(rng);
        for (float& v : x) v = nd(rng);
        std::vector<float> wd(cols);
        auto p = qt::pack_f32_to_vj_q4_dot8(W.data(), 1u, cols);
        qt::dequantize_vj_q4_dot8(p, wd.data());
        const ActImage act = quant_act(x, cols, kW4A4);
        double ref = 0.0;
        for (uint32_t c = 0; c < cols; ++c)
            ref += static_cast<double>(wd[c]) * decode_act(act, cols, kW4A4, c);
        std::vector<float> y(1, 0.0f);
        TrunkGemvBArgs a{};
        a.w = reinterpret_cast<uint64_t>(p.qs.data());
        a.ws = reinterpret_cast<uint64_t>(p.ds.data());
        a.x = reinterpret_cast<uint64_t>(act.x.data());
        a.xs = reinterpret_cast<uint64_t>(act.xs.data());
        a.y = reinterpret_cast<uint64_t>(y.data());
        a.rows = 1u; a.cols = cols; a.format = kW4A4;
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(a, 1u);
        const double d0 = static_cast<double>(y[0]) - ref;
        const double rel_clean = std::fabs(ref) > 1e-300 ? std::fabs(d0 / ref) : 0.0;
        CHECK(rel_clean <= 1e-6);
        p.qs[0] ^= 0x77777777u;  // corrupt all eight packed weight nibbles of the first word
        y[0] = 0.0f;
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(a, 1u);
        const double d1 = static_cast<double>(y[0]) - ref;
        const double rel_bad = std::fabs(ref) > 1e-300 ? std::fabs(d1 / ref) : 0.0;
        std::printf("negative control: clean relL2=%.3g corrupted relL2=%.3g\n", rel_clean, rel_bad);
        CHECK(rel_bad > 1e-3);
    }

    // Dual-output corruption negative controls: a flipped weight byte on one side changes that side's
    // output and leaves the other side bit-identical (both weight planes are read through the shared x).
    {
        const uint32_t ra = 9u, rb = 7u, cols = 256u, nb = cols / 32u;
        std::mt19937 rng(0xD0B1u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> Wa(static_cast<size_t>(ra) * cols), Wb(static_cast<size_t>(rb) * cols), x(cols);
        for (float& v : Wa) v = nd(rng);
        for (float& v : Wb) v = nd(rng);
        for (float& v : x) v = nd(rng);
        auto pa = qt::pack_f32_to_vj_q8(Wa.data(), ra, cols);
        auto pb = qt::pack_f32_to_vj_q8(Wb.data(), rb, cols);
        const ActImage act = quant_act(x, cols, kQ8);
        const auto run = [&](std::vector<float>* ya, std::vector<float>* yb) {
            ya->assign(ra, 0.0f); yb->assign(rb, 0.0f);
            TrunkGemvDualArgs da{};
            da.w_a = reinterpret_cast<uint64_t>(pa.qs.data()); da.ws_a = reinterpret_cast<uint64_t>(pa.ds.data());
            da.w_b = reinterpret_cast<uint64_t>(pb.qs.data()); da.ws_b = reinterpret_cast<uint64_t>(pb.ds.data());
            da.x = reinterpret_cast<uint64_t>(act.x.data()); da.xs = reinterpret_cast<uint64_t>(act.xs.data());
            da.y_a = reinterpret_cast<uint64_t>(ya->data()); da.y_b = reinterpret_cast<uint64_t>(yb->data());
            da.rows_a = ra; da.rows_b = rb; da.cols = cols;
            da.grid_a = vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(ra);
            da.grid_b = vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rb);
            vjds41trunk_b::vj_ds41_trunk_gemv_dual_cpu(da);
        };
        std::vector<float> ya0, yb0, ya1, yb1;
        run(&ya0, &yb0);
        const auto rel_change = [](const std::vector<float>& a, const std::vector<float>& b) {
            double n = 0.0, d = 0.0;
            for (size_t i = 0; i < a.size(); ++i) { const double t = double(a[i]) - double(b[i]); n += t * t; d += double(a[i]) * double(a[i]); }
            return d > 0.0 ? std::sqrt(n / d) : 1.0;
        };
        pa.qs[0] ^= 0x7Fu;  // corrupt a byte of weight plane A only
        run(&ya1, &yb1);
        const double da_rel = rel_change(ya0, ya1), db_rel = rel_change(yb0, yb1);
        CHECK(da_rel > 1e-4 && db_rel == 0.0);
        pa.qs[0] ^= 0x7Fu;
        pb.qs[0] ^= 0x7Fu;  // corrupt weight plane B only
        run(&ya1, &yb1);
        const double da_rel2 = rel_change(ya0, ya1), db_rel2 = rel_change(yb0, yb1);
        CHECK(da_rel2 == 0.0 && db_rel2 > 1e-4);
        std::printf("dual negative control: A-corrupt rel %.3g / B %.3g; B-corrupt rel A %.3g / B %.3g\n",
                    da_rel, db_rel, da_rel2, db_rel2);
    }

    std::printf("worst relL2 = %.3g%s\n", worst, full ? " (full target rows)" : "");
    std::printf(fails ? "test_ds41_trunk_gemv_b_cpu FAIL (%d)\n" : "test_ds41_trunk_gemv_b_cpu PASS\n", fails);
    return fails ? 1 : 0;
}
