// SPDX-License-Identifier: AGPL-3.0-only
// Production VJ_Q2G64 routed FFN (vj_ds41_q2_gu_raw / vj_ds41_q2_down_raw) and the T3 -> Q2
// load-time repack: offline oracles and a gpuq-gated silicon parity + timing probe.
//
//   bench_q2_ffn --cpu-test            offline: exact math, quantiser, repack, overlay, config, packets
//   bench_q2_ffn --fixture FILE        offline: tools/repack_t3_to_q2.py ffn-fixture, bit-exact
//   bench_q2_ffn --silicon HSACO_DIR   exclusive TP3 lease only (gpuq): GPU == CPU oracle, bit for bit
//
// stdout is exactly one JSON object; chatter goes to stderr.
#include "tests/bench_op_common.hpp"
#include "core/ds41_q2_routed.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vjpack_manifest.hpp"
#include "ops/kernels/vj_ds41_q2.hpp"
#include "ops/kernels/vj_ds41_q2_ffn.hpp"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace {
using namespace vjbench;
using namespace vjq2ffn;
using Clock = std::chrono::steady_clock;
constexpr double hbm_gbs = 839.7; // sealed critical-card HBM2 GB/s

U bits(float x) { U v; std::memcpy(&v, &x, 4); return v; }

// ---------------------------------------------------------------- random Q2 banks and frames
uint16_t random_scale(std::mt19937& rng) {
    const U e = 6 + rng() % 6, m = rng() & 1023; // positive normal halves 2^-9 .. 2^-4
    return uint16_t((e << 10) | m);
}
std::vector<uint8_t> random_bank(U kind, U experts, std::mt19937& rng) {
    const U groups = kind == ds41q2::kDown ? dn_groups : gu_groups, packs = (groups + pack - 1) / pack;
    const uint64_t block = uint64_t(lanes) * (groups + packs) * 16, eb = ds41q2::q2_expert_bytes(kind);
    std::vector<uint8_t> b(ds41q2::q2_bank_bytes(kind, experts));
    for (uint64_t e = 0; e < experts; ++e)
        for (uint64_t blk = 0; blk < eb / block; ++blk) {
            uint8_t* p = b.data() + e * eb + blk * block;
            for (uint64_t i = 0; i < uint64_t(groups) * lanes * 16; i += 4) { const U r = rng(); std::memcpy(p + i, &r, 4); }
            for (U pk = 0; pk < packs; ++pk)
                for (U lane = 0; lane < lanes; ++lane)
                    for (U h = 0; h < pack; ++h) {
                        const uint16_t s = pk * pack + h < groups ? random_scale(rng) : 0;
                        std::memcpy(p + uint64_t(groups) * lanes * 16 + (uint64_t(pk) * lanes + lane) * 16 + 2 * h, &s, 2);
                    }
        }
    for (uint64_t i = experts * eb; i < b.size(); ++i) b[i] = uint8_t(rng());
    return b;
}
// Q8 frame(s): header {act_scale, sum_q} + int8 payload; `count` frames `stride` bytes apart.
std::vector<uint8_t> random_frames(U k, U count, U stride, std::mt19937& rng) {
    std::vector<uint8_t> f(uint64_t(count) * stride, 0);
    for (U i = 0; i < count; ++i) {
        uint8_t* p = f.data() + uint64_t(i) * stride;
        const float s = 0.001f + float(rng() % 1000) * 1e-5f;
        int sum = 0;
        for (U j = 0; j < k; ++j) { const int8_t x = int8_t(int(rng() % 255) - 127); p[frame_header + j] = uint8_t(x); sum += x; }
        std::memcpy(p, &s, 4);
        std::memcpy(p + 4, &sum, 4);
    }
    return f;
}

// Independent double model: sum_g s_g sum_j (2c-3) x_j, times act_scale.
// *mag = act_scale * sum_g |s_g t_g|: the FP32 chain's condition scale (errors are judged against it).
double gu_double(const uint8_t* rec, U row, const uint8_t* frame, double* mag) {
    const auto* x = reinterpret_cast<const int8_t*>(frame + frame_header);
    float as; std::memcpy(&as, frame, 4);
    const uint8_t* blk = rec + uint64_t(row / lanes) * gu_block_bytes;
    double acc = 0, abs_acc = 0;
    for (U g = 0; g < gu_groups; ++g) {
        const double t = double(ref::scale_of(blk, gu_groups, row % lanes, g)) *
                         ref::t_group(blk + (uint64_t(g) * lanes + row % lanes) * 16, x + g * group);
        acc += t;
        abs_acc += std::fabs(t);
    }
    *mag = abs_acc * as;
    return acc * as;
}

// ---------------------------------------------------------------- CPU tests
void test_int_decomposition() {
    std::mt19937 rng(5);
    for (U n = 0; n < 200000; ++n) {
        U c[4]; int8_t x[64];
        for (auto& w : c) w = rng();
        for (auto& v : x) v = int8_t(int(rng() % 255) - 127);
        int sum = 0;
        for (auto v : x) sum += v;
        auto xd = [&](U i) { U v; std::memcpy(&v, x + 4 * i, 4); return v; };
        const int dev = vjq2::group_dot_ref(c, xd, -3 * sum); // the kernel's masked dp4a decomposition
        check(dev == ref::t_group(reinterpret_cast<const uint8_t*>(c), x), "dp4a decomposition != sum (2c-3) x");
    }
}

void test_f16() {
    for (U h = 0; h < 0x7c00; ++h) {
        const float f = ref::half_to_float(uint16_t(h));
        check(ds41q2::f16_rne(double(f)) == h, "f16_rne round trip");
        // Midpoints round to even, just-below / just-above round to the neighbours.
        if (h + 1 < 0x7c00) {
            const double lo = f, hi = ref::half_to_float(uint16_t(h + 1)), mid = (lo + hi) / 2;
            check(ds41q2::f16_rne(mid) == ((h & 1) ? h + 1 : h), "f16_rne ties to even");
            check(ds41q2::f16_rne(std::nextafter(mid, 0.0)) == h && ds41q2::f16_rne(std::nextafter(mid, 1e9)) == h + 1,
                  "f16_rne nearest");
        }
    }
}

double group_sse(const float* w, const uint8_t* c, double s) {
    double e = 0;
    for (U j = 0; j < group; ++j) { const double d = double(w[j]) - (2.0 * c[j] - 3.0) * s; e += d * d; }
    return e;
}

void test_quantiser() {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 0.03f);
    double worst_gap = 0;
    for (U n = 0; n < 20000; ++n) {
        float w[64];
        for (auto& v : w) v = nd(rng) * (n % 7 == 0 ? 10.f : 1.f);
        if (n % 97 == 0) w[n % 64] *= 40.f; // outlier
        uint8_t c[64]; uint16_t s;
        ds41q2::quantize_group(w, c, &s);
        const double sv = ref::half_to_float(s);
        for (U j = 0; j < group; ++j) {
            // Codes are the nearest level for the stored scale (outer iff |w| > 2s, sign kept).
            const double l = 2.0 * c[j] - 3.0, a = std::fabs(double(w[j]));
            check((w[j] < 0) == (l < 0) && (std::fabs(l) == 3) == (a > 2 * sv), "opt codes not nearest");
        }
        const double e = group_sse(w, c, sv);
        // No FP16 scale near the optimum (+-64 ulps) does better with its own nearest codes.
        for (int d = -64; d <= 64; ++d) {
            const int hb = int(s) + d;
            if (hb <= 0 || hb >= 0x7c00) continue;
            const double s2 = ref::half_to_float(uint16_t(hb));
            uint8_t c2[64];
            for (U j = 0; j < group; ++j) {
                const U outer = std::fabs(double(w[j])) > 2 * s2;
                c2[j] = uint8_t(w[j] < 0 ? 1 - outer : 2 + outer);
            }
            const double e2 = group_sse(w, c2, s2);
            worst_gap = std::max(worst_gap, (e - e2) / std::max(e, 1e-30));
        }
    }
    // The prefix search is exact up to the FP64 rounding of the gain.
    check(worst_gap < 1e-9, "opt quantiser is not the FP16-scale optimum");
    float z[64] = {};
    uint8_t c[64]; uint16_t s;
    ds41q2::quantize_group(z, c, &s);
    check(s == 0, "zero group scale");
}

void test_ref_vs_double() {
    std::mt19937 rng(11);
    const U experts = 8;
    const auto gate = random_bank(ds41q2::kGate, experts, rng), up = random_bank(ds41q2::kUp, experts, rng);
    const auto down = random_bank(ds41q2::kDown, experts, rng);
    const auto frame = random_frames(dim, 1, 5136, rng);
    const auto frames = random_frames(inter, 6, dn_frame_stride, rng);
    const int ids[6] = {3, 0, 7, -1, 5, 99}; // -1 / out of range read record 0 (stock select_slot)
    std::vector<float> g(6 * inter), u(6 * inter), y(6 * dim);
    ref::gu(gate.data(), up.data(), experts, frame.data(), ids, g.data(), u.data());
    double worst = 0;
    for (U slot = 0; slot < 6; ++slot) {
        const U e = U(ids[slot]) < experts ? U(ids[slot]) : 0;
        for (U r = 0; r < inter; ++r) {
            double mg, mu;
            const double dg = gu_double(gate.data() + e * gu_expert_bytes, r, frame.data(), &mg);
            const double du = gu_double(up.data() + e * gu_expert_bytes, r, frame.data(), &mu);
            worst = std::max({worst, std::fabs(g[slot * inter + r] - dg) / mg, std::fabs(u[slot * inter + r] - du) / mu});
        }
    }
    // 80 FMAs + 4 adds + 1 mul in FP32: |err| <= ~86 u * mag (u = 2^-24); 1e-5 is a loose cap.
    check(worst < 1e-5, "GU oracle vs double model");
    std::vector<U> signs(dim / 32);
    for (auto& s : signs) s = rng();
    ref::down(down.data(), experts, frames.data(), ids, signs.data(), y.data());
    // Double model: rotated rows, then the orthonormal H128 (Sylvester order, 1/sqrt(128)) and signs.
    double worst_dn = 0;
    for (U slot = 0; slot < 6; ++slot) {
        const U e = U(ids[slot]) < experts ? U(ids[slot]) : 0;
        const uint8_t* frame6 = frames.data() + slot * dn_frame_stride;
        const auto* x = reinterpret_cast<const int8_t*>(frame6 + frame_header);
        float as; std::memcpy(&as, frame6, 4);
        for (U grp = 0; grp < dim / 128; grp += 7) {
            double rot[128], mag = 0; // mag: sum_i as * sum_g |s t| / sqrt(128), the H128 output's condition scale
            for (U i = 0; i < 128; ++i) {
                const uint8_t* blk = down.data() + e * dn_expert_bytes + uint64_t(2 * grp + i / 64) * dn_block_bytes;
                double acc = 0;
                for (U gg = 0; gg < dn_groups; ++gg) {
                    const double t = double(ref::scale_of(blk, dn_groups, i % 64, gg)) *
                                     ref::t_group(blk + (uint64_t(gg) * lanes + i % 64) * 16, x + gg * group);
                    acc += t;
                    mag += std::fabs(t) * as;
                }
                rot[i] = acc * as;
            }
            mag /= std::sqrt(128.0);
            for (U j = 0; j < 128; ++j) {
                double v = 0;
                for (U i = 0; i < 128; ++i) v += ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0) * rot[i];
                v /= std::sqrt(128.0);
                const U row = grp * 128 + j;
                if ((signs[row >> 5] >> (row & 31)) & 1) v = -v;
                worst_dn = std::max(worst_dn, std::fabs(y[slot * dim + row] - v) / mag);
            }
        }
    }
    check(worst_dn < 1e-5, "down oracle vs double H128 model");
    std::cerr << "ref vs double: gu " << worst << " down " << worst_dn << '\n';
}

// Synthetic signed T3 record (every ring is a valid codeword), positive finite row scales.
std::vector<uint8_t> synthetic_t3(U kind, std::mt19937& rng) {
    const U rows = ds41q2::rows_of(kind);
    std::vector<uint8_t> r(ds41q2::t3_expert_bytes(kind));
    const uint64_t scales = r.size() - 2 * rows;
    for (uint64_t i = 0; i < scales; i += 4) { const U v = rng(); std::memcpy(r.data() + i, &v, 4); }
    for (U i = 0; i < rows; ++i) {
        const uint16_t h = uint16_t((10u << 10) | (rng() & 1023)); // ~2^-5 .. 2^-4
        std::memcpy(r.data() + scales + 2 * i, &h, 2);
    }
    return r;
}

void test_repack() {
    std::mt19937 rng(13);
    for (U kind : {ds41q2::kGate, ds41q2::kDown}) {
        const U experts = 3, rows = ds41q2::rows_of(kind), cols = ds41q2::cols_of(kind);
        std::vector<uint8_t> t3;
        for (U e = 0; e < experts; ++e) { auto r = synthetic_t3(kind, rng); t3.insert(t3.end(), r.begin(), r.end()); }
        if (kind == ds41q2::kDown) for (U i = 0; i < ds41q2::kSignTail; ++i) t3.push_back(uint8_t(rng()));
        std::vector<uint8_t> q2, q2b;
        std::string why;
        check(ds41q2::transcode_bank(t3, kind, experts, &q2, 4, &why), why);
        check(ds41q2::transcode_bank(t3, kind, experts, &q2b, 1, &why) && q2 == q2b, "repack is thread-count dependent");
        check(q2.size() == ds41q2::q2_bank_bytes(kind, experts), "Q2 bank size");
        if (kind == ds41q2::kDown)
            check(!std::memcmp(q2.data() + experts * dn_expert_bytes, t3.data() + experts * ds41q2::t3_expert_bytes(kind),
                               ds41q2::kSignTail), "sign tail not carried");
        // Decoded T3 weights vs the Q2 dequantisation: the 4-level floor on these bounded weights.
        std::vector<float> w(uint64_t(lanes) * cols);
        double se = 0, ss = 0;
        const U groups = cols / group;
        for (U e = 0; e < experts; ++e)
            for (U b = 0; b < rows / lanes; b += 5) {
                ds41q2::decode_t3_rows(t3.data() + e * ds41q2::t3_expert_bytes(kind), rows, cols, b * lanes, lanes, w.data());
                const uint8_t* blk = q2.data() + e * ds41q2::q2_expert_bytes(kind) +
                                     uint64_t(b) * (kind == ds41q2::kDown ? dn_block_bytes : gu_block_bytes);
                for (U lane = 0; lane < lanes; ++lane)
                    for (U j = 0; j < cols; ++j) {
                        U word;
                        std::memcpy(&word, blk + (uint64_t(j / group) * lanes + lane) * 16 + 4 * ((j % group) >> 4), 4);
                        const U jj = j % group;
                        const int c = int((word >> (8 * (jj & 3) + 2 * ((jj >> 2) & 3))) & 3);
                        const double q = (2.0 * c - 3.0) * ref::scale_of(blk, groups, lane, j / group);
                        const double v = w[uint64_t(lane) * cols + j];
                        se += (q - v) * (q - v); ss += v * v;
                    }
            }
        const double rel = se / ss;
        std::cerr << "repack kind " << kind << " rel_mse " << rel << '\n';
        check(rel > 0.01 && rel < 0.2, "repack error outside the 2-bit floor band");
        t3.pop_back();
        check(!ds41q2::transcode_bank(t3, kind, experts, &q2, 2, &why), "bad T3 size accepted");
    }
}

void test_config() {
    auto ok = [](const char* o, const char* r, const char* l, const char* t) { return ds41q2::parse(o, r, l, t); };
    check(!ok(nullptr, nullptr, nullptr, nullptr).enabled && ok(nullptr, nullptr, nullptr, nullptr).error.empty(), "unset");
    check(!ok(nullptr, "0", nullptr, nullptr).enabled && ok(nullptr, "0", nullptr, nullptr).error.empty(), "repack=0");
    check(!ok(nullptr, "2", nullptr, nullptr).error.empty() && !ok(nullptr, "yes", nullptr, nullptr).error.empty(), "repack value");
    const auto c = ok(nullptr, "1", "0-3,10,20-39", "8");
    check(c.enabled && c.repack && c.error.empty() && c.threads == 8 && c.layer_on(0) && c.layer_on(3) &&
          !c.layer_on(4) && c.layer_on(10) && !c.layer_on(11) && c.layer_on(39) && !c.layer_on(40), "layers");
    check(ok(nullptr, "1", nullptr, nullptr).layer_on(7), "all layers");
    for (const char* bad : {"", "a", "3-1", "1,,2", "-1", "5-"})
        check(!ok(nullptr, "1", bad, nullptr).error.empty(), std::string("layers accepted: ") + bad);
    check(!ok(nullptr, "1", nullptr, "0").error.empty() && !ok(nullptr, "1", nullptr, "x").error.empty(), "threads");
    check(!ok(nullptr, nullptr, "1", nullptr).error.empty(), "layers without source");
    check(!ok("/nonexistent/q2.ovl", nullptr, nullptr, nullptr).error.empty(), "missing overlay");
    check(!ok("", nullptr, nullptr, nullptr).error.empty(), "empty overlay");
    check(!ok("/tmp", "1", nullptr, nullptr).error.empty(), "both sources");
}

void test_overlay() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vj_q2_ovl_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string path = (dir / ds41q2::kOverlayFile).string();
    std::mt19937 rng(17);
    const auto gate = random_bank(ds41q2::kGate, 6, rng), down = random_bank(ds41q2::kDown, 6, rng);
    std::string why;
    {
        ds41q2::OverlayWriter wr;
        check(wr.open(path, 2, &why), why);
        ds41q2::OverlayEntry e{};
        std::snprintf(e.name, sizeof e.name, "blk.3.ffn_gate_exps.weight");
        e.layer = 3; e.rank = 1; e.kind = ds41q2::kGate; e.experts = 6; e.r0 = 768; e.r1 = 1536; e.source_fp = 42;
        e.bytes = gate.size();
        check(wr.add(e, gate, &why), why);
        std::snprintf(e.name, sizeof e.name, "blk.3.ffn_down_exps.weight");
        e.kind = ds41q2::kDown; e.r0 = 0; e.r1 = 5120; e.c0 = 768; e.c1 = 1536; e.bytes = down.size();
        check(wr.add(e, down, &why), why);
        check(wr.finish(&why), why);
    }
    check(!fs::exists(path + ".partial"), "partial file left behind");
    ds41q2::OverlayWriter again;
    check(!again.open(path, 1, &why), "overlay overwrite accepted");
    // Directory form resolves to the overlay file.
    const auto cfg = ds41q2::parse(dir.c_str(), nullptr, nullptr, nullptr);
    check(cfg.enabled && cfg.overlay == path, "overlay dir resolution");
    ds41q2::Overlay ov;
    check(ov.open(path, &why) && ov.size() == 2, why);
    std::vector<uint8_t> got;
    check(ov.read("blk.3.ffn_gate_exps.weight", 1, 3, 6, 768, 1536, 0, 0, 42, &got, &why) && got == gate, why);
    check(ov.read("blk.3.ffn_down_exps.weight", 1, 3, 6, 0, 5120, 768, 1536, 42, &got, &why) && got == down, why);
    check(!ov.read("blk.3.ffn_gate_exps.weight", 0, 3, 6, 0, 768, 0, 0, 42, &got, &why), "missing rank accepted");
    check(!ov.read("blk.3.ffn_gate_exps.weight", 1, 3, 6, 768, 1536, 0, 0, 43, &got, &why), "stale source accepted");
    check(!ov.read("blk.3.ffn_gate_exps.weight", 1, 3, 7, 768, 1536, 0, 0, 42, &got, &why), "expert count accepted");
    // Flip one payload byte: checksum must refuse it.
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(std::streamoff(ov.find("blk.3.ffn_gate_exps.weight", 1)->offset + 12345));
        f.put(char(gate[12345] ^ 1));
    }
    check(!ov.read("blk.3.ffn_gate_exps.weight", 1, 3, 6, 768, 1536, 0, 0, 42, &got, &why), "corrupt payload accepted");
    // Truncation breaks the header's file size.
    fs::resize_file(path, fs::file_size(path) - 1);
    ds41q2::Overlay bad;
    check(!bad.open(path, &why), "truncated overlay accepted");
    fs::remove_all(dir);
}

void test_packets() {
    namespace ds = vegajet::vmds41;
    namespace vmling = vegajet::vmling;
    ds::FitqRoute r{0x100000000, 0x200000000, 0x300000000, 0x400000000, 0x500000000, 0x600000000, 224};
    r.q2 = 1;
    vmling::Dispatch d;
    std::string why;
    const uint64_t sign_base = r.down + 224 * dn_expert_bytes; // gi: the tail follows the Q2 bank
    // Stage 7 -> Q2 GU.
    check(ds::pack_fitq_route(ds::kFitqGuStage, r, &d, &why), why);
    GuArgs g{};
    check(d.symbol == kGuSymbol && d.object == kGuObject && d.args.size() == sizeof g && d.wg_x == gu_threads &&
          d.grid_x == gu_grid_x * gu_threads && d.grid_y == slots, "Q2 GU packet shape");
    std::memcpy(&g, d.args.data(), sizeof g);
    const uint64_t pairs = 6, dy = r.scratch + pairs * dim * 4, gate = dy + pairs * dim * 4, up = gate + pairs * inter * 4;
    const uint64_t act = up + pairs * inter * 4, frame = act + pairs * inter * 4 + 8, frames = frame + 5136;
    check(g.gate == r.gate && g.up == r.up && g.frame == frame && g.ids == r.ids && g.gate_out == gate &&
          g.up_out == up && g.experts == 224 && g.abi == abi_v1, "Q2 GU args");
    // Stage 15 -> Q2 down.
    check(ds::pack_fitq_route(ds::kFitqRawDownH128Stage, r, &d, &why), why);
    DownArgs dn{};
    check(d.symbol == kDownSymbol && d.object == kDownObject && d.args.size() == sizeof dn && d.wg_x == dn_threads &&
          d.grid_x == dn_grid_x * dn_threads && d.grid_y == slots, "Q2 down packet shape");
    std::memcpy(&dn, d.args.data(), sizeof dn);
    check(dn.down == r.down && dn.frames == frames && dn.ids == r.ids && dn.out == r.scratch && dn.experts == 224 &&
          dn.signs_out == sign_base + 640 + 96 + 96 && dn.abi == abi_v1, "Q2 down args");
    // Stage 0 / 12 stay stock but read the sign tail behind the Q2 bank.
    check(ds::pack_fitq_route(0, r, &d, &why) && d.symbol == "vj_ds41_fitq_act_bridge", why);
    fitq_act::Args act_args{};
    std::memcpy(&act_args, d.args.data(), sizeof act_args);
    check(act_args.signs_in == sign_base && act_args.out == frame && act_args.x == r.x, "Q2 route act bridge signs");
    check(ds::pack_fitq_route(ds::kFitqScalarBridgeStage, r, &d, &why) && d.symbol == ds::kFitqBatchBridge, why);
    fitq_verify::GuBridge br{};
    std::memcpy(&br, d.args.data(), sizeof br);
    check(br.gate == gate && br.up == up && br.signs_out == sign_base + 640 && br.signs_in == sign_base + 640 + 96 &&
          br.frames == frames, "Q2 route bridge signs");
    // Everything else fails closed on a Q2 bank.
    for (unsigned st : {1u, 2u, 3u, 4u, 5u, 6u, ds::kFitqDownH128Stage, ds::kFitqBatchDownStage, ds::kFitqBatchGuStage,
                        ds::kFitqBatchBridgeStage, ds::kFitqRawGuStage, ds::kFitqRawDownStage})
        check(!ds::pack_fitq_route(st, r, &d, &why), "Q2 bank accepted by stage " + std::to_string(st));
    r.weights = 0x700000000; r.dynk = {2u, 0.8f, 1u, fitq_dynk::abi_v1};
    check(!ds::pack_fitq_route(ds::kFitqGuStage, r, &d, &why), "Q2 + dynk accepted");
    // q2 == 0: the stock packet, unchanged.
    ds::FitqRoute s{0x100000000, 0x200000000, 0x300000000, 0x400000000, 0x500000000, 0x600000000, 224};
    check(ds::pack_fitq_route(ds::kFitqGuStage, s, &d, &why) && d.symbol == "vj_ds41_fitq_t3_gu_hdr", "stock GU");
    check(ds::pack_fitq_route(ds::kFitqRawDownH128Stage, s, &d, &why) && d.symbol == ds::kFitqRawDownH128, "stock down");
}

void cpu_test() {
    test_int_decomposition();
    test_f16();
    test_quantiser();
    test_ref_vs_double();
    test_repack();
    test_config();
    test_overlay();
    test_packets();
    std::cout << "{\"cpu_test\":\"pass\",\"gu_expert_bytes\":" << gu_expert_bytes << ",\"dn_expert_bytes\":"
              << dn_expert_bytes << ",\"t3_gu_expert_bytes\":" << ds41q2::t3_expert_bytes(ds41q2::kGate)
              << ",\"t3_dn_expert_bytes\":" << ds41q2::t3_expert_bytes(ds41q2::kDown) << "}\n";
}

// ---------------------------------------------------------------- Python fixture (bit-exact)
void fixture(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
    size_t pos = 0;
    auto take = [&](size_t n) { check(pos + n <= raw.size(), "fixture truncated"); pos += n; return raw.data() + pos - n; };
    auto u32 = [&]() { U v; std::memcpy(&v, take(4), 4); return v; };
    auto u64 = [&]() { uint64_t v; std::memcpy(&v, take(8), 8); return v; };
    check(u32() == 0x58463251u, "fixture: Q2FX magic");
    const U experts = u32();
    (void)u32();
    std::vector<uint8_t> q2[3];
    uint64_t checked = 0;
    for (U kind = 0; kind < 3; ++kind) {
        const uint64_t nt3 = u64(), nq2 = u64();
        const uint8_t* t3p = take(nt3);
        const uint8_t* want = take(nq2);
        std::vector<uint8_t> t3(t3p, t3p + nt3);
        if (kind == ds41q2::kDown) t3.resize(t3.size() + ds41q2::kSignTail, 0); // fixture banks carry no tail
        std::string why;
        check(ds41q2::transcode_bank(t3, kind, experts, &q2[kind], 0, &why), why);
        check(q2[kind].size() == nq2 + (kind == ds41q2::kDown ? ds41q2::kSignTail : 0) &&
              !std::memcmp(q2[kind].data(), want, nq2), "C++ repack != Python quantize_q2_opt + pack_q2 (bit-exact)");
        checked += nq2;
    }
    std::vector<uint8_t> frame(5136, 0);
    std::memcpy(frame.data(), take(8 + dim), 8 + dim);
    int ids[6];
    std::memcpy(ids, take(24), 24);
    std::vector<float> g(6 * inter), u(6 * inter);
    ref::gu(q2[0].data(), q2[1].data(), experts, frame.data(), ids, g.data(), u.data());
    const U nrows = u32();
    U rows_checked = 0;
    for (U i = 0; i < 12 * nrows; ++i) {
        const U slot = u32(), proj = u32(), row = u32();
        float want; std::memcpy(&want, take(4), 4);
        check(bits((proj ? u : g)[slot * inter + row]) == bits(want), "GU oracle != Python exact model (bit-exact)");
        ++rows_checked;
    }
    check(pos == raw.size(), "fixture: trailing bytes");
    std::cout << "{\"fixture\":\"pass\",\"experts\":" << experts << ",\"q2_bytes_bit_exact\":" << checked
              << ",\"gu_rows_bit_exact\":" << rows_checked << "}\n";
}

// ---------------------------------------------------------------- silicon
constexpr U ranks = 3;
constexpr U order[] = {0, 1, 2};
template<class T> using Trio = std::array<T, ranks>;
using Kernel = vegajet::kfd::LoadedKernel;
using vegajet::kfd::Device;

uint64_t alloc(Device& d, U r, size_t bytes) {
    auto va = d.vram_arena(r).alloc(bytes);
    check(va && !(va & 63), "bad allocation");
    return va;
}

template<class Args>
void launch(Device& d, const Trio<Kernel>& k, U gx, U wg, const Trio<Args>& args, U repeat) {
    check(!Device::drain_requested(), "drain requested");
    check(d.submit_group(order, ranks, repeat, [&](size_t r) {
        for (U i = 0; i < repeat; ++i) {
            auto a = args[r];
            if (!d.enqueue_kernel(r, k[r], gx * wg, slots, 1, wg, 1, 1, &a, sizeof(a), true, 0)) return false;
        }
        return true;
    }), "AQL group prepare failed");
    bool ok = true;
    for (U r : order) ok &= d.wait_group_rank(r);
    check(ok, "AQL timeout; quarantine");
}

struct SiliconResult {
    double gu_us = 0, down_us = 0;
    uint64_t gu_bytes = 0, down_bytes = 0;
    U cases = 0, experts = 0;
    std::string json(bool ok) const {
        auto m = [](double x) { return x > 0 && std::isfinite(x) ? std::to_string(x) : std::string("null"); };
        const double ge = gu_us > 0 ? gu_bytes / (gu_us * hbm_gbs * 1000) : 0, de = down_us > 0 ? down_bytes / (down_us * hbm_gbs * 1000) : 0;
        std::ostringstream j;
        j << std::boolalpha << "{\"measurement_ok\":" << ok << ",\"bit_exact_cases\":" << cases << ",\"experts\":" << experts
          << ",\"gu_us\":" << m(gu_us) << ",\"gu_bytes\":" << gu_bytes << ",\"gu_eta\":" << m(ge)
          << ",\"down_us\":" << m(down_us) << ",\"down_bytes\":" << down_bytes << ",\"down_eta\":" << m(de)
          << ",\"routed_layer_us\":" << m(gu_us + down_us) << ",\"hbm_peak_gbs\":" << hbm_gbs
          << ",\"timing\":\"wall clock / back-to-back barrier dispatches (includes AQL launch cost)\"}";
        return j.str();
    }
};

void silicon(Device& d, const std::string& dir, SiliconResult& res) {
    std::string err;
    if (!d.init(3.0, 64, &err)) throw std::runtime_error(err);
    check(d.num_gpus() == ranks, "need three GPUs");
    d.set_dispatch_fences(vegajet::kfd::kFenceScopeSystem, vegajet::kfd::kFenceScopeSystem);
    Trio<Kernel> gk, dk;
    Summary summary;
    for (U r : order) {
        auto& info = d.devices()[r];
        check(info.n_cu == 60 && info.gfx_target_version == 90006, "device is not a 60-CU gfx906");
        load(d, dir + "/vj_kfd_base.hsaco", r);
        for (auto [out, obj, sym, ka, wg] : {std::tuple{&gk, kGuObject, kGuSymbol, sizeof(GuArgs), gu_threads},
                                             std::tuple{&dk, kDownObject, kDownSymbol, sizeof(DownArgs), dn_threads}}) {
            load(d, dir + "/" + obj, r);
            const Kernel fn = kernel(d, r, dir + "/" + obj, sym, summary, 40);
            check(fn.from_msgpack_note && fn.kd_gpu_va &&
                  (fn.kernarg_size == ka || fn.kernarg_size == 256 + ka) && fn.wavefront_size == 64 &&
                  fn.max_flat_workgroup_size == wg && fn.resident_waves_per_simd >= 6 && summary.text_bytes <= 16384,
                  std::string("kernel ABI, residency or L1I refused: ") + sym);
            (*out)[r] = fn;
        }
    }
    const U experts = 224; // the largest kept-expert count of the GIGA FITQ pack
    res.experts = experts;
    std::mt19937 rng(2026);
    const auto gate = random_bank(ds41q2::kGate, experts, rng), up = random_bank(ds41q2::kUp, experts, rng);
    const auto down = random_bank(ds41q2::kDown, experts, rng);
    Trio<GuArgs> ga{};
    Trio<DownArgs> da{};
    for (U r : order) {
        d.vram_arena(r).reset();
        ga[r] = {alloc(d, r, gate.size()), alloc(d, r, up.size()), alloc(d, r, 5136 + 16) + 8, alloc(d, r, 64),
                 alloc(d, r, 6 * inter * 4), alloc(d, r, 6 * inter * 4), experts, abi_v1};
        da[r] = {alloc(d, r, down.size()), alloc(d, r, 6 * dn_frame_stride + 16) + 8, ga[r].ids,
                 0, alloc(d, r, 6 * dim * 4), experts, abi_v1};
        da[r].signs_out = da[r].down + experts * dn_expert_bytes + 640 + 96 + 96;
        put(d, r, ga[r].gate, gate);
        put(d, r, ga[r].up, up);
        put(d, r, da[r].down, down);
    }
    const U* signs = reinterpret_cast<const U*>(down.data() + experts * dn_expert_bytes + 640 + 96 + 96);
    const U cases = 6;
    for (U c = 0; c < cases; ++c) {
        auto frame = random_frames(dim, 1, 5136, rng), frames = random_frames(inter, 6, dn_frame_stride, rng);
        std::vector<int> ids(6);
        for (auto& id : ids) id = int(rng() % experts);
        if (c == 1) ids[2] = -1;                   // nucleus-tail id: reads record 0
        if (c == 2) ids = {223, 223, 0, 0, 1, 222}; // duplicates and the bank ends
        std::vector<float> g(6 * inter), u(6 * inter), y(6 * dim);
        ref::gu(gate.data(), up.data(), experts, frame.data(), ids.data(), g.data(), u.data());
        ref::down(down.data(), experts, frames.data(), ids.data(), signs, y.data());
        for (U r : order) {
            // The frame address is 8 mod 16 (payload 16 B aligned), as in the stock FITQ scratch.
            put(d, r, ga[r].frame, frame);
            put(d, r, da[r].frames, frames);
            put(d, r, ga[r].ids, ids);
            put(d, r, ga[r].gate_out, std::vector<U>(6 * inter, 0xdeadbeefu));
            put(d, r, ga[r].up_out, std::vector<U>(6 * inter, 0xdeadbeefu));
            put(d, r, da[r].out, std::vector<U>(6 * dim, 0xdeadbeefu));
        }
        launch(d, gk, gu_grid_x, gu_threads, ga, 1);
        launch(d, dk, dn_grid_x, dn_threads, da, 1);
        for (U r : order) {
            const auto og = get<float>(d, r, ga[r].gate_out, 6 * inter), ou = get<float>(d, r, ga[r].up_out, 6 * inter);
            const auto oy = get<float>(d, r, da[r].out, 6 * dim);
            for (size_t i = 0; i < og.size(); ++i)
                check(bits(og[i]) == bits(g[i]) && bits(ou[i]) == bits(u[i]), "vj_ds41_q2_gu_raw != CPU oracle (bit-exact)");
            for (size_t i = 0; i < oy.size(); ++i)
                check(bits(oy[i]) == bits(y[i]), "vj_ds41_q2_down_raw != CPU oracle (bit-exact)");
        }
        ++res.cases;
    }
    // Timing: distinct experts per slot, batches of back-to-back barrier dispatches (wall clock).
    for (U r : order) put(d, r, ga[r].ids, std::vector<int>{11, 57, 101, 150, 190, 222});
    res.gu_bytes = 12 * gu_expert_bytes;
    res.down_bytes = 6 * dn_expert_bytes;
    constexpr U batch = 64, reps = 7;
    for (bool gu : {true, false}) {
        std::vector<double> samples;
        for (U rep = 0; rep < reps; ++rep) {
            const auto t0 = Clock::now();
            if (gu) launch(d, gk, gu_grid_x, gu_threads, ga, batch);
            else launch(d, dk, dn_grid_x, dn_threads, da, batch);
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / batch;
            if (rep) samples.push_back(us);
        }
        (gu ? res.gu_us : res.down_us) = median(samples);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-test") { cpu_test(); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "--fixture") { fixture(argv[2]); return 0; }
    check(argc == 3 && std::string_view(argv[1]) == "--silicon",
          "usage: bench_q2_ffn --cpu-test | --fixture FILE | --silicon HSACO_DIR");
    auto env = [](const char* key) { const char* v = std::getenv(key); return std::string_view(v ? v : ""); };
    check(env("VJ_ALLOW_GPU") == "1" && !env("GPUQ_JOB_ID").empty() && env("GPUQ_CARDS") == "0,1,2" &&
          env("GPUQ_EXCLUSIVE") == "1" && env("VJ_ALLOW_SPILLS").empty(),
          "requires an exclusive TP3 lease; no overrides");
    int out = dup(STDOUT_FILENO);
    check(out >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "stdout redirect");
    SiliconResult res;
    bool ok = false;
    auto before = Device::release_refusal_count();
    {
        Device d;
        try { silicon(d, argv[2], res); ok = true; }
        catch (const std::exception& e) { std::cerr << e.what() << '\n'; }
        d.shutdown();
    }
    ok &= Device::teardown_verified(before) && !Device::retained_buffer_count();
    std::fflush(stdout);
    check(dup2(out, STDOUT_FILENO) >= 0, "stdout restore");
    close(out);
    std::cout << res.json(ok) << '\n';
    return ok ? 0 : 2;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
