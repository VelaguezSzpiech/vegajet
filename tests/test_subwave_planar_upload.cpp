// SPDX-License-Identifier: AGPL-3.0-only
// Planar -> row-interleaved upload repack (w20 planar_repack at H2D time): a pure layout transform. Row r of the
// interleaved image is row r's code block followed by row r's own metadata, byte for byte equal to the planar planes.
#include "core/subwave_upload.hpp"
#include "core/vj_subwave_dot8_common.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void run_w4(uint32_t rows, uint32_t cols) {
    std::mt19937 rng(rows * 31 + cols);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(size_t(rows) * cols);
    for (auto& v : w) v = nd(rng);
    const quant::PackedVjQ4Dot8 p = quant::pack_f32_to_vj_q4_dot8(w.data(), rows, cols);
    std::vector<uint8_t> img(p.qs.size() * 4 + p.ds.size() * 2);
    std::memcpy(img.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(img.data() + p.qs.size() * 4, p.ds.data(), p.ds.size() * 2);
    std::vector<uint8_t> out;
    uint32_t r = 0;
    std::string why;
    CHECK(subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q4_DOT8, img, p.qs.size() * 4, cols, &out, &r, &why));
    CHECK(r == rows);
    const size_t cb = cols / 2, mb = cols / 32 * 2, rb = cb + mb;
    CHECK(out.size() == size_t(rows) * rb && int(rb) == vjsw::row_bytes(vjsw::kW4, int(cols)));
    size_t bad = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        bad += std::memcmp(out.data() + i * rb, img.data() + size_t(i) * cb, cb) != 0;
        bad += std::memcmp(out.data() + i * rb + cb, img.data() + p.qs.size() * 4 + size_t(i) * mb, mb) != 0;
    }
    CHECK(bad == 0);
    std::printf("W4 %ux%u: %zu row images, %zu mismatching\n", rows, cols, size_t(rows), bad);
}

static void run_q3(uint32_t rows, uint32_t cols) {
    std::mt19937 rng(rows * 17 + cols);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(size_t(rows) * cols);
    for (auto& v : w) v = nd(rng);
    // synthetic Q3 planar image (layout only): codes (3 words / 32 weights) + 4 guard words, then 1 word / 64 weights
    const size_t qw = size_t(rows) * (cols / 32) * 3, dw = size_t(rows) * (cols / 64);
    std::vector<uint32_t> qs(qw + 4, 0), dm(dw);
    for (size_t i = 0; i < qw; ++i) qs[i] = uint32_t(rng());
    for (auto& d : dm) d = uint32_t(rng());
    std::vector<uint8_t> img((qs.size() + dm.size()) * 4);
    std::memcpy(img.data(), qs.data(), qs.size() * 4);
    std::memcpy(img.data() + qs.size() * 4, dm.data(), dm.size() * 4);
    std::vector<uint8_t> out;
    std::string why;
    CHECK(subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q3_DOT8, img, qs.size() * 4, cols, &out, nullptr, &why));
    const size_t cb = cols / 32 * 12, mb = cols / 64 * 4, rb = cb + mb;
    CHECK(out.size() == size_t(rows) * rb && int(rb) == vjsw::row_bytes(vjsw::kQ3, int(cols)));
    size_t bad = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        bad += std::memcmp(out.data() + i * rb, img.data() + size_t(i) * cb, cb) != 0;
        bad += std::memcmp(out.data() + i * rb + cb, img.data() + qs.size() * 4 + size_t(i) * mb, mb) != 0;
    }
    CHECK(bad == 0);
    std::printf("Q3 %ux%u: %zu mismatching\n", rows, cols, bad);
}

int main() {
    run_w4(37, 768);
    run_w4(8, 1280);
    run_q3(33, 768);
    run_q3(5, 1536);
    // refusals: unsupported K, wrong format, size mismatch
    std::vector<uint8_t> img(1024), out;
    std::string why;
    CHECK(!subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q4_DOT8, img, 512, 1024 - 32 + 0 + 64, &out, nullptr, &why));
    CHECK(!subwave::planar_to_row_interleaved(quant::NativeFormat::VJ_Q8_DP4A, img, 512, 1024, &out, nullptr, &why));
    std::printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
