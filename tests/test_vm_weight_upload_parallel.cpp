// SPDX-License-Identifier: AGPL-3.0-only
// WeightStreamer::image_experts: the parallel routed-expert repack must equal the engine's serial loop (one
// image() per expert, then concatenate the parts plane by plane) byte for byte, including plane_off. Synthetic
// GGUF fixtures only; the real-model timing lives outside this test.
#include "core/vm_weight_upload.hpp"

#include "tests/test_common.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace ve = vegajet::vmengine;
namespace quant = vegajet::quant;

constexpr uint32_t kQ4_0 = 2, kQ8_0 = 8;
constexpr uint64_t kCols = 128, kPer = 96;  // per = 3 x 32 rows: one 32-row unit per TP=3 rank
constexpr const char* kTensor = "blk.1.ffn_down_exps.weight";

// fp16 2^-6 in low-endian order: a finite scale, so every block decodes to a real quantized row.
constexpr uint8_t kScale[2] = {0x00, 0x24};

std::vector<uint8_t> q8_0_payload(uint64_t rows, uint64_t seed) {
    std::vector<uint8_t> out;
    out.reserve(size_t(rows) * (kCols / 32) * 34);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t b = 0; b < kCols / 32; ++b) {
            out.push_back(kScale[0]);
            out.push_back(kScale[1]);
            for (int i = 0; i < 32; ++i) {
                x = x * 6364136223846793005ull + 1442695040888963407ull;
                out.push_back(static_cast<uint8_t>(static_cast<int8_t>((x >> 57) - 64)));
            }
        }
    return out;
}

std::vector<uint8_t> q4_0_payload(uint64_t rows, uint64_t seed) {
    std::vector<uint8_t> out;
    out.reserve(size_t(rows) * (kCols / 32) * 18);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t b = 0; b < kCols / 32; ++b) {
            out.push_back(kScale[0]);
            out.push_back(kScale[1]);
            for (int i = 0; i < 16; ++i) {
                x = x * 6364136223846793005ull + 1442695040888963407ull;
                out.push_back(static_cast<uint8_t>(x >> 56));
            }
        }
    return out;
}

// The engine's serial path (core/vm_engine.cpp): one image per expert slice, then plane by plane in expert order.
ve::TensorImage serial_reference(ve::WeightStreamer& ws, quant::NativeFormat fmt, uint64_t experts, uint64_t r0,
                                uint64_t r1) {
    std::vector<ve::TensorImage> parts(experts);
    for (uint64_t e = 0; e < experts; ++e) {
        std::string why;
        if (!ws.image(kTensor, fmt, true, e * kPer + r0, e * kPer + r1, &parts[e], &why)) {
            std::fprintf(stderr, "serial image of expert %llu failed: %s\n", static_cast<unsigned long long>(e),
                         why.c_str());
            std::exit(1);
        }
    }
    ve::TensorImage img;
    const size_t planes = parts[0].plane_off.empty() ? 1 : parts[0].plane_off.size();
    for (size_t pl = 0; pl < planes; ++pl) {
        img.plane_off.push_back(img.bytes.size());
        for (const auto& part : parts) {
            const uint64_t b = part.plane_off.empty() ? 0 : part.plane_off[pl];
            const uint64_t e = pl + 1 < planes ? part.plane_off[pl + 1] : part.bytes.size();
            img.bytes.insert(img.bytes.end(), part.bytes.begin() + long(b), part.bytes.begin() + long(e));
        }
    }
    return img;
}

void expect_identical(const ve::TensorImage& want, const ve::TensorImage& got, const std::string& tag) {
    const bool same = want.plane_off == got.plane_off && want.bytes.size() == got.bytes.size() &&
                      (want.bytes.empty() || std::memcmp(want.bytes.data(), got.bytes.data(), want.bytes.size()) == 0);
    if (!same) {
        std::fprintf(stderr, "MISMATCH %s: bytes %zu vs %zu, planes %zu vs %zu\n", tag.c_str(), want.bytes.size(),
                     got.bytes.size(), want.plane_off.size(), got.plane_off.size());
        std::exit(1);
    }
}

struct Case {
    const char* tag;
    uint32_t disk_type;
    quant::NativeFormat fmt;
    uint64_t experts;  // 5 is not a multiple of any 2 x threads batch: the last batch is short
};

}  // namespace

int main() {
    const Case cases[] = {
        {"q8_0->vj_q2_dot8", kQ8_0, quant::NativeFormat::VJ_Q2_DOT8, 6},
        {"q4_0->vj_q4_dot8", kQ4_0, quant::NativeFormat::VJ_Q4_DOT8, 5},
        {"q8_0->vj_q8_dp4a", kQ8_0, quant::NativeFormat::VJ_Q8_DP4A, 4},
    };
    // TP=3 over 96 rows of 32-row units: [0,32) [32,64) [64,96) per rank, plus the whole tensor and two wider slices.
    const uint64_t splits[][2] = {{0, 32}, {32, 64}, {64, 96}, {0, 96}, {0, 64}, {32, 96}};
    const unsigned thread_counts[] = {1, 2, 7};

    for (const Case& c : cases) {
        const uint64_t rows = kPer * c.experts;
        const std::vector<uint8_t> payload =
            c.disk_type == kQ8_0 ? q8_0_payload(rows, 1234) : q4_0_payload(rows, 4321);
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "qwen3moe");
        w.tensor(kTensor, {kCols, kPer, c.experts}, c.disk_type, payload);
        const std::string path = vjtest::write_temp(w.build(), std::string("wup_") + c.tag);
        ve::WeightStreamer ws;
        std::string why;
        VJ_CHECK(ws.open(path, &why));

        size_t checked = 0, planes = 0, bytes = 0;
        for (const auto& s : splits) {
            const ve::TensorImage want = serial_reference(ws, c.fmt, c.experts, s[0], s[1]);
            VJ_CHECK(!want.bytes.empty() && !want.plane_off.empty());
            for (unsigned threads : thread_counts) {
                ve::TensorImage got;
                std::string iw;
                VJ_CHECK(ws.image_experts(kTensor, c.fmt, c.experts, kPer, s[0], s[1], &got, &iw, threads));
                expect_identical(want, got, std::string(c.tag) + " rows [" + std::to_string(s[0]) + "," +
                                                  std::to_string(s[1]) + ") threads " + std::to_string(threads));
                ++checked;
            }
            ve::TensorImage got;  // threads = 0: hardware_concurrency(), capped at 16
            std::string iw;
            VJ_CHECK(ws.image_experts(kTensor, c.fmt, c.experts, kPer, s[0], s[1], &got, &iw));
            expect_identical(want, got, std::string(c.tag) + " rows [" + std::to_string(s[0]) + "," +
                                              std::to_string(s[1]) + ") threads auto");
            ++checked;
            planes = want.plane_off.size();
            bytes = want.bytes.size();
        }
        VJ_CHECK(ws.stats().expert_seconds > 0.0);
        std::printf("ok %-20s experts %llu per %llu cols %llu planes %zu bytes %zu: %zu images identical to the serial reference\n",
                    c.tag, static_cast<unsigned long long>(c.experts), static_cast<unsigned long long>(kPer),
                    static_cast<unsigned long long>(kCols), planes, bytes, checked);
        std::remove(path.c_str());
    }
    std::printf("all image_experts comparisons identical\n");
    return 0;
}
