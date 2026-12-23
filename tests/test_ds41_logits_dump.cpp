// SPDX-License-Identifier: AGPL-3.0-only
// VJLG v1 full-vocabulary logits dump writer unit test (--dump-logits / VEGAJET_LOGITS_DUMP):
// writes reference/candidate/identical dumps and checks the little-endian header, exact size and float
// round-trip. tests/test_ds41_logits_dump_kld.py then proves eval/kld.py reads these exact files.
#include "core/vjlg_dump.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static uint32_t rd32(const std::vector<uint8_t>& b, size_t at) {
    return uint32_t(b[at]) | (uint32_t(b[at + 1]) << 8) | (uint32_t(b[at + 2]) << 16) | (uint32_t(b[at + 3]) << 24);
}

static std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), {});
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "vjlg_dump_test";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const uint32_t n_pos = 4, V = 257;
    std::vector<std::vector<float>> ref(n_pos, std::vector<float>(V));
    std::vector<std::vector<float>> cand = ref;
    for (uint32_t m = 0; m < n_pos; ++m)
        for (uint32_t v = 0; v < V; ++v) {
            const float base = 0.03f * float((v * 17u + m * 13u) % 97u) - 1.5f;
            ref[m][v] = std::sin(float(v + 1u) * 0.07f + float(m) * 0.31f) * 3.0f + base - 0.0001f * float(v);
            cand[m][v] = ref[m][v] + (v % 5u == 0 ? 0.15f : -0.02f);
        }
    const std::string refp = dir + "/ref.vjlg", candp = dir + "/cand.vjlg", samep = dir + "/same.vjlg";
    std::string err;
    CHECK(logitsdump::write_vjlg(refp, ref, &err));
    CHECK(logitsdump::write_vjlg(candp, cand, &err));
    CHECK(logitsdump::write_vjlg(samep, ref, &err));

    auto raw = slurp(refp);
    CHECK(raw.size() == 16u + size_t(n_pos) * V * 4u);
    CHECK(raw.size() >= 4 && std::memcmp(raw.data(), "VJLG", 4) == 0);  // little-endian magic bytes
    if (raw.size() >= 16) {
        CHECK(rd32(raw, 0) == logitsdump::kVjlgMagic);
        CHECK(rd32(raw, 4) == logitsdump::kVjlgVersion && logitsdump::kVjlgVersion == 1u);
        CHECK(rd32(raw, 8) == n_pos);
        CHECK(rd32(raw, 12) == V);
    }
    // exact float32 round-trip of every row
    bool exact = raw.size() == 16u + size_t(n_pos) * V * 4u;
    if (exact) {
        for (uint32_t m = 0; m < n_pos; ++m)
            for (uint32_t v = 0; v < V; ++v) {
                uint32_t bits = 0;
                std::memcpy(&bits, &ref[m][v], 4);
                if (rd32(raw, 16u + (size_t(m) * V + v) * 4u) != bits) exact = false;
            }
    }
    CHECK(exact);
    CHECK(slurp(candp).size() == raw.size() && slurp(samep).size() == raw.size());

    // Streaming writer API: add rows one by one, reject a vocabulary mismatch, finalize header on flush.
    logitsdump::VjlgWriter w(dir + "/stream.vjlg");
    CHECK(w.open(&err));
    CHECK(w.add_row(ref[0].data(), V, &err));
    CHECK(!w.add_row(ref[1].data(), V - 1, &err));  // ragged width refused, file untouched
    CHECK(w.add_row(ref[1].data(), V, &err));
    CHECK(w.flush(&err));
    CHECK(w.rows() == 2);
    const auto sraw = slurp(dir + "/stream.vjlg");
    CHECK(sraw.size() == 16u + 2u * V * 4u);
    if (sraw.size() >= 16) {
        CHECK(rd32(sraw, 0) == logitsdump::kVjlgMagic && rd32(sraw, 4) == 1u);
        CHECK(rd32(sraw, 8) == 2u && rd32(sraw, 12) == V);
    }
    std::printf(fails ? "test_ds41_logits_dump: FAILED %d\n" : "test_ds41_logits_dump: OK\n", fails);
    return fails ? 1 : 0;
}
