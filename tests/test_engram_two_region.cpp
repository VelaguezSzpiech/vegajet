// SPDX-License-Identifier: AGPL-3.0-only
// Two-region (split tensor) Engram reader: a payload tensor [N][256] and a scale tensor [N][8] stored apart, read in place
// through plain IORING_OP_READ + O_DIRECT (never READ_FIXED) and stitched in host RAM. Byte-compares against pread.
#include "core/vj_engram_iouring.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static uint8_t pat(uint64_t o) {
    uint64_t h = o * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return uint8_t(h);
}

int main(int argc, char** argv) {
    const std::string tables_path = argc > 1 ? argv[1] : "tests/data/engram_hash_tables.bin";
    const std::string tmp = std::string(argc > 2 ? argv[2] : ".") + "/engram_two_region.bin";
    const uint64_t N = 2048, HDR = 4096 + 40;  // an unaligned base, like a safetensors header
    // layout: hdr | w(L1) N*256 | s(L1) N*8 | w(L14) | s(L14)
    const uint64_t w1 = HDR, s1 = w1 + N * 256, w14 = s1 + N * 8, s14 = w14 + N * 256, total = s14 + N * 8;
    {
        std::vector<uint8_t> b(total);
        for (uint64_t i = 0; i < total; ++i) b[i] = pat(i);
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size()) { std::printf("cannot write %s\n", tmp.c_str()); return 1; }
        std::fclose(f);
    }
    vj::HashTables tables;
    std::string err;
    if (!tables.load(tables_path, &err)) { std::printf("SKIP: %s\n", err.c_str()); return 77; }
    std::vector<vj::TableSource> src(2);
    const uint64_t wo[2] = {w1, w14}, so[2] = {s1, s14};
    for (int i = 0; i < 2; ++i) {
        src[i].path = tmp; src[i].layer_id = tables.layer_id(i); src[i].n_rows = N; src[i].two_region = true;
        src[i].weight_offset = wo[i]; src[i].scale_offset = so[i];
    }
    vj::EngramStreamer st;
    vj::EngramStreamer::Config cfg;
    cfg.allow_row_count_mismatch = true;
    cfg.queue_depth = 256;
    CHECK(st.open(src, tables, cfg, &err));
    if (fails) { std::printf("open: %s\n", err.c_str()); return 1; }
    std::string path;
    CHECK(st.io_path(&path));
    std::printf("io path: %s  backend: %s\n", path.c_str(), st.backend_name());
    CHECK(std::string(st.backend_name()).find("FIXED") == std::string::npos);
    CHECK(path.find("registered=0") != std::string::npos);
    CHECK(st.is_two_region(0) && st.is_two_region(1));

    std::mt19937 rng(5);
    std::vector<vj::EngramStreamer::RowKey> keys;
    for (int i = 0; i < 600; ++i) keys.push_back({uint32_t(rng() % 2), uint32_t(rng() % N)});
    keys.push_back({0, 0}); keys.push_back({0, 1}); keys.push_back({1, uint32_t(N - 1)});  // row 1 is where a 264 B stride drifts
    uint64_t t = 0;
    CHECK(st.prefetch_rows(keys.data(), keys.size(), &t, &err));
    CHECK(st.wait(t, &err));
    size_t bad = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        uint8_t row[264];
        if (!st.assemble_row_at(t, i, row, sizeof row)) { ++bad; continue; }
        const uint64_t wbase = wo[keys[i].layer_slot] + uint64_t(keys[i].row_id) * 256;
        const uint64_t sbase = so[keys[i].layer_slot] + uint64_t(keys[i].row_id) * 8;
        for (int b = 0; b < 256; ++b) bad += row[b] != pat(wbase + b);
        for (int b = 0; b < 8; ++b) bad += row[256 + b] != pat(sbase + b);
    }
    CHECK(bad == 0);
    std::printf("two-region rows compared: %zu, mismatching bytes: %zu\n", keys.size(), bad);
    // a 264-byte-interleaved reading of the same bytes must differ at row 1 (the layout w5/w9 wrongly assumed)
    uint8_t row1[264];
    CHECK(st.assemble_row_at(t, keys.size() - 2, row1, sizeof row1));
    bool drift = false;
    for (int b = 0; b < 264; ++b) drift |= row1[b] != pat(wo[0] + 264 + b);
    CHECK(drift);
    st.release(t);
    st.close();
    ::unlink(tmp.c_str());
    std::printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
