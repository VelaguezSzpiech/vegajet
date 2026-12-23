// SPDX-License-Identifier: AGPL-3.0-only
// Real-shard two-region Engram reader parity (CPU + filesystem only, no device).
//
// Opens the real split-tensor Engram shards through TableSource::two_region_from_safetensors +
// plain IORING_OP_READ + O_DIRECT (never IORING_OP_READ_FIXED), replays the token lookups with
// HashPlanner, assembles each 264 B row (256 B F8_E4M3 || 8 B F8_E8M0) and decodes it to BF16.
// Every hash id, raw row and BF16 value is compared against the golden produced by the reference
// inference/engram.py NgramHashState + torch ParallelEngramEmbedding dequantisation.
//
// usage: test_engram_real_shards [tables.bin] [golden.dat] [shard_dir]
// Exit 77 (skipped) when the real shards / golden are not present on this machine.
#include "core/vj_engram_iouring.hpp"

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct TensorLoc {
    bool ok = false;
    std::string dtype;
    uint64_t rows = 0, cols = 0;
    uint64_t data_off = 0, data_end = 0;
};

bool scan_str(const std::string& s, size_t from, const char* key, std::string* out) {
    const size_t p = s.find(key, from);
    if (p == std::string::npos) return false;
    const size_t c = s.find(':', p + std::strlen(key));
    if (c == std::string::npos) return false;
    const size_t q0 = s.find('"', c);
    if (q0 == std::string::npos) return false;
    const size_t q1 = s.find('"', q0 + 1);
    if (q1 == std::string::npos) return false;
    *out = s.substr(q0 + 1, q1 - q0 - 1);
    return true;
}

bool scan_u64_pair(const std::string& s, size_t from, const char* key, uint64_t* a, uint64_t* b) {
    const size_t p = s.find(key, from);
    if (p == std::string::npos) return false;
    const size_t lb = s.find('[', p);
    if (lb == std::string::npos) return false;
    const char* q = s.c_str() + lb + 1;
    char* end = nullptr;
    *a = std::strtoull(q, &end, 10);
    if (end == q) return false;
    while (*end == ' ' || *end == ',') ++end;
    *b = std::strtoull(end, nullptr, 10);
    return true;
}

bool find_tensor(const std::string& doc, const std::string& name, TensorLoc* out) {
    const std::string key = "\"" + name + "\"";
    const size_t p = doc.find(key);
    if (p == std::string::npos) return false;
    const size_t end = doc.find('}', p);
    if (end == std::string::npos) return false;
    const std::string obj = doc.substr(p, end - p);
    out->ok = true;
    if (!scan_str(obj, 0, "\"dtype\"", &out->dtype)) return false;
    uint64_t a = 0, b = 0;
    if (!scan_u64_pair(obj, 0, "\"shape\"", &a, &b)) return false;
    out->rows = a;
    out->cols = b;
    if (!scan_u64_pair(obj, 0, "\"data_offsets\"", &a, &b)) return false;
    out->data_off = a;
    out->data_end = b;
    return true;
}

bool read_safetensors_header(const std::string& path, uint64_t* header_len, std::string* doc) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hl = 0;
    bool ok = ::pread(fd, &hl, 8, 0) == 8;
    if (ok && hl > 0 && hl < (16ull << 20)) {
        doc->resize(static_cast<size_t>(hl));
        ok = ::pread(fd, &(*doc)[0], static_cast<size_t>(hl), 8) == static_cast<ssize_t>(hl);
    } else {
        ok = false;
    }
    ::close(fd);
    if (!ok) return false;
    *header_len = hl;
    return true;
}

struct Golden {
    uint32_t n_pos = 0, n_layers = 0, n_cols = 0, dim = 0, block = 0;
    std::vector<uint32_t> tokens, layer_ids, ids;
    std::vector<uint16_t> bf16;  // [n_pos][n_layers][n_cols][dim]
};

bool load_golden(const std::string& path, Golden* g) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (f.gcount() != 8 || std::memcmp(magic, "VJENGOLD", 8) != 0) return false;
    uint32_t hdr[7];
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f) return false;
    if (hdr[0] != 1) return false;
    g->n_pos = hdr[1];
    g->n_layers = hdr[2];
    g->n_cols = hdr[3];
    g->dim = hdr[4];
    g->block = hdr[5];
    const uint32_t ntokens = hdr[6];
    if (ntokens != g->n_pos || !g->n_pos || !g->n_layers || !g->n_cols || g->dim != 256 || g->block != 32) return false;
    g->tokens.resize(g->n_pos);
    f.read(reinterpret_cast<char*>(g->tokens.data()), g->tokens.size() * 4);
    g->layer_ids.resize(g->n_layers);
    f.read(reinterpret_cast<char*>(g->layer_ids.data()), g->layer_ids.size() * 4);
    const size_t nrec = size_t(g->n_pos) * g->n_layers * g->n_cols;
    g->ids.resize(nrec);
    f.read(reinterpret_cast<char*>(g->ids.data()), g->ids.size() * 4);
    g->bf16.resize(nrec * g->dim);
    f.read(reinterpret_cast<char*>(g->bf16.data()), g->bf16.size() * 2);
    return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_path = argc > 1 ? argv[1] : "tests/data/engram_hash_tables.bin";
    const std::string golden_path = argc > 2 ? argv[2] : "tests/data/engram_real_shard_golden.dat";
    std::string shard_dir = argc > 3 ? argv[3] : "";
    if (shard_dir.empty()) {
        const char* env = std::getenv("VJ_ENGRAM_SHARD_DIR");
        if (env && *env) shard_dir = env;
    }
    const std::string shard47 = shard_dir + "/model-00047-of-00048.safetensors";
    const std::string shard48 = shard_dir + "/model-00048-of-00048.safetensors";
    if (::access(shard47.c_str(), R_OK) != 0 || ::access(shard48.c_str(), R_OK) != 0 ||
        ::access(golden_path.c_str(), R_OK) != 0) {
        std::printf("SKIP: real Engram shards or golden not present (%s)\n", shard_dir.c_str());
        return 77;
    }

    Golden g;
    if (!load_golden(golden_path, &g)) {
        std::printf("FAIL: cannot load golden %s\n", golden_path.c_str());
        return 1;
    }
    std::printf("golden: %s pos=%u layers=%u cols=%u dim=%u block=%u\n", golden_path.c_str(), g.n_pos, g.n_layers,
                g.n_cols, g.dim, g.block);

    vj::HashTables tables;
    std::string err;
    if (!tables.load(tables_path, &err)) {
        std::printf("SKIP: %s\n", err.c_str());
        return 77;
    }
    CHECK(tables.n_layers() == g.n_layers && tables.n_hash_cols() == g.n_cols);
    CHECK(tables.head_dim() == g.dim);

    // 1. hash lookup parity against inference/engram.py (golden ids produced by NgramHashState).
    vj::HashPlanner planner;
    CHECK(planner.init(tables, 1u << 20, &err));
    std::vector<uint32_t> computed(g.ids.size());
    planner.plan(g.tokens.data(), g.n_pos, 0, nullptr, computed.data());
    size_t id_bad = 0;
    for (size_t i = 0; i < g.ids.size(); ++i)
        if (computed[i] != g.ids[i]) {
            if (id_bad < 5)
                std::printf("ID MISMATCH record %zu: golden %u computed %u\n", i, g.ids[i], computed[i]);
            ++id_bad;
        }
    std::printf("hash ids: %zu lookups, %zu mismatches\n", g.ids.size(), id_bad);
    CHECK(id_bad == 0);

    // 2. Resolve both split-tensor tables from the real safetensors headers.
    std::vector<vj::TableSource> src;
    struct RawLoc {
        std::string path;
        uint64_t weight_off = 0, scale_off = 0;
    };
    std::vector<RawLoc> raw_locs(g.n_layers);
    for (uint32_t li = 0; li < g.n_layers; ++li) {
        const uint32_t lid = g.layer_ids[li];
        CHECK(tables.layer_id(li) == lid);
        vj::TableSource found;
        RawLoc rl;
        bool ok = false;
        for (const std::string& path : {shard47, shard48}) {
            uint64_t hl = 0;
            std::string doc;
            if (!read_safetensors_header(path, &hl, &doc)) continue;
            TensorLoc w, s;
            const std::string wname = "layers." + std::to_string(lid) + ".engram.embed.weight";
            const std::string sname = "layers." + std::to_string(lid) + ".engram.embed.scale";
            if (!find_tensor(doc, wname, &w) || !find_tensor(doc, sname, &s)) continue;
            CHECK(w.dtype == "F8_E4M3" && s.dtype == "F8_E8M0");
            CHECK(w.cols == g.dim && s.cols == g.dim / g.block && w.rows == s.rows);
            CHECK(w.rows == tables.n_rows(li));
            found = vj::TableSource::two_region_from_safetensors(path, lid, w.data_off, s.data_off, w.rows, hl);
            CHECK(found.weight_offset == 8 + hl + w.data_off);
            CHECK(found.scale_offset == 8 + hl + s.data_off);
            CHECK(found.row_bytes == 264 && found.two_region);
            rl.path = path;
            rl.weight_off = found.weight_offset;
            rl.scale_off = found.scale_offset;
            ok = true;
            std::printf("layer %u: %s rows=%llu weight@%llu scale@%llu\n", lid, path.c_str(),
                        static_cast<unsigned long long>(w.rows),
                        static_cast<unsigned long long>(found.weight_offset),
                        static_cast<unsigned long long>(found.scale_offset));
            break;
        }
        CHECK(ok);
        src.push_back(found);
        raw_locs[li] = rl;
    }
    if (fails) {
        std::printf("FAILED resolving shard tables\n");
        return 1;
    }

    // 3. Open through the production reader: two-region + plain IORING_OP_READ + O_DIRECT.
    vj::EngramStreamer st;
    vj::EngramStreamer::Config cfg;
    cfg.backend = vj::EngramStreamer::Backend::Auto;
    cfg.direct_io = true;
    cfg.queue_depth = 2048;
    cfg.allow_row_count_mismatch = false;
    if (!st.open(src, tables, cfg, &err)) {
        std::printf("FAIL: open: %s\n", err.c_str());
        return 1;
    }
    std::string io;
    CHECK(st.io_path(&io));
    std::printf("io path: %s  backend: %s\n", io.c_str(), st.backend_name());
    CHECK(io.find("two_region=1") != std::string::npos);
    CHECK(io.find("registered=0") != std::string::npos);  // plain IORING_OP_READ, never READ_FIXED
    CHECK(std::string(st.backend_name()).find("FIXED") == std::string::npos);
    CHECK(io.find("direct=1") != std::string::npos);
    CHECK(io.find("io_uring") != std::string::npos);
    CHECK(st.is_two_region(0) && st.is_two_region(1));

    // 4. Fetch every real lookup row in one batch and compare raw + decoded BF16 bit for bit.
    uint64_t ticket = 0;
    if (!st.prefetch_ids(g.ids.data(), g.n_pos, &ticket, &err)) {
        std::printf("FAIL: prefetch_ids: %s\n", err.c_str());
        return 1;
    }
    if (!st.wait(ticket, &err)) {
        std::printf("FAIL: wait: %s\n", err.c_str());
        return 1;
    }
    const vj::StreamStats& stats = st.stats();
    std::printf("stats: reads=%llu weight=%llu scale=%llu scale_hits=%llu io_errors=%llu\n",
                static_cast<unsigned long long>(stats.reads),
                static_cast<unsigned long long>(stats.weight_reads),
                static_cast<unsigned long long>(stats.scale_reads),
                static_cast<unsigned long long>(stats.scale_sector_hits),
                static_cast<unsigned long long>(stats.io_errors));
    CHECK(stats.weight_reads > 0 && stats.scale_reads > 0 && stats.io_errors == 0);

    std::vector<int> raw_fds(g.n_layers, -1);
    for (uint32_t li = 0; li < g.n_layers; ++li) raw_fds[li] = ::open(raw_locs[li].path.c_str(), O_RDONLY);
    size_t rows_checked = 0, raw_bad = 0, bf16_bad = 0;
    for (uint32_t pos = 0; pos < g.n_pos; ++pos) {
        for (uint32_t li = 0; li < g.n_layers; ++li) {
            for (uint32_t c = 0; c < g.n_cols; ++c) {
                const size_t rec = (size_t(pos) * g.n_layers + li) * g.n_cols + c;
                const uint32_t row_id = g.ids[rec];
                uint8_t row[264];
                if (!st.row_assembled(ticket, pos, li, c, row, sizeof(row), &err)) {
                    ++raw_bad;
                    continue;
                }
                uint8_t want[264];
                const bool rd =
                    ::pread(raw_fds[li], want, 256,
                            static_cast<off_t>(raw_locs[li].weight_off + uint64_t(row_id) * 256)) == 256 &&
                    ::pread(raw_fds[li], want + 256, 8,
                            static_cast<off_t>(raw_locs[li].scale_off + uint64_t(row_id) * 8)) == 8;
                if (!rd || std::memcmp(row, want, 264) != 0) ++raw_bad;

                uint16_t bf16[256];
                if (!st.row_bf16(ticket, pos, li, c, bf16, 256, &err)) {
                    ++bf16_bad;
                    continue;
                }
                const uint16_t* golden = g.bf16.data() + rec * g.dim;
                if (std::memcmp(bf16, golden, g.dim * 2) != 0) {
                    if (bf16_bad < 5)
                        std::printf("BF16 MISMATCH pos %u layer %u col %u row %u\n", pos, g.layer_ids[li], c, row_id);
                    ++bf16_bad;
                }
                ++rows_checked;
            }
        }
    }
    for (int fd : raw_fds)
        if (fd >= 0) ::close(fd);
    st.release(ticket);
    st.close();

    std::printf("real-shard rows: %zu checked, %zu raw mismatches, %zu bf16 mismatches\n", rows_checked, raw_bad,
                bf16_bad);
    CHECK(rows_checked == g.ids.size());
    CHECK(raw_bad == 0 && bf16_bad == 0);
    std::printf(fails ? "test_engram_real_shards: FAILED %d\n" : "test_engram_real_shards: PASS\n", fails);
    return fails ? 1 : 0;
}
