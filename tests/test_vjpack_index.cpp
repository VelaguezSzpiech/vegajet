// SPDX-License-Identifier: AGPL-3.0-only
// The pack's per-tensor payload index (`pack.idx`): a round trip through the file, the name lookup a consumer
// serves from, and the rejections that keep a truncated or inconsistent index off the load path.
#include "core/vjpack_manifest.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

using vegajet::vjpack::manifest::Index;
using vegajet::vjpack::manifest::IndexEntry;
using vegajet::vjpack::manifest::kIndexFile;
using vegajet::vjpack::manifest::kIndexVerbatimFormat;

Index sample() {
    Index idx;
    idx.data_bytes = 0;
    const char* names[] = {"model.layers.0.mlp.experts.17.down_proj.weight",
                          "model.layers.0.self_attn.q_a_proj.weight",
                          "model.mtp.0.embed_tokens.weight"};
    for (size_t i = 0; i < 3; ++i) {
        IndexEntry e;
        e.name = names[i];
        e.rows = 128u * (i + 1u);
        e.cols = 64u;
        e.offset = idx.data_bytes;
        e.bytes = 4096u * (i + 1u);
        e.converted = i < 2;
        e.format = e.converted ? 4u : kIndexVerbatimFormat;
        e.disk_type = e.converted ? 0xFFFFFFFFu : 30u;
        e.group = e.converted ? 128u : 0u;
        e.drafter = i == 2;
        idx.data_bytes += e.bytes;
        idx.entries.push_back(std::move(e));
    }
    return idx;
}

std::string make_dir() {
    char tmpl[] = "/tmp/vj_index_test_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    return d ? std::string(d) : std::string();
}

size_t file_size(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return 0;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fclose(f);
    return n > 0 ? static_cast<size_t>(n) : 0;
}

void truncate_file(const std::string& path, size_t keep) {
    std::vector<uint8_t> b(keep);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return;
    const size_t got = std::fread(b.data(), 1, keep, f);
    std::fclose(f);
    b.resize(got);
    f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
}

void test_round_trip(const std::string& dir) {
    const Index src = sample();
    std::string err;
    check(src.save(dir, &err), ("save: " + err).c_str());
    check(file_size(dir + "/" + kIndexFile) > 16, "the index file holds its header and entries");

    Index back;
    check(back.load(dir, &err), ("load: " + err).c_str());
    check(back.entries.size() == src.entries.size(), "every entry survives the round trip");
    check(back.data_bytes == src.data_bytes, "the payload size survives the round trip");
    for (size_t i = 0; i < src.entries.size() && i < back.entries.size(); ++i) {
        const IndexEntry& a = src.entries[i];
        const IndexEntry& b = back.entries[i];
        check(a.name == b.name && a.offset == b.offset && a.bytes == b.bytes && a.rows == b.rows &&
                  a.cols == b.cols && a.group == b.group && a.format == b.format && a.disk_type == b.disk_type &&
                  a.drafter == b.drafter && a.converted == b.converted,
              "an entry comes back field for field");
        const IndexEntry* f = back.find(a.name);
        check(f != nullptr && f->offset == a.offset && f->bytes == a.bytes, "the name lookup resolves the entry");
    }
    check(back.find("model.layers.0.mlp.experts.18.down_proj.weight") == nullptr, "an absent name resolves to null");
    check(back.index_of(src.entries[1].name) == 1, "index_of returns the payload position");
}

void test_offset_beyond_payload_is_refused(const std::string& dir) {
    Index bad;
    bad.data_bytes = 100;
    IndexEntry e;
    e.name = "x";
    e.offset = 80;
    e.bytes = 40;  // 80 + 40 > 100
    e.rows = 1;
    e.cols = 1;
    bad.entries.push_back(e);
    std::string err;
    check(bad.save(dir, &err), "an inconsistent index still writes (the writer is not the gate)");
    Index back;
    check(!back.load(dir, &err), "an entry past the payload is refused on load");
}

void test_truncated_is_refused(const std::string& dir) {
    const Index src = sample();
    std::string err;
    check(src.save(dir, &err), "save for the truncation case");
    const std::string path = dir + "/" + kIndexFile;
    const size_t full = file_size(path);
    truncate_file(path, full / 2);
    Index back;
    check(!back.load(dir, &err), "a truncated index is refused");

    // A file that carries the magic but no entries must still be rejected, not silently accepted as empty.
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f) {
        std::fwrite("VJIDX001", 1, 8, f);
        std::fclose(f);
    }
    check(!back.load(dir, &err), "a header without its body is refused");
}

void test_missing_is_refused(const std::string& empty_dir) {
    Index idx;
    std::string err;
    check(!idx.load(empty_dir, &err), "a directory without a pack.idx is refused");
    check(!err.empty(), "the refusal explains itself");
}

}  // namespace

int main() {
    const std::string dir = make_dir();
    const std::string empty = make_dir();
    if (dir.empty() || empty.empty()) {
        std::fprintf(stderr, "FAIL cannot create a scratch directory\n");
        return 1;
    }
    test_round_trip(dir);
    test_offset_beyond_payload_is_refused(dir);
    test_truncated_is_refused(dir);
    test_missing_is_refused(empty);

    ::unlink((dir + "/" + kIndexFile).c_str());
    ::rmdir(dir.c_str());
    ::rmdir(empty.c_str());
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("payload index: round trip, lookup and refusals hold\n");
    return 0;
}
