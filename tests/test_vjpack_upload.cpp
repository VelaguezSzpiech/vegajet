// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/vjpack_upload.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace vp = vegajet::pack;
namespace vb = vegajet::bundle;
namespace fs = std::filesystem;

constexpr uint64_t kAlign2M = vp::kBlobAlignmentBytes;

class MockUploadSink final : public vp::DeviceUploadSink {
public:
    std::map<uint32_t, std::vector<uint8_t>> rank_buffers;
    std::vector<uint32_t> alloc_calls;
    std::vector<uint32_t> free_calls;
    uint64_t max_copy_chunk_seen = 0;
    uint64_t copy_call_count = 0;
    std::optional<uint32_t> fail_alloc_rank;
    std::optional<uint64_t> fail_copy_at_call;

    bool alloc_rank_buffer(uint32_t rank, uint64_t bytes) override {
        alloc_calls.push_back(rank);
        if (fail_alloc_rank.has_value() && *fail_alloc_rank == rank) {
            return false;
        }
        rank_buffers[rank].assign(size_t(bytes), 0);
        return true;
    }

    bool copy_chunk(uint32_t rank, uint64_t dst_offset, const void* src_ptr, uint64_t bytes) override {
        ++copy_call_count;
        if (fail_copy_at_call.has_value() && copy_call_count == *fail_copy_at_call) {
            return false;
        }
        auto it = rank_buffers.find(rank);
        VJ_CHECK(it != rank_buffers.end());
        VJ_CHECK(dst_offset <= it->second.size());
        VJ_CHECK(bytes <= it->second.size() - dst_offset);
        max_copy_chunk_seen = std::max(max_copy_chunk_seen, bytes);
        if (bytes > 0) {
            std::memcpy(it->second.data() + dst_offset, src_ptr, size_t(bytes));
        }
        return true;
    }

    void free_rank_buffer(uint32_t rank) override {
        free_calls.push_back(rank);
        rank_buffers.erase(rank);
    }
};

void put_le(std::vector<uint8_t>& out, uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        out.push_back(uint8_t((v >> (8u * i)) & 0xffu));
    }
}

std::string sha256_hex(const uint8_t* data, size_t n) {
    return vb::to_hex(vb::sha256(data, n));
}

std::string sha256_str(const std::string& s) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

struct TestTensorDesc {
    std::string name;
    uint64_t offset;
    uint64_t bytes;
    uint64_t alignment;
};

struct TestRankBlob {
    std::string card_digest;
    std::string isa;
    std::vector<uint8_t> payload;
    std::vector<TestTensorDesc> tensors;
};

uint64_t align_up(uint64_t n, uint64_t align) {
    return (n + align - 1) / align * align;
}

std::vector<uint8_t> build_vjpack_v2(const std::vector<TestRankBlob>& ranks,
                                     const std::string& placement_json = "{}", uint32_t format = 3) {
    constexpr size_t kHeaderSize = 24;
    constexpr size_t kMaxManifestReserve = 4ull << 20;
    uint64_t offset = align_up(kHeaderSize + kMaxManifestReserve, kAlign2M);

    std::string manifest = "{\"model_hash\":" + vegajet::json::quote(sha256_str("synthetic-model")) +
                           ",\"hardware_hash\":" + vegajet::json::quote(sha256_str("synthetic-hw")) +
                           ",\"plan_json\":\"{\\\"estimated\\\":true}\"" +
                           ",\"placement_json\":" + vegajet::json::quote(placement_json) +
                           ",\"ranks\":[";

    std::vector<uint64_t> rank_offsets;
    for (size_t r = 0; r < ranks.size(); ++r) {
        const auto& rb = ranks[r];
        rank_offsets.push_back(offset);
        if (r > 0) manifest += ',';
        manifest += "{\"card_digest\":" + vegajet::json::quote(rb.card_digest) +
                    ",\"isa\":" + vegajet::json::quote(rb.isa) +
                    ",\"offset\":" + std::to_string(offset) +
                    ",\"bytes\":" + std::to_string(rb.payload.size()) +
                    ",\"sha256\":" + vegajet::json::quote(sha256_hex(rb.payload.data(), rb.payload.size()));
        if (!rb.tensors.empty()) {
            manifest += ",\"tensors\":[";
            for (size_t ti = 0; ti < rb.tensors.size(); ++ti) {
                const auto& t = rb.tensors[ti];
                if (ti > 0) manifest += ',';
                manifest += "{\"name\":" + vegajet::json::quote(t.name) +
                            ",\"offset\":" + std::to_string(t.offset) +
                            ",\"bytes\":" + std::to_string(t.bytes) +
                            ",\"alignment\":" + std::to_string(t.alignment) + '}';
            }
            manifest += ']';
        }
        manifest += '}';
        offset = align_up(offset + rb.payload.size(), kAlign2M);
    }
    manifest += "]}";

    std::vector<uint8_t> out;
    const char magic[] = "VJPACK\r\n";
    out.insert(out.end(), magic, magic + 8);
    put_le(out, format, 4);             // pack format (3 = segments; 2 = the pre-VJ-201-trunk layout, stale)
    put_le(out, 20001, 4);              // kPlannerVersion = 20001
    put_le(out, manifest.size(), 8);    // manifest_len
    out.insert(out.end(), manifest.begin(), manifest.end());

    for (size_t r = 0; r < ranks.size(); ++r) {
        out.resize(size_t(rank_offsets[r]), 0);
        out.insert(out.end(), ranks[r].payload.begin(), ranks[r].payload.end());
    }

    const auto checksum = vb::sha256(out.data(), out.size());
    out.insert(out.end(), checksum.begin(), checksum.end());
    return out;
}

void save_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    VJ_CHECK(f.is_open());
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    VJ_CHECK(f.good());
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = uint8_t((i * 131u + seed * 17u + (i >> 8)) & 0xffu);
    }
    return out;
}

} // namespace

int main() {
    const fs::path dir = fs::current_path() / ("vjpack-upload-test-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    VJ_CHECK(fs::create_directory(dir));

    // 2 ranks with multi-chunk payloads (> 4 KiB staging chunk size used below) and aligned tensors.
    std::vector<TestRankBlob> ranks;
    {
        TestRankBlob r0;
        r0.card_digest = sha256_str("rank-0");
        r0.isa = "gfx906";
        r0.payload = make_pattern(160 * 1024 + 123, 1);
        r0.tensors = {
            {"blk.0.attn_q.weight", 0, 64 * 1024, 256},
            {"blk.0.attn_k.weight", 64 * 1024, 96 * 1024 + 123, 256},
        };
        ranks.push_back(std::move(r0));

        TestRankBlob r1;
        r1.card_digest = sha256_str("rank-1");
        r1.isa = "gfx906";
        r1.payload = make_pattern(240 * 1024 + 77, 2);
        r1.tensors = {
            {"blk.0.ffn_gate.weight", 0, 128 * 1024, 256},
            {"blk.0.ffn_up.weight", 128 * 1024, 64 * 1024, 256},
            {"blk.0.ffn_down.weight", 192 * 1024, 48 * 1024 + 77, 256},
        };
        ranks.push_back(std::move(r1));
    }

    const std::vector<uint8_t> valid_pack = build_vjpack_v2(ranks);
    const fs::path pack_path = dir / "valid.vjpack";
    save_bytes(pack_path, valid_pack);

    // 0. A format-2 pack (written before the trunk coverage) is refused by name, never half-read.
    {
        const fs::path old_path = dir / "format2.vjpack";
        save_bytes(old_path, build_vjpack_v2(ranks, "{}", 2));
        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(old_path.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(rep.error.find("Unsupported .vjpack version: 2") != std::string::npos);
        VJ_CHECK(rep.error.find("rewrite the pack with vj_pack_write") != std::string::npos);
    }

    // 1. Streaming upload of a valid .vjpack (format 3) with bounded chunk size smaller than tensor size.
    {
        MockUploadSink sink;
        vp::UploadConfig cfg;
        cfg.staging_chunk_bytes = 4096; // 4 KiB < smallest tensor (48 KiB)
        cfg.verify_sha256 = true;
        const vp::UploadReport rep = vp::upload_vjpack(pack_path.string(), sink, cfg);
        VJ_CHECK(rep.ok());
        VJ_CHECK(rep.sha256_verified);
        VJ_CHECK(rep.ranks_populated == 2);
        VJ_CHECK(rep.tensors_uploaded == 5);
        VJ_CHECK(rep.bytes_uploaded == ranks[0].payload.size() + ranks[1].payload.size());
        VJ_CHECK(rep.elapsed_ms >= 0.0);
        VJ_CHECK(sink.max_copy_chunk_seen > 0 && sink.max_copy_chunk_seen <= 4096);
        VJ_CHECK(sink.copy_call_count > 10);
        VJ_CHECK(sink.free_calls.empty());
        VJ_CHECK(sink.rank_buffers.size() == 2);
        VJ_CHECK(sink.rank_buffers.at(0) == ranks[0].payload);
        VJ_CHECK(sink.rank_buffers.at(1) == ranks[1].payload);
    }

    // 2. Rank filtering: upload only rank 1, ensure rank 0 is never allocated/copied.
    {
        MockUploadSink sink;
        vp::UploadConfig cfg;
        cfg.rank_filter = 1;
        cfg.staging_chunk_bytes = 16384;
        const vp::UploadReport rep = vp::upload_vjpack(pack_path.string(), sink, cfg);
        VJ_CHECK(rep.ok());
        VJ_CHECK(rep.sha256_verified);
        VJ_CHECK(rep.ranks_populated == 1);
        VJ_CHECK(rep.tensors_uploaded == 3);
        VJ_CHECK(rep.bytes_uploaded == ranks[1].payload.size());
        VJ_CHECK(sink.alloc_calls == std::vector<uint32_t>{1});
        VJ_CHECK(sink.rank_buffers.count(0) == 0);
        VJ_CHECK(sink.rank_buffers.at(1) == ranks[1].payload);
        VJ_CHECK(sink.max_copy_chunk_seen <= 16384);
    }

    // 3. Corrupted payload on rank 1 -> fail-closed + full rollback of rank 0 and rank 1.
    {
        std::vector<uint8_t> corrupt = valid_pack;
        // Corrupt a byte inside rank 1's payload (near the end before trailing checksum).
        corrupt[corrupt.size() - 32 - 17] ^= 0x5au;
        const fs::path corrupt_path = dir / "corrupt_payload.vjpack";
        save_bytes(corrupt_path, corrupt);

        MockUploadSink sink;
        vp::UploadConfig cfg;
        cfg.staging_chunk_bytes = 8192;
        const vp::UploadReport rep = vp::upload_vjpack(corrupt_path.string(), sink, cfg);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(!rep.sha256_verified);
        VJ_CHECK(rep.bytes_uploaded == 0);
        VJ_CHECK(rep.ranks_populated == 0);
        VJ_CHECK(rep.tensors_uploaded == 0);
        VJ_CHECK(sink.rank_buffers.empty());
        VJ_CHECK(std::find(sink.free_calls.begin(), sink.free_calls.end(), 0u) != sink.free_calls.end());
        VJ_CHECK(std::find(sink.free_calls.begin(), sink.free_calls.end(), 1u) != sink.free_calls.end());

        // When verify_sha256 is explicitly false, payload checksum mismatch is not checked.
        MockUploadSink unchecked_sink;
        cfg.verify_sha256 = false;
        const vp::UploadReport unchecked_rep = vp::upload_vjpack(corrupt_path.string(), unchecked_sink, cfg);
        VJ_CHECK(unchecked_rep.ok());
        VJ_CHECK(!unchecked_rep.sha256_verified);
        VJ_CHECK(unchecked_sink.rank_buffers.size() == 2);
    }

    // 4. Corrupted trailing whole-file checksum (with valid per-rank payloads) -> rollback!
    {
        std::vector<uint8_t> bad_tail = valid_pack;
        bad_tail[bad_tail.size() - 1] ^= 0x01u;
        const fs::path bad_tail_path = dir / "bad_tail.vjpack";
        save_bytes(bad_tail_path, bad_tail);

        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(bad_tail_path.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(!rep.sha256_verified);
        VJ_CHECK(sink.rank_buffers.empty());
        VJ_CHECK(sink.free_calls.size() == 2);
    }

    // 5. Truncated file -> fail-closed before allocation.
    {
        std::vector<uint8_t> truncated(valid_pack.begin(), valid_pack.end() - 10);
        const fs::path trunc_path = dir / "truncated.vjpack";
        save_bytes(trunc_path, truncated);

        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(trunc_path.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(sink.alloc_calls.empty());
        VJ_CHECK(sink.rank_buffers.empty());
    }

    // 6. Sink alloc failure on rank 1 -> rollback rank 0.
    {
        MockUploadSink sink;
        sink.fail_alloc_rank = 1;
        const vp::UploadReport rep = vp::upload_vjpack(pack_path.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(sink.rank_buffers.empty());
        VJ_CHECK(sink.free_calls == std::vector<uint32_t>{0});
    }

    // 7. Sink copy_chunk failure mid-stream -> rollback all allocated ranks.
    {
        MockUploadSink sink;
        sink.fail_copy_at_call = 5;
        vp::UploadConfig cfg;
        cfg.staging_chunk_bytes = 32768;
        const vp::UploadReport rep = vp::upload_vjpack(pack_path.string(), sink, cfg);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(sink.rank_buffers.empty());
        VJ_CHECK(!sink.free_calls.empty());
    }

    // 8. Unaligned tensor offset in manifest -> fail-closed before allocation.
    {
        std::vector<TestRankBlob> bad_align_ranks = {ranks[0]};
        bad_align_ranks[0].tensors[1].offset += 1; // breaks 256-byte alignment & causes overlap/bounds
        const fs::path bad_align_path = dir / "unaligned_tensor.vjpack";
        save_bytes(bad_align_path, build_vjpack_v2(bad_align_ranks));

        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(bad_align_path.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(sink.alloc_calls.empty());
    }

    // 9. Invalid config & symlink rejection -> fail-closed before allocation.
    {
        MockUploadSink sink;
        vp::UploadConfig bad_cfg;
        bad_cfg.staging_chunk_bytes = 0;
        VJ_CHECK(!vp::upload_vjpack(pack_path.string(), sink, bad_cfg).ok());
        bad_cfg.staging_chunk_bytes = 4096;
        bad_cfg.rank_filter = 99;
        VJ_CHECK(!vp::upload_vjpack(pack_path.string(), sink, bad_cfg).ok());

        const fs::path link_path = dir / "link.vjpack";
        fs::create_symlink(pack_path, link_path);
        VJ_CHECK(!vp::upload_vjpack(link_path.string(), sink).ok());
        VJ_CHECK(sink.alloc_calls.empty());
    }

    // 10. Unaligned rank blob offset crafted cleanly with matching payload & checksum -> fail-closed.
    {
        // Build a 1-rank file with rank offset shifted by +4096 (not 2 MiB aligned).
        const auto& rb = ranks[0];
        const uint64_t bad_offset = align_up(24 + (4ull << 20), kAlign2M) + 4096;
        const std::string manifest =
            "{\"model_hash\":" + vegajet::json::quote(sha256_str("m")) +
            ",\"hardware_hash\":" + vegajet::json::quote(sha256_str("h")) +
            ",\"plan_json\":\"{}\",\"placement_json\":\"{}\",\"ranks\":[{\"card_digest\":" +
            vegajet::json::quote(rb.card_digest) + ",\"isa\":\"gfx906\",\"offset\":" +
            std::to_string(bad_offset) + ",\"bytes\":" + std::to_string(rb.payload.size()) +
            ",\"sha256\":" + vegajet::json::quote(sha256_hex(rb.payload.data(), rb.payload.size())) + "}]}";
        std::vector<uint8_t> raw;
        const char magic[] = "VJPACK\r\n";
        raw.insert(raw.end(), magic, magic + 8);
        put_le(raw, 2, 4);
        put_le(raw, 20001, 4);
        put_le(raw, manifest.size(), 8);
        raw.insert(raw.end(), manifest.begin(), manifest.end());
        raw.resize(size_t(bad_offset), 0);
        raw.insert(raw.end(), rb.payload.begin(), rb.payload.end());
        const auto csum = vb::sha256(raw.data(), raw.size());
        raw.insert(raw.end(), csum.begin(), csum.end());

        const fs::path bad_rank_align = dir / "bad_rank_align.vjpack";
        save_bytes(bad_rank_align, raw);
        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(bad_rank_align.string(), sink);
        VJ_CHECK(!rep.ok());
        VJ_CHECK(sink.alloc_calls.empty());
    }

    // 11. placement_json with slices (including rank -1 host expert slice) counts per-rank tensors cleanly.
    {
        std::vector<TestRankBlob> plain_ranks = ranks;
        plain_ranks[0].tensors.clear();
        plain_ranks[1].tensors.clear();
        const std::string placement =
            "{\"schema\":1,\"slices\":[{\"rank\":0},{\"rank\":0},{\"rank\":1},{\"rank\":-1}]}";
        const fs::path placed_path = dir / "placed.vjpack";
        save_bytes(placed_path, build_vjpack_v2(plain_ranks, placement));

        MockUploadSink sink;
        const vp::UploadReport rep = vp::upload_vjpack(placed_path.string(), sink);
        VJ_CHECK(rep.ok());
        VJ_CHECK(rep.ranks_populated == 2);
        VJ_CHECK(rep.tensors_uploaded == 3); // 2 on rank 0 + 1 on rank 1 (host rank -1 excluded)

        MockUploadSink sink_r0;
        vp::UploadConfig cfg_r0;
        cfg_r0.rank_filter = 0;
        const vp::UploadReport rep_r0 = vp::upload_vjpack(placed_path.string(), sink_r0, cfg_r0);
        VJ_CHECK(rep_r0.ok());
        VJ_CHECK(rep_r0.ranks_populated == 1);
        VJ_CHECK(rep_r0.tensors_uploaded == 2);
    }

    fs::remove_all(dir);
    std::puts("vjpack_upload: streaming, sha256, rollback, rank_filter, bounded chunk, and alignment tests passed");
    return 0;
}
