// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/vjpack_upload.hpp"
#include "core/autopack/cache.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/fast_load.hpp"
#include "core/hw_profile.hpp"
#include "core/json_lite.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace vegajet::pack {
namespace {

constexpr char kMagic[] = "VJPACK\r\n";
constexpr size_t kHeaderBytes = 24;
constexpr size_t kChecksumBytes = bundle::kSha256Bytes;
constexpr size_t kMaxManifestBytes = 4ull << 20;
constexpr uint64_t kMaxExactJsonInt = 9007199254740991ull; // 2^53 - 1
constexpr char kEmptySha256Hex[] = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

static_assert(cache::kAlignment == kBlobAlignmentBytes, "pack blob alignment must match cache alignment");

struct Fd {
    int n = -1;
    ~Fd() {
        if (n >= 0) ::close(n);
    }
};

bool is_power_of_two(uint64_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

bool is_hex64(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

uint64_t get_le(const uint8_t* p, unsigned width) {
    uint64_t v = 0;
    for (unsigned i = 0; i < width; ++i) {
        v |= uint64_t(p[i]) << (8u * i);
    }
    return v;
}

bool bounded_json(std::string_view text, json::Value& out) {
    unsigned depth = 0;
    bool quoted = false;
    bool escaped = false;
    for (char c : text) {
        if (quoted) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                quoted = false;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == '{' || c == '[') {
            if (++depth > 64) return false;
        } else if (c == '}' || c == ']') {
            if (!depth) return false;
            --depth;
        }
    }
    return !depth && !quoted && json::parse(text, out);
}

bool parse_str(const json::Value& v, const char* name, std::string& out, std::string& err) {
    const auto* p = v.get(name);
    if (!p || p->type != json::Value::Type::String) {
        err = std::string("Invalid or missing string manifest field: ") + name;
        return false;
    }
    out = p->str;
    return true;
}

bool parse_u64(const json::Value& v, const char* name, uint64_t& out, std::string& err) {
    const auto* p = v.get(name);
    if (!p || p->type != json::Value::Type::Number) {
        err = std::string("Invalid or missing numeric manifest field: ") + name;
        return false;
    }
    const double n = p->num;
    if (!std::isfinite(n) || n < 0.0 || n > double(kMaxExactJsonInt) || std::floor(n) != n) {
        err = std::string("Out-of-range or non-integer manifest field: ") + name;
        return false;
    }
    out = uint64_t(n);
    return true;
}

bool read_exact(int fd, uint8_t* dst, size_t n, uint64_t offset, std::string& err) {
    while (n > 0) {
        if (offset > uint64_t(std::numeric_limits<off_t>::max())) {
            err = "File offset exceeds off_t range";
            return false;
        }
        const ssize_t got = ::pread(fd, dst, n, off_t(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) {
            err = std::string("I/O error reading pack file: ") + std::strerror(errno);
            return false;
        }
        if (got == 0) {
            err = "Unexpected EOF / truncated pack file";
            return false;
        }
        dst += got;
        n -= size_t(got);
        offset += uint64_t(got);
    }
    return true;
}

bool stream_gap(int fd, uint64_t from, uint64_t to, std::vector<uint8_t>& staging,
                bundle::Sha256* file_sha, std::string& err) {
    if (!file_sha) return true;
    uint64_t pos = from;
    while (pos < to) {
        const size_t chunk = size_t(std::min<uint64_t>(staging.size(), to - pos));
        if (!read_exact(fd, staging.data(), chunk, pos, err)) return false;
        file_sha->update(staging.data(), chunk);
        pos += chunk;
    }
    return true;
}

struct RankExtent {
    std::string card_digest;
    std::string isa;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    std::string sha256;
    uint64_t tensor_count = 0;
    // Native weight groups (PackGroupV2). Present when the writer shipped pre-packed planes; every entry
    // must be self-consistent (strides x rows == bytes, 256-byte aligned, inside the rank payload).
    std::vector<NativeGroup> native;
};

bool parse_cols_list(const json::Value& tv, std::vector<uint32_t>& out, std::string& err) {
    const auto* c = tv.get("cols_list");
    if (!c) return true;
    if (!c->is_array()) {
        err = "Invalid cols_list in tensor entry";
        return false;
    }
    uint64_t prev = 0;
    bool first = true;
    for (const auto& x : c->arr) {
        if (!x.is_number() || !std::isfinite(x.num) || x.num < 0.0 || std::floor(x.num) != x.num ||
            x.num > double(UINT32_MAX)) {
            err = "Invalid cols_list element in tensor entry";
            return false;
        }
        const uint64_t v = uint64_t(x.num);
        if (!first && v <= prev) {
            err = "cols_list must be strictly ascending";
            return false;
        }
        first = false;
        prev = v;
        out.push_back(uint32_t(v));
    }
    return true;
}

// One rank's native weight groups: offsets relative to the rank payload, 256-byte aligned, ascending and
// non-overlapping. Each group's own digest is checked while it is copied; sizes must match the native
// row strides so a copy can never overrun the staging buffer.
bool parse_native_groups(const json::Value& tv, uint64_t rank_bytes, std::vector<NativeGroup>& out,
                         std::string& err) {
    NativeGroup g;
    uint64_t u64[3] = {}; // expert/layer/source_type are uint32 fields: parse wide, range-check below.
    if (!parse_str(tv, "kind", g.kind, err) || !parse_str(tv, "tensor", g.tensor, err) ||
        !parse_str(tv, "sha256", g.sha256, err) || !parse_u64(tv, "offset", g.offset, err) ||
        !parse_u64(tv, "bytes", g.bytes, err) || !parse_u64(tv, "first", g.first, err) ||
        !parse_u64(tv, "rows", g.rows, err) || !parse_u64(tv, "cb", g.cb, err) ||
        !parse_u64(tv, "cols", g.cols, err) || !parse_u64(tv, "qs_stride", g.qs_stride, err) ||
        !parse_u64(tv, "dm_stride", g.dm_stride, err) || !parse_u64(tv, "expert_bytes", g.expert_bytes, err) ||
        !parse_u64(tv, "expert", u64[0], err) || !parse_u64(tv, "layer", u64[1], err) ||
        !parse_u64(tv, "source_type", u64[2], err)) {
        return false;
    }
    NativePlane plane;
    // A fused group (several upload segments joined in the runner's call order) is a VJ_Q4_A8 plane: the parser
    // only needs its class, and the hook reads its segments from the manifest.
    if (g.kind == "fused") g.kind = "q4a8";
    if (!parse_native_plane(g.kind, plane)) {
        err = "Unknown native plane kind: " + g.kind;
        return false;
    }
    if (u64[0] > UINT32_MAX || u64[1] > UINT32_MAX || u64[2] > UINT32_MAX) {
        err = "Native group field exceeds uint32";
        return false;
    }
    g.expert = uint32_t(u64[0]);
    g.layer = uint32_t(u64[1]);
    g.source_type = uint32_t(u64[2]);
    if (!is_hex64(g.sha256)) {
        err = "Invalid native group sha256";
        return false;
    }
    if (!parse_cols_list(tv, g.cols_list, err)) return false;
    const uint64_t ncols = g.cols_list.empty() ? g.cols : g.cols_list.size();
    uint64_t expect = 0;
    switch (plane) {
        case NativePlane::Q4A8:
        case NativePlane::Q8: expect = g.rows * (g.qs_stride + g.dm_stride); break;
        case NativePlane::Iq: expect = g.rows * g.qs_stride; break;
        case NativePlane::Source: expect = g.rows * g.qs_stride; break;
    }
    if (!g.rows || !g.cols || !ncols || g.bytes != expect) {
        err = "Native group size disagrees with its row strides: " + g.tensor;
        return false;
    }
    if (g.offset % kTensorAlignmentBytes != 0) {
        err = "Unaligned native group offset (must align to 256 B)";
        return false;
    }
    if (g.offset > rank_bytes || g.bytes > rank_bytes - g.offset) {
        err = "Native group outside the rank payload";
        return false;
    }
    out.push_back(std::move(g));
    return true;
}

struct RollbackGuard {
    DeviceUploadSink& sink;
    std::vector<uint32_t> allocated;
    std::mutex mu;
    bool committed = false;

    RollbackGuard(DeviceUploadSink& s, std::vector<uint32_t> a, bool c) : sink(s), allocated(std::move(a)), committed(c) {}
    void add(uint32_t rank) {
        const std::lock_guard<std::mutex> g(mu);
        allocated.push_back(rank);
    }

    ~RollbackGuard() {
        if (committed) return;
        for (auto it = allocated.rbegin(); it != allocated.rend(); ++it) {
            try {
                sink.free_rank_buffer(*it);
            } catch (...) {
                // Best-effort cleanup during rollback; never throw from destructor.
            }
        }
    }
};

} // namespace

UploadReport upload_vjpack(const std::string& pack_path, DeviceUploadSink& sink,
                           const UploadConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    UploadReport report;
    auto fail = [&](const std::string& msg) -> UploadReport {
        report.tensors_uploaded = 0;
        report.bytes_uploaded = 0;
        report.ranks_populated = 0;
        report.sha256_verified = false;
        report.gb_per_sec = 0.0;
        report.threads_used = 1;
        report.peak_staging_bytes = 0;
        report.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        report.error = msg;
        return report;
    };

    if (pack_path.empty()) return fail("Pack path is empty");
    if (cfg.staging_chunk_bytes == 0) return fail("staging_chunk_bytes must be positive");
    if (!is_power_of_two(cfg.tensor_alignment_bytes)) {
        return fail("tensor_alignment_bytes must be a power of two");
    }

    Fd fd{::open(pack_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    if (fd.n < 0) {
        return fail(std::string("Cannot open pack file: ") + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(fd.n, &st) != 0) {
        return fail(std::string("Cannot stat pack file: ") + std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        return fail("Pack path is not a regular file");
    }
    if (st.st_size < off_t(kHeaderBytes + kChecksumBytes)) {
        return fail("Truncated pack file: smaller than header + checksum");
    }
    const uint64_t file_size = uint64_t(st.st_size);
    const uint64_t end = file_size - kChecksumBytes;

    std::string err;
    uint8_t header[kHeaderBytes]{};
    if (!read_exact(fd.n, header, kHeaderBytes, 0, err)) {
        return fail(err);
    }
    if (std::memcmp(header, kMagic, 8) != 0) {
        return fail("Invalid .vjpack magic");
    }
    const uint64_t version = get_le(header + 8, 4);
    const uint64_t planner_version = get_le(header + 12, 4);
    if (version != 3) {
        return fail("Unsupported .vjpack version: " + std::to_string(version) +
                    " (this build reads format 3; rewrite the pack with vj_pack_write)");
    }
    if (planner_version != cache::kPlannerVersion) {
        return fail("Planner version mismatch: " + std::to_string(planner_version));
    }
    const uint64_t manifest_len = get_le(header + 16, 8);
    if (manifest_len == 0 || manifest_len > kMaxManifestBytes || manifest_len > end - kHeaderBytes) {
        return fail("Invalid .vjpack manifest length");
    }

    std::string manifest_raw(size_t(manifest_len), '\0');
    if (!read_exact(fd.n, reinterpret_cast<uint8_t*>(manifest_raw.data()), size_t(manifest_len),
                    kHeaderBytes, err)) {
        return fail(err);
    }

    json::Value manifest;
    if (!bounded_json(manifest_raw, manifest) || !manifest.is_object()) {
        return fail("Invalid manifest JSON");
    }

    std::string model_hash, hardware_hash, plan_str, placement_str;
    if (!parse_str(manifest, "model_hash", model_hash, err) ||
        !parse_str(manifest, "hardware_hash", hardware_hash, err) ||
        !parse_str(manifest, "plan_json", plan_str, err) ||
        !parse_str(manifest, "placement_json", placement_str, err)) {
        return fail(err);
    }
    if (!is_hex64(model_hash) || !is_hex64(hardware_hash)) {
        return fail("Invalid model_hash or hardware_hash in manifest");
    }
    json::Value plan_json, placement_json;
    if (plan_str.size() > kMaxManifestBytes || !bounded_json(plan_str, plan_json) || !plan_json.is_object()) {
        return fail("Invalid plan_json in manifest");
    }
    if (placement_str.size() > kMaxManifestBytes || !bounded_json(placement_str, placement_json) ||
        !placement_json.is_object()) {
        return fail("Invalid placement_json in manifest");
    }

    const auto* ranks_val = manifest.get("ranks");
    if (!ranks_val || !ranks_val->is_array() || ranks_val->arr.empty() ||
        ranks_val->arr.size() > hw::kMaxGpus) {
        return fail("Invalid or out-of-range manifest ranks array");
    }
    const size_t num_ranks = ranks_val->arr.size();

    // Optional placement slice counts per rank (if placement_json carries a "slices" array).
    std::vector<uint64_t> slice_counts(num_ranks, 0);
    bool has_slices = false;
    if (const auto* slices_val = placement_json.get("slices")) {
        if (!slices_val->is_array()) {
            return fail("Invalid placement_json slices array");
        }
        has_slices = true;
        for (const auto& s : slices_val->arr) {
            if (!s.is_object()) return fail("Invalid slice entry in placement_json");
            const auto* r_val = s.get("rank");
            if (!r_val || !r_val->is_number() || !std::isfinite(r_val->num) ||
                std::floor(r_val->num) != r_val->num) {
                return fail("Invalid slice rank in placement_json");
            }
            if (r_val->num == -1.0) continue; // host/cut expert slice
            if (r_val->num < 0.0 || r_val->num >= double(num_ranks)) {
                return fail("Slice rank out of range in placement_json");
            }
            ++slice_counts[size_t(r_val->num)];
        }
    }

    std::vector<RankExtent> ranks;
    ranks.reserve(num_ranks);
    uint64_t previous_end = kHeaderBytes + manifest_len;
    for (size_t r = 0; r < num_ranks; ++r) {
        const auto& rv = ranks_val->arr[r];
        if (!rv.is_object()) return fail("Manifest rank entry is not an object");
        RankExtent ext;
        if (!parse_str(rv, "card_digest", ext.card_digest, err) ||
            !parse_str(rv, "isa", ext.isa, err) ||
            !parse_u64(rv, "offset", ext.offset, err) ||
            !parse_u64(rv, "bytes", ext.bytes, err) ||
            !parse_str(rv, "sha256", ext.sha256, err)) {
            return fail(err);
        }
        if (!is_hex64(ext.card_digest) || ext.isa.empty() || ext.isa.size() > 64 || !is_hex64(ext.sha256)) {
            return fail("Invalid rank identity or sha256 digest");
        }
        if (ext.bytes == 0 && placement_str == "{}") {
            return fail("Empty rank blob in non-placement pack");
        }
        if (ext.offset % kBlobAlignmentBytes != 0) {
            return fail("Unaligned rank blob offset (must align to 2 MiB)");
        }
        if (ext.offset < previous_end || ext.offset > end || ext.bytes > end - ext.offset) {
            return fail("Invalid or overlapping rank extent bounds");
        }
        previous_end = ext.offset + ext.bytes;

        // Validate optional per-rank tensor directory if present.
        if (const auto* tensors_val = rv.get("tensors")) {
            if (!tensors_val->is_array()) return fail("Invalid rank tensors array");
            uint64_t prev_t_end = 0;
            for (const auto& tv : tensors_val->arr) {
                if (!tv.is_object()) return fail("Tensor entry is not an object");
                uint64_t t_off = 0, t_bytes = 0;
                if (!parse_u64(tv, "offset", t_off, err) ||
                    !parse_u64(tv, "bytes", t_bytes, err)) {
                    return fail(err);
                }
                uint64_t t_align = cfg.tensor_alignment_bytes;
                if (tv.get("alignment")) {
                    if (!parse_u64(tv, "alignment", t_align, err)) return fail(err);
                    if (!is_power_of_two(t_align)) return fail("Invalid tensor alignment in manifest");
                }
                const uint64_t eff_align = std::max(t_align, cfg.tensor_alignment_bytes);
                if (eff_align > 1 && (t_off % eff_align) != 0) {
                    return fail("Unaligned tensor offset in rank blob");
                }
                if (t_off < prev_t_end || t_off > ext.bytes || t_bytes > ext.bytes - t_off) {
                    return fail("Invalid or overlapping tensor bounds in rank blob");
                }
                prev_t_end = t_off + t_bytes;
                if (tv.get("kind")) {
                    if (!parse_native_groups(tv, ext.bytes, ext.native, err)) return fail(err);
                }
            }
            if (!ext.native.empty()) {
                std::sort(ext.native.begin(), ext.native.end(),
                          [](const NativeGroup& a, const NativeGroup& b) { return a.offset < b.offset; });
                uint64_t prev = 0;
                for (const auto& g : ext.native) {
                    if (g.offset < prev) return fail("Overlapping native groups in rank blob");
                    prev = g.offset + g.bytes;
                }
            }
            ext.tensor_count = tensors_val->arr.size();
        } else if (has_slices && slice_counts[r] > 0) {
            ext.tensor_count = slice_counts[r];
        } else if (ext.bytes > 0) {
            ext.tensor_count = 1;
        }

        ranks.push_back(std::move(ext));
    }
    if (previous_end != end) {
        return fail("Trailing data or payload truncation after last rank");
    }

    if (cfg.rank_filter.has_value() && *cfg.rank_filter >= ranks.size()) {
        return fail("rank_filter out of range");
    }

    RollbackGuard guard{sink, {}, false};

    // Per-rank upload worker; writes into the caller's staging buffer so a parallel worker has its own bounded slice.
    auto upload_rank = [&](uint32_t r, const RankExtent& rank, bundle::Sha256* file_sha,
                           std::vector<uint8_t>& stage, uint64_t* bytes_out, uint64_t* tensors_out,
                           bool* populated_out, std::string& out_err) -> bool {
        *bytes_out = 0;
        *tensors_out = 0;
        *populated_out = false;
        if (rank.bytes == 0) {
            if (cfg.verify_sha256 && rank.sha256 != kEmptySha256Hex) {
                out_err = "Empty rank checksum mismatch on rank " + std::to_string(r);
                return false;
            }
            return true;
        }
        try {
            if (!sink.alloc_rank_buffer(r, rank.bytes)) {
                out_err = "Sink failed to allocate buffer for rank " + std::to_string(r);
                return false;
            }
        } catch (const std::exception& e) {
            out_err = std::string("Sink allocation threw for rank ") + std::to_string(r) + ": " + e.what();
            return false;
        } catch (...) {
            out_err = "Sink allocation threw unknown exception for rank " + std::to_string(r);
            return false;
        }
        guard.add(r);

        bundle::Sha256 rank_sha;
        uint64_t dst_off = 0;
        // Per-group digests cover exactly the groups' bytes; every other byte of the rank payload (padding)
        // is covered by the rank digest only, so both branches below hash each byte once.
        std::vector<bundle::Sha256> group_sha(rank.native.size());
        std::vector<uint64_t> group_seen(rank.native.size(), 0);
        const auto group_at = [&](uint64_t off) -> std::optional<size_t> {
            for (size_t i = 0; i < rank.native.size(); ++i)
                if (off >= rank.native[i].offset && off < rank.native[i].offset + rank.native[i].bytes) return i;
            return std::nullopt;
        };
        const auto write_chunk = [&](uint64_t offset, uint64_t bytes) -> bool {
            try {
                if (!sink.copy_chunk(r, offset, stage.data(), bytes)) {
                    out_err = "Sink failed to copy chunk for rank " + std::to_string(r);
                    return false;
                }
            } catch (const std::exception& e) {
                out_err = std::string("Sink copy_chunk threw for rank ") + std::to_string(r) + ": " + e.what();
                return false;
            } catch (...) {
                out_err = "Sink copy_chunk threw unknown exception for rank " + std::to_string(r);
                return false;
            }
            return true;
        };
        // One contiguous copy per native group (a group never spans a read chunk boundary because it is
        // staged whole), so a pre-packed plane is inserted in place at (payload, offset).
        size_t next_group = 0;
        while (dst_off < rank.bytes) {
            const size_t chunk = size_t(std::min<uint64_t>(stage.size(), rank.bytes - dst_off));
            if (!read_exact(fd.n, stage.data(), chunk, rank.offset + dst_off, out_err)) return false;
            if (cfg.verify_sha256) {
                rank_sha.update(stage.data(), chunk);
                if (file_sha) file_sha->update(stage.data(), chunk);
                uint64_t pos = 0;
                while (pos < chunk) {
                    const uint64_t abs = dst_off + pos;
                    const auto gi = group_at(abs);
                    if (!gi) {
                        // Padding up to the next group.
                        const uint64_t next = next_group < rank.native.size() ? rank.native[next_group].offset
                                                                               : rank.bytes;
                        pos += std::min<uint64_t>(chunk - pos, next - abs);
                        continue;
                    }
                    const auto& g = rank.native[*gi];
                    const uint64_t take = std::min<uint64_t>(chunk - pos, g.offset + g.bytes - abs);
                    group_sha[*gi].update(stage.data() + pos, take);
                    group_seen[*gi] += take;
                    pos += take;
                }
            }
            if (!write_chunk(dst_off, chunk)) return false;
            dst_off += chunk;
        }
        while (next_group < rank.native.size() && rank.native[next_group].offset + rank.native[next_group].bytes <= dst_off)
            ++next_group;
        if (cfg.verify_sha256) {
            for (size_t i = 0; i < rank.native.size(); ++i) {
                if (group_seen[i] != rank.native[i].bytes) {
                    out_err = "Native group not covered by the payload: " + rank.native[i].tensor;
                    return false;
                }
                if (bundle::to_hex(group_sha[i].finish()) != rank.native[i].sha256) {
                    out_err = "Native group SHA-256 mismatch: " + rank.native[i].tensor;
                    return false;
                }
            }
        }
        if (cfg.verify_sha256) {
            const std::string actual_hex = bundle::to_hex(rank_sha.finish());
            if (actual_hex != rank.sha256) {
                out_err = "SHA-256 mismatch on rank " + std::to_string(r);
                return false;
            }
        }
        *bytes_out = rank.bytes;
        *tensors_out = rank.tensor_count;
        *populated_out = true;
        return true;
    };

    const unsigned fast_threads = fastload::env_threads();
    const bool parallel_ranks =
        fast_threads >= 2 && !cfg.rank_filter.has_value() && ranks.size() > 1;

    if (parallel_ranks) {
        const unsigned n_workers = static_cast<unsigned>(std::min<size_t>(fast_threads, ranks.size()));
        uint64_t max_rank_bytes = 1;
        for (const auto& rk : ranks) max_rank_bytes = std::max(max_rank_bytes, rk.bytes);
        const uint64_t chunk_cap = fastload::bounded_staging_bytes(cfg.staging_chunk_bytes, n_workers);
        const size_t worker_stage_bytes =
            static_cast<size_t>(std::max<uint64_t>(1, std::min<uint64_t>(chunk_cap, max_rank_bytes)));
        const uint64_t worker_staging_total = uint64_t(worker_stage_bytes) * n_workers;
        bool parallel_ok = true;
        std::vector<std::unique_ptr<fastload::StagingReservation>> reservations;
        std::vector<std::vector<uint8_t>> worker_bufs;
        {
            reservations.reserve(n_workers);
            for (unsigned i = 0; i < n_workers; ++i) {
                auto res = std::make_unique<fastload::StagingReservation>(worker_stage_bytes);
                if (!res->ok()) {
                    parallel_ok = false;
                    break;
                }
                reservations.push_back(std::move(res));
            }
        }
        if (parallel_ok) {
            worker_bufs.resize(n_workers);
            for (unsigned i = 0; i < n_workers; ++i) worker_bufs[i].resize(worker_stage_bytes);
            struct RankOutcome {
                bool ok = false;
                uint64_t bytes = 0, tensors = 0;
                bool populated = false;
                std::string err;
            };
            std::vector<RankOutcome> outcomes(ranks.size());
            std::atomic<size_t> next_rank{0};
            std::atomic<bool> failed{false};
            auto worker = [&](unsigned wi) {
                std::vector<uint8_t>& stage = worker_bufs[wi];
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) return;
                    const size_t r = next_rank.fetch_add(1, std::memory_order_relaxed);
                    if (r >= ranks.size()) return;
                    RankOutcome out;
                    std::string ew;
                    out.ok = upload_rank(static_cast<uint32_t>(r), ranks[r], nullptr, stage, &out.bytes,
                                         &out.tensors, &out.populated, ew);
                    out.err = std::move(ew);
                    if (!out.ok) failed.store(true, std::memory_order_relaxed);
                    outcomes[r] = std::move(out);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(n_workers - 1);
            for (unsigned t = 1; t < n_workers; ++t) pool.emplace_back(worker, t);
            worker(0);
            for (auto& th : pool) th.join();
            for (const auto& out : outcomes) {
                if (!out.ok) return fail(out.err);
                if (out.populated) {
                    report.bytes_uploaded += out.bytes;
                    report.tensors_uploaded += out.tensors;
                    ++report.ranks_populated;
                }
            }
            report.threads_used = n_workers;
            report.peak_staging_bytes = worker_staging_total;
        }
        reservations.clear();
        worker_bufs.clear();
        if (parallel_ok) {
            if (cfg.verify_sha256) {
                const uint64_t hstage_bytes = fastload::bounded_staging_bytes(
                    std::min<uint64_t>(cfg.staging_chunk_bytes, std::max<uint64_t>(1, end)), 1);
                fastload::StagingReservation hres(hstage_bytes);
                if (!hres.ok()) return fail("Parallel cold-loader host staging exceeds 2 GiB cap");
                std::vector<uint8_t> hs(static_cast<size_t>(hstage_bytes));
                bundle::Sha256 file_sha;
                uint64_t pos = 0;
                while (pos < end) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(hstage_bytes, end - pos));
                    if (!read_exact(fd.n, hs.data(), n, pos, err)) return fail(err);
                    file_sha.update(hs.data(), n);
                    pos += n;
                }
                uint8_t expected_checksum[kChecksumBytes]{};
                if (!read_exact(fd.n, expected_checksum, kChecksumBytes, end, err)) return fail(err);
                const auto actual_checksum = file_sha.finish();
                if (std::memcmp(actual_checksum.data(), expected_checksum, kChecksumBytes) != 0) {
                    return fail("Pack file trailing SHA-256 checksum mismatch");
                }
                report.sha256_verified = true;
                report.peak_staging_bytes = std::max(report.peak_staging_bytes, hstage_bytes);
            }
        } else {
            // Fall back to the deterministic single-threaded path if the 2 GiB staging reservation could not be met.
            const size_t staging_cap = size_t(std::min<uint64_t>(
                cfg.staging_chunk_bytes,
                std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::max<uint64_t>(1, end))));
            std::vector<uint8_t> staging(staging_cap);
            report.threads_used = 1;
            report.peak_staging_bytes = staging_cap;
            bundle::Sha256 file_sha;
            if (cfg.verify_sha256) {
                file_sha.update(header, kHeaderBytes);
                file_sha.update(reinterpret_cast<const uint8_t*>(manifest_raw.data()), manifest_raw.size());
            }
            uint64_t pos = kHeaderBytes + manifest_len;
            for (size_t r = 0; r < ranks.size(); ++r) {
                if (!stream_gap(fd.n, pos, ranks[r].offset, staging,
                                cfg.verify_sha256 ? &file_sha : nullptr, err)) return fail(err);
                uint64_t b = 0, t = 0;
                bool pop = false;
                if (!upload_rank(uint32_t(r), ranks[r], cfg.verify_sha256 ? &file_sha : nullptr, staging,
                                 &b, &t, &pop, err)) return fail(err);
                if (pop) {
                    report.bytes_uploaded += b;
                    report.tensors_uploaded += t;
                    ++report.ranks_populated;
                }
                pos = ranks[r].offset + ranks[r].bytes;
            }
            if (cfg.verify_sha256) {
                uint8_t expected_checksum[kChecksumBytes]{};
                if (!read_exact(fd.n, expected_checksum, kChecksumBytes, end, err)) return fail(err);
                const auto actual_checksum = file_sha.finish();
                if (std::memcmp(actual_checksum.data(), expected_checksum, kChecksumBytes) != 0)
                    return fail("Pack file trailing SHA-256 checksum mismatch");
                report.sha256_verified = true;
            }
        }
    } else if (!cfg.rank_filter.has_value()) {
        // Bound host staging allocation strictly to staging_chunk_bytes (and <= file payload size).
        const size_t staging_cap = size_t(std::min<uint64_t>(
            cfg.staging_chunk_bytes,
            std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::max<uint64_t>(1, end))));
        std::vector<uint8_t> staging(staging_cap);
        report.threads_used = 1;
        report.peak_staging_bytes = staging_cap;
        bundle::Sha256 file_sha;
        if (cfg.verify_sha256) {
            file_sha.update(header, kHeaderBytes);
            file_sha.update(reinterpret_cast<const uint8_t*>(manifest_raw.data()), manifest_raw.size());
        }
        uint64_t pos = kHeaderBytes + manifest_len;
        for (size_t r = 0; r < ranks.size(); ++r) {
            if (!stream_gap(fd.n, pos, ranks[r].offset, staging,
                            cfg.verify_sha256 ? &file_sha : nullptr, err)) return fail(err);
            uint64_t b = 0, t = 0;
            bool pop = false;
            if (!upload_rank(uint32_t(r), ranks[r], cfg.verify_sha256 ? &file_sha : nullptr, staging,
                             &b, &t, &pop, err)) return fail(err);
            if (pop) {
                report.bytes_uploaded += b;
                report.tensors_uploaded += t;
                ++report.ranks_populated;
            }
            pos = ranks[r].offset + ranks[r].bytes;
        }
        if (cfg.verify_sha256) {
            uint8_t expected_checksum[kChecksumBytes]{};
            if (!read_exact(fd.n, expected_checksum, kChecksumBytes, end, err)) return fail(err);
            const auto actual_checksum = file_sha.finish();
            if (std::memcmp(actual_checksum.data(), expected_checksum, kChecksumBytes) != 0) {
                return fail("Pack file trailing SHA-256 checksum mismatch");
            }
            report.sha256_verified = true;
        }
    } else {
        const uint32_t r = *cfg.rank_filter;
        const size_t staging_cap = size_t(std::min<uint64_t>(
            cfg.staging_chunk_bytes,
            std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::max<uint64_t>(1, end))));
        std::vector<uint8_t> staging(staging_cap);
        report.threads_used = 1;
        report.peak_staging_bytes = staging_cap;
        uint64_t b = 0, t = 0;
        bool pop = false;
        if (!upload_rank(r, ranks[r], nullptr, staging, &b, &t, &pop, err)) return fail(err);
        if (pop) {
            report.bytes_uploaded += b;
            report.tensors_uploaded += t;
            ++report.ranks_populated;
        }
        if (cfg.verify_sha256) {
            uint8_t expected_checksum[kChecksumBytes]{};
            if (!read_exact(fd.n, expected_checksum, kChecksumBytes, end, err)) return fail(err);
            report.sha256_verified = true;
        }
    }

    guard.committed = true;
    report.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    if (report.elapsed_ms > 0.0 && report.bytes_uploaded > 0) {
        report.gb_per_sec = (double(report.bytes_uploaded) / 1e9) / (report.elapsed_ms / 1000.0);
    }
    return report;
}

} // namespace vegajet::pack
