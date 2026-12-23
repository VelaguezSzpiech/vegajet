// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/prefix_cache_12g.hpp"
#include <cstdlib>
#include <cstring>

namespace vegajet::prefix12g {

// The cache certifies source adjacency. Only the engine knows destination VAs;
// require the same run on every rank before issuing one shared upload.
template<class Replica, class Backend>
void enable_fixed_runs(StateIO& io, Replica& replica, Backend& backend) {
    const char* flag = std::getenv("VJ_DS41_RESTORE_COALESCE");
    if (!flag || std::strcmp(flag, "1")) return;
    io.write_fixed_run = [&replica, &backend, ranks = io.ranks](const Layout& layout, size_t first, size_t limit,
                                                               const uint8_t* src, std::string* why) -> size_t {
        auto fail = [&](const char* reason) -> size_t {
            if (why) *why = reason;
            return 0;
        };
        typename Backend::SharedUpload dst[8];
        if (!ranks || ranks > 8 || replica.ranks.size() != ranks || replica.st.size() != ranks)
            return fail("prefix cache fixed run: invalid rank count");
        if (!src || first >= limit || limit > layout.regions.size())
            return fail("prefix cache fixed run: invalid range");
        size_t bytes = 0, end = first;
        for (; end < limit; ++end) {
            const auto& spec = layout.regions[end];
            if (!spec.bytes || spec.bytes > (4u << 20) - bytes)
                return fail("prefix cache fixed run: invalid upload size");
            bool adjacent = true;
            for (size_t t = 0; t < ranks; ++t) {
                const auto& regs = replica.st[t].prefix_kv_regions;
                if (end >= regs.size()) return fail("prefix cache fixed run: missing region");
                const auto& reg = regs[end];
                if (!reg.va || reg.va > UINT64_MAX - spec.bytes || reg.bytes != spec.bytes ||
                    reg.kind != uint8_t(spec.kind) || reg.layer != spec.layer || reg.ratio != spec.ratio ||
                    reg.row_stride != spec.row_stride || reg.win_slots != spec.win_slots)
                    return fail("prefix cache fixed run: invalid destination");
                if (end == first) dst[t] = {replica.ranks[t], reg.va};
                else if (reg.va != dst[t].va + bytes) adjacent = false;
            }
            if (!adjacent) break;
            bytes += spec.bytes;
        }
        return backend.upload_many_same(dst, ranks, src, bytes, why) ? end : 0;
    };
}

// VJ_DS41_TTFT_ZERO_COPY=1: hand the restore one zero-copy batch of ranges
// (pointing straight into the cached host image) plus one batched per-rank
// read-back. The backend stages each source range once and emits one copy
// packet list per rank, replacing one synchronous round trip per region.
template<class Replica, class Backend>
void enable_ttft_zero_copy(StateIO& io, Replica& replica, Backend& backend) {
    const char* flag = std::getenv("VJ_DS41_TTFT_ZERO_COPY");
    if (!flag || std::strcmp(flag, "1")) return;
    io.write_batch = [&replica, &backend, ranks = io.ranks](const Layout& layout, const RestoreWrite* ranges,
                                                            size_t n, std::string* why) -> bool {
        auto fail = [&](const char* reason) -> bool {
            if (why) *why = reason;
            return false;
        };
        if (!ranks || ranks > 8 || replica.ranks.size() != ranks || replica.st.size() != ranks)
            return fail("prefix cache batch: invalid rank count");
        if (n && !ranges) return fail("prefix cache batch: missing ranges");
        if (!n) return true;
        std::vector<typename Backend::SharedRange> srcs(n);
        std::vector<uint64_t> dsts(size_t(ranks) * n);
        std::vector<uint32_t> rank_ids(ranks);
        for (size_t t = 0; t < ranks; ++t) rank_ids[t] = uint32_t(replica.ranks[t]);
        for (size_t i = 0; i < n; ++i) {
            const auto& w = ranges[i];
            if (w.region_index >= layout.regions.size()) return fail("prefix cache batch: region out of range");
            const auto& spec = layout.regions[w.region_index];
            if (!w.src || !w.bytes || w.offset > spec.bytes || w.bytes > spec.bytes - w.offset)
                return fail("prefix cache batch: invalid source range");
            srcs[i] = {w.src, w.bytes};
            for (size_t t = 0; t < ranks; ++t) {
                const auto& regs = replica.st[t].prefix_kv_regions;
                if (w.region_index >= regs.size()) return fail("prefix cache batch: missing destination region");
                const auto& reg = regs[w.region_index];
                if (!reg.va || reg.va > UINT64_MAX - spec.bytes || reg.bytes != spec.bytes ||
                    reg.kind != uint8_t(spec.kind) || reg.layer != spec.layer || reg.ratio != spec.ratio ||
                    reg.row_stride != spec.row_stride || reg.win_slots != spec.win_slots)
                    return fail("prefix cache batch: invalid destination");
                dsts[t * n + i] = reg.va + w.offset;
            }
        }
        return backend.upload_many_same_ranges(rank_ids.data(), ranks, srcs.data(), n, dsts.data(), why);
    };
    io.read_rank_batch = [&replica, &backend, ranks = io.ranks](uint32_t rank, const Layout& layout,
                                                               const RestoreRead* ranges, size_t n,
                                                               std::string* why) -> bool {
        auto fail = [&](const char* reason) -> bool {
            if (why) *why = reason;
            return false;
        };
        if (!ranks || ranks > 8 || rank >= ranks || replica.ranks.size() != ranks || replica.st.size() != ranks)
            return fail("prefix cache batch read: invalid rank");
        if (n && !ranges) return fail("prefix cache batch read: missing ranges");
        if (!n) return true;
        std::vector<typename Backend::DownloadRequest> reqs;
        reqs.reserve(n);
        const auto& regs = replica.st[rank].prefix_kv_regions;
        for (size_t i = 0; i < n; ++i) {
            const auto& rd = ranges[i];
            if (rd.region_index >= regs.size() || rd.region_index >= layout.regions.size())
                return fail("prefix cache batch read: region out of range");
            const auto& spec = layout.regions[rd.region_index];
            const auto& reg = regs[rd.region_index];
            if (!rd.dst || !rd.bytes || rd.offset > reg.bytes || rd.bytes > reg.bytes - rd.offset)
                return fail("prefix cache batch read: invalid destination range");
            if (!reg.va || reg.va > UINT64_MAX - reg.bytes || reg.bytes != spec.bytes ||
                reg.kind != uint8_t(spec.kind) || reg.layer != spec.layer || reg.ratio != spec.ratio ||
                reg.row_stride != spec.row_stride || reg.win_slots != spec.win_slots)
                return fail("prefix cache batch read: invalid region binding");
            typename Backend::DownloadRequest r{};
            r.rank = uint32_t(replica.ranks[rank]);
            r.dst = rd.dst;
            r.va = reg.va + rd.offset;
            r.bytes = rd.bytes;
            reqs.push_back(r);
        }
        return backend.download_many(reqs.data(), reqs.size(), why);
    };
}

}  // namespace vegajet::prefix12g
