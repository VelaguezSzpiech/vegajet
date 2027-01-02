// SPDX-License-Identifier: AGPL-3.0-only
// R01: page-grouped Engram reads vs current lookup, then bounded double-buffer
// prefetch. CPU model with explicit page/IO/compute cost parameters.
//
// Current lookup reads each requested row individually in original order.
// Page-grouped lookup deduplicates page reads per batch, then feeds the same rows
// to the same accumulation loop in the original order (bit-identical hidden output).
// Bounded double buffering prefetches a whole next batch only when its unique pages
// fit in the buffer capacity; larger batches fetch synchronously.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vegajet::hy41::trials {

struct EngramTable {
    uint32_t num_rows = 0;
    uint32_t rows_per_page = 64;
    uint32_t row_dim = 8;
    uint64_t row_bytes = 64;     // modeled persisted bytes per row (may exceed row_dim*4)
    uint64_t page_bytes = 4096;  // modeled page fetch bytes (>= rows_per_page*row_bytes)
    std::vector<float> values;   // [num_rows * row_dim]

    uint32_t num_pages() const { return (num_rows + rows_per_page - 1u) / rows_per_page; }
    uint32_t page_of(uint32_t row) const { return row / rows_per_page; }
    const float* row(uint32_t id) const { return values.data() + size_t(id) * row_dim; }

    static EngramTable synthetic(uint32_t rows, uint32_t rows_per_page, uint32_t dim, uint64_t seed,
                                 uint64_t row_bytes = 64, uint64_t page_bytes = 0) {
        EngramTable t;
        t.num_rows = rows; t.rows_per_page = rows_per_page ? rows_per_page : 1; t.row_dim = dim;
        t.row_bytes = row_bytes;
        t.page_bytes = page_bytes ? page_bytes : uint64_t(t.rows_per_page) * row_bytes;
        t.values.resize(size_t(rows) * dim);
        Rng rng(seed);
        for (float& x : t.values) x = rng.signed_f32();
        return t;
    }
};

struct EngramQuery {
    std::vector<uint32_t> row_ids;
    std::vector<float> weights;
};
struct EngramBatch {
    std::vector<EngramQuery> queries;
};

struct EngramIoModel {
    double latency_ns_per_read = 3000.0;
    double bytes_per_ns = 8.0;
    double compute_ns_per_entry = 0.0;  // modeled row combination work per entry
    double batch_compute_overhead_ns = 0.0;
    double load_ns(uint64_t bytes, uint64_t requests) const {
        return double(requests) * latency_ns_per_read + double(bytes) / bytes_per_ns;
    }
};

struct EngramStats {
    uint64_t selected_rows = 0;       // total entries requested
    uint64_t unique_rows = 0;         // unique row ids across all lookups
    uint64_t unique_pages = 0;        // unique pages fetched
    uint64_t io_requests = 0;         // row reads or page faults
    uint64_t bytes_read = 0;
    uint64_t prefetch_pages = 0;
    uint64_t ondemand_pages = 0;
    uint64_t capacity_skips = 0;      // batches too large to prefetch in the buffer
    double io_wait_ns = 0.0;
    double overlapped_ns = 0.0;
    double bytes_per_selected_row = 0.0;
    double bytes_per_unique_row = 0.0;
    std::string mode;
};

struct EngramOutput {
    std::vector<std::vector<float>> per_query;
    bool valid = true;
    std::string err;
};

inline EngramOutput engram_reference(const EngramTable& table, const std::vector<EngramBatch>& batches) {
    EngramOutput out;
    for (const EngramBatch& b : batches) {
        for (const EngramQuery& q : b.queries) {
            if (q.row_ids.size() != q.weights.size()) { out.valid = false; out.err = "row/weight size"; return out; }
            std::vector<float> acc(table.row_dim, 0.0f);
            for (size_t i = 0; i < q.row_ids.size(); ++i) {
                const uint32_t id = q.row_ids[i];
                if (id >= table.num_rows) { out.valid = false; out.err = "row id out of range"; return out; }
                if (!std::isfinite(q.weights[i])) { out.valid = false; out.err = "non-finite weight"; return out; }
                const float* r = table.row(id);
                for (uint32_t d = 0; d < table.row_dim; ++d) acc[d] += q.weights[i] * r[d];
            }
            out.per_query.push_back(std::move(acc));
        }
    }
    return out;
}

inline bool outputs_bit_equal(const EngramOutput& a, const EngramOutput& b) {
    if (a.per_query.size() != b.per_query.size()) return false;
    for (size_t i = 0; i < a.per_query.size(); ++i) {
        if (a.per_query[i].size() != b.per_query[i].size()) return false;
        for (size_t d = 0; d < a.per_query[i].size(); ++d)
            if (fbits(a.per_query[i][d]) != fbits(b.per_query[i][d])) return false;
    }
    return true;
}

// Current lookup: per row IO in original order, no page grouping.
inline EngramOutput engram_current_lookup(const EngramTable& table, const std::vector<EngramBatch>& batches,
                                          const EngramIoModel& io, EngramStats& st) {
    st = {}; st.mode = "current_row_lookup";
    EngramOutput out;
    for (const EngramBatch& b : batches) {
        for (const EngramQuery& q : b.queries) {
            if (q.row_ids.size() != q.weights.size()) { out.valid = false; out.err = "row/weight size"; return out; }
            std::vector<float> acc(table.row_dim, 0.0f);
            for (size_t i = 0; i < q.row_ids.size(); ++i) {
                const uint32_t id = q.row_ids[i];
                if (id >= table.num_rows) { out.valid = false; out.err = "row id out of range"; return out; }
                if (!std::isfinite(q.weights[i])) { out.valid = false; out.err = "non-finite weight"; return out; }
                // Each selected row is a separate row read.
                ++st.selected_rows;
                ++st.io_requests;
                st.bytes_read += table.row_bytes;
                st.io_wait_ns += io.latency_ns_per_read + double(table.row_bytes) / io.bytes_per_ns;
                const float* r = table.row(id);
                for (uint32_t d = 0; d < table.row_dim; ++d) acc[d] += q.weights[i] * r[d];
            }
            out.per_query.push_back(std::move(acc));
        }
    }
    // Unique counts for comparison are computed without changing the IO model.
    {
        std::vector<uint8_t> row_seen(table.num_rows, 0), page_seen(table.num_pages(), 0);
        for (const EngramBatch& b : batches)
            for (const EngramQuery& q : b.queries)
                for (uint32_t id : q.row_ids) {
                    if (id >= table.num_rows) continue;
                    if (!row_seen[id]) { row_seen[id] = 1; ++st.unique_rows; }
                    const uint32_t p = table.page_of(id);
                    if (!page_seen[p]) { page_seen[p] = 1; ++st.unique_pages; }
                }
    }
    st.bytes_per_selected_row = st.selected_rows ? double(st.bytes_read) / double(st.selected_rows) : 0.0;
    st.bytes_per_unique_row = st.unique_rows ? double(st.bytes_read) / double(st.unique_rows) : 0.0;
    return out;
}

// Page-grouped: deduplicate pages per batch, fetch each page once, then replay the
// original query order and accumulation.
struct PageFetchResult {
    EngramOutput out;
    uint64_t bytes = 0;
    double wait_ns = 0.0;
    uint64_t pages = 0;
};

inline PageFetchResult engram_grouped_fetch(const EngramTable& table, const EngramBatch& batch,
                                            const EngramIoModel& io, EngramStats& st) {
    PageFetchResult r;
    // Collect unique pages in deterministic first-appearance order (does not affect output).
    std::unordered_map<uint32_t, std::vector<uint32_t>> page_rows; // page -> row offsets within page
    std::unordered_map<uint32_t, uint8_t> page_seen;
    for (const EngramQuery& q : batch.queries) {
        if (q.row_ids.size() != q.weights.size()) { r.out.valid = false; r.out.err = "row/weight size"; return r; }
        for (uint32_t id : q.row_ids) {
            if (id >= table.num_rows) { r.out.valid = false; r.out.err = "row id out of range"; return r; }
            const uint32_t p = table.page_of(id);
            if (!page_seen[p]) page_seen[p] = 1;
        }
    }
    std::vector<uint32_t> pages;
    pages.reserve(page_seen.size());
    for (uint32_t p = 0; p < table.num_pages(); ++p) if (page_seen.count(p)) pages.push_back(p);
    r.pages = pages.size();
    r.bytes = uint64_t(pages.size()) * table.page_bytes;
    r.wait_ns = io.load_ns(r.bytes, pages.size());
    // Local fetched-page set; rows are read from table values which model cached pages.
    std::vector<uint8_t> present(table.num_pages(), 0);
    for (uint32_t p : pages) present[p] = 1;
    for (const EngramQuery& q : batch.queries) {
        std::vector<float> acc(table.row_dim, 0.0f);
        for (size_t i = 0; i < q.row_ids.size(); ++i) {
            const uint32_t id = q.row_ids[i];
            if (!std::isfinite(q.weights[i])) { r.out.valid = false; r.out.err = "non-finite weight"; return r; }
            const uint32_t p = table.page_of(id);
            if (!present[p]) { r.out.valid = false; r.out.err = "internal: page not fetched"; return r; }
            const float* row = table.row(id);
            for (uint32_t d = 0; d < table.row_dim; ++d) acc[d] += q.weights[i] * row[d];
        }
        r.out.per_query.push_back(std::move(acc));
    }
    (void)page_rows;
    st.selected_rows += 0;
    return r;
}

inline EngramOutput engram_page_grouped(const EngramTable& table, const std::vector<EngramBatch>& batches,
                                        const EngramIoModel& io, EngramStats& st) {
    st = {}; st.mode = "page_grouped";
    EngramOutput out;
    for (const EngramBatch& b : batches) {
        EngramStats dummy;
        PageFetchResult r = engram_grouped_fetch(table, b, io, dummy);
        if (!r.out.valid) { out.valid = false; out.err = r.out.err; return out; }
        st.io_requests += r.pages;
        st.bytes_read += r.bytes;
        st.io_wait_ns += r.wait_ns;
        for (auto& q : r.out.per_query) out.per_query.push_back(std::move(q));
    }
    // Count selected/unique rows/pages once for metrics.
    std::vector<uint8_t> row_seen(table.num_rows, 0), page_seen(table.num_pages(), 0);
    for (const EngramBatch& b : batches)
        for (const EngramQuery& q : b.queries)
            for (uint32_t id : q.row_ids) {
                if (id >= table.num_rows) continue;
                ++st.selected_rows;
                if (!row_seen[id]) { row_seen[id] = 1; ++st.unique_rows; }
                const uint32_t p = table.page_of(id);
                if (!page_seen[p]) { page_seen[p] = 1; ++st.unique_pages; }
            }
    st.bytes_per_selected_row = st.selected_rows ? double(st.bytes_read) / double(st.selected_rows) : 0.0;
    st.bytes_per_unique_row = st.unique_rows ? double(st.bytes_read) / double(st.unique_rows) : 0.0;
    return out;
}

// Bounded double-buffer prefetch: two page buffers of buffer_bytes each. A batch can
// be prefetched only if all its unique pages fit; otherwise it is fetched on demand.
inline EngramOutput engram_page_grouped_prefetch(const EngramTable& table, const std::vector<EngramBatch>& batches,
                                                 const EngramIoModel& io, uint64_t buffer_bytes,
                                                 EngramStats& st) {
    st = {}; st.mode = "page_grouped_bounded_double_buffer";
    EngramOutput out;
    auto batch_info = [&](const EngramBatch& b, uint64_t& pages, uint64_t& bytes, double& wait, uint64_t& entries) {
        std::vector<uint8_t> seen(table.num_pages(), 0);
        pages = 0; bytes = 0; entries = 0;
        for (const EngramQuery& q : b.queries) {
            entries += q.row_ids.size();
            for (uint32_t id : q.row_ids) {
                if (id >= table.num_rows) continue;
                const uint32_t p = table.page_of(id);
                if (!seen[p]) { seen[p] = 1; ++pages; }
            }
        }
        bytes = pages * table.page_bytes;
        wait = io.load_ns(bytes, pages);
    };
    // Count metrics and validate ids/weights first.
    {
        std::vector<uint8_t> row_seen(table.num_rows, 0), page_seen(table.num_pages(), 0);
        for (const EngramBatch& b : batches)
            for (const EngramQuery& q : b.queries) {
                if (q.row_ids.size() != q.weights.size()) { out.valid = false; out.err = "row/weight size"; return out; }
                for (size_t i = 0; i < q.row_ids.size(); ++i) {
                    const uint32_t id = q.row_ids[i];
                    if (id >= table.num_rows) { out.valid = false; out.err = "row id out of range"; return out; }
                    if (!std::isfinite(q.weights[i])) { out.valid = false; out.err = "non-finite weight"; return out; }
                    ++st.selected_rows;
                    if (!row_seen[id]) { row_seen[id] = 1; ++st.unique_rows; }
                    const uint32_t p = table.page_of(id);
                    if (!page_seen[p]) { page_seen[p] = 1; ++st.unique_pages; }
                }
            }
    }
    const size_t B = batches.size();
    if (B == 0) return out;
    std::vector<uint64_t> pages(B), bytes(B), entries(B);
    std::vector<double> waits(B);
    for (size_t b = 0; b < B; ++b) batch_info(batches[b], pages[b], bytes[b], waits[b], entries[b]);
    // Batch 0 must be fetched before any compute. Later batches can be prefetched.
    double compute = [&](size_t b) {
        return double(entries[b]) * io.compute_ns_per_entry + io.batch_compute_overhead_ns;
    };
    // Fetch batch 0 synchronously.
    st.io_requests += pages[0];
    st.bytes_read += bytes[0];
    st.io_wait_ns += waits[0];
    st.ondemand_pages += pages[0];
    for (size_t b = 0; b < B; ++b) {
        // Compute batch b from its buffer while prefetching batch b+1 if it fits.
        bool prefetched_next = false;
        double next_wait = 0.0;
        double next_bytes = 0.0;
        if (b + 1 < B) {
            if (bytes[b + 1] <= buffer_bytes) {
                prefetched_next = true;
                next_wait = waits[b + 1];
                next_bytes = double(bytes[b + 1]);
                st.io_requests += pages[b + 1];
                st.bytes_read += bytes[b + 1];
                st.prefetch_pages += pages[b + 1];
                const double comp = compute(b);
                const double exposed = std::max(0.0, next_wait - comp);
                st.io_wait_ns += exposed;
                st.overlapped_ns += next_wait - exposed;
            } else {
                ++st.capacity_skips;
            }
        }
        // Produce outputs for batch b in original order.
        PageFetchResult r = engram_grouped_fetch(table, batches[b], io, st);
        if (!r.out.valid) { out.valid = false; out.err = r.out.err; return out; }
        if (prefetched_next) {
            // Already accounted transfer; page fetch results for next batch will be
            // validated/computed at its turn without waiting again.
            (void)next_bytes;
        } else if (b + 1 < B) {
            // Next batch did not fit: synchronous on-demand fetch at the boundary.
            st.io_requests += pages[b + 1];
            st.bytes_read += bytes[b + 1];
            st.io_wait_ns += waits[b + 1];
            st.ondemand_pages += pages[b + 1];
        }
        for (auto& q : r.out.per_query) out.per_query.push_back(std::move(q));
    }
    st.bytes_per_selected_row = st.selected_rows ? double(st.bytes_read) / double(st.selected_rows) : 0.0;
    st.bytes_per_unique_row = st.unique_rows ? double(st.bytes_read) / double(st.unique_rows) : 0.0;
    return out;
}

struct R01Result {
    EngramOutput current, grouped, prefetch;
    EngramStats current_stats, grouped_stats, prefetch_stats;
    bool grouped_exact = false, prefetch_exact = false, current_exact = false;
    uint64_t unique_pages_saved = 0;
    uint64_t bytes_saved_grouped = 0;
    double wait_saved_prefetch = 0.0;
};

inline R01Result run_r01(const TrialFlags& flags, const EngramTable& table, const std::vector<EngramBatch>& batches,
                         const EngramIoModel& io, uint64_t buffer_bytes) {
    R01Result res;
    const EngramOutput ref = engram_reference(table, batches);
    res.current = engram_current_lookup(table, batches, io, res.current_stats);
    res.grouped = engram_page_grouped(table, batches, io, res.grouped_stats);
    res.prefetch = engram_page_grouped_prefetch(table, batches, io, buffer_bytes, res.prefetch_stats);
    res.current_exact = ref.valid && res.current.valid && outputs_bit_equal(ref, res.current);
    res.grouped_exact = ref.valid && res.grouped.valid && outputs_bit_equal(ref, res.grouped);
    res.prefetch_exact = ref.valid && res.prefetch.valid && outputs_bit_equal(ref, res.prefetch);
    // Default-off gate: flags.r01 false reports only current; candidate fields stay
    // exact copies so comparison does not silently activate.
    if (!flags.r01) {
        res.grouped = res.current; res.grouped_stats = res.current_stats; res.grouped_exact = res.current_exact;
        res.prefetch = res.current; res.prefetch_stats = res.current_stats; res.prefetch_exact = res.current_exact;
        return res;
    }
    res.unique_pages_saved = res.current_stats.io_requests > res.grouped_stats.io_requests
                               ? res.current_stats.io_requests - res.grouped_stats.io_requests : 0;
    res.bytes_saved_grouped = res.current_stats.bytes_read > res.grouped_stats.bytes_read
                                ? res.current_stats.bytes_read - res.grouped_stats.bytes_read : 0;
    res.wait_saved_prefetch = res.grouped_stats.io_wait_ns - res.prefetch_stats.io_wait_ns;
    return res;
}

}  // namespace vegajet::hy41::trials
