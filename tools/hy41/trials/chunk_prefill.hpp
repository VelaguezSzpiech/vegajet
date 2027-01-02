// SPDX-License-Identifier: AGPL-3.0-only
// R04: chunked prefill in 128/256/512-token scheduler quanta vs an uninterrupted
// 128-row reader, under a mixed long ingest plus ongoing short decode workload.
//
// Discrete-event CPU model. Reader tile size is fixed at 128 rows; a scheduler
// quantum must be a positive multiple of the reader tile. Baseline runs the whole
// ingest uninterrupted; candidate yields after each quantum to perform one decode
// step for the active short-decode job. Timing parameters are explicit models.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

constexpr uint32_t kR04ReaderTile = 128;

struct R04Config {
    uint64_t ingest_tokens = 1048576;
    double ms_per_tile = 1.2;          // fixed 128-row reader tile
    double quantum_overhead_ms = 0.03; // scheduler/launch overhead per chunk
    double decode_step_ms = 0.25;      // one short-decode step
    uint32_t decode_steps_per_job = 8;
    uint32_t num_decode_jobs = 64;
    double first_decode_arrival_ms = 5.0;
    double decode_arrival_interval_ms = 100.0;
};

struct DecodeJobTrace {
    uint64_t id = 0;
    double arrival_ms = 0.0;
    double first_service_ms = -1.0;
    double completion_ms = -1.0;
    double stall_ms = 0.0;
    double latency_ms = 0.0;
};

struct R04Report {
    bool valid = true;
    std::string err;
    bool chunked = false;
    uint32_t quantum_tokens = 0;  // 0 = uninterrupted baseline
    uint32_t reader_tile_rows = kR04ReaderTile;
    uint64_t ingest_tokens = 0;
    uint32_t total_tiles = 0;
    double prefill_pure_ms = 0.0;
    double prefill_complete_ms = 0.0;
    double aggregate_prefill_tok_s = 0.0;
    double total_wall_ms = 0.0;
    uint64_t decode_tokens = 0;
    double decode_tok_s = 0.0;
    uint32_t decode_jobs_completed = 0;
    double worst_decode_stall_ms = 0.0;
    double p95_decode_stall_ms = 0.0;
    double worst_decode_latency_ms = 0.0;
    double mean_decode_stall_ms = 0.0;
    uint64_t chunks = 0;
    uint64_t decode_steps_during_prefill = 0;
    uint64_t chunk_overhead_ms = 0.0; // total modeled overhead
    std::vector<DecodeJobTrace> jobs;

    double stall_ms() const { return worst_decode_stall_ms; }
};

inline double percentile_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    size_t idx = size_t(std::ceil(p * double(s.size()))) ;
    if (idx > 0) --idx;
    if (idx >= s.size()) idx = s.size() - 1;
    return s[idx];
}

inline R04Report run_r04(const TrialFlags& flags, const R04Config& cfg, uint32_t quantum_tokens) {
    R04Report rep;
    rep.reader_tile_rows = kR04ReaderTile;
    if (cfg.ingest_tokens == 0) { rep.valid = false; rep.err = "ingest_tokens must be positive"; return rep; }
    if (cfg.ms_per_tile <= 0.0 || cfg.decode_step_ms <= 0.0) { rep.valid = false; rep.err = "non-positive time model"; return rep; }
    const bool use_chunked = flags.r04 && quantum_tokens > 0;
    if (flags.r04 && quantum_tokens > 0) {
        if (quantum_tokens % kR04ReaderTile != 0 ||
            (quantum_tokens != 128 && quantum_tokens != 256 && quantum_tokens != 512)) {
            rep.valid = false; rep.err = "quantum must be 128, 256 or 512 (multiple of fixed 128-row reader tile)";
            return rep;
        }
    }
    rep.chunked = use_chunked;
    rep.quantum_tokens = use_chunked ? quantum_tokens : 0;
    rep.ingest_tokens = cfg.ingest_tokens;
    rep.total_tiles = uint32_t((cfg.ingest_tokens + kR04ReaderTile - 1u) / kR04ReaderTile);
    rep.prefill_pure_ms = double(rep.total_tiles) * cfg.ms_per_tile;

    const uint32_t n_jobs = cfg.num_decode_jobs;
    const uint32_t steps_per_job = std::max<uint32_t>(1, cfg.decode_steps_per_job);
    struct Job { uint64_t id; double arrival; uint32_t remaining; double first_service = -1.0; };
    std::vector<Job> arrivals;
    arrivals.reserve(n_jobs);
    for (uint32_t i = 0; i < n_jobs; ++i) {
        Job j;
        j.id = i;
        j.arrival = cfg.first_decode_arrival_ms + double(i) * cfg.decode_arrival_interval_ms;
        j.remaining = steps_per_job;
        arrivals.push_back(j);
    }
    std::vector<DecodeJobTrace> traces;
    traces.reserve(n_jobs);
    auto finish_job = [&](const Job& j, double done_ms) {
        DecodeJobTrace t;
        t.id = j.id; t.arrival_ms = j.arrival;
        t.first_service_ms = j.first_service;
        t.completion_ms = done_ms;
        t.stall_ms = std::max(0.0, (j.first_service >= 0.0 ? j.first_service : done_ms) - j.arrival);
        t.latency_ms = std::max(0.0, done_ms - j.arrival);
        traces.push_back(t);
    };

    if (!use_chunked) {
        // Uninterrupted prefill: no decode progress until all tiles are read.
        double t = rep.prefill_pure_ms;
        rep.prefill_complete_ms = t;
        size_t next_arrival = 0;
        std::vector<Job> waiting;
        auto admit = [&](double now) {
            while (next_arrival < arrivals.size() && arrivals[next_arrival].arrival <= now) {
                waiting.push_back(arrivals[next_arrival]);
                ++next_arrival;
            }
        };
        // Decode queue is FIFO; active job already admitted at t=0? None can arrive before t=0.
        double active_until_step = t;
        size_t active_idx = 0;
        // Simplify: serve waiting jobs FIFO one step at a time, with arrivals admitted as clock advances.
        std::vector<Job> queue;
        admit(t);
        double clock = t;
        while (next_arrival < arrivals.size() || !queue.empty()) {
            if (queue.empty() && next_arrival < arrivals.size() && clock < arrivals[next_arrival].arrival) {
                clock = arrivals[next_arrival].arrival;
                admit(clock);
            }
            if (queue.empty()) continue;
            Job& cur = queue.front();
            if (cur.first_service < 0.0) cur.first_service = clock;
            clock += cfg.decode_step_ms;
            --cur.remaining;
            admit(clock);
            if (cur.remaining == 0) {
                finish_job(cur, clock);
                queue.erase(queue.begin());
            }
        }
        rep.total_wall_ms = clock;
        rep.prefill_complete_ms = t;
    } else {
        // Chunked: each turn processes one quantum (Q tokens, max Q/128 tiles) of the
        // remaining ingest; if a decode job is arriving/ready by the turn boundary,
        // perform one decode step before the next chunk.
        const uint32_t tiles_per_chunk = quantum_tokens / kR04ReaderTile;
        uint64_t tokens_done = 0;
        double clock = 0.0;
        size_t next_arrival = 0;
        std::vector<Job> queue;
        auto admit = [&](double now) {
            while (next_arrival < arrivals.size() && arrivals[next_arrival].arrival <= now) {
                queue.push_back(arrivals[next_arrival]);
                ++next_arrival;
            }
        };
        admit(0.0);
        while (tokens_done < cfg.ingest_tokens) {
            const uint32_t remaining_tokens = uint32_t(std::min<uint64_t>(cfg.ingest_tokens - tokens_done, UINT32_MAX));
            const uint32_t take_tokens = std::min<uint32_t>(quantum_tokens, remaining_tokens);
            const uint32_t tiles = (take_tokens + kR04ReaderTile - 1u) / kR04ReaderTile;
            const double chunk_cost = double(tiles) * cfg.ms_per_tile + cfg.quantum_overhead_ms;
            clock += chunk_cost;
            rep.chunk_overhead_ms += cfg.quantum_overhead_ms;
            tokens_done += take_tokens;
            rep.chunks++;
            admit(clock);
            if (!queue.empty()) {
                Job& cur = queue.front();
                if (cur.first_service < 0.0) cur.first_service = clock;
                clock += cfg.decode_step_ms;
                --cur.remaining;
                ++rep.decode_steps_during_prefill;
                admit(clock);
                if (cur.remaining == 0) {
                    finish_job(cur, clock);
                    queue.erase(queue.begin());
                }
            }
            // Avoid empty turns when tokens done? loop ends when prefilled.
        }
        rep.prefill_complete_ms = clock;
        // Drain remaining decode work (and future arrivals) without prefill.
        while (next_arrival < arrivals.size() || !queue.empty()) {
            if (queue.empty() && next_arrival < arrivals.size() && clock < arrivals[next_arrival].arrival) {
                clock = arrivals[next_arrival].arrival;
                admit(clock);
            }
            if (queue.empty()) continue;
            Job& cur = queue.front();
            if (cur.first_service < 0.0) cur.first_service = clock;
            clock += cfg.decode_step_ms;
            --cur.remaining;
            admit(clock);
            if (cur.remaining == 0) {
                finish_job(cur, clock);
                queue.erase(queue.begin());
            }
        }
        rep.total_wall_ms = clock;
    }
    // Fill missing trace entries (jobs never admitted? impossible with drain loop).
    std::sort(traces.begin(), traces.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    rep.jobs = std::move(traces);
    rep.decode_jobs_completed = uint32_t(rep.jobs.size());
    rep.decode_tokens = uint64_t(rep.decode_jobs_completed) * steps_per_job;
    std::vector<double> stalls, latencies;
    double sum_stall = 0.0;
    for (const auto& j : rep.jobs) {
        rep.worst_decode_stall_ms = std::max(rep.worst_decode_stall_ms, j.stall_ms);
        rep.worst_decode_latency_ms = std::max(rep.worst_decode_latency_ms, j.latency_ms);
        stalls.push_back(j.stall_ms);
        latencies.push_back(j.latency_ms);
        sum_stall += j.stall_ms;
    }
    rep.mean_decode_stall_ms = stalls.empty() ? 0.0 : sum_stall / double(stalls.size());
    rep.p95_decode_stall_ms = percentile_sorted(stalls, 0.95);
    rep.aggregate_prefill_tok_s = rep.prefill_complete_ms > 0.0
                                    ? double(cfg.ingest_tokens) / (rep.prefill_complete_ms / 1000.0) : 0.0;
    rep.decode_tok_s = rep.total_wall_ms > 0.0 ? double(rep.decode_tokens) / (rep.total_wall_ms / 1000.0) : 0.0;
    return rep;
}

}  // namespace vegajet::hy41::trials
