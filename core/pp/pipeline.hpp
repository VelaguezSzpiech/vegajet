// SPDX-License-Identifier: AGPL-3.0-only
// Pipeline-parallel (VJ-311) stage scheduler: contiguous layer blocks over S stages, a callback
// that computes one stage's layers on a hidden-state tensor, and a 1-token decode ring plus
// prefill micro-batches flowing through the stages concurrently.
//
// What PP is for: capacity. With S stages the per-token time is sum(t_stage) + (S-1)*hop, i.e.
// roughly what one device holding the whole model would take -- not faster for a single stream.
// Throughput comes from concurrent requests: while stage i computes micro-batch k, stage i+1
// computes micro-batch k-1, so a hop costs latency only when the ring is empty (B = 1).
//
// Layer split: contiguous blocks proportional to per-stage throughput, using the same
// largest-remainder apportionment as core/sharder (ties go to the lower stage), so a stage that
// streams 2x the bytes gets 2x the layers and every stage finishes in the same wall time.
#pragma once

#include "core/sharder.hpp"
#include "core/transport/tcp_transport.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::pp {

struct StagePlan {
    bool ok = false;
    status::Error error;
    std::vector<shard::Range> layers; // contiguous [begin,end) layer ranges, one per stage
    std::vector<double> throughput;   // per-stage weight used for the split
    uint32_t stage_count() const { return static_cast<uint32_t>(layers.size()); }
    uint32_t layer_count() const;
};

// Splits `layers` layers into `throughput.size()` stages proportionally to `throughput`.
// Refuses fewer layers than stages, non-positive/non-finite weights and empty stages.
StagePlan plan_stages(uint32_t layers, const std::vector<double>& throughput);

// max(layer_i/throughput_i) / mean(layer_i/throughput_i); 0 when the plan is invalid.
// 1.0 means every stage finishes at the same time.
double stage_imbalance(const StagePlan& plan);

// Computes one stage's layers: `in` and `out` are `elements` contiguous F32 values.
using StageCompute = std::function<void(uint32_t stage, const float* in, size_t elements, float* out)>;

// Opaque-payload form of the same callback, used by the IR path: `in` is the micro-batch payload
// (stage 0: the request's input bytes; later stages: the previous stage's output bytes) and `out`
// replaces it. The payload layout belongs to the caller; the pipeline only moves bytes.
using StageBytes = std::function<void(uint32_t stage, const std::vector<uint8_t>& in, std::vector<uint8_t>& out)>;

struct PipelineConfig {
    StagePlan plan;
    uint32_t ring_depth = 4; // micro-batches in flight per link before a stage stalls
    transport::pp::LinkModel link{};
    bool tcp = false; // true: 127.0.0.1 sockets; false: in-memory loopback links
    std::string host = "127.0.0.1";
    double stall_timeout_ms = 30000.0; // whole-run deadline; a wedged ring reports Timeout
};

struct PipelineStats {
    uint64_t micro_batches = 0;
    uint64_t frames = 0;
    double wall_us = 0.0;
    double hop_us_max = 0.0;          // worst receiver-side hop (submit -> visible at the next stage)
    double hop_us_p50 = 0.0, hop_us_p99 = 0.0; // the same samples, every stage boundary of the run
    std::vector<double> stage_us;     // measured stage compute time
};

class Pipeline {
public:
    Pipeline(PipelineConfig cfg, std::vector<StageCompute> stage_fns);
    Pipeline(PipelineConfig cfg, std::vector<StageBytes> stage_bytes);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Builds the links and starts one thread per stage. TCP links complete their handshake here.
    status::Error start();
    void stop();

    // Runs one `run()` per start(): every entry of `batches` is one micro-batch (flat F32,
    // tokens*hidden) and `results` comes back in the same order. The end-of-stream control frame
    // is injected after the last micro-batch, so the stages wind down once the run completes.
    status::Error run(const std::vector<std::vector<float>>& batches, std::vector<std::vector<float>>& results);
    // The same scheduling for opaque payloads: `batches` are the stage-0 input bytes and `results`
    // the last stage's output bytes, both in request order.
    status::Error run_bytes(const std::vector<std::vector<uint8_t>>& batches, std::vector<std::vector<uint8_t>>& results);

    PipelineStats stats() const;
    uint32_t stage_count() const { return static_cast<uint32_t>(cfg_.plan.stage_count()); }

private:
    struct FeedItem {
        uint64_t batch = 0, step = 0, token_index = 0;
        bool eos = false;
        std::vector<uint8_t> data;
    };
    enum class Feed { Frame, Idle, Stop };

    // Per-hop samples, taken where the frame becomes visible to the next stage: 1 us buckets up to
    // kBuckets, plus an overflow tail. Receiver-side by construction, so the figure does not depend
    // on when the peer's acknowledgement happens to land.
    struct HopSamples {
        static constexpr uint32_t kBuckets = 8192; // 8.192 ms at 1 us resolution
        std::array<uint32_t, kBuckets> count{};
        uint64_t samples = 0, overflow = 0;
        double max_us = 0.0;
        void add(double us);
        double percentile(double p) const;
    };
    static uint64_t hop_key(uint32_t stage, uint64_t batch) {
        return (static_cast<uint64_t>(stage) << 32) | (batch & 0xffffffffull);
    }

    void stage_loop(uint32_t stage);
    Feed next_feed(transport::pp::Frame& f);
    void forward(transport::pp::Frame f, uint32_t stage, std::deque<transport::Ticket>& outstanding);
    // Closes the hop interval of the frame this stage just received (no-op for stage 0).
    void close_hop(uint32_t stage, const transport::pp::Frame& f);
    void publish(uint64_t batch, std::vector<uint8_t> out);
    status::Error run_feed(const std::vector<std::vector<uint8_t>>& batches,
                           std::vector<std::vector<uint8_t>>& results);
    void fail(status::Error err);
    bool aborted();

    PipelineConfig cfg_;
    std::vector<StageCompute> stage_fns_;
    std::vector<StageBytes> stage_bytes_;
    std::vector<std::unique_ptr<transport::pp::Link>> in_links_, out_links_;
    std::vector<std::thread> threads_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<FeedItem> feed_;
    std::map<uint64_t, std::vector<uint8_t>> done_;
    std::map<uint64_t, transport::pp::Clock::time_point> hop_sent_; // hop_key -> submit instant
    HopSamples hops_;
    status::Error error_;
    bool abort_ = false, ran_ = false, started_ = false, finished_ = false;
    uint64_t batch_seq_ = 0;
    PipelineStats stats_;
};

} // namespace vegajet::pp
