// SPDX-License-Identifier: AGPL-3.0-only
#include "core/pp/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace vegajet::pp {

using transport::Completion;
using transport::DType;
using transport::Ticket;
using transport::pp::Clock;
using transport::pp::Frame;
using transport::pp::FrameKind;

namespace {
using status::ErrorCode;

double us_since(Clock::time_point t0) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()) / 1000.0;
}

Frame data_frame(uint64_t batch, uint64_t step, uint64_t token_index, const std::vector<float>& values) {
    Frame f;
    f.kind = FrameKind::Hidden;
    f.dtype = DType::F32;
    f.tensor_id = batch;
    f.step = step;
    f.token_index = token_index;
    const auto* p = reinterpret_cast<const uint8_t*>(values.data());
    f.payload.assign(p, p + values.size() * sizeof(float));
    return f;
}
} // namespace

uint32_t StagePlan::layer_count() const {
    uint32_t n = 0;
    for (const auto& r : layers) n += static_cast<uint32_t>(r.size());
    return n;
}

StagePlan plan_stages(uint32_t layers, const std::vector<double>& throughput) {
    StagePlan p;
    p.throughput = throughput;
    if (layers == 0 || throughput.empty()) {
        p.error = {ErrorCode::InvalidInput, "plan_stages needs at least one layer and one stage"};
        return p;
    }
    if (throughput.size() > layers) {
        p.error = {ErrorCode::NoPlan,
                   "cannot give " + std::to_string(throughput.size()) + " stages a layer out of " +
                       std::to_string(layers)};
        return p;
    }
    for (double w : throughput) {
        if (!std::isfinite(w) || w <= 0.0) {
            p.error = {ErrorCode::InvalidInput, "stage throughput must be finite and positive"};
            return p;
        }
    }
    // Same largest-remainder apportionment as the TP sharder: ties go to the lower stage.
    const auto counts = shard::apportion(layers, throughput);
    uint64_t pos = 0;
    for (uint64_t c : counts) {
        if (c == 0) {
            p.layers.clear();
            p.error = {ErrorCode::NoPlan, "a stage would own no layers; use fewer stages"};
            return p;
        }
        p.layers.push_back(shard::Range{pos, pos + c});
        pos += c;
    }
    p.ok = true;
    return p;
}

double stage_imbalance(const StagePlan& plan) {
    if (!plan.ok || plan.layers.empty() || plan.layers.size() != plan.throughput.size()) return 0.0;
    double sum = 0.0, worst = 0.0;
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const double t = static_cast<double>(plan.layers[i].size()) / plan.throughput[i];
        sum += t;
        worst = std::max(worst, t);
    }
    const double mean = sum / static_cast<double>(plan.layers.size());
    return mean > 0.0 ? worst / mean : 0.0;
}

Pipeline::Pipeline(PipelineConfig cfg, std::vector<StageCompute> stage_fns)
    : cfg_(std::move(cfg)), stage_fns_(std::move(stage_fns)) {
    stats_.stage_us.assign(cfg_.plan.stage_count(), 0.0);
}

Pipeline::~Pipeline() { stop(); }

status::Error Pipeline::start() {
    if (started_) return {ErrorCode::InvalidInput, "pipeline already started"};
    if (!cfg_.plan.ok) return cfg_.plan.error ? cfg_.plan.error : status::Error{ErrorCode::InvalidInput, "invalid stage plan"};
    const uint32_t stages = cfg_.plan.stage_count();
    if (stages < 2) return {ErrorCode::InvalidInput, "a pipeline needs at least two stages"};
    if (stage_fns_.size() != stages) return {ErrorCode::InvalidInput, "one compute callback per stage is required"};
    if (cfg_.ring_depth == 0 || cfg_.ring_depth > transport::pp::kMaxRingFrames)
        return {ErrorCode::InvalidInput, "ring_depth must be 1.." + std::to_string(transport::pp::kMaxRingFrames)};

    {
        // A stopped pipeline can be started again: every run starts from a clean slate.
        std::lock_guard<std::mutex> lk(mu_);
        ran_ = false;
        finished_ = false;
        abort_ = false;
        error_ = {};
        feed_.clear();
        done_.clear();
        batch_seq_ = 0;
        stats_ = PipelineStats{};
        stats_.stage_us.assign(stages, 0.0);
    }

    in_links_.resize(stages);
    out_links_.resize(stages);
    auto drop_links = [this] {
        in_links_.clear();
        out_links_.clear();
    };

    if (!cfg_.tcp) {
        for (uint32_t s = 0; s + 1 < stages; ++s) {
            transport::pp::LoopbackConfig a;
            a.stage = s;
            a.peer_stage = s + 1;
            a.ring_frames = cfg_.ring_depth;
            a.link = cfg_.link;
            transport::pp::LoopbackConfig b;
            b.stage = s + 1;
            b.peer_stage = s;
            b.ring_frames = cfg_.ring_depth;
            b.link = cfg_.link;
            auto pair = transport::pp::make_loopback_pair(a, b);
            out_links_[s] = std::move(pair.first);
            in_links_[s + 1] = std::move(pair.second);
        }
    } else {
        // Bind every listener first (ephemeral ports), then connect the upstream side.
        for (uint32_t s = 1; s < stages; ++s) {
            transport::pp::TcpConfig lc;
            lc.role = transport::pp::Role::Listen;
            lc.host = cfg_.host;
            lc.port = 0;
            lc.stage = s;
            lc.peer_stage = s - 1;
            lc.ring_frames = cfg_.ring_depth;
            lc.link = cfg_.link;
            auto listener = std::make_unique<transport::pp::TcpTransport>(lc);
            if (status::Error err = listener->start()) {
                drop_links();
                return err;
            }
            in_links_[s] = std::move(listener);
        }
        for (uint32_t s = 0; s + 1 < stages; ++s) {
            auto* listener = static_cast<transport::pp::TcpTransport*>(in_links_[s + 1].get());
            transport::pp::TcpConfig cc;
            cc.role = transport::pp::Role::Connect;
            cc.host = cfg_.host;
            cc.port = listener->local_port();
            cc.stage = s;
            cc.peer_stage = s + 1;
            cc.ring_frames = cfg_.ring_depth;
            cc.link = cfg_.link;
            auto connector = std::make_unique<transport::pp::TcpTransport>(cc);
            if (status::Error err = connector->start()) {
                drop_links();
                return err;
            }
            out_links_[s] = std::move(connector);
        }
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        for (uint32_t s = 0; s + 1 < stages; ++s) {
            while (!out_links_[s]->connected()) {
                if (Clock::now() > deadline) {
                    drop_links();
                    return {ErrorCode::Timeout, "stage link handshake timed out"};
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
    }

    started_ = true;
    threads_.reserve(stages);
    for (uint32_t s = 0; s < stages; ++s) threads_.emplace_back([this, s] { stage_loop(s); });
    return {};
}

void Pipeline::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        abort_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
    // Destroying a link stops its progress thread; listeners go first so a connector sees EOF.
    in_links_.clear();
    out_links_.clear();
    started_ = false;
}

bool Pipeline::aborted() {
    std::lock_guard<std::mutex> lk(mu_);
    return abort_;
}

void Pipeline::fail(status::Error err) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!error_) error_ = std::move(err);
        abort_ = true;
    }
    cv_.notify_all();
}

Pipeline::Feed Pipeline::next_feed(Frame& f) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(20), [this] { return abort_ || !feed_.empty(); });
    if (abort_) return Feed::Stop;
    if (feed_.empty()) return Feed::Idle;
    FeedItem item = std::move(feed_.front());
    feed_.pop_front();
    if (item.eos) {
        f = Frame{};
        f.kind = FrameKind::Control;
        f.flags = transport::pp::kFlagEos;
        f.dtype = DType::F32;
        return Feed::Frame;
    }
    f = data_frame(item.batch, item.step, item.token_index, item.data);
    return Feed::Frame;
}

void Pipeline::forward(Frame f, uint32_t stage, std::deque<Ticket>& outstanding) {
    auto* link = out_links_[stage].get();
    for (;;) {
        if (aborted()) return;
        while (!outstanding.empty()) {
            const auto st = link->wait(outstanding.front(), std::chrono::nanoseconds(0));
            if (st.completion == Completion::Pending) break;
            if (st.completion == Completion::Failed) {
                fail(st.error);
                return;
            }
            outstanding.pop_front();
        }
        const auto sub = link->send(f); // copies the payload
        if (!sub.error) {
            outstanding.push_back(sub.ticket);
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.frames;
            return;
        }
        if (sub.error.code != ErrorCode::Busy) {
            fail(sub.error);
            return;
        }
        // Ring full: the oldest hop has to retire before another frame can enter the wire.
        if (!outstanding.empty()) {
            link->wait(outstanding.front(), std::chrono::milliseconds(2));
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
}

void Pipeline::publish(uint64_t batch, std::vector<float> out) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        done_[batch] = std::move(out);
    }
    cv_.notify_all();
}

void Pipeline::stage_loop(uint32_t stage) {
    const uint32_t stages = cfg_.plan.stage_count();
    const StageCompute& fn = stage_fns_[stage];
    std::deque<Ticket> outstanding;
    std::vector<float> out;
    for (;;) {
        if (aborted()) return;
        Frame f;
        if (stage == 0) {
            const Feed feed = next_feed(f);
            if (feed == Feed::Stop) return;
            if (feed == Feed::Idle) continue;
        } else {
            const auto st = in_links_[stage]->poll(f, std::chrono::milliseconds(20));
            if (st.completion == Completion::Pending) continue;
            if (st.completion == Completion::Failed) {
                fail(st.error);
                return;
            }
        }
        if (f.kind == FrameKind::Control) {
            if ((f.flags & transport::pp::kFlagEos) == 0) continue;
            if (stage + 1 < stages) {
                forward(std::move(f), stage, outstanding);
            } else {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    finished_ = true;
                }
                cv_.notify_all();
            }
            return;
        }
        if (f.kind != FrameKind::Hidden && f.kind != FrameKind::Logits) continue;
        if (f.payload.empty() || f.payload.size() % sizeof(float) != 0) {
            fail({ErrorCode::InvalidInput, "stage frame payload is not a whole number of F32 values"});
            return;
        }
        const size_t n = f.payload.size() / sizeof(float);
        out.assign(n, 0.0f);
        const auto t0 = Clock::now();
        try {
            fn(stage, reinterpret_cast<const float*>(f.payload.data()), n, out.data());
        } catch (const std::exception& e) {
            fail({ErrorCode::ExecutionFailed, std::string("stage ") + std::to_string(stage) + " threw: " + e.what()});
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.stage_us[stage] += us_since(t0);
        }
        if (stage + 1 == stages) {
            publish(f.tensor_id, std::move(out));
            out.clear();
        } else {
            forward(data_frame(f.tensor_id, f.step, f.token_index, out), stage, outstanding);
        }
    }
}

status::Error Pipeline::run(const std::vector<std::vector<float>>& batches,
                            std::vector<std::vector<float>>& results) {
    if (!started_) return {ErrorCode::InvalidInput, "pipeline is not started"};
    if (batches.empty()) return {ErrorCode::InvalidInput, "no micro-batches"};
    for (const auto& b : batches)
        if (b.empty()) return {ErrorCode::InvalidInput, "empty micro-batch"};
    const size_t total = batches.size();
    const auto t0 = Clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (ran_ || finished_) return {ErrorCode::InvalidInput, "run() may be called once per start()"};
        ran_ = true;
        for (const auto& b : batches) {
            FeedItem item;
            item.batch = ++batch_seq_;
            item.step = item.batch;
            item.token_index = 0;
            item.data = b;
            feed_.push_back(std::move(item));
        }
        FeedItem eos;
        eos.eos = true;
        feed_.push_back(std::move(eos));
    }
    cv_.notify_all();

    std::unique_lock<std::mutex> lk(mu_);
    const auto deadline =
        Clock::now() + std::chrono::microseconds(static_cast<int64_t>(cfg_.stall_timeout_ms * 1000.0));
    // Complete when the end-of-stream frame reaches the last stage: every frame is then counted,
    // even if the last result was published before stage 0 had sent its EOS.
    auto ready = [&] { return finished_ || abort_; };
    if (!cv_.wait_until(lk, deadline, ready)) {
        error_ = {ErrorCode::Timeout, "pipeline stalled before producing " + std::to_string(done_.size()) + "/" +
                                         std::to_string(total) + " micro-batches"};
        abort_ = true;
        lk.unlock();
        cv_.notify_all();
        return error_;
    }
    if (abort_) return error_ ? error_ : status::Error{ErrorCode::ExecutionFailed, "pipeline aborted"};
    if (done_.size() != total)
        return {ErrorCode::ExecutionFailed, "pipeline finished with " + std::to_string(done_.size()) + "/" +
                                                std::to_string(total) + " micro-batches"};
    results.clear();
    results.reserve(done_.size());
    for (auto& entry : done_) results.push_back(std::move(entry.second));
    done_.clear();
    stats_.micro_batches += total;
    stats_.wall_us = us_since(t0);
    return {};
}

PipelineStats Pipeline::stats() const {
    PipelineStats s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        s = stats_;
    }
    for (const auto& l : in_links_)
        if (l) s.hop_us_max = std::max(s.hop_us_max, l->stats().max_hop_us);
    for (const auto& l : out_links_)
        if (l) s.hop_us_max = std::max(s.hop_us_max, l->stats().max_hop_us);
    return s;
}

} // namespace vegajet::pp
