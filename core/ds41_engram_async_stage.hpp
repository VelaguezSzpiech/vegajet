#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cstring>
#include <string>
#include <type_traits>

namespace vegajet::vmds41 {
// A synchronous fallback still needs every destination when staging was requested.
// Match ds41_engram_step's first binding for each layer, before any row is read.
template<class Sources, class States>
bool engram_destinations(bool async_stage, const Sources& sources, const States& states, size_t nr,
                         std::vector<std::vector<uint64_t>>* out, std::string* why) {
    if (!async_stage) return true;
    if (!nr || states.size() != nr) {
        if (why) *why = "missing Engram rank state";
        return false;
    }
    if (out) out->assign(sources.size(), std::vector<uint64_t>(nr));
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto layer = int32_t(sources[i].layer);
        for (size_t t = 0; t < nr; ++t) {
            uint64_t va = 0;
            for (const auto& kv : states[t].ds41_en_va)
                if (kv.first == layer) { va = kv.second; break; }
            if (!va) {
                if (why) *why = "missing Engram row destination on rank " + std::to_string(t) +
                                " for layer " + std::to_string(layer);
                return false;
            }
            if (out) (*out)[i][t] = va;
        }
    }
    return true;
}

// Single host owner. The epoch is a host ticket, not a GPU spin flag: the
// consumer packets are withheld until their copy can be enqueued in order.
class EngramStage {
    uint64_t epoch_ = 0;
    std::vector<uint64_t> ready_;
    std::vector<float> rows_;
    bool active_ = false;
public:
    uint64_t epoch() const { return epoch_; }
    bool ready(size_t slot, uint64_t epoch) const {
        return epoch && epoch == epoch_ && slot < ready_.size() && ready_[slot] == epoch;
    }
    // submit(i) publishes all ranks up to (excluding) injecting layer i.
    // Decode into private memory while that prefix runs. Even an I/O failure
    // must drain the prefix before returning the pinned arena to its owner.
    template<class Submit, class Read, class Wait, class Publish>
    bool run(size_t layers, size_t words, Submit submit, Read read, Wait wait, Publish publish) {
        if (active_ || !layers || !words || epoch_ == UINT64_MAX) return false;
        rows_.resize(words);
        ready_.assign(layers, 0);
        ++epoch_;
        active_ = true;
        struct Reset { bool& active; ~Reset() { active = false; } } reset{active_};
        for (size_t i = 0; i < layers; ++i) {
            if (!submit(i)) {
                wait(); // even a failed backend may have accepted a subset
                return false;
            }
            const bool decoded = read(i, rows_.data());
            if (!wait() || !decoded || !publish(i, rows_.data(), words * sizeof(float))) return false;
            ready_[i] = epoch_;
        }
        return true;
    }

    template<class Backend, class Submission, class Read, class Publish, class Failure = std::nullptr_t>
    bool run_bound(Backend& backend, const Submission* full, size_t nr, size_t stride,
                   const std::vector<size_t>& cuts, const std::vector<std::vector<uint64_t>>& destinations,
                   size_t words, Read read, Publish publish, std::string* why, Failure failed = nullptr) {
        auto reject = [&](const char* msg) { if (why) *why = msg; return false; };
        if (!nr || !stride || cuts.empty() || cuts.size() != destinations.size())
            return reject("invalid Engram slice shape");
        const size_t count = full[0].count;
        size_t prev = 0;
        for (size_t i = 0; i <= cuts.size(); ++i) {
            const size_t end = i == cuts.size() ? count : cuts[i];
            if (end <= prev || end - prev > 1536) return reject("invalid Engram slice boundary or capacity");
            prev = end;
            if (i == cuts.size()) break;
            if (destinations[i].size() != nr) return reject("missing Engram rank");
            for (auto va : destinations[i]) if (!va) return reject("missing Engram row VA");
        }
        auto epoch_of = [](const auto& l) {
            uint32_t value = l.bar0_epoch;
            if (l.direct_kernarg && l.bar0_epoch_off != UINT32_MAX && size_t(l.bar0_epoch_off)+4 <= l.direct_bytes)
                std::memcpy(&value, l.direct_kernarg + l.bar0_epoch_off, 4);
            return value;
        };
        for (size_t t = 0; t < nr; ++t) {
            const auto& s = full[t];
            if (s.count != count || !s.launches || s.launches->size() < count ||
                !s.kernargs || s.kernargs->size() / stride < count) return reject("Engram rank boundary mismatch");
            for (size_t j = 0; j < count; ++j) {
                const auto& a = (*full[0].launches)[j];
                const auto& b = (*s.launches)[j];
                if (!b.kernel_object || a.system_collective != b.system_collective ||
                    a.bar0_collective != b.bar0_collective ||
                    (a.bar0_collective && (epoch_of(a) != epoch_of(b) || a.bar0_epoch_stream != b.bar0_epoch_stream ||
                                           a.bar0_tiles != b.bar0_tiles || a.bar0_tropical != b.bar0_tropical)))
                    return reject("Engram rank collective mismatch");
            }
        }
        using Launches = std::decay_t<decltype(*full[0].launches)>;
        std::vector<Launches> pieces(nr);
        std::vector<std::vector<uint8_t>> args(nr);
        std::vector<Submission> subs(full, full + nr);
        auto submit = [&](size_t i) {
            const size_t lo = i ? cuts[i-1] : 0, hi = i < cuts.size() ? cuts[i] : count;
            for (size_t t = 0; t < nr; ++t) {
                const auto& s = full[t];
                pieces[t].assign(s.launches->begin()+lo, s.launches->begin()+hi);
                args[t].assign(s.kernargs->begin()+lo*stride, s.kernargs->begin()+hi*stride);
                subs[t].launches = &pieces[t];
                subs[t].kernargs = &args[t];
                subs[t].count = hi-lo;
            }
            return backend.submit_engram_group(subs.data(), nr, stride, why);
        };
        auto drain = [&] {
            bool ok = true;
            for (const auto& s : subs) if (!backend.wait_engram_rank(s.rank, why)) {
                if constexpr (!std::is_same_v<Failure, std::nullptr_t>) if (ok) failed(subs);
                ok = false;
            }
            return ok;
        };
        if (!run(cuts.size(), words, submit, read, drain, publish)) return false;
        const bool sent = submit(cuts.size());
        return drain() && sent;
    }
};
} // namespace vegajet::vmds41
