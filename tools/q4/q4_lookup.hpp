// SPDX-License-Identifier: AGPL-3.0-only
// Drafts copied from the text so far: if the last tokens occurred before, what followed there is the draft. Costs no card time,
// so in code, quotations and edits a round is only the check. Each round takes the source with more expected tokens per ms.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace vegajet::q4 {

class LookupIndex {
public:
    static constexpr size_t kLong = 8, kShort = 3, kMaxMatch = 32;
    struct Hit { size_t next = 0, match = 0; };  // position of the first draft token; number of equal tokens before it
    void append(int32_t t) {
        // The n-gram before t becomes findable only now that something follows it, so a search never finds itself.
        const size_t n = text_.size();
        if (n >= kLong) long_[hash(n, kLong)] = n;
        if (n >= kShort) short_[hash(n, kShort)] = n;
        text_.push_back(t);
    }
    void append(std::span<const int32_t> v) { for (int32_t t : v) append(t); }
    Hit find() const {
        const size_t n = text_.size();
        for (const auto& [len, map] : {std::pair{kLong, &long_}, std::pair{kShort, &short_}}) {
            if (n < len) continue;
            const auto it = map->find(hash(n, len));
            if (it == map->end()) continue;
            size_t m = 0;
            while (m < kMaxMatch && m < it->second && text_[it->second - 1 - m] == text_[n - 1 - m]) ++m;
            if (m >= len) return {it->second, m};  // a hash collision fails here
        }
        return {};
    }
    const std::vector<int32_t>& text() const { return text_; }

private:
    uint64_t hash(size_t end, size_t len) const {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = end - len; i < end; ++i) h = (h ^ uint32_t(text_[i])) * 1099511628211ull;
        return h;
    }
    std::vector<int32_t> text_;
    std::unordered_map<uint64_t, size_t> long_, short_;
};

class SourceChoice {
public:
    static constexpr int kMax = 7, kBuckets = 4;
    struct Plan { bool lookup = false; int k = 0; };
    static int bucket(size_t match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }
    Plan choose(size_t match, int max_lookup, int mtp_k) const {
        Plan best{false, mtp_k};
        double reach = 1, sum = 1;
        for (int i = 0; i < mtp_k; ++i) reach *= mtp_p_[i], sum += reach;
        double rate = sum / mtp_ms_[mtp_k];
        reach = sum = 1;
        for (int k = 1; match && k <= max_lookup; ++k) {
            reach *= look_p_[bucket(match)], sum += reach;
            if (sum / look_ms_[k] > rate) best = {true, k}, rate = sum / look_ms_[k];
        }
        return best;
    }
    void observe(Plan p, size_t match, int accepted, double ms) {
        for (int i = 0; i < p.k && i <= accepted; ++i) {
            double& q = p.lookup ? look_p_[bucket(match)] : mtp_p_[i];
            q += 0.08 * ((i < accepted ? 1.0 : 0.0) - q);
        }
        if (ms > 0) { double& t = p.lookup ? look_ms_[p.k] : mtp_ms_[p.k]; t += 0.1 * (ms - t); }
    }

private:
    std::array<double, kBuckets> look_p_{0.35, 0.6, 0.8, 0.93};
    std::array<double, kMax> mtp_p_{0.8, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6};
    // ms per round, measured with build54; both adapt while running
    std::array<double, kMax + 1> look_ms_{5.3, 6.7, 7.7, 8.5, 10.5, 11.5, 12.3, 13.0}, mtp_ms_{5.3, 6.9, 8.2, 9.5, 12.0, 13.5, 15.0, 16.0};
};

// How many drafts of the draft layer a round makes. Its margin (best minus second-best score) tells how likely a draft holds;
// a draft is checked only if it brings more tokens than the time for its row would bring otherwise.
class DraftOdds {
public:
    static constexpr int kDepth = 7, kBuckets = 9;
    static int bucket(float m) {
        constexpr std::array<float, kBuckets - 1> edge{0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 10.0f};
        return int(std::upper_bound(edge.begin(), edge.end(), m) - edge.begin());
    }
    bool all = false;  // to collect data: always make and check every draft
    DraftOdds() {
        // share of held drafts by margin, measured on 8 texts with 260 to 400 tokens each
        constexpr std::array<double, kBuckets> prior{0.32, 0.41, 0.51, 0.57, 0.65, 0.69, 0.86, 0.97, 0.99};
        for (int b = 0; b < kBuckets; ++b) seen_[b] = 40, hit_[b] = 40 * prior[b];
    }
    double p(float margin) const { return hit_[bucket(margin)] / seen_[bucket(margin)]; }
    double next() const { return held_ / judged_; }  // share of drafts that held lately
    // reach: probability that all drafts up to this one hold; rows: rows of the check without it
    bool keep(double reach, int rows) const { return all || reach > rate() * row_ms(rows); }
    // Is another draft worth its time? Its margin is not known yet: the share of drafts that held in this text stands for it.
    bool more(double reach, int rows) const { return all || reach * held_ / judged_ > rate() * (row_ms(rows) + draft_ms_); }
    void learn(float margin, bool ok) {
        double &h = hit_[bucket(margin)], &n = seen_[bucket(margin)];
        h = h * 0.995 + ok, n = n * 0.995 + 1;
        held_ = held_ * 0.98 + ok, judged_ = judged_ * 0.98 + 1;
    }
    void time(int drafts, double draft_ms, int rows, double check_ms, int emitted) {
        if (!(check_ms > 0)) return;
        if (drafts) draft_ms_ += 0.05 * (draft_ms / drafts - draft_ms_);
        check_ms_[rows] += 0.05 * (check_ms - check_ms_[rows]);
        tok_ = tok_ * 0.97 + emitted, ms_ = ms_ * 0.97 + draft_ms + check_ms;
    }

private:
    static constexpr double kBold = 0.8;  // below 1: a longer round also saves the fixed part of the next one; best of 0.4 to 1.2 on the same texts
    double rate() const { return kBold * tok_ / ms_; }
    double row_ms(int rows) const { return std::max(0.0, check_ms_[rows + 1] - check_ms_[rows]); }
    std::array<double, kBuckets> hit_{}, seen_{};
    double held_ = 7, judged_ = 10;
    std::array<double, kDepth + 2> check_ms_{0, 4.9, 6.2, 7.05, 8.0, 9.4, 10.0, 10.6, 11.2};  // by rows, build58; adapts
    double draft_ms_ = 0.4, tok_ = 15, ms_ = 55;
};

struct LookupStats { uint64_t rounds = 0, drafted = 0, accepted = 0, mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
    struct Seen { int depth; float margin; bool ok; };
    std::vector<Seen> log;  // every gated draft whose true token is known
};

// Like m5n::spec_decode: greedy, the output does not depend on where the drafts come from.
// adaptive: mtp_k is only the upper limit, DraftOdds decides draft by draft.
// emit(token) gets every new token and ends the text by returning false; the chat may then hold more tokens than were emitted.
// Backend: mtp_draft(pending, k, out), mtp_draft_one(token, depth, margin), expect_drafts(k), lookup_draft(pending, drafts), verify(in, argmax), rollback(keep).
template <class Backend, class Clock, class Emit>
std::vector<int32_t> lookup_decode(Backend& be, std::span<const int32_t> prompt, int32_t first, size_t max_new, int mtp_k, int max_lookup,
                                   LookupStats& st, Clock&& now_ms, bool adaptive, Emit&& emit) {
    std::vector<int32_t> out;
    if (!max_new) return out;
    max_lookup = std::min(max_lookup, SourceChoice::kMax);
    LookupIndex idx;
    idx.append(prompt);
    idx.append(first);
    SourceChoice choice;
    DraftOdds odds;
    odds.all = std::getenv("VJ_Q4_DRAFT_ALL") != nullptr;
    int last_k = std::min(mtp_k, 3);
    out.push_back(first);
    if (!emit(first)) return out;
    while (out.size() < max_new) {
        const int room = int(std::min<size_t>(max_new - out.size() - 1, SourceChoice::kMax));
        const auto hit = idx.find();
        const int have = hit.match ? int(std::min<size_t>(idx.text().size() - hit.next, size_t(std::min(room, max_lookup)))) : 0;
        auto plan = choice.choose(have ? hit.match : 0, have, std::min(room, adaptive ? last_k : mtp_k));
        std::array<int32_t, SourceChoice::kMax + 1> in{out.back()}, pred{};
        std::array<float, SourceChoice::kMax> margin{};
        int made = 0;
        const double t0 = now_ms();
        if (plan.lookup) {
            std::copy_n(idx.text().begin() + std::ptrdiff_t(hit.next), plan.k, in.begin() + 1);
            be.lookup_draft(in[0], std::span<const int32_t>(in.data() + 1, size_t(plan.k)));
        } else if (adaptive && room && mtp_k) {
            const int limit = std::min({room, mtp_k, DraftOdds::kDepth});
            double reach = 1;
            be.expect_drafts(std::min(last_k, limit));
            for (made = plan.k = 0; made < limit;) {
                in[size_t(made) + 1] = be.mtp_draft_one(in[size_t(made)], made, margin[size_t(made)]);
                reach *= odds.p(margin[size_t(made)]);
                ++made;
                if (!odds.keep(reach, made)) break;
                plan.k = made;
                if (made == limit || !odds.more(reach, made + 1)) break;
            }
            be.expect_drafts(plan.k);
            last_k = std::max(plan.k, 1);
        } else if (plan.k) be.mtp_draft(in[0], plan.k, in.data() + 1);
        const double tc = now_ms();
        be.verify(std::span<const int32_t>(in.data(), size_t(plan.k) + 1), pred.data());
        int a = 0;
        while (a < plan.k && in[size_t(a) + 1] == pred[size_t(a)]) ++a;
        be.rollback(a + 1);
        const double t1 = now_ms();
        choice.observe(plan, hit.match, a, t1 - t0);
        if (made) {
            for (int i = 0; i < made && i <= a; ++i) {
                const bool ok = in[size_t(i) + 1] == pred[size_t(i)];  // true also for the last draft that was not checked
                odds.learn(margin[size_t(i)], ok);
                st.log.push_back({i, margin[size_t(i)], ok});
            }
            odds.time(made, tc - t0, plan.k + 1, t1 - tc, a + 1);
        }
                if (plan.lookup) ++st.rounds, st.drafted += uint64_t(plan.k), st.accepted += uint64_t(a);
        else ++st.mtp_rounds, st.mtp_drafted += uint64_t(plan.k), st.mtp_accepted += uint64_t(a);
        for (int i = 0; i <= a; ++i) {
            out.push_back(pred[size_t(i)]), idx.append(pred[size_t(i)]);
            if (!emit(out.back())) return out;
        }
    }
    return out;
}

template <class Backend, class Clock>
std::vector<int32_t> lookup_decode(Backend& be, std::span<const int32_t> prompt, int32_t first, size_t max_new, int mtp_k, int max_lookup,
                                   LookupStats& st, Clock&& now_ms, bool adaptive = false) {
    return lookup_decode(be, prompt, first, max_new, mtp_k, max_lookup, st, now_ms, adaptive, [](int32_t) { return true; });
}

}  // namespace vegajet::q4
