// SPDX-License-Identifier: AGPL-3.0-only
// D04 and D05. Included only by a pinned, private experimental HY41 build.
#pragma once
#include "core/hy41_copy_draft.hpp"  // stock reverse scan + unmodified D01 decisions
#include "core/hy41_draft_skip.hpp"
#include "core/hy41_row_steps.hpp"
#include "suffix.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vegajet::hy41::width_trial {
using Tokens = std::vector<uint32_t>;
using Suffix = trials::IncrementalSuffixAutomaton;
static_assert(kCopyMin == trials::kCopyMin && kCopyMax == trials::kCopyMax);
enum class Mode { adaptive4, cap2, fixed1, fixed2, fixed4, fixed2gate };
enum class Route { stock, indexed, suffix, dfly };
inline constexpr const char* modes[] = {"adaptive4", "cap2", "fixed1", "fixed2", "fixed4", "fixed2gate"};
inline constexpr const char* routes[] = {"stock", "indexed", "suffix", "dfly"};

struct Policy {
    Mode mode;
    Route route;
    constexpr uint32_t cap() const {
        if (mode == Mode::fixed1) return 1u;
        return mode == Mode::fixed2 || mode == Mode::fixed2gate || mode == Mode::cap2 ? 2u : 4u;
    }
    constexpr bool copies() const { return route != Route::dfly && cap()>1; }
    // A fixed-width diagnostic computes all three slots in the fixed2 control.
    // Never use skipped IDs as proposals. The incumbent retains the
    // forced 500-round refresh and its original shared host/card FP32 threshold.
    constexpr float limit(uint32_t age, float confidence) const {
        // The native launch validator allows at most 1.0. Saturation is legal
        // and keeps extra slots alive. The target still verifies just slot 0.
        if (mode==Mode::fixed2gate) return 1.f;
        return age >= 500u || mode == Mode::fixed2 || mode == Mode::fixed4 ? 0.f : confidence;
    }
    struct Decision { uint32_t k, computed; };
    Decision decide(const uint32_t* ids, const float* confidence, uint32_t n,
                    float device_limit, uint32_t target_bound) const {
        if (!ids || !confidence || n!=draft::kDraftSlots || target_bound<2u || target_bound>cap() ||
            !(device_limit>=0.f && device_limit<=1.f) ||
            (mode==Mode::fixed2gate && device_limit!=1.f) ||
            ((mode==Mode::fixed2 || mode==Mode::fixed4) && device_limit!=0.f) ||
            ((mode==Mode::adaptive4 || mode==Mode::cap2) && device_limit!=0.f && device_limit!=.8f))
            throw std::logic_error("width trial: incompatible launch profile");
        for (uint32_t m=0;m<n;++m)
            if (!(confidence[m]>=0.f && confidence[m]<=1.f))
                throw std::logic_error("width trial: invalid slot confidence");
        if (!draft::draft_slots_ok(ids,confidence,n,device_limit))
            throw std::logic_error("width trial: invalid slot marker or ID");
        const uint32_t computed=draft::draft_slots_needed(confidence,n,device_limit);
        const uint32_t proposed = mode==Mode::fixed2gate ? rows_for(confidence,1u,0.f)
                                                        : rows_for(confidence,n,device_limit);
        const uint32_t k=std::min(target_bound,proposed);
        if (k>computed+1u || (mode==Mode::fixed2gate && k!=2u))
            throw std::logic_error("width trial: attempt to verify uncomputed slot");
        return {k,computed};
    }
};

struct Session {
    std::unique_ptr<Suffix> sam;
    std::string id;
    bool valid = false;
    // Called at the start of every GEN before prefill can cancel or throw.
    bool consume() {
        const bool ok = valid;
        valid = false;
        return ok;
    }
};

struct Stats {
    uint64_t queries=0, matched=0, matched_len=0, appended=0, rebuilds=0, resumed=0, fallback=0;
    uint64_t update_ns=0, query_ns=0;
    std::array<uint32_t, 4> count{}, commits{};
    std::array<double, 4> verify_us{};
};

// One immutable committed prefix per request. Native generation never mutates
// old IDs during a request. Only the exact session seam is checked linearly.
class Request {
    using Clock = std::chrono::steady_clock;
    static uint64_t elapsed(Clock::time_point t) {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count());
    }
    Session& s;
    Policy policy;
    bool copy_allowed, index_on, sam_on, opened=false, sealed=false;
    uint64_t state_limit;
    CopyDraftIndex index;  // never survives a request
    struct Receipt {
        uint32_t pos,computed,k;
        std::array<uint32_t,draft::kDraftSlots> token,confidence_bits;
    };
    std::vector<Receipt> receipts;
    bool update(const Tokens& tokens) {
        if (!sam_on) return false;
        const auto start = Clock::now();
        if (!s.sam) {
            s.sam = std::make_unique<Suffix>(state_limit);
            ++stats.rebuilds;
        }
        const size_t n = s.sam->text().size();
        if (n > tokens.size()) throw std::logic_error("width trial: committed IDs shrank mid-request");
        const size_t add = tokens.size()-n;
        if (add && !s.sam->append_batch(tokens.data()+n, add)) {
            s.sam.reset();  // failed clone or configured bound; never query partial state
            sam_on = false;
        } else stats.appended += add;
        stats.update_ns += elapsed(start);
        return sam_on;
    }
public:
    Stats stats;
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Session& session, bool previously_valid, Policy p, const std::string& id,
            bool fresh, bool live, const Tokens& prompt, uint32_t from, uint32_t remaining,
            bool allowed, uint64_t max_states=2097152u)
        : s(session), policy(p), copy_allowed(allowed && p.copies()),
          index_on(allowed && p.route==Route::indexed && from>=60000u && remaining>=64u),
          sam_on(allowed && p.route==Route::suffix && p.copies()), state_limit(max_states) {
        const auto start = Clock::now();
        if (s.valid) throw std::logic_error("width trial: missing GEN boundary");
        // No cache sharing across unnamed sessions. Never carry a snapshot,
        // RAM restore, fresh prompt, cancelled request, branch or rewind.
        const bool same = previously_valid && sam_on && live && !id.empty() && id==s.id &&
                          !fresh && s.sam && s.sam->text().size()<=prompt.size() &&
                          std::equal(s.sam->text().begin(), s.sam->text().end(), prompt.begin());
        if (!same) s.sam.reset();
        else ++stats.resumed;
        s.id = sam_on ? id : "";
        stats.update_ns += elapsed(start);
    }
    uint32_t lookup(const Tokens& tokens, uint32_t want, uint32_t* copied) {
        if (sealed || tokens.empty() || !copied || !want || want>=policy.cap() || !copy_allowed)
            throw std::logic_error("width trial: invalid proposal request");
        opened = true;
        const bool sam = update(tokens);
        const auto start = Clock::now();
        uint32_t match = 0;
        if (sam) {
            if (s.sam->lookup(want, copied)) match = s.sam->match_length();
        } else if (index_on) {
            match = index.lookup(tokens, want, copied);
        } else {
            if (policy.route!=Route::stock) ++stats.fallback;
            match = copy_drafts(tokens, want, copied);
        }
        stats.query_ns += elapsed(start);
        ++stats.queries;
        stats.matched += match>0;
        stats.matched_len += match;
        return match;
    }
    // Both arms retain all three slots. With exact saturation, the second
    // slot decides whether the third is computed. A slot-zero-only record
    // cannot distinguish that path from a corrupt two-slot receipt.
    void capture(uint32_t pos, const uint32_t* tokens, const float* confidence, Policy::Decision d) {
        if (sealed || (!receipts.empty() && receipts.back().pos>=pos) ||
            (policy.mode!=Mode::fixed2 && policy.mode!=Mode::fixed2gate) ||
            d.k!=2 || !tokens || !confidence || d.computed<1u || d.computed>draft::kDraftSlots)
            throw std::logic_error("width trial: invalid paired receipt");
        Receipt r{pos,d.computed,d.k,{},{}};
        for (uint32_t m=0;m<draft::kDraftSlots;++m) {
            r.token[m]=tokens[m];
            r.confidence_bits[m]=std::bit_cast<uint32_t>(confidence[m]);
            if (m>=d.computed && (r.token[m]!=draft::kDraftSkipped || r.confidence_bits[m]!=0))
                throw std::logic_error("width trial: inconsistent skipped slot");
        }
        receipts.push_back(r);
    }
    void round(uint32_t k, uint32_t committed, double us) {
        if (sealed || !k || k>policy.cap() || !committed || committed>k || !(us>=0) || !std::isfinite(us))
            throw std::logic_error("width trial: invalid verification sample");
        ++stats.count[k-1];
        stats.commits[k-1] += committed;
        stats.verify_us[k-1] += us;
    }
    void finish(const Tokens& tokens, bool complete) {
        if (sealed) throw std::logic_error("width trial: double commit");
        sealed = true;
        if (complete && sam_on && opened && !s.id.empty() && update(tokens)) s.valid=true;
        else if (!complete) s.sam.reset();
    }
    uint64_t bytes() const { return s.sam ? s.sam->memory_bytes() : index.memory_bytes(); }
    uint64_t states() const { return s.sam ? s.sam->states() : 0u; }
    uint64_t transitions() const { return s.sam ? s.sam->transitions() : 0u; }
    uint64_t chain_fallbacks() const { return index.chain_fallbacks(); }
    void report(size_t entry, const char* name) const {
        if (!sealed) throw std::logic_error("width trial: unsealed request");
        // This is a separate diagnostic line. Keep native SPEC/COPY/VERIFY unchanged.
        auto u=[](uint64_t x){return static_cast<unsigned long long>(x);};
        const auto& a=stats;
        for (const auto& row:receipts)
            std::printf("HY41WIDTH_SLOT %zu %s %u %u %u %u %08x %u %08x %u %08x\n",entry,name,row.pos,
                        row.computed,row.k,row.token[0],row.confidence_bits[0],row.token[1],
                        row.confidence_bits[1],row.token[2],row.confidence_bits[2]);
        std::printf("HY41WIDTH %zu %s %s %s q=%llu hit=%llu len=%llu append=%llu rebuild=%llu resume=%llu "
                    "fallback=%llu chain=%llu bytes=%llu states=%llu edges=%llu update_ns=%llu query_ns=%llu "
                    "rounds=%u,%u,%u,%u commits=%u,%u,%u,%u verify_us=%.3f,%.3f,%.3f,%.3f\n",
                    entry,name,modes[unsigned(policy.mode)],routes[unsigned(policy.route)],
                    u(a.queries),u(a.matched),u(a.matched_len),u(a.appended),u(a.rebuilds),u(a.resumed),
                    u(a.fallback),u(chain_fallbacks()),u(bytes()),u(states()),u(transitions()),
                    u(a.update_ns),u(a.query_ns),
                    a.count[0],a.count[1],a.count[2],a.count[3],
                    a.commits[0],a.commits[1],a.commits[2],a.commits[3],
                    a.verify_us[0],a.verify_us[1],a.verify_us[2],a.verify_us[3]);
    }
};
}  // namespace vegajet::hy41::width_trial
