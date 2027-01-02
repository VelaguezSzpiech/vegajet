// SPDX-License-Identifier: AGPL-3.0-only
// One list of everything an engine puts on its cards, checked before the first allocation.
// The engine names each block with the size its own sizing code gives; nothing here re-derives a formula. Blocks of a pool lie inside one reserved
// buffer: the card pays for the pool, and the blocks have to fit into it. What the driver takes unseen by the engine is a block of its own, and says
// whether it was measured. Elastic blocks (expert slots, prefix cache) get as many units as fit, in the order in which they were added.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vegajet::planning {

class CardMemory {
public:
    static constexpr int kOwnBuffer = -1;
    struct Result {
        bool fits = false;
        std::vector<std::string> refuse;       // one sentence for each reason
        std::vector<uint64_t> total, left;     // per card; left: up to the limit, 0 if it does not fit
        std::vector<uint32_t> units;           // per elastic block
    };
    // limit: what this process may use on each card, already without what others use and what must stay free
    explicit CardMemory(std::vector<uint64_t> limit, uint64_t round = 4096) : limit_(std::move(limit)), round_(round) {
        if (limit_.empty() || !round_) throw std::invalid_argument("card memory: no cards or no rounding");
    }
    int pool(std::string name, std::vector<uint64_t> bytes, uint64_t align = 256) {
        if (!align) throw std::invalid_argument("card memory: " + name + ": alignment 0");
        pools_.push_back({std::move(name), each(bytes), align});
        return int(pools_.size()) - 1;
    }
    void add(std::string name, std::vector<uint64_t> bytes, int pool = kOwnBuffer) { check(pool); blocks_.push_back({std::move(name), each(bytes), pool, false, true}); }
    void driver(std::vector<uint64_t> bytes, bool measured) { blocks_.push_back({"driver", each(bytes), kOwnBuffer, true, measured}); }
    void elastic(std::string name, std::vector<uint64_t> unit, uint32_t min, uint32_t max, int pool = kOwnBuffer) {
        check(pool);
        if (min > max || max == 0) throw std::invalid_argument("card memory: " + name + ": wrong range");
        elastic_.push_back({std::move(name), each(unit), min, max, pool});
    }

    Result plan() const {
        Result r;
        const size_t n = limit_.size();
        std::vector<uint64_t> own(n, 0);
        std::vector<std::vector<uint64_t>> in(pools_.size(), std::vector<uint64_t>(n, 0));
        for (const auto& p : pools_) for (size_t c = 0; c < n; ++c) own[c] = sum(own[c], up(p.bytes[c], round_));
        const auto put = [&](const std::vector<uint64_t>& b, int pool, uint64_t k) {
            for (size_t c = 0; c < n; ++c) {
                uint64_t& at = pool < 0 ? own[c] : in[size_t(pool)][c];
                at = sum(at, up(times(b[c], k), pool < 0 ? round_ : pools_[size_t(pool)].align));
            }
        };
        const auto room = [&] {
            for (size_t c = 0; c < n; ++c) {
                if (own[c] > limit_[c]) return false;
                for (size_t p = 0; p < pools_.size(); ++p) if (in[p][c] > pools_[p].bytes[c]) return false;
            }
            return true;
        };
        for (const auto& b : blocks_) put(b.bytes, b.pool, 1);
        // the minimum of every elastic block comes first, so that an early one cannot starve a later one
        for (const auto& e : elastic_) put(e.unit, e.pool, e.min), r.units.push_back(e.min);
        if (room())
            for (size_t i = 0; i < elastic_.size(); ++i) {
                const auto& e = elastic_[i];
                const auto own0 = own; const auto in0 = in;
                uint32_t lo = 0, hi = e.max - e.min;                // more units on top of the minimum
                while (lo < hi) {
                    const uint32_t mid = lo + (hi - lo + 1) / 2;
                    own = own0, in = in0, put(e.unit, e.pool, mid);
                    if (room()) lo = mid; else hi = mid - 1;
                }
                own = own0, in = in0, put(e.unit, e.pool, lo), r.units[i] += lo;
            }
        for (size_t c = 0; c < n; ++c) {
            if (own[c] > limit_[c]) r.refuse.push_back("card " + std::to_string(c) + " needs " + gib(own[c]) + " GiB, allowed are " + gib(limit_[c]));
            for (size_t p = 0; p < pools_.size(); ++p)
                if (in[p][c] > pools_[p].bytes[c]) r.refuse.push_back("card " + std::to_string(c) + ": " + pools_[p].name + " holds " + gib(pools_[p].bytes[c]) + " GiB, its blocks need " + gib(in[p][c]));
            r.left.push_back(own[c] > limit_[c] ? 0 : limit_[c] - own[c]);
        }
        r.total = own, r.fits = r.refuse.empty();
        return r;
    }

    std::string table(const Result& r) const {
        std::string s = "card memory in GiB\n";
        const auto row = [&](const std::string& name, const std::vector<uint64_t>& b, const std::string& note) {
            char t[80]; std::snprintf(t, sizeof t, "  %-30.30s", name.c_str()); s += t;
            for (uint64_t x : b) { std::snprintf(t, sizeof t, " %8.3f", double(x) / kGiB); s += t; }
            s += note.empty() ? "\n" : "  " + note + "\n";
        };
        for (const auto& p : pools_) row(p.name, p.bytes, "reserved as a whole");
        for (const auto& b : blocks_) row(b.name, b.bytes, b.pool >= 0 ? "in " + pools_[size_t(b.pool)].name : b.driver ? b.measured ? "measured" : "ASSUMED" : "");
        for (size_t i = 0; i < elastic_.size(); ++i) {
            auto b = elastic_[i].unit; for (auto& x : b) x = times(x, r.units.at(i));
            row(elastic_[i].name, b, std::to_string(r.units[i]) + " units" + (elastic_[i].pool >= 0 ? ", in " + pools_[size_t(elastic_[i].pool)].name : ""));
        }
        row("total", r.total, ""), row("left", r.left, "");
        for (const auto& x : r.refuse) s += "  DOES NOT FIT: " + x + "\n";
        return s;
    }

private:
    static constexpr double kGiB = double(1ull << 30);
    struct Pool { std::string name; std::vector<uint64_t> bytes; uint64_t align; };
    struct Block { std::string name; std::vector<uint64_t> bytes; int pool; bool driver, measured; };
    struct Elastic { std::string name; std::vector<uint64_t> unit; uint32_t min, max; int pool; };
    static uint64_t sum(uint64_t a, uint64_t b) { if (b > std::numeric_limits<uint64_t>::max() - a) throw std::overflow_error("card memory: size too large"); return a + b; }
    static uint64_t times(uint64_t a, uint64_t k) { if (k && a > std::numeric_limits<uint64_t>::max() / k) throw std::overflow_error("card memory: size too large"); return a * k; }
    static uint64_t up(uint64_t x, uint64_t to) { return sum(x, to - 1) / to * to; }
    static std::string gib(uint64_t x) { char t[32]; std::snprintf(t, sizeof t, "%.3f", double(x) / kGiB); return t; }
    std::vector<uint64_t> each(std::vector<uint64_t>& b) const {       // one number stands for all cards
        if (b.size() == 1) b.resize(limit_.size(), b[0]);
        if (b.size() != limit_.size()) throw std::invalid_argument("card memory: sizes for another number of cards");
        return b;
    }
    void check(int pool) const { if (pool < kOwnBuffer || pool >= int(pools_.size())) throw std::invalid_argument("card memory: unknown pool"); }
    std::vector<uint64_t> limit_;
    uint64_t round_;
    std::vector<Pool> pools_;
    std::vector<Block> blocks_;
    std::vector<Elastic> elastic_;
};

}  // namespace vegajet::planning
