// SPDX-License-Identifier: AGPL-3.0-only
// CPU only. No HIP runtime, model, or device needed.
#include "core/certified_head_rescan.hpp"
#include "ops/kernels/vj_ds41_head_rescore.hip"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace vegajet::sampling;
using namespace vegajet::sampling::certified_head;
namespace h = vjds41head;
namespace hr = vjds41headrescore;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)

constexpr uint32_t vocab = 129280;
constexpr uint32_t split[] = {0, 43104, 86208, vocab};
constexpr uint32_t nwg = 360;

struct Random {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

// Independent, ascending-ID scatter into the scalar kernel's two planes.
std::vector<Shard> partials(const std::vector<float>& logits) {
    std::vector<Shard> out;
    for (unsigned rank = 0; rank < 3; ++rank) {
        const uint32_t first = split[rank], rows = split[rank + 1] - first;
        uint32_t wire[2 * nwg];
        std::fill_n(wire, nwg, h::as_u32(-INFINITY));
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t g = (i % (8 * nwg)) >> 3;
            if (logits[first + i] > h::as_f32(wire[g])) {
                wire[g] = h::as_u32(logits[first + i]);
                wire[nwg + g] = first + i;
            }
        }
        out.push_back(Shard::scalar(first, rows, wire, sizeof wire));
    }
    return out;
}

Pair top(const std::vector<float>& v) {
    const auto it = std::max_element(v.begin(), v.end());
    return {*it, uint32_t(it - v.begin())};
}

// Dense full sweep. No module score, tie, eligibility or projection helpers.
Pair brute(const std::vector<float>& logits, const PresenceWindow& history, const Rules& rules) {
    std::vector<uint32_t> count(vocab);
    std::vector<float> bias(vocab);
    std::vector<bool> ban(vocab);
    for (auto e : history.counts()) count[e.first] = e.second;
    for (auto e : rules.logit_bias) bias[e.first] = e.second;
    for (auto id : rules.banned) ban[id] = true;
    Pair best;
    for (uint32_t id = 0; id < vocab; ++id) {
        if (ban[id]) continue;
        float v = logits[id];
        if (count[id] && rules.presence) v -= rules.presence;
        if (count[id] && rules.frequency) v -= rules.frequency * float(count[id]);
        if (bias[id]) v += bias[id];
        if (v > best.value) best = {v, id};
    }
    return best;
}

void same(Pair got, Pair want) {
    if (got.id != want.id || h::as_u32(got.value) != h::as_u32(want.value)) {
        std::fprintf(stderr, "got (%u,%a), want (%u,%a)\n", got.id, got.value, want.id, want.value);
        std::abort();
    }
}

void edges() {
    PresenceWindow history(kPresenceWindow);
    history.accept(7); history.accept(7);
    for (uint32_t i = 2; i < kPresenceWindow; ++i) history.accept(3);
    history.accept(2);
    CHECK(history.counts().at(7) == 1);
    history.accept(2);
    CHECK(!history.contains(7) && history.counts().at(2) == 2);
    history.reset();

    std::vector<float> v(26, -100);
    Rules r;
    auto run = [&](bool corrupt = false) {
        Shard s{0, uint32_t(v.size()), std::vector<Pair>(4)};
        for (uint32_t i = 0; i < v.size(); ++i) s.maxima[i / 8].offer(v[i], i);
        return rescan(top(v), {s}, history, r, [&](size_t, const auto& ids) {
            std::vector<float> scores;
            for (auto id : ids) scores.push_back(v[id]);
            if (corrupt) scores.front() = 999;
            return scores;
        });
    };
    v[25] = 100; v[0] = 4; v[8] = 3; v[16] = 2;
    r.banned = {25, 0}; // original threshold would discard every eligible maximum
    r.logit_bias[16] = 1;
    auto z = run();
    CHECK(z.hot == 4 && z.rows == 26);
    same(z.winner, {3, 8});
    r.banned.insert(8); r.banned.insert(16);
    v[24] = 1;
    same(run().winner, {1, 24}); // every partial banned; hidden runner-up in tail
    for (unsigned i = 0; i < v.size(); ++i) r.banned.insert(i);
    CHECK(run().winner.id == UINT32_MAX);
    r = {}; v.assign(26, -100);
    v[0] = -1.e-10f; v[25] = 1;
    r.logit_bias[0] = 1;
    same(run().winner, {1, 0}); // FP32 rounding tie below naive raw - tau
    r = {}; v[0] = -0.f; v[25] = 0.f;
    same(run().winner, {-0.f, 0});
    v[25] = 1.5f;
    r.presence = 1.5f; history.accept(25);
    same(run().winner, {-0.f, 0}); // equality at threshold; lowest ID
    bool rejected = false;
    try { run(true); } catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected); // negative control: altered evaluator must not silently commit
    rejected = false;
    try { Shard::scalar(0, 26, v.data(), 31); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
    std::puts("ring, bans, tail, FP32 ties, malformed scratch and corrupted evaluator: PASS");
}

// Both stock CPU entry points delegate to the SAME serial sum. Also replay
// the actual lane schedules independently on the same staged Q8 activation.
struct Q4 {
    static constexpr unsigned dim = 5120, nb = dim / 32;
    float x[dim], gamma[dim], xd[nb], xd2[nb];
    int8_t q[dim], q2[dim];
    uint32_t w[dim / 8];
    uint16_t scale[nb];
    vjds41spec::HeadArgs a{};

    Q4() {
        Random rng{451};
        for (unsigned i = 0; i < dim; ++i) {
            x[i] = float(int(rng.next() % 8192) - 4096) / 4096;
            gamma[i] = 0.5f + float(rng.next() % 1024) / 1024;
        }
        a.x = uintptr_t(x); a.w = uintptr_t(w); a.ws = uintptr_t(scale);
        a.dim = dim; a.rows = 1; a.eps = 1.e-20f;
        for (auto g : {uintptr_t(0), uintptr_t(gamma)}) {
            a.gamma = g;
            h::head_cpu_activation(a, q, xd);
            hr::head_rescore_cpu_activation(a, q2, xd2);
            CHECK(!std::memcmp(q, q2, sizeof q) && !std::memcmp(xd, xd2, sizeof xd));
        }
    }
    // Stream one deterministic row at a time rather than allocating 372 MB.
    void load(uint32_t id) {
        Random rng{(id + 1) * 2654435761u};
        for (auto& word : w) word = rng.next();
        for (auto& half : scale) half = uint16_t(0x1400u + rng.next() % 3072);
    }
    static float butterfly(float* lanes) {
        for (unsigned mask = 16; mask; mask >>= 1)
            for (unsigned i = 0; i < mask; ++i) lanes[i] += lanes[i + mask];
        return lanes[0];
    }
    float fast() const {
        const auto step = [&](unsigned b, float acc) {
            int dot = 0;
            for (unsigned i = 32 * b; i < 32 * (b + 1); ++i) {
                const int nib = (w[i / 8] >> (4 * (i % 8))) & 15;
                dot += (nib < 8 ? nib : nib - 16) * q[i];
            }
            return std::fma(float(dot), h::f16_to_f32(scale[b]) * xd[b], acc);
        };
        float lane[32]{};
        for (unsigned l = 0; l < 32; ++l) {
            unsigned b = l;
            for (; b + 32 < nb; b += 64) lane[l] = step(b + 32, step(b, lane[l]));
            if (b < nb) lane[l] = step(b, lane[l]);
        }
        return butterfly(lane);
    }
    float rescore() const {
        float lane[32]{};
        for (unsigned l = 0; l < 32; ++l) {
            for (unsigned b = l; b < nb; b += 32) {
                int dot = 0, sum = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    const uint32_t u = w[4 * b + i] ^ 0x88888888u;
                    for (unsigned j = 0; j < 8; ++j) {
                        const int code = q2[32 * b + 8 * i + j];
                        dot += int((u >> (4 * j)) & 15) * code;
                        sum += code;
                    }
                }
                lane[l] = std::fma(float(dot - 8 * sum), h::f16_to_f32(scale[b]) * xd2[b], lane[l]);
            }
        }
        return butterfly(lane);
    }
};

void audit_q4() {
    Q4 fixture;
    std::vector<float> v(vocab);
    unsigned different = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        fixture.load(i);
        const float serial = h::head_cpu_row(fixture.a, fixture.q, fixture.xd, 0);
        const float other = hr::head_rescore_cpu_row(fixture.a, fixture.q2, fixture.xd2, 0);
        CHECK(h::as_u32(serial) == h::as_u32(other));
        v[i] = fixture.fast();
        CHECK(h::as_u32(v[i]) == h::as_u32(fixture.rescore()));
        different += h::as_u32(serial) != h::as_u32(v[i]);
    }
    CHECK(different > 0);
    const Pair raw = top(v);
    PresenceWindow history(kPresenceWindow);
    history.accept(raw.id);
    Rules r;
    r.presence = 1.5f;
    const auto shards = partials(v);
    unsigned calls = 0, evaluated = 0;
    auto z = rescan(raw, shards, history, r, [&](size_t rank, const auto& ids) {
        return stock_rescore(shards[rank], ids, [&](const StockCandidates& cand) {
            // Emulate the stock 256-slot kernel's local filter and SoA output.
            ++calls;
            StockPart part{};
            for (unsigned wg = 0; wg < hr::kGridWgs; ++wg) {
                float best = NAN;
                uint32_t winner = UINT32_MAX;
                for (unsigned j = wg * 8; j < (wg + 1) * 8; ++j) {
                    const uint32_t id = cand[2 * j + 1];
                    if (id < split[rank] || id >= split[rank + 1]) continue;
                    fixture.load(id);
                    h::head_merge(best, winner, fixture.rescore(), id);
                    ++evaluated;
                }
                part[wg] = h::as_u32(best);
                part[hr::kGridWgs + wg] = winner;
            }
            return part;
        });
    });
    same(z.winner, brute(v, history, r));
    CHECK(evaluated == z.rows);
    std::printf("Q4 dim=5120: %u/%u stock helper pairs and lane pairs identical; serial vs butterfly differs on %u; "
                "rescan %u/%u WGs, %u rows, %u stock calls: PASS\n",
                vocab, vocab, different, z.hot, z.groups, z.rows, calls);
}

void sweep() {
    Random rng{0x41f3a5u};
    constexpr unsigned trials = 1250;
    std::vector<float> v(vocab);
    const char* names[] = {"peaked", "medium", "flat", "tied"};
    PresenceWindow history(kPresenceWindow);
    for (unsigned kind = 0; kind < 4; ++kind) for (float tau : {1.5f, 3.f}) {
        uint64_t hot = 0, rows = 0;
        unsigned flips = 0, redraws = 0, max_hot = 0, below_two = 0;
        for (unsigned t = 0; t < trials; ++t) {
            // Exponential upper tails; flat uniform; integer bins with forced
            // cross-rank ties. Dyadic grid also permits a literal tau check.
            for (float& x : v) {
                const float u = float(rng.next()) * 0x1p-32f;
                if (kind == 2) x = u - 0.5f;
                else x = -std::log(u) * (kind == 0 ? 3.f : 1.5f);
                x = kind == 3 ? std::floor(x) : std::floor(x * 4096) / 4096;
            }
            if (kind == 3) {
                const float high = top(v).value;
                v[rng.next() % split[1]] = high;
                v[split[2] + rng.next() % (vocab - split[2])] = high;
            }
            const Pair raw = top(v);
            const auto shards = partials(v);
            // Full sliding window, four occurrences per token; usually
            // include the raw winner to exercise actual rank changes.
            history.reset();
            for (unsigned i = 0; i < kPresenceWindow / 4; ++i) {
                const uint32_t id = (raw.id + (t % 5 == 0) + 31 * i) % vocab;
                for (int j = 0; j < 4; ++j) history.accept(id);
            }
            Rules rules;
            rules.presence = tau;
            if (t % 4) {
                rules.presence = (t % 4 == 2 ? -0.5f : 0.5f) * tau;
                rules.frequency = (t % 4 == 3 ? -1.f : 1.f) * tau / 16;
                rules.logit_bias[raw.id] = -tau / 8;
                rules.logit_bias[(raw.id + 1 + rng.next() % (vocab - 1)) % vocab] = tau / 8;
            }
            if (t % 11 == 0) { rules.banned.insert(raw.id); ++redraws; }
            const auto want = brute(v, history, rules);
            float anchor = -INFINITY;
            for (const auto& s : shards) for (Pair p : s.maxima)
                if (!rules.banned.count(p.id)) anchor = std::max(anchor, p.value);
            unsigned expected = 0;
            for (const auto& s : shards) for (Pair p : s.maxima) expected += p.value >= anchor - tau;
            const auto z = rescan(raw, shards, history, rules, [&](size_t rank, const auto& ids) {
                std::vector<float> scores;
                scores.reserve(ids.size());
                for (auto i : ids) {
                    CHECK(i < shards[rank].rows);
                    CHECK(shards[rank].maxima[(i % 2880) / 8].value >= anchor - tau);
                    scores.push_back(v[split[rank] + i]);
                }
                return scores;
            });
            CHECK(z.tau == tau && z.hot == expected && z.groups == 3 * nwg);
            same(z.winner, want);
            flips += raw.id != want.id;
            hot += z.hot; rows += z.rows;
            max_hot = std::max(max_hot, z.hot);
            below_two += z.hot * 100 < 2 * z.groups;
        }
        const double pct = 100. * hot / (trials * 3 * nwg);
        std::printf("%-6s tau=%.1f %u/%u exact, flips=%u bans=%u hot=%.4f%% max=%u/1080 <2%%=%u mean_rows=%.1f\n",
                    names[kind], tau, trials, trials, flips, redraws, pct, max_hot, below_two, double(rows) / trials);
        if (kind < 2) CHECK(pct < 2.);
        if (kind == 2) CHECK(pct == 100.);
    }
}
} // namespace

int main() {
    edges();
    audit_q4();
    sweep();
    std::puts("10000/10000 (100.000%) exact IDs and score bits: PASS");
}
