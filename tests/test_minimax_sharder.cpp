// SPDX-License-Identifier: AGPL-3.0-only
// Discrete minimax bandwidth partitioning (core/sharder.hpp minimax_tiles / minimax_rows) and its use by the TP
// planner:
//   * the exact TP=3 row splits at measured 871 : 745 : 871 GB/s for the three quanta the plan uses (16 for the
//     512-row expert FF, 32 for a dense FF, 64 for a vocabulary);
//   * a randomised property run (fixed seed, thousands of cases, P=1..8, N=1..500000, quantum in 8..256) that
//     checks the exact sum, contiguity / coverage, quantum alignment, and minimax optimality -- no rank can be
//     relieved by taking one tile from another, plus a brute-force optimum for the small cases;
//   * the edge cases: T == 0, P == 0, P == 1, all-zero bandwidths, a single zero-bandwidth rank, 1 : 1000 : 1;
//   * a case where minimax and the legacy largest-remainder apportion() disagree, with both answers asserted;
//   * the planner path itself: plan_tp3()'s FFN / expert / vocab rows are the minimax split, not largest remainder.
#include "core/hw_profile.hpp"
#include "core/sharder.hpp"
#include "core/tp3_plan.hpp"
#include "ops/layer_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace vegajet;
using shard::minimax_rows;
using shard::minimax_tiles;
using shard::Range;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    }
}

std::string join(const std::vector<uint64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " / " : "") + std::to_string(v[i]);
    return s;
}

std::vector<uint64_t> sizes_of(const std::vector<Range>& r) {
    std::vector<uint64_t> v;
    for (const auto& x : r) v.push_back(x.size());
    return v;
}

double slowest(const std::vector<uint64_t>& t, const std::vector<double>& bw) {
    double m = 0.0;
    for (size_t i = 0; i < t.size(); ++i) m = std::max(m, static_cast<double>(t[i]) / bw[i]);
    return m;
}

// Minimax local optimality: moving one tile from the worst-loaded rank to any other must not lower the slowest
// rank's load, i.e. t_a / R_a <= (t_b + 1) / R_b for every ordered pair (a, b). The property is stated as a
// transfer rather than in the reflexive form t_a / R_a >= (t_a + 1) / R_a, which no vector can satisfy.
bool no_improving_move(const std::vector<uint64_t>& t, const std::vector<double>& bw, std::string* why) {
    for (size_t a = 0; a < t.size(); ++a) {
        if (!(bw[a] > 0.0)) continue;  // a rank measured at zero bandwidth holds nothing to give away
        const double load_a = static_cast<double>(t[a]) / bw[a];
        for (size_t b = 0; b < t.size(); ++b) {
            if (!(bw[b] > 0.0)) continue;  // handing a tile to a zero-bandwidth rank only raises the maximum
            const double after = static_cast<double>(t[b] + 1) / bw[b];
            if (load_a > after * (1.0 + 1e-12)) {
                if (why)
                    *why = "rank " + std::to_string(a) + " holds " + std::to_string(t[a]) + " (" +
                           std::to_string(load_a) + " per GB/s) while rank " + std::to_string(b) +
                           " would take one more for " + std::to_string(after);
                return false;
            }
        }
    }
    return true;
}

// Smallest slowest-rank load over every integer vector with the same total; only for the brute-force cases.
void best_composition(const std::vector<double>& bw, size_t pos, uint64_t left, std::vector<uint64_t>& cur,
                      double& best) {
    if (pos + 1 == bw.size()) {
        cur[pos] = left;
        best = std::min(best, slowest(cur, bw));
        return;
    }
    for (uint64_t k = 0; k <= left; ++k) {
        cur[pos] = k;
        best_composition(bw, pos + 1, left - k, cur, best);
    }
}

bool brute_force_optimal(const std::vector<uint64_t>& t, const std::vector<double>& bw) {
    const uint64_t total = std::accumulate(t.begin(), t.end(), uint64_t{0});
    std::vector<uint64_t> cur(t.size(), 0);
    double best = 1e300;
    best_composition(bw, 0, total, cur, best);
    return slowest(t, bw) <= best * (1.0 + 1e-12);
}

ops::ModelDesc split_model() {
    ops::ModelDesc m;
    m.arch = "minimax-split";
    m.d_model = 2048;
    m.vocab = 248320;
    m.dense_ff = 14336;
    m.attn = {16, 2, 128};
    m.moe = {64, 8, 512, 512, ops::ExpertShard::SplitFf};
    m.mixer.assign(4, ops::MixerKind::Gqa);
    m.ffn.assign(4, ops::FfnKind::Moe);
    m.ffn[0] = ops::FfnKind::Dense;  // one dense layer so the FF rows are split too
    return m;
}

} // namespace

int main() {
    const std::vector<double> bw3 = {871.0, 745.0, 871.0};

    // ---- the acceptance splits: measured 871 : 745 : 871 GB/s on three ranks.
    struct Acceptance { uint64_t rows, quantum; uint64_t want[3]; };
    for (const Acceptance& c : {Acceptance{512, 16, {176, 160, 176}},
                                Acceptance{14336, 32, {5024, 4288, 5024}},
                                Acceptance{248320, 64, {86976, 74368, 86976}}}) {
        const auto r = minimax_rows(c.rows, c.quantum, bw3);
        const auto s = sizes_of(r);
        const auto tiles = minimax_tiles(c.rows / c.quantum + (c.rows % c.quantum ? 1 : 0), bw3);
        std::printf("  N=%llu q=%llu -> %s (tiles %s)\n", (unsigned long long)c.rows,
                    (unsigned long long)c.quantum, join(s).c_str(), join(tiles).c_str());
        check(s.size() == 3, "one range per rank");
        check(s.size() == 3 && s[0] == c.want[0] && s[1] == c.want[1] && s[2] == c.want[2],
              "TP=3 split at 871 : 745 : 871", join(s));
        check(s[0] + s[1] + s[2] == c.rows, "the ranges cover the tensor exactly", join(s));
    }

    // ---- minimax vs the legacy largest-remainder split. 6 tiles at 1000 : 600 : 1000 GB/s: largest remainder hands
    // the leftover tile to the rank with the biggest fractional remainder (2.31 / 1.38 / 2.31 -> 2 / 2 / 2), which
    // makes the 600 GB/s card the wall at 2/600 while the fast cards idle at 2/1000. Minimax instead gives a fast
    // card that tile (3 / 1 / 2) and the wall drops to 3/1000 -- 10.0 % faster, and no integer split of 6 does
    // better (0.0029 per GB/s would need sum <= 5 tiles).
    {
        const std::vector<double> bw = {1000.0, 600.0, 1000.0};
        const auto legacy = shard::apportion(6, bw);
        const auto best = minimax_tiles(6, bw);
        std::printf("  apportion 6 tiles at 1000:600:1000 -> %s (slowest rank %.2e per GB/s)\n", join(legacy).c_str(),
                    slowest(legacy, bw));
        std::printf("  minimax   6 tiles at 1000:600:1000 -> %s (slowest rank %.2e per GB/s)\n", join(best).c_str(),
                    slowest(best, bw));
        check(legacy == std::vector<uint64_t>({2, 2, 2}), "largest remainder balances the remainders, not the wall",
              join(legacy));
        check(best == std::vector<uint64_t>({3, 1, 2}), "minimax moves the tiles to the cards that can carry them",
              join(best));
        check(best != legacy, "the two rules disagree on this split");
        check(slowest(best, bw) < slowest(legacy, bw) * 0.95, "minimax lowers the slowest rank's load",
              std::to_string(slowest(best, bw)) + " vs " + std::to_string(slowest(legacy, bw)));
    }

    // ---- edge cases.
    {
        const std::vector<double> bw = {871.0, 745.0, 871.0};
        check(minimax_tiles(0, bw) == std::vector<uint64_t>({0, 0, 0}), "T == 0 apportions nothing");
        check(minimax_tiles(5, {}).empty(), "P == 0 returns no ranks");
        check(minimax_rows(4096, 32, {}).empty(), "P == 0 returns no ranges");
        check(minimax_tiles(7, {5.0}) == std::vector<uint64_t>({7}), "P == 1 keeps the whole tensor");
        check(sizes_of(minimax_rows(1000, 32, {5.0})) == std::vector<uint64_t>({1000}),
              "P == 1 rows are one clamped range");
        // No measurement at all: the whole tensor stays on rank 0 instead of dividing by zero.
        check(minimax_tiles(7, {0.0, 0.0, 0.0}) == std::vector<uint64_t>({7, 0, 0}),
              "all-zero bandwidths fall back to rank 0");
        check(sizes_of(minimax_rows(1000, 32, {0.0, 0.0, 0.0})) == std::vector<uint64_t>({1000, 0, 0}),
              "all-zero bandwidths keep the rows on rank 0");
        // One dead card: it never receives a tile while the others still have work -- and the leftover tile goes to
        // the 1000 GB/s card, whose 1000/1000 load is below the 1/1 a single tile would cost the 1 GB/s rank.
        const auto one = minimax_tiles(1000, {1.0, 0.0, 1000.0});
        std::printf("  1000 tiles at 1 : 0 : 1000 -> %s\n", join(one).c_str());
        check(one == std::vector<uint64_t>({0, 0, 1000}), "a zero-bandwidth rank gets no tile", join(one));
        // Huge asymmetry, the whole point of the rule: the 1000 GB/s card takes ~99.8 % of the rows.
        const auto asym = minimax_rows(500000, 32, {1.0, 1000.0, 1.0});
        const auto as = sizes_of(asym);
        std::printf("  500000 rows at 32, 1 : 1000 : 1 -> %s\n", join(as).c_str());
        check(as == std::vector<uint64_t>({480, 499040, 480}), "1 : 1000 : 1 leaves each straggler a few quanta",
              join(as));
        check(std::accumulate(as.begin(), as.end(), uint64_t{0}) == 500000, "1 : 1000 : 1 covers every row exactly",
              join(as));
        check(no_improving_move({as[0] / 32, as[1] / 32, as[2] / 32}, {1.0, 1000.0, 1.0}, nullptr),
              "1 : 1000 : 1 is minimax-optimal");
        // Order stability: the same bandwidths handed over in a different order give the same counts in that order.
        const auto a = minimax_tiles(37, {871.0, 745.0, 900.0});
        const auto b = minimax_tiles(37, {900.0, 871.0, 745.0});
        check(a[2] == b[0] && a[0] == b[1] && a[1] == b[2], "the split follows the rank order",
              join(a) + " vs " + join(b));
        check(a[1] < a[0] && a[0] <= a[2], "the slowest rank keeps the fewest tiles", join(a));
    }

    // ---- brute-force optimality over a deterministic small sweep: for every total the enumeration can cover, no
    // integer vector with the same sum has a lower slowest-rank load.
    {
        uint32_t small = 0;
        for (const auto& bw : std::vector<std::vector<double>>{{871.0, 745.0, 871.0}, {1000.0, 600.0, 1000.0},
                                                               {2.0, 1.0, 3.0, 1.0}, {1.0, 7.0, 3.0},
                                                               {5.0, 5.0, 5.0, 5.0}}) {
            for (uint64_t t = 1; t <= 24; ++t) {
                const auto best = minimax_tiles(t, bw);
                ++small;
                check(brute_force_optimal(best, bw), "minimax matches the enumerated optimum",
                      "T=" + std::to_string(t) + " -> " + join(best));
            }
        }
        std::printf("  brute-force sweep: %u totals, largest enumeration C(27,3) = 2925 vectors\n", small);
    }

    // ---- property run. Fixed seed so a failure reproduces; thousands of cases over P=1..8, N=1..500000 and the
    // quanta the plan uses.
    {
        std::mt19937_64 rng(20261206);
        const uint64_t quanta[6] = {8, 16, 32, 64, 128, 256};
        uint32_t cases = 0, brute = 0, zero_ranks = 0;
        for (uint32_t it = 0; it < 4000; ++it) {
            const size_t p = 1 + static_cast<size_t>(rng() % 8);
            const uint64_t rows = 1 + rng() % 500000;
            const uint64_t q = quanta[rng() % 6];
            std::vector<double> bw(p, 0.0);
            switch (rng() % 3) {
            case 0:
                for (double& x : bw) x = 1.0 + static_cast<double>(rng() % 2000);
                break;
            case 1:
                for (double& x : bw) x = 1000.0;  // symmetric: the split must be even
                break;
            default:
                for (double& x : bw) x = (rng() % 4 == 0) ? 0.0 : 1.0 + static_cast<double>(rng() % 2000);
                break;
            }
            double total = 0.0;
            for (double x : bw) total += x;
            const uint64_t tiles = rows / q + (rows % q ? 1 : 0);
            const auto t = minimax_tiles(tiles, bw);
            const auto r = minimax_rows(rows, q, bw);
            ++cases;

            const uint64_t sum_t = std::accumulate(t.begin(), t.end(), uint64_t{0});
            check(sum_t == tiles, "sum(t_r) == T exactly",
                  "P=" + std::to_string(p) + " T=" + std::to_string(tiles) + " got " + join(t));
            check(r.size() == p, "one range per rank");
            uint64_t pos = 0;
            bool contiguous = true, aligned = true, sizes_match = true;
            for (size_t i = 0; i < r.size(); ++i) {
                contiguous = contiguous && r[i].begin == pos && r[i].end >= r[i].begin;
                pos = r[i].end;
                if (r[i].end != rows) aligned = aligned && r[i].begin % q == 0 && r[i].size() % q == 0;
                sizes_match = sizes_match && (r[i].size() == t[i] * q || r[i].end == rows);
            }
            check(contiguous && pos == rows, "ranges are contiguous and cover [0, N)",
                  "N=" + std::to_string(rows) + " end=" + std::to_string(pos));
            check(aligned, "every boundary but the clamped last is a whole quantum",
                  "N=" + std::to_string(rows) + " q=" + std::to_string(q));
            check(sizes_match, "the ranges are the tile counts times the quantum",
                  join(sizes_of(r)) + " vs " + join(t));
            std::string why;
            check(no_improving_move(t, bw, &why), "no rank can be relieved by taking one tile from another", why);
            if (total > 0.0) {
                bool zero_ok = true;
                for (size_t i = 0; i < p; ++i)
                    if (!(bw[i] > 0.0)) {
                        zero_ok = zero_ok && t[i] == 0;
                        ++zero_ranks;
                    }
                check(zero_ok, "a zero-bandwidth rank never receives a tile", join(t));
            } else {
                check(t[0] == tiles && sum_t == tiles, "no bandwidth at all keeps the tensor on rank 0", join(t));
            }
            bool positive = true;
            for (double x : bw) positive = positive && x > 0.0;
            if (positive && tiles <= 8 && p <= 3) {  // exhaustive optimum where the enumeration is small
                ++brute;
                check(brute_force_optimal(t, bw), "no vector with the same total has a lower slowest rank",
                      "P=" + std::to_string(p) + " T=" + std::to_string(tiles) + " -> " + join(t));
            }
        }
        std::printf("  property run: %u cases, %u brute-force optima, %u zero-bandwidth ranks\n", cases, brute,
                    zero_ranks);
    }

    // ---- the planner uses the same split: measured shares, one call per quantum, no largest-remainder path left in
    // the row split.
    {
        tp3::Tp3Config cfg;
        cfg.share = {871.0, 745.0, 871.0};
        const ops::ModelDesc m = split_model();
        struct Expect { uint32_t row_unit; uint64_t expert[3], ffn[3], vocab[3]; };
        for (const Expect& e : {Expect{16, {176, 160, 176}, {5024, 4288, 5024}, {86976, 74384, 86960}},
                                Expect{32, {192, 160, 160}, {5024, 4288, 5024}, {86976, 74368, 86976}},
                                Expect{64, {192, 128, 192}, {5056, 4288, 4992}, {86976, 74368, 86976}}}) {
            tp3::Tp3Config c = cfg;
            c.row_unit = e.row_unit;
            const tp3::Plan p = tp3::plan_tp3(m, c);
            std::vector<uint64_t> er, fr, vr;
            for (uint32_t g = 0; g < tp3::kGpus; ++g) {
                er.push_back(p.gpu[g].expert_rows.size());
                fr.push_back(p.gpu[g].ffn_rows.size());
                vr.push_back(p.gpu[g].vocab_rows.size());
            }
            std::printf("  plan_tp3 row_unit %u: expert rows %s, dense FF rows %s, vocab rows %s\n", e.row_unit,
                        join(er).c_str(), join(fr).c_str(), join(vr).c_str());
            check(er == std::vector<uint64_t>(e.expert, e.expert + 3), "planner expert rows are the minimax split",
                  join(er));
            check(fr == std::vector<uint64_t>(e.ffn, e.ffn + 3), "planner dense FF rows are the minimax split",
                  join(fr));
            check(vr == std::vector<uint64_t>(e.vocab, e.vocab + 3), "planner vocab rows are the minimax split",
                  join(vr));
            bool quantum_ok = true;
            for (uint32_t g = 0; g + 1 < tp3::kGpus; ++g)
                quantum_ok = quantum_ok && p.gpu[g].vocab_rows.end % c.row_unit == 0;
            check(quantum_ok, "every non-final row boundary is a whole row quantum");
            bool reported = false;
            for (const auto& ck : p.checks)
                reported = reported || ck.name == "split.vocab_rows" || ck.name == "split.expert_rows";
            check(reported, "the plan reports its row quanta");
        }
        // Quantum-alignment law: a row unit the quant block does not divide gives a coarser quantum (48 -> 96 rows).
        // A 192-row shared expert then holds only two quanta for three ranks, so the split falls back to the old
        // 48-row one and *says so* instead of idling a card or emitting a range outside the quantum.
        {
            ops::ModelDesc m = split_model();
            m.moe.shared_ff = 192;
            tp3::Tp3Config c = cfg;
            c.row_unit = 48;
            const tp3::Plan p = tp3::plan_tp3(m, c);
            const tp3::Check* shared = nullptr;
            for (const auto& ck : p.checks)
                if (ck.name == "split.shared_rows") shared = &ck;
            std::printf("  plan_tp3 row_unit 48 (96-row quantum), 192 shared rows: %s\n",
                        shared ? shared->detail.c_str() : "no check");
            check(shared != nullptr && !shared->ok, "a quantum the tensor cannot fill is reported, not hidden");
            check(shared && shared->detail.find("cannot cover") != std::string::npos,
                  "the report names the reason");
            check(!p.ok, "the plan refuses the split it could not honour");
        }
    }

    // ---- measured bandwidth reaches the plan through the hardware profile, and a profile that is absent or does
    // not describe the ranks being planned leaves the fixed default split exactly where it was.
    {
        const double bw_gbs[3] = {871.0, 745.0, 871.0};
        hw::Profile prof;
        for (uint32_t i = 0; i < 3; ++i) {
            hw::Gpu g;
            g.index = i;
            g.id = "gpu" + std::to_string(i);
            g.cu = 60;
            g.vram_bytes = 32ull << 30;
            g.bus_bits = 4096;
            g.mem_clock_mhz = 1000.0;
            g.sclk_ghz = 1.725;
            g.bw_gbs = bw_gbs[i];
            g.power_cap_w = 175.0;
            prof.gpus.push_back(g);
        }
        const std::string path = "./test_minimax_sharder.tmp.json";
        tp3::Tp3Config cfg;
        std::string err;
        check(hw::save(path, prof), "the profile fixture is written");
        check(tp3::load_shares_from_profile(&cfg, &err, path), "measured bandwidth becomes the plan's shares", err);
        check(std::fabs(cfg.share[0] - 871.0 / 2487.0) < 1e-12 && std::fabs(cfg.share[1] - 745.0 / 2487.0) < 1e-12 &&
                  std::fabs(cfg.share[2] - 871.0 / 2487.0) < 1e-12,
              "the shares are the per-card bandwidth, normalised");
        check(std::fabs(cfg.share[0] + cfg.share[1] + cfg.share[2] - 1.0) < 1e-12, "the shares sum to 1");
        // A profile for a different rank count is refused: the shares describe the cards being planned, not some
        // other box.
        hw::Profile two = prof;
        two.gpus.pop_back();
        check(hw::save(path, two), "the two-card fixture is written");
        tp3::Tp3Config untouched;
        check(!tp3::load_shares_from_profile(&untouched, &err, path) && !err.empty(),
              "a profile for two cards cannot plan three", err);
        check(untouched.share == std::array<double, 3>{0.317, 0.341, 0.341},
              "a refused load leaves the default split alone");
        std::remove(path.c_str());
        check(!tp3::load_shares_from_profile(&untouched, &err, path) && !err.empty(), "a missing profile is refused",
              err);
        check(untouched.share == std::array<double, 3>{0.317, 0.341, 0.341},
              "a missing profile leaves the default split alone");
    }

    std::printf("test_minimax_sharder: %d checks, %d failures\n", checks, failures);
    if (failures) return 1;
    std::printf("PASS\n");
    return 0;
}
