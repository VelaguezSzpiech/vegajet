// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_csa.hip's batched vj_ds41_rope_tail_multi.
//
// The same .hip is compiled for the host under VJ_DS41_CSA_CPU_EMU; the fused multi-task mirror is checked
// against (a) the sequential single-task vj_ds41_cpu_rope_tail path and (b) an independent fp64 rotation
// reference.  relL2 < 1e-6; the first dim-64 columns must be bit-untouched.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

struct Task {
    uint32_t rows, dim, pos;
    int32_t sign;
    std::vector<float> table;
    std::vector<float> x;
    std::vector<float> orig;
};

void run_case(const char* name, const std::vector<Task>& tasks) {
    vjds41spec::RopeMultiArgs a{};
    a.n = static_cast<uint32_t>(tasks.size());
    CHECK(a.n >= 1 && a.n <= vjds41spec::kRopeMultiMax);
    std::vector<std::vector<float>> seq(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        const Task& t = tasks[i];
        a.x[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t.x.data()));
        a.table[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t.table.data()));
        a.rows[i] = t.rows; a.dim[i] = t.dim; a.pos[i] = t.pos; a.sign[i] = t.sign;
        seq[i] = t.orig;
        CHECK(vj_ds41_cpu_rope_tail(seq[i].data(), t.rows, t.dim, t.pos, t.table.data(), t.sign) == 0);
    }
    CHECK(vj_ds41_cpu_rope_tail_multi(a) == 0);

    std::vector<float> got_all;
    std::vector<double> ref_all;
    double worst = 0.0;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const Task& t = tasks[i];
        // bit-identical to the single-task path for every element
        double seq_diff = 0.0;
        for (size_t j = 0; j < t.x.size(); ++j) seq_diff = std::max(seq_diff, std::fabs(double(t.x[j]) - double(seq[i][j])));
        CHECK(seq_diff == 0.0);
        // non-tail dims untouched
        for (uint32_t r = 0; r < t.rows; ++r) {
            const size_t base = size_t(r) * t.dim;
            for (uint32_t d = 0; d < t.dim - 64u; ++d) CHECK(t.x[base + d] == t.orig[base + d]);
        }
        // independent fp64 reference of the adjacent tail-64 pair rotation
        std::vector<double> ref(t.x.size());
        for (size_t j = 0; j < t.x.size(); ++j) ref[j] = t.orig[j];
        for (uint32_t r = 0; r < t.rows; ++r) {
            const size_t base = size_t(r) * t.dim + (t.dim - 64u);
            for (uint32_t p = 0; p < 32u; ++p) {
                const float angle = float(t.pos) * t.table[p];
                double c = std::cos(static_cast<double>(angle));
                double s = std::sin(static_cast<double>(angle));
                if (t.sign < 0) s = -s;
                const double x0 = t.orig[base + 2u * p], x1 = t.orig[base + 2u * p + 1u];
                ref[base + 2u * p] = x0 * c - x1 * s;
                ref[base + 2u * p + 1u] = x0 * s + x1 * c;
            }
        }
        const std::vector<float> got(t.x.begin() + 0, t.x.begin() + t.x.size());
        // accumulate only the rotated tail against the reference (the untouched prefix is exact)
        std::vector<float> gt;
        std::vector<double> rf;
        for (uint32_t r = 0; r < t.rows; ++r) {
            const size_t base = size_t(r) * t.dim + (t.dim - 64u);
            for (size_t j = base; j < base + 64u; ++j) { gt.push_back(got[j]); rf.push_back(ref[j]); }
        }
        const double e = rel_l2(gt, rf);
        worst = std::max(worst, e);
        CHECK(e < 1e-6);
        got_all.insert(got_all.end(), gt.begin(), gt.end());
        ref_all.insert(ref_all.end(), rf.begin(), rf.end());
    }
    const double total = rel_l2(got_all, ref_all);
    CHECK(total < 1e-6);
    std::printf("rope_multi %-22s tasks=%zu relL2 total=%.3e worst=%.3e  PASS\n", name, tasks.size(), total, worst);
}

Task make_task(std::mt19937& rng, uint32_t rows, uint32_t dim, uint32_t pos, int32_t sign, bool table_b) {
    Task t{rows, dim, pos, sign, std::vector<float>(32), {}, {}};
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int p = 0; p < 32; ++p) {
        const double theta = table_b ? 160000.0 : 10000.0;
        t.table[p] = static_cast<float>(1.0 / std::pow(theta, double(2 * p) / 64.0));
    }
    t.x.resize(size_t(rows) * dim);
    for (float& v : t.x) v = dist(rng);
    t.orig = t.x;
    return t;
}
}  // namespace

int main() {
    std::mt19937 rng(0x41c0de);
    {  // 2 tasks: Q (64 x 512) + K (1 x 512), the common non-source layer
        run_case("qk", {make_task(rng, 64, 512, 3, 1, false), make_task(rng, 1, 512, 3, 1, false)});
    }
    {  // 5 tasks: Q + K + compressed latent + index K + index Q (a full source layer)
        run_case("full5", {make_task(rng, 64, 512, 129, 1, true), make_task(rng, 1, 512, 129, 1, true),
                           make_task(rng, 1, 512, 128, 1, true), make_task(rng, 1, 128, 128, 1, true),
                           make_task(rng, 32, 128, 129, 1, true)});
    }
    {  // 3 tasks with mixed signs / positions / dims, inverse direction
        run_case("mixed3", {make_task(rng, 7, 512, 1024, -1, false), make_task(rng, 1, 128, 1, 1, true),
                            make_task(rng, 32, 128, 0, -1, true)});
    }
    if (fails) { std::printf("test_ds41_rope_multi_parity: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_rope_multi_parity: PASS");
    return 0;
}
