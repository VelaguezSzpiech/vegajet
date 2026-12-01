// SPDX-License-Identifier: AGPL-3.0-only
#include "core/sharder.hpp"
#include <cstddef>
#include <cstdio>

int main() {
    using namespace vegajet::shard;
    std::puts("ornith_split_test: TP=2 must keep Q<=16/rank and KV=1/rank; TP=3 11/11/10 KV 1/2/1");
    for (const std::vector<double>& bw : std::vector<std::vector<double>>{
             {840, 972}, {972, 840}, {1, 1}, {1, 9}, {810, 800, 871.4}, {871, 745, 747}}) {
        const auto a = plan_attention(32, 2, bw);
        const auto g = plan_gdn(16, 64, bw);
        const auto f = split_rows(1024, bw, 64);
        const auto v = split_rows(248320, bw);
        uint64_t q = 0, k = 0, rows = 0, ff = 0;
        for (std::size_t i = 0; i < bw.size(); ++i) {
            const auto& s = a.gpus[i];
            const auto count = bw.size() == 2 ? 16u : (i == 2 ? 10u : 11u);
            if (s.q_heads.begin != q || s.q_heads.size() != count) return 1;
            q += count;
            if (s.kv_heads.begin != s.q_heads.begin / 16 || s.kv_heads.end != (q - 1) / 16 + 1) return 2;
            if (g[i].k_groups.begin != k || !g[i].k_groups.size() || g[i].v_heads.size() > 32 ||
                g[i].v_heads.size() != 4 * g[i].k_groups.size()) return 3;
            k = g[i].k_groups.end;
            if (v[i].begin != rows || v[i].size() % 32) return 4;
            rows = v[i].end;
            if (bw.size() == 3 && (f[i].begin != ff || f[i].size() % 64 ||
                f[i].size() != ((bw[i] > 850) ? 384u : 320u))) return 5;
            ff = f[i].end;
        }
        if (q != 32 || k != 16 || rows != 248320 || ff != 1024 ||
            a.total_kv_heads_stored() != (bw.size() == 2 ? 2u : 4u)) return 6;
        std::printf("  bw");
        for (double w : bw) std::printf(" %.1f", w);
        std::printf(" N=%zu:", bw.size());
        for (std::size_t i = 0; i < bw.size(); ++i)
            std::printf(" [Q %llu KV %llu | K %llu V %llu | FF %llu | LM %llu]",
                        (unsigned long long)a.gpus[i].q_heads.size(),
                        (unsigned long long)a.gpus[i].kv_heads.size(),
                        (unsigned long long)g[i].k_groups.size(),
                        (unsigned long long)g[i].v_heads.size(),
                        (unsigned long long)f[i].size(),
                        (unsigned long long)v[i].size());
        std::printf(" stored_kv=%u\n", a.total_kv_heads_stored());
    }
    std::puts("PASS");
    return 0;
}
