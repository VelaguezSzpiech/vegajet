// SPDX-License-Identifier: AGPL-3.0-only
// Compile with HY41_EMU and the pinned HY41 test support tree. The same
// rows_list kernel source runs in the CPU SIMT emulator, never on a card.
#ifndef HY41_EMU
#error "Only the CPU emulator target is supported"
#endif
#ifdef NDEBUG
#error "Assertions are required"
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include "ops/kernels/hy41/vj_hy41_rows_list.hip"

using namespace vegajet::hy41;

int main() {
    std::mt19937 rng(1229);
    uint32_t cases = 0, rejected = 0;
    for (uint32_t rows = 1; rows <= 4; ++rows) {
        for (uint32_t distinct : {16u, 32u, 64u, 128u, 512u}) {
            size_t unique = 0;
            for (unsigned trial = 0; trial < 60; ++trial) {
                uint32_t ids[4][16]{}, status = 0;
                for (uint32_t r = 0; r < rows; ++r) {
                    std::set<uint32_t> pool;
                    while (pool.size() < 16)
                        pool.insert(distinct == 512 ? r * 16 + rng() % 16 : rng() % distinct);
                    std::copy(pool.begin(), pool.end(), ids[r]);
                    std::shuffle(ids[r], ids[r] + 16, rng);
                }
                DownList want{}, got{};
                if (trial % 10 == 0) ids[0][3] = 512;
                if (trial % 10 == 1) ids[0][3] = ids[0][7];
                const auto valid = dr_list(want, ids, rows, 512);
                assert(valid == (trial % 10 > 1));
                emu::launch(1, 1, 1, 64, [&] {
                    vj_hy41_rows_list(RowsListKA{uint64_t(ids), uint64_t(&got), uint64_t(&status), rows, 512});
                });
                ++cases;
                if (!valid) {
                    ++rejected;
                    assert(status == 1);
                    continue;
                }
                assert(status == 0 && !std::memcmp(&want, &got, sizeof want));
                const auto count = got.counts & 255;
                if (distinct == 16) assert(count == 16);
                if (distinct == 512) assert(count == 16 * rows);
                unique += count;
                // Recover the exact per-row routing order after grouping. For
                // a shared expert, value acquisition happens once but the
                // original reduction sequence must survive the scatter.
                uint32_t reconstructed[4][16];
                std::memset(reconstructed, 0xff, sizeof reconstructed);
                for (uint32_t i = 0; i < count; ++i) {
                    for (unsigned r = 0; r < rows; ++r) {
                        if (i >= ((got.counts >> (r * 8)) & 255)) break;
                        const auto pair = (got.e[i][1] >> (r * 8)) & 255;
                        assert(pair < 16 * rows);
                        auto& entry = reconstructed[pair / 16][pair % 16];
                        assert(entry == UINT32_MAX);
                        entry = got.e[i][0];
                    }
                }
                assert(!std::memcmp(ids, reconstructed, rows * 16 * 4));
            }
            std::cout << "PASS rows=" << rows << " routing_pool=" << distinct
                      << " logical_uses=" << 48 * 16 * rows << " unique_experts=" << unique << '\n';
        }
    }
    std::cout << "PASS SIMT expert choices=" << cases << " invalid_rejected=" << rejected << '\n';
}
