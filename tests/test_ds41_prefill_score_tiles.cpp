// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "core/ds41_prefill_trunk.hpp"
#include "core/prefill_planner.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include <vj_ds41_csa.hip>
#include <cassert>
#include <cstdio>
#include <vector>
using namespace vegajet;
namespace pf = vmengine::ds41pf;

// Real host mirrors of the device score and select, including a later
// selector reading the first layer's mask after every score slot was reused.
struct Result {
    std::vector<int32_t> sel;
    std::vector<uint8_t> mask;
};
static Result replay(unsigned rows, unsigned ratio, bool tiled) {
    constexpr unsigned cols = 8, max_n = 1536;
    Result out{std::vector<int32_t>(2 * rows * 512, -7), std::vector<uint8_t>(rows * max_n, 0xab)};
    std::vector<float> keys(cols * max_n), scores(max_n * (tiled ? pf::score_rows : rows));
    for (unsigned i = 0; i < keys.size(); ++i) keys[i] = float(int((i * 13 + i / 37) % 97) - 48) / 64;
    for (unsigned layer = 0; layer < 2; ++layer) {
        const auto run = [&](unsigned first, unsigned count) {
            for (unsigned j = 0; j < count; ++j) {
                const unsigned m = first + j;
                float q[cols], weight = 1.f;
                for (unsigned d = 0; d < cols; ++d) q[d] = float(int((m * (d+3) + layer*5) % 43) - 21);
                vj_ds41_cpu_idx_score(q, keys.data(), &weight, scores.data() + j * max_n,
                                      (1179 + m) / ratio, 1, cols);
            }
            for (unsigned j = 0; j < count; ++j) {
                const unsigned m = first + j;
                vj_ds41_cpu_idx_select_fast(scores.data() + j * max_n, out.sel.data() + (layer * rows + m) * 512,
                    out.mask.data() + m * max_n, (1179 + m) / ratio, 1u << layer, 8, 68);
            }
            return true;
        };
        if (tiled) assert(pf::score_tiles(0, rows, run));
        else run(0, rows);
    }
    return out;
}
int main() {
    for (unsigned cap : {32u, 128u, 256u}) {
        unsigned pos = 0;
        while (pos < 169) {
            const auto c = prefill::ds41_ced_chunk(297-pos, cap, true);
            assert(c.layers == (pos < 41 ? 38u : 39u));
            if (pos == 32) assert(c.tokens == 9);
            assert(c.tokens && pos + c.tokens <= (pos < 41 ? 41u : 169u));
            pos += c.tokens;
        }
        assert(pos == 169 && prefill::ds41_ced_chunk(297-pos, cap, true).layers == 40);
    }
    for (unsigned n : {2u, 9u, 17u, 32u, 41u, 128u, 129u, 169u, 256u}) for (unsigned ratio : {1u, 2u}) {
        auto a = replay(n, ratio, false), b = replay(n, ratio, true);
        assert(a.sel == b.sel && a.mask == b.mask);
        b.sel[512] ^= 1; b.mask[1536] ^= 1;
        assert(a.sel != b.sel && a.mask != b.mask);
    }
    for (uint64_t old : {5759488u, 5755392u, 5759232u}) {
        constexpr uint64_t score = 4ull * 1048576;
        pf::Workspace w{old-score, score, old};
        assert(w.row * 10 < 18 * 1048576 && w.values(12) == old * 12);
        assert(w.values(128) == w.row * 128 + score * pf::score_rows);
    }
    std::puts("PASS: score/select mask build+reuse bit parity, negative controls, CED 41/169, workspace bounds");
}
