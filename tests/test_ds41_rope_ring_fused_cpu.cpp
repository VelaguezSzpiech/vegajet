// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_csa.hip's vj_ds41_rope_ring_fused
// (VJ_DS41_FUSE_ROPE_RING=1): one launch that runs the batched rope_tail tasks and folds the ring write of
// task `ring_task` into the same dispatch. The oracle is the original chain vj_ds41_rope_tail_multi followed by
// vj_ds41_ring_fuse; the fused kernel must produce identical ring bytes and identical rotated source images.
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "ops/kernels/vj_ds41_csa.hip"
#include "ops/kernels/vj_ds41_rope_ring_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Task {
    uint32_t rows = 0, dim = 0, pos = 0;
    int32_t sign = 1;
    std::vector<float> table;
    std::vector<float> orig;
};

Task make_task(std::mt19937& rng, uint32_t rows, uint32_t dim, uint32_t pos, int32_t sign, bool table_b) {
    Task t;
    t.rows = rows; t.dim = dim; t.pos = pos; t.sign = sign;
    t.table.resize(32);
    for (int p = 0; p < 32; ++p) {
        const double theta = table_b ? 160000.0 : 10000.0;
        t.table[p] = static_cast<float>(1.0 / std::pow(theta, double(2 * p) / 64.0));
    }
    t.orig.resize(size_t(rows) * dim);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : t.orig) v = dist(rng);
    return t;
}

bool run_case(const char* name, std::vector<Task> tasks, uint32_t ring_task, uint32_t m, uint32_t D,
              uint32_t start_pos, uint32_t ring_slots, uint32_t fmt, uint32_t seed) {
    CHECK(ring_task < tasks.size());
    CHECK(tasks.size() >= 1 && tasks.size() <= vjds41spec::kRopeMultiMax);
    CHECK(tasks[ring_task].rows == m && tasks[ring_task].dim == D);
    std::mt19937 rng(seed);
    for (auto& t : tasks) t.orig = make_task(rng, t.rows, t.dim, t.pos, t.sign, false).orig;

    const uint32_t row_bytes = fmt == vjdelta::kFmtBf16 ? D * 2u : D + (D >> 5);
    const uint32_t slots = ring_slots ? ring_slots : m;
    const size_t ring_bytes = size_t(slots) * row_bytes;

    // ---- sequential oracle: rope_tail_multi (all tasks) then ring_fuse on the rotated ring task ----
    std::vector<std::vector<float>> seq_x(tasks.size());
    vjds41spec::RopeMultiArgs rm{};
    rm.n = static_cast<uint32_t>(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        seq_x[i] = tasks[i].orig;
        rm.x[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seq_x[i].data()));
        rm.table[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tasks[i].table.data()));
        rm.rows[i] = tasks[i].rows; rm.dim[i] = tasks[i].dim;
        rm.pos[i] = tasks[i].pos; rm.sign[i] = tasks[i].sign;
    }
    CHECK(vj_ds41_cpu_rope_tail_multi(rm) == 0);
    std::vector<uint8_t> ref_ring(ring_bytes, 0xA5u);
    CHECK(vj_ds41_ring_fuse_launch(seq_x[ring_task].data(), ref_ring.data(), m, D, start_pos, ring_slots, fmt, nullptr) == 0);

    // ---- fused path: one call over the same tasks ----
    std::vector<std::vector<float>> got_x(tasks.size());
    vjds41spec::RopeRingFusedArgs a{};
    a.rope.n = static_cast<uint32_t>(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        got_x[i] = tasks[i].orig;
        a.rope.x[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(got_x[i].data()));
        a.rope.table[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tasks[i].table.data()));
        a.rope.rows[i] = tasks[i].rows; a.rope.dim[i] = tasks[i].dim;
        a.rope.pos[i] = tasks[i].pos; a.rope.sign[i] = tasks[i].sign;
    }
    std::vector<uint8_t> got_ring(ring_bytes, 0xA5u);
    a.ring_dst = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(got_ring.data()));
    a.m = m; a.D = D; a.start_pos = start_pos; a.ring_slots = ring_slots;
    a.fmt = fmt; a.ring_task = ring_task;
    CHECK(vj_ds41_cpu_rope_ring_fused(a) == 0);

    const bool exact_ring = std::memcmp(ref_ring.data(), got_ring.data(), ring_bytes) == 0;
    CHECK(exact_ring);
    bool exact_rows = true;
    for (size_t i = 0; i < tasks.size(); ++i)
        exact_rows = exact_rows && (got_x[i] == seq_x[i]);
    CHECK(exact_rows);
    std::printf("rope_ring_fused %-18s tasks=%zu ring_task=%u m=%u D=%u pos=%u slots=%u fmt=%u: bytes_exact=%d rows_exact=%d\n",
                name, tasks.size(), ring_task, m, D, start_pos, ring_slots, fmt, int(exact_ring), int(exact_rows));
    return exact_ring && exact_rows;
}
// Each draft slot keeps a distinct source and fixed output index even
// across a window wrap. Use the actual fused leaves with a CPU shuffle mirror.
void dspark_block_store(uint32_t pos, uint32_t rows) {
    constexpr unsigned D = 512, stride = 528;
    std::mt19937 rng(0xc341u + pos);
    std::vector<uint8_t> ref((rows + 2u) * stride, 0xA5), got = ref;
    for (unsigned r = 0; r < rows; ++r) {
        auto task = make_task(rng, 1, D, pos + 1u + r, 1, false);
        auto a = task.orig, b = task.orig;
        vj_csa::rope_tail_row(a.data(), D, task.pos, task.table.data(), 1);
        CHECK(vj_ds41_ring_fuse_launch(a.data(), ref.data() + stride, 1, D, r, rows,
                                       vjdelta::kFmtFp8E4m3, nullptr) == 0);
        for (unsigned t = 0; t < D / 4; t += 8) {
            float x[8][4];
            float mx = 0.f;
            for (unsigned lane = 0; lane < 8; ++lane) {
                const float v = vj_csa::rope_ring_load<false>(reinterpret_cast<uintptr_t>(b.data()),
                    reinterpret_cast<uintptr_t>(task.table.data()), pos + 1u + r, t + lane, x[lane]);
                mx = v > mx ? v : mx;
            }
            for (unsigned lane = 0; lane < 8; ++lane)
                vj_csa::rope_ring_store(reinterpret_cast<uintptr_t>(got.data() + (r + 1u) * stride), t + lane, x[lane], mx);
        }
        CHECK(std::memcmp(task.orig.data(), b.data(), D * sizeof(float)) == 0);
    }
    CHECK(ref == got);
    got[stride + 511u] ^= 1u;
    CHECK(ref != got);
}
}  // namespace

int main() {
    dspark_block_store(0, 5);
    dspark_block_store(127, 6);
    dspark_block_store(65535, 3);
    std::mt19937 rng(0x5eed41);
    auto mk = [&](uint32_t rows, uint32_t dim, uint32_t pos, int32_t sign, bool tb) {
        return make_task(rng, rows, dim, pos, sign, tb);
    };
    run_case("qk", {mk(64, 512, 3, 1, false), mk(1, 512, 3, 1, false)}, 1, 1, 512, 3, 128,
             vjdelta::kFmtFp8E4m3, 1);
    run_case("full5", {mk(64, 512, 129, 1, true), mk(1, 512, 129, 1, true), mk(1, 512, 128, 1, true),
                       mk(1, 128, 128, 1, true), mk(32, 128, 129, 1, true)}, 1, 1, 512, 129, 128,
             vjdelta::kFmtFp8E4m3, 2);
    run_case("wrap1000", {mk(64, 512, 1000, 1, false), mk(1, 512, 1000, 1, false)}, 1, 1, 512, 1000, 128,
             vjdelta::kFmtFp8E4m3, 3);
    run_case("m2_ringwrap", {mk(64, 512, 127, 1, false), mk(2, 512, 127, 1, false)}, 1, 2, 512, 127, 128,
             vjdelta::kFmtFp8E4m3, 4);
    run_case("m5_ringwrap", {mk(32, 512, 200, 1, true), mk(5, 512, 200, 1, true)}, 1, 5, 512, 200, 128,
             vjdelta::kFmtFp8E4m3, 5);
    run_case("only_ring_skip", {mk(130, 64, 0, -1, false)}, 0, 130, 64, 0, 128,
             vjdelta::kFmtFp8E4m3, 6);
    run_case("chunk_bf16", {mk(2, 128, 0, 1, false), mk(3, 512, 0, -1, true)}, 0, 2, 128, 0, 0,
             vjdelta::kFmtBf16, 7);
    run_case("inverse_sign", {mk(64, 512, 33, 1, false), mk(1, 512, 33, -1, false)}, 1, 1, 512, 33, 128,
             vjdelta::kFmtFp8E4m3, 8);
    if (fails) { std::printf("test_ds41_rope_ring_fused_cpu: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_rope_ring_fused_cpu: PASS");
    return 0;
}
