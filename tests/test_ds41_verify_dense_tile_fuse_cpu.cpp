// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_DENSE_TILE_FUSE=1 host pass (no device):
//   * mixed-format W4A8 + W4A4 independent dense packets become one Pair launch
//     (canonical a=W4A4, b=W4A8);
//   * same-format shared-input Q8 siblings reuse the v5 DualArgs (rows_a/rows_b);
//   * packet dependencies (input overlaps the sibling output), a patch on the
//     removed member, and non-dense neighbours all refuse the merge.
#include "core/ds41_verify_dense_tile_fuse.hpp"
#include <cstdio>
#include <cstdlib>
#define VJ_TF_CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#include <cstring>
#include <vector>

namespace {
struct Patch {
    enum Kind { Position, Bar0, Handoff, UndoSrc, Coprune } kind;
    size_t packet;
    size_t down_packet = 0;
};
struct Dispatch {
    uint64_t kernel_object = 0;
    uint32_t grid_x = 0, grid_y = 1, grid_z = 1, wg_x = 192, wg_y = 1, wg_z = 1, kernarg_bytes = 0;
    uint8_t barrier = 1, system_collective = 0, bar0_collective = 0, bar0_tropical = 0;
    uint8_t kernarg[288]{};
};
constexpr uint32_t kThreads = vjsol::threads;
Dispatch packet(uint64_t ko, const vjsol::DualArgs& a) {
    Dispatch d;
    d.kernel_object = ko;
    d.kernarg_bytes = sizeof a;
    std::memcpy(d.kernarg, &a, sizeof a);
    d.grid_x = static_cast<uint32_t>(vjtf::grid_wgs(a) * kThreads);
    return d;
}
vjsol::DualArgs dense(uint32_t f, uint32_t M, uint64_t w, uint64_t x, uint64_t y, uint32_t rows, uint32_t cols) {
    vjsol::DualArgs a{};
    a.w_a = w; a.ws_a = w + 0x1000;
    a.x = x; a.xs = x + 0x8000;
    a.y_a = y;
    a.rows_a = rows; a.cols = cols; a.format = f; a.M = M;
    a.x_tok_bytes = cols; a.xs_tok_bytes = cols / 8; a.y_a_tok_bytes = rows * 4;
    return a;
}
bool non_dense(const Patch&) { return false; }
} // namespace

int main() {
    vjtf::Kernels k;
    k.old[0] = 0x10; k.old[1] = 0x20; k.old[2] = 0x30;
    k.fq[0] = 0x40; k.fq[1] = 0x50; k.fq[2] = 0x60;
    k.pair[0] = 0x70; k.pair[1] = 0x80; k.pair[2] = 0x90;
    const uint32_t M = 6;
    // Mixed W4A8 -> W4A4 independent launches (different outputs, shared read-only x).
    const auto w8 = dense(2, M, 0x1000000, 0x2000000, 0x3000000, 128, 5120);
    const auto w4 = dense(0, M, 0x4000000, 0x2000000, 0x5000000, 64, 5120);
    std::vector<Dispatch> ds{packet(k.old[2], w8), packet(k.old[0], w4), Dispatch{}};
    ds[2].kernel_object = 0x999; ds[2].kernarg_bytes = 8; ds[2].grid_x = 1; ds[2].wg_x = 1;
    std::vector<Patch> ps{Patch{Patch::Position, 2}};
    VJ_TF_CHECK(vjtf::fuse_run(ds, 0, &ps, k, M, non_dense) == 1 && ds.size() == 2);
    VJ_TF_CHECK(ds[0].kernel_object == k.pair[1] && ds[0].kernarg_bytes == sizeof(vjsol::Fuse2Args));
    vjsol::Fuse2Args f{};
    std::memcpy(&f, ds[0].kernarg, sizeof f);
    VJ_TF_CHECK(f.a.format == 0 && f.b.format == 2 && f.a.rows_a == 64 && f.b.rows_a == 128);
    VJ_TF_CHECK(ds[0].grid_x == static_cast<uint32_t>((vjtf::grid_wgs(f.a) + vjtf::grid_wgs(f.b)) * kThreads));
    VJ_TF_CHECK(ps[0].packet == 1);
    // Same-format shared-input Q8 siblings -> existing DualArgs rows_a/rows_b kernel.
    const auto q1 = dense(1, M, 0x1000000, 0x2000000, 0x6000000, 512, 5120);
    const auto q2 = dense(1, M, 0x4000000, 0x2000000, 0x7000000, 512, 5120);
    std::vector<Dispatch> dq{packet(k.old[1], q1), packet(k.old[1], q2)};
    VJ_TF_CHECK(vjtf::fuse_run(dq, 0, static_cast<std::vector<Patch>*>(nullptr), k, M, non_dense) == 1 &&
                dq.size() == 1 && dq[0].kernel_object == k.old[1]);
    vjsol::DualArgs m{};
    std::memcpy(&m, dq[0].kernarg, sizeof m);
    VJ_TF_CHECK(m.rows_a == 512 && m.rows_b == 512 && m.w_b == q2.w_a && m.y_b == q2.y_a);
    // Dependent sibling (B reads A's output) stays two packets.
    const auto dep = dense(0, M, 0x4000000, 0x3000000, 0x5000000, 64, 5120);
    std::vector<Dispatch> dd{packet(k.old[2], w8), packet(k.old[0], dep)};
    VJ_TF_CHECK(vjtf::fuse_run(dd, 0, static_cast<std::vector<Patch>*>(nullptr), k, M, non_dense) == 0 &&
                dd.size() == 2);
    // A patch on the removed second member refuses the merge.
    std::vector<Dispatch> dp{packet(k.old[2], w8), packet(k.old[0], w4)};
    std::vector<Patch> pp{Patch{Patch::Position, 1}};
    VJ_TF_CHECK(vjtf::fuse_run(dp, 0, &pp, k, M, non_dense) == 0 && dp.size() == 2);
    std::puts("DS41 dense tile fuse host CPU: mixed w4a8+w4a4, same-format q8 pair and dependency/patch refusals OK");
    return 0;
}
