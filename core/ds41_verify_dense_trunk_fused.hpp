// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Host peephole for the opt-in M=12 dense-trunk fusion (VJ_DS41_DENSE_TRUNK_FUSED=1).
//
// Rewrites only the adjacent barriered packets on all three TP ranks when every rank
// binds the candidate object and all ranks agree on the same replacement plan:
//   [i]   vj_verify_dense_v5_m12_w4a8  (plain DualArgs, 192 thr, 24-row WG)
//   [i+1] vj_ds41_micro_rms            (256 thr, 8 WGs x M, both Q/KV rows of row i)
//   -> [i] vj_verify_dense_v5_m12_w4a8_trunk  (512 thr, 16-row WG, 4 token panels,
//        32-block single-buffer LDS, spin-free last-arrival RMS tail on f.counter)
// The fused packet uses vjshort::Args (272 B, DualArgs byte offsets unchanged).
//   [i]   vj_woa_w4_verify_v3_m12      (plain WoAArgs, 256 thr, 8-row WG)
//   [i+1] vj_verify_dense_v5_quant     (32 thr, one Y WG per token)
//   [i+2] consumer DualArgs @ 0 (W4A4 dense) or @ sizeof(ArArgs) (wob_ar_v6/v7 or
//         trunk_mega_post)
//   -> [i] vj_woa_w4_verify_v3_q_m12  (1024 thr, 32-row WG, weights once, quant
//        epilogue on the WG's own 32-row LDS tile, q/scale relocated past the WoA Q8
//        input; consumer x/xs re-pointed to the relocated bytes)
//   -> [i+1] consumer (patches remapped, non-x/xs consumer patches preserved)
// Patched or cut members are never consumed; max_*_{vgpr,lds} and all kernel-object
// choices are handled by the shared prover/compiler gates. With the flag off this
// file does nothing.
#include "core/ds41_verify_mega_fuse.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_dense_trunk_fused.hpp"
#include "ops/kernels/vj_ds41_verify_micro_batch.hpp"
#include "ops/kernels/vj_ds41_verify_short.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_woa_quant.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace vjdt {

struct Kernels {
    uint64_t woa_stock = 0, quant = 0, woa_fused = 0;
    uint64_t dense8 = 0, rms = 0, dense_fused = 0;
    uint64_t dense4 = 0, wobar6 = 0, wobar7 = 0, post = 0;
    uint64_t scratch = 0, scratch_bytes = 0, arrivals = 0;
    bool any() const { return woa_fused && dense_fused; }
};

template <class Rank>
inline Kernels lookup_kernels(const Rank& rank) {
    const auto get = [&](const char* name) {
        const auto it = rank.ds41_verify_k.find(name);
        return it == rank.ds41_verify_k.end() ? uint64_t{0} : it->second;
    };
    Kernels k;
    k.woa_stock = get("vj_woa_w4_verify_v3_m12");
    k.quant = get("vj_verify_dense_v5_quant");
    k.woa_fused = get(kWoAQuantSymbol);
    k.dense8 = get("vj_verify_dense_v5_m12_w4a8");
    k.rms = get("vj_ds41_micro_rms");
    k.dense_fused = get(kDenseSymbol);
    k.dense4 = get("vj_verify_dense_v5_m12_w4a4");
    k.wobar6 = get("vj_ds41_verify_wob_ar_v6_m12");
    k.wobar7 = get("vj_ds41_verify_wob_ar_v7_m12");
    k.post = get("vj_ds41_verify_trunk_mega_post");
    k.scratch = rank.ds41_verify_v3_scratch;
    k.scratch_bytes = rank.ds41_verify_v3_scratch_bytes;
    k.arrivals = rank.ds41_verify_arrivals;
    return k;
}

template <class Dispatch>
inline bool plain(const Dispatch& d) {
    return d.kernel_object && !d.system_collective && !d.bar0_collective && !d.bar0_tropical && d.grid_z == 1u &&
           d.wg_y == 1u && d.wg_z == 1u;
}
inline bool overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    if (!a || !b || !an || !bn) return false;
    return a <= b ? (b - a) < an : (a - b) < bn;
}

struct Action {
    uint8_t kind = 0;  // 0 copy, 1 dense+rms, 2 woa+quant
    uint32_t rows_a = 0, rows_b = 0, groups = 0;
    bool operator==(const Action& o) const {
        return kind == o.kind && rows_a == o.rows_a && rows_b == o.rows_b && groups == o.groups;
    }
    bool operator!=(const Action& o) const { return !(*this == o); }
};

// Per-rank plan: validate every packet/argument relation but write nothing.
template <class Dispatch, class Patch>
bool plan_rank(const std::vector<Dispatch>& ds, const std::vector<Patch>& patches,
               const std::vector<uint32_t>& cuts, const Kernels& k, uint32_t M,
               std::vector<Action>& acts, std::vector<std::vector<uint32_t>>& patch_offsets) {
    const size_t n = ds.size();
    acts.assign(n, Action{});
    patch_offsets.assign(n, {});
    std::vector<uint8_t> marked(n, 0), cut_mark(n + 1, 0);
    for (const auto& p : patches) {
        if (p.packet < n) {
            marked[p.packet] = 1;
            patch_offsets[p.packet].push_back(p.offset);
        }
        if (p.kind == Patch::Coprune && p.down_packet < n) {
            marked[p.down_packet] = 1;
            patch_offsets[p.down_packet].push_back(UINT32_MAX);
        }
    }
    for (uint32_t c : cuts)
        if (c <= n) cut_mark[c] = 1;
    const auto xs_patched = [&](size_t idx, size_t off) {
        const size_t xoff = off + offsetof(vjsol::DualArgs, x);
        const size_t xsend = off + offsetof(vjsol::DualArgs, xs) + 8u;
        for (uint32_t o : patch_offsets[idx])
            if (o == UINT32_MAX || (size_t(o) + 8u > xoff && size_t(o) < xsend)) return true;
        return false;
    };
    for (size_t i = 0; i < n;) {
        // Dense W4A8 + micro RMS tail.
        if (i + 1u < n && !marked[i] && !marked[i + 1u] && !cut_mark[i] && !cut_mark[i + 1u]) {
            const Dispatch& d = ds[i];
            const Dispatch& r = ds[i + 1u];
            vjsol::DualArgs a{};
            vjmicro::Args rms{};
            bool ok = plain(d) && d.barrier && d.grid_y == 1u && d.kernel_object == k.dense8 &&
                      d.wg_x == vjsol::threads && d.kernarg_bytes == sizeof(a);
            if (ok) {
                std::memcpy(&a, d.kernarg, sizeof a);
                const uint32_t blocks = a.cols / 32u;
                ok = a.format == vjdensev3::kW4A8 && a.flags == 0u && a.M == M && M == 12u &&
                     a.rows_a == 1280u && a.rows_b == 512u && a.cols == 5120u &&
                     dense_shape_ok(a.rows_a, a.rows_b, a.cols, a.M, a.format, a.flags, blocks) &&
                     a.w_a && a.ws_a && a.w_b && a.ws_b && a.x && a.xs && a.y_a && a.y_b &&
                     d.grid_x == ((((a.rows_a + 23u) / 24u) + ((a.rows_b + 23u) / 24u)) * vjsol::threads);
            }
            if (ok) {
                ok = plain(r) && r.barrier && r.grid_y == M && r.grid_z == 1u &&
                     r.kernel_object == k.rms && r.wg_x == 256u && r.kernarg_bytes == sizeof(rms) &&
                     r.grid_x == 256u * vjmicro::kRmsWorkgroups;
            }
            if (ok) {
                std::memcpy(&rms, r.kernarg, sizeof rms);
                const auto& q = rms.rows[0].base;
                const auto& kv = rms.rows[1].base;
                ok = k.arrivals != 0u && q.x == a.y_a && kv.x == a.y_b && q.cols == a.rows_a &&
                     kv.cols == a.rows_b && q.w && kv.w && q.q && q.sc && kv.out && q.mode <= 1u &&
                     kv.mode == 2u;
            }
            if (ok) {
                acts[i].kind = 1;
                i += 2u;
                continue;
            }
        }
        // WoA + activation quant + its dense/AR consumer.
        if (i + 2u < n && !marked[i] && !marked[i + 1u] && !cut_mark[i] && !cut_mark[i + 1u]) {
            const Dispatch& dw = ds[i];
            const Dispatch& dq = ds[i + 1u];
            vjdt::WoAQuantArgs f{};
            bool ok = plain(dw) && dw.barrier && dw.kernel_object == k.woa_stock && dw.wg_x == 256u &&
                      dw.kernarg_bytes == sizeof(f.woa) && dw.grid_y >= 1u;
            vjsol::Quant q{};
            if (ok) {
                std::memcpy(&f.woa, dw.kernarg, sizeof f.woa);
                const auto& g = f.woa.base;
                const uint32_t rows = g.rows, groups = dw.grid_y;
                ok = g.m == M && M == 12u && rows && !(rows % kWoARows) && g.dg == 4096u && (g.flags & 2u) &&
                     g.out && g.weights && g.o && f.woa.scratch &&
                     dw.grid_x == ((rows + 7u) / 8u) * 256u;
                if (ok) {
                    ok = plain(dq) && dq.barrier && dq.kernel_object == k.quant &&
                         dq.wg_x == vjsol::quant_threads && dq.kernarg_bytes == sizeof(q) &&
                         dq.grid_y == M && dq.grid_z == 1u;
                }
                if (ok) {
                    std::memcpy(&q, dq.kernarg, sizeof q);
                    ok = q.M == M && q.src == g.out && q.stride == g.out_stride * 4u &&
                         q.cols == groups * rows && q.cols && !(q.cols % vjsol::quant_cols) &&
                         dq.grid_x == (q.cols / vjsol::quant_cols) * vjsol::quant_threads &&
                         q.format <= 2u && q.q && q.scale && !(q.q & 15u) && !(q.scale & 3u) &&
                         uint64_t(groups) * rows <= g.out_stride;
                }
                if (ok) {
                    std::memcpy(&f.q, &q, sizeof q);
                    static_assert(sizeof(f.q) == sizeof(q), "Quant layout");
                    const uint64_t base = f.woa.scratch + woa_x_bytes(f.woa, groups);
                    f.q.q = (base + 255u) & ~uint64_t(255u);
                    f.q.scale = f.q.q + q_bytes(f.q);
                    ok = woa_supported(f, groups) && f.q.scale + scale_bytes(f.q) <= k.scratch + k.scratch_bytes &&
                         f.woa.scratch >= k.scratch && f.woa.scratch + woa_x_bytes(f.woa, groups) <=
                         k.scratch + k.scratch_bytes;
                }
            }
            if (ok) {
                const Dispatch& dc = ds[i + 2u];
                size_t off = SIZE_MAX;
                if (dc.kernel_object == k.dense4) off = 0u;
                else if (dc.kernel_object == k.wobar6 || dc.kernel_object == k.wobar7 || dc.kernel_object == k.post)
                    off = sizeof(vjds41split::ArArgs);
                vjsol::DualArgs c{};
                ok = off != SIZE_MAX && dc.kernel_object && dc.barrier && dc.kernarg_bytes >= off + sizeof(c) &&
                     !xs_patched(i + 2u, off);
                if (ok) {
                    std::memcpy(&c, dc.kernarg + off, sizeof c);
                    const bool four = q.format == 0u;
                    ok = c.M == M && c.cols == q.cols && c.format == q.format && c.flags == 0u &&
                         c.x == q.q && c.xs == q.scale &&
                         c.x_tok_bytes == (four ? q.cols / 2u : q.cols) &&
                         c.xs_tok_bytes == (four ? q.cols / 4u : q.cols / 8u);
                }
                if (ok) {
                    vjmega::Args mf{};
                    std::memcpy(&mf.woa, &f.woa, sizeof f.woa);
                    std::memcpy(&mf.q, &q, sizeof q);
                    static_assert(sizeof(mf.q) == sizeof(f.q) && sizeof(mf.woa) == sizeof(f.woa) &&
                                      offsetof(vjmega::Args, q) == offsetof(vjdt::WoAQuantArgs, q) &&
                                      offsetof(vjmega::Args, woa) == offsetof(vjdt::WoAQuantArgs, woa),
                                  "vjmega ABI match");
                    mf.q.q = f.q.q;
                    mf.q.scale = f.q.scale;
                    vjmega::Kernels kk{};
                    kk.scratch = k.scratch;
                    kk.scratch_bytes = k.scratch_bytes;
                    ok = vjmega::disjoint(mf, dw.grid_y, c, kk);
                }
            }
            if (ok) {
                acts[i] = Action{2, 0, 0, dw.grid_y};
                i += 3u;
                continue;
            }
        }
        ++i;
    }
    return true;
}

// Fuse on all three ranks. `patches` and `cuts` are remapped in place.
template <class Dispatch, class Patch, class Rank>
unsigned fuse_run(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                  std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts,
                  uint32_t M) {
    if (!env_on() || M != 12u) return 0;
    if (ds.size() != 3u || ranks.size() != 3u || patches.size() != 3u || cuts.size() != 3u) return 0;
    Kernels kern[3];
    for (unsigned r = 0; r < 3u; ++r) {
        kern[r] = lookup_kernels(ranks[r]);
        if (!kern[r].any() || !kern[r].woa_stock || !kern[r].quant || !kern[r].dense8 || !kern[r].rms ||
            !kern[r].scratch || !kern[r].arrivals)
            return 0;
    }
    const size_t n = ds[0].size();
    std::vector<std::vector<Action>> acts(3);
    std::vector<std::vector<std::vector<uint32_t>>> poffs(3);
    for (unsigned r = 0; r < 3u; ++r) {
        if (ds[r].size() != n) return 0;
        if (!plan_rank(ds[r], patches[r], cuts[r], kern[r], M, acts[r], poffs[r])) return 0;
        if (acts[r] != acts[0]) return 0;
    }
    bool any = false;
    for (const auto& a : acts[0]) any = any || a.kind != 0;
    if (!any) return 0;

    std::vector<std::vector<Dispatch>> newds(3);
    std::vector<std::vector<Patch>> newpatches(3);
    std::vector<std::vector<uint32_t>> newcuts(3);
    for (unsigned r = 0; r < 3u; ++r) {
        const auto& in = ds[r];
        const auto& a = acts[r];
        const auto& k = kern[r];
        std::vector<Dispatch>& outds = newds[r];
        outds.reserve(n);
        std::vector<size_t> remap(n + 1, 0);
        size_t dst = 0;
        for (size_t i = 0; i < n;) {
            if (a[i].kind == 1u) {
                vjshort::Args f{};
                std::memcpy(&f.dense, in[i].kernarg, sizeof(vjsol::DualArgs));
                std::memcpy(&f.rms, in[i + 1u].kernarg, sizeof(vjmicro::Args));
                f.counter = k.arrivals + vjshort::offset;
                Dispatch out = in[i];
                out.kernel_object = k.dense_fused;
                out.wg_x = kDenseThreads;
                out.wg_y = 1u;
                out.wg_z = 1u;
                out.grid_x = dense_grid_x(f.dense.rows_a, f.dense.rows_b) * kDenseThreads;
                out.grid_y = 1u;
                out.grid_z = 1u;
                out.barrier = true;
                out.kernarg_bytes = sizeof(f);
                std::memset(out.kernarg, 0, sizeof out.kernarg);
                std::memcpy(out.kernarg, &f, sizeof f);
                remap[i] = dst;
                remap[i + 1u] = dst;
                outds.push_back(out);
                i += 2u;
                ++dst;
                continue;
            }
            if (a[i].kind == 2u) {
                vjdt::WoAQuantArgs f{};
                std::memcpy(&f.woa, in[i].kernarg, sizeof f.woa);
                vjsol::Quant q{};
                std::memcpy(&q, in[i + 1u].kernarg, sizeof q);
                const uint32_t groups = in[i].grid_y;
                std::memcpy(&f.q, &q, sizeof q);
                const uint64_t base = f.woa.scratch + woa_x_bytes(f.woa, groups);
                f.q.q = (base + 255u) & ~uint64_t(255u);
                f.q.scale = f.q.q + q_bytes(f.q);
                Dispatch out = in[i];
                out.kernel_object = k.woa_fused;
                out.wg_x = kWoAThreads;
                out.wg_y = 1u;
                out.wg_z = 1u;
                out.grid_x = woa_grid_x(f.woa) * kWoAThreads;
                out.grid_y = groups;
                out.grid_z = 1u;
                out.barrier = true;
                out.kernarg_bytes = sizeof(f);
                std::memset(out.kernarg, 0, sizeof out.kernarg);
                std::memcpy(out.kernarg, &f, sizeof f);
                remap[i] = dst;
                remap[i + 1u] = dst;
                outds.push_back(out);
                // Consumer stays, x/xs re-pointed to the relocated quant bytes.
                Dispatch consumer = in[i + 2u];
                size_t off = consumer.kernel_object == k.dense4 ? 0u : sizeof(vjds41split::ArArgs);
                vjsol::DualArgs c{};
                std::memcpy(&c, consumer.kernarg + off, sizeof c);
                c.x = f.q.q;
                c.xs = f.q.scale;
                std::memcpy(consumer.kernarg + off, &c, sizeof c);
                consumer.barrier = true;
                remap[i + 2u] = dst + 1u;
                outds.push_back(consumer);
                i += 3u;
                dst += 2u;
                continue;
            }
            remap[i] = dst;
            outds.push_back(in[i]);
            ++i;
            ++dst;
        }
        remap[n] = dst;
        auto np = patches[r];
        for (auto& p : np) {
            if (p.packet < n) p.packet = remap[p.packet];
            if (p.kind == Patch::Coprune && p.down_packet < n) p.down_packet = remap[p.down_packet];
        }
        auto nc = cuts[r];
        for (auto& c : nc) if (c <= n) c = static_cast<uint32_t>(remap[c]);
        newpatches[r] = std::move(np);
        newcuts[r] = std::move(nc);
    }
    ds.swap(newds);
    patches.swap(newpatches);
    cuts.swap(newcuts);
    return static_cast<unsigned>(n - ds[0].size());
}

}  // namespace vjdt
