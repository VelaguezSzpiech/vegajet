// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// DS41 batched-verify dense tile fusion (VJ_DS41_VERIFY_DENSE_TILE_FUSE=1, M=2..6, opt-in).
//
// Two independent, zero-sync dense improvements run on the same packet list:
//   1. Producer quant packets emitted by ds41_dense_trunk_steps are already folded into the
//      consumer dense descriptor (flags=kFuseQ + raw FP32 x); the consumer's work-group
//      staging prologue quantizes the slice locally with the standalone quant math.
//   2. Adjacent dense packets with no pointer dependency are merged into one launch:
//      same-format shared-input pairs reuse the existing v5 DualArgs kernel (rows_a/rows_b),
//      mixed-format pairs use the two-tile Pair kernel (w4a4+q8 / w4a4+w4a8 / q8+w4a8).
// No barrier, ticket, atomic or cross-work-group wait is introduced: each tile is an
// independent blockIdx range executing the unchanged per-work-group body.
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace vjtf {
struct Kernels {
    uint64_t old[3] = {}, fq[3] = {}, pair[3] = {};
    bool any() const { return old[0] || old[1] || old[2] || fq[0] || fq[1] || fq[2] || pair[0] || pair[1] || pair[2]; }
};
inline Kernels kernels(const std::map<std::string, uint64_t>& km, uint32_t M) {
    Kernels r;
    if (M < 2u || M > 6u) return r;
    const auto get = [&](const char* name) {
        const auto it = km.find(name);
        return it == km.end() ? uint64_t{0} : it->second;
    };
    const int w = M > 4u ? 1 : 0;
    for (int f = 0; f < 3; ++f) {
        r.old[f] = get(vjsol::dense[w][f]);
        r.fq[f] = get(vjsol::dense_fq[w][f]);
        r.pair[f] = get(vjsol::dense_pair[w][f]);
    }
    return r;
}

template <class Dispatch> bool plain_packet(const Dispatch& d) {
    return d.kernel_object && !d.system_collective && !d.bar0_collective && !d.bar0_tropical && d.grid_y == 1u &&
           d.grid_z == 1u && d.wg_y == 1u && d.wg_z == 1u && d.wg_x == vjsol::threads && d.kernarg_bytes == sizeof(vjsol::DualArgs);
}
template <class Dispatch> bool read_args(const Dispatch& d, vjsol::DualArgs* out) {
    if (d.kernarg_bytes != sizeof(*out)) return false;
    std::memcpy(out, d.kernarg, sizeof(*out));
    return true;
}
inline uint64_t grid_wgs(const vjsol::DualArgs& a) {
    return uint64_t((a.rows_a + vjsol::rows - 1u) / vjsol::rows) +
           uint64_t((a.rows_b + vjsol::rows - 1u) / vjsol::rows);
}
template <class Dispatch> int dense_member(const Dispatch& d, const Kernels& k, uint32_t M, vjsol::DualArgs* a) {
    if (!plain_packet(d) || !read_args(d, a)) return -1;
    if (a->M != M || a->format > vjdensev3::kW4A8 || !a->rows_a || !a->cols || (a->cols & 31u) ||
        !a->w_a || !a->ws_a || !a->x || !a->y_a || uint64_t(d.grid_x) != grid_wgs(*a) * vjsol::threads)
        return -1;
    const int kind = (a->flags == vjdensev3::kFuseQ) ? 1 : (a->flags == 0u ? 0 : -1);
    if (kind < 0) return -1;
    for (int f = 0; f < 3; ++f) {
        if (int(a->format) != f) continue;
        const uint64_t ko = kind ? k.fq[f] : k.old[f];
        if (!ko || d.kernel_object != ko) return -1;
        return f;
    }
    return -1;
}

inline uint64_t tok_extent(uint32_t M, uint32_t stride, uint64_t image) {
    if (!M || !stride || !image) return 0;
    return uint64_t(M - 1u) * stride + image;
}
inline bool overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    if (!a || !b || !an || !bn) return false;
    return a <= b ? (b - a) < an : (a - b) < bn;
}

struct Ranges {
    uint64_t out_va[4]{}, out_n[4]{};
    uint64_t all_va[10]{}, all_n[10]{};
    int nout = 0, nall = 0;
    void out(uint64_t va, uint64_t n) {
        if (!va || !n) return;
        out_va[nout] = va; out_n[nout++] = n;
        all_va[nall] = va; all_n[nall++] = n;
    }
    void read(uint64_t va, uint64_t n) {
        if (!va || !n) return;
        all_va[nall] = va; all_n[nall++] = n;
    }
};
inline Ranges ranges(const vjsol::DualArgs& a, uint32_t M) {
    Ranges r;
    const uint32_t nb = a.cols >> 5;
    const uint64_t wb = a.format == vjdensev3::kQ8 ? a.cols : a.cols / 2u;
    r.out(a.y_a, tok_extent(M, a.y_a_tok_bytes, uint64_t(a.rows_a) * 4u));
    if (a.rows_b) r.out(a.y_b, tok_extent(M, a.y_b_tok_bytes, uint64_t(a.rows_b) * 4u));
    if (a.flags == vjdensev3::kFuseQ) {
        r.read(a.x, tok_extent(M, a.x_tok_bytes, uint64_t(a.cols) * 4u));
    } else {
        r.read(a.x, tok_extent(M, a.x_tok_bytes, a.format == vjdensev3::kW4A4 ? a.cols / 2u : uint64_t(a.cols)));
        r.read(a.xs, tok_extent(M, a.xs_tok_bytes, uint64_t(nb) * (a.format == vjdensev3::kW4A4 ? 8u : 4u)));
    }
    r.read(a.w_a, uint64_t(a.rows_a) * wb);
    r.read(a.ws_a, uint64_t(a.rows_a) * nb * 2u);
    if (a.rows_b) {
        r.read(a.w_b, uint64_t(a.rows_b) * wb);
        r.read(a.ws_b, uint64_t(a.rows_b) * nb * 2u);
    }
    return r;
}
inline bool independent(const Ranges& a, const Ranges& b) {
    for (int i = 0; i < a.nout; ++i)
        for (int j = 0; j < b.nall; ++j)
            if (overlap(a.out_va[i], a.out_n[i], b.all_va[j], b.all_n[j])) return false;
    for (int i = 0; i < b.nout; ++i)
        for (int j = 0; j < a.nall; ++j)
            if (overlap(b.out_va[i], b.out_n[i], a.all_va[j], a.all_n[j])) return false;
    return true;
}

// Merge adjacent independent dense packets in ds[begin..]. `patches` are remapped like collapse_run.
// Returns the number of removed packets (0 = nothing changed).
template <class Dispatch, class Patch, class IsCoprune>
uint32_t fuse_run(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>* patches, const Kernels& k,
                  uint32_t M, IsCoprune is_coprune) {
    if (begin >= ds.size() || M < 2u || M > 6u || !k.any()) return 0;
    const size_t n = ds.size() - begin;
    std::vector<uint8_t> patched(n, 0);
    if (patches)
        for (const auto& p : *patches) {
            if (p.packet < n) patched[p.packet] = 1;
            if (is_coprune(p) && p.down_packet < n) patched[p.down_packet] = 1;
        }
    std::vector<size_t> remap(n, 0);
    std::vector<Dispatch> out;
    out.reserve(n);
    uint32_t removed = 0;
    for (size_t i = 0; i < n;) {
        Dispatch fused{};
        size_t consumed = 0;
        if (i + 1u < n && !patched[i + 1u]) {
            vjsol::DualArgs a{}, b{};
            const int fa = dense_member(ds[begin + i], k, M, &a);
            const int fb = dense_member(ds[begin + i + 1u], k, M, &b);
            if (fa >= 0 && fb >= 0 && independent(ranges(a, M), ranges(b, M))) {
                if (fa == fb && a.flags == b.flags && !a.rows_b && !b.rows_b && a.cols == b.cols && a.x == b.x &&
                    a.xs == b.xs && a.x_tok_bytes == b.x_tok_bytes && a.xs_tok_bytes == b.xs_tok_bytes) {
                    // Same-format shared-input pair: reuse the existing v5 DualArgs (rows_a/rows_b) kernel.
                    vjsol::DualArgs m = a;
                    m.rows_b = b.rows_a;
                    m.w_b = b.w_a; m.ws_b = b.ws_a; m.y_b = b.y_a; m.y_b_tok_bytes = b.y_a_tok_bytes;
                    fused = Dispatch{};
                    fused.kernel_object = a.flags == vjdensev3::kFuseQ ? k.fq[fa] : k.old[fa];
                    fused.grid_x = static_cast<uint32_t>(grid_wgs(m) * vjsol::threads);
                    fused.grid_y = 1u; fused.grid_z = 1u;
                    fused.wg_x = vjsol::threads; fused.wg_y = 1u; fused.wg_z = 1u;
                    fused.kernarg_bytes = sizeof(m);
                    std::memcpy(fused.kernarg, &m, sizeof(m));
                    fused.barrier = ds[begin + i].barrier;
                    consumed = 2u;
                } else if (fa != fb) {
                    const int lo = fa < fb ? fa : fb, hi = fa < fb ? fb : fa;
                    const int pi = lo == int(vjdensev3::kW4A4) ? (hi == int(vjdensev3::kQ8) ? 0 : 1) : 2;
                    const uint64_t pko = k.pair[pi];
                    const bool swap = fa != lo;
                    if (pko && !(swap && patched[i])) {
                        vjsol::Fuse2Args f{};
                        f.a = swap ? b : a;
                        f.b = swap ? a : b;
                        fused = Dispatch{};
                        fused.kernel_object = pko;
                        fused.grid_x = static_cast<uint32_t>((grid_wgs(f.a) + grid_wgs(f.b)) * vjsol::threads);
                        fused.grid_y = 1u; fused.grid_z = 1u;
                        fused.wg_x = vjsol::threads; fused.wg_y = 1u; fused.wg_z = 1u;
                        fused.kernarg_bytes = sizeof(f);
                        std::memcpy(fused.kernarg, &f, sizeof(f));
                        fused.barrier = ds[begin + i].barrier;
                        consumed = 2u;
                    }
                }
            }
        }
        if (consumed) {
            for (size_t j = 0; j < consumed; ++j) remap[i + j] = out.size();
            out.push_back(fused);
            removed += static_cast<uint32_t>(consumed - 1u);
            i += consumed;
        } else {
            remap[i] = out.size();
            out.push_back(ds[begin + i]);
            ++i;
        }
    }
    if (!removed) return 0;
    ds.resize(begin);
    ds.insert(ds.end(), out.begin(), out.end());
    if (patches)
        for (auto& p : *patches) {
            if (p.packet < n) p.packet = remap[p.packet];
            if (is_coprune(p) && p.down_packet < n) p.down_packet = remap[p.down_packet];
        }
    return removed;
}
} // namespace vjtf
