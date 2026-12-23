// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// DS41 batched-verify wo_a + wo_b-quant fusion (M=1 via VERIFY_M1_K0; M=2..6 via MEGA_FUSE).
//
// Host peephole over one rank's emitted BatchDispatch run (runs after the AR_V6 pass). It rewrites the
// adjacent barriered triple
//     [i]   vj_woa_w4_verify_v3        (plain WoAArgs, FP32 out, rows % 32 == 0)
//     [i+1] vj_verify_dense_v5_quant   (Quant.src == wo_a out, cols == groups * rows)
//     [i+2] consumer: dense_v5 / dense_v5_m2 / dense_v6 (DualArgs @0) or wob_ar_v6 (DualArgs @128)
// into
//     [i]   vj_woa_w4_verify_v3_q      (Args{WoAArgs, Quant'}, grid (rows/32) x groups, 512 threads)
//     [i+1] consumer with x/xs re-pointed to Quant'.q/.scale
// Quant' keeps every field of the quant packet except q/scale, which move to the first 256-B boundary
// after the wo_a Q8 input region inside the same verify scratch (the two-kernel order let quant overwrite
// that region only after every wo_a WG finished; one dispatch must not). Bytes written to q'/scale' are
// identical to the bytes the standalone quant wrote to q/scale, so the consumer computes the same result.
// Declined (left byte-identical): patched wo_a/quant packets, consumer patches on x/xs, any other kernel,
// shape or format, an undersized scratch, and any read/write aliasing of the fused dispatch.
#include "ops/kernels/vj_ds41_verify_woa_quant.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v6.hpp"
#include "core/ds41_verify_wob_ar_v6.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vjmega {
inline bool env_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MEGA_FUSE");
    return v && !std::strcmp(v, "1");
}

struct Kernels {
    uint64_t woa = 0, quant = 0, fused = 0;
    uint64_t consumers[8] = {};    // DualArgs @ 0
    uint64_t wobar = 0;            // vjwar6::Args (DualArgs @ sizeof(ArArgs))
    uint64_t scratch = 0, scratch_bytes = 0;
    bool any() const { return woa && quant && fused && scratch && scratch_bytes; }
};
inline Kernels kernels(const std::map<std::string, uint64_t>& km, uint32_t M, uint64_t scratch, uint64_t scratch_bytes) {
    Kernels r;
    if (!M || M > 6u) return r;
    const auto get = [&](const char* name) {
        const auto it = name ? km.find(name) : km.end();
        return it == km.end() ? uint64_t{0} : it->second;
    };
    r.woa = get(vjverify::v3::kWoASymbol);
    r.quant = get(vjsol::prep);
    r.fused = get(M == 1 ? kM1Symbol : kSymbol);
    uint32_t n = 0;
    for (uint32_t f = 0; f < 3u; ++f) {
        r.consumers[n++] = get(M == 1 ? vjsol::dense_m1[f] : vjsol::dense[M > 4u][f]);
        if (M == 2u) r.consumers[n++] = get(vjsol::dense_m2[f]);
        else r.consumers[n++] = 0;
    }
    r.consumers[n++] = get(vjdv6::symbol(vjdensev3::kW4A4));
    r.consumers[n++] = get(vjdv6::symbol(vjdensev3::kW4A8));
    if (vjwar6::bar0_i8_on()) {
        r.wobar = get(vjwar6::i8_symbol(M));
    } else {
        r.wobar = vjwar7::lookup(km, M);
        if (!r.wobar) r.wobar = get(vjwar6::symbol(M));
    }
    r.scratch = scratch;
    r.scratch_bytes = scratch_bytes;
    return r;
}

template <class Dispatch> bool plain(const Dispatch& d) {
    return d.kernel_object && !d.system_collective && !d.bar0_collective && !d.bar0_tropical && d.wg_y == 1u &&
           d.wg_z == 1u && d.grid_z == 1u;
}
template <class Dispatch> bool woa_member(const Dispatch& d, const Kernels& k, uint32_t M, vjverify::v3::WoAArgs* w) {
    if (!k.woa || d.kernel_object != k.woa || !plain(d) || d.wg_x != 256u || d.grid_y < 1u ||
        d.kernarg_bytes != sizeof(*w))
        return false;
    std::memcpy(w, d.kernarg, sizeof(*w));
    return w->base.m == M && w->base.rows && uint64_t(d.grid_x) == uint64_t((w->base.rows + 7u) / 8u) * 256u;
}
template <class Dispatch> bool quant_member(const Dispatch& d, const Kernels& k, uint32_t M, vjsol::Quant* q) {
    if (!k.quant || d.kernel_object != k.quant || !plain(d) || d.wg_x != vjsol::quant_threads ||
        d.kernarg_bytes != sizeof(*q))
        return false;
    std::memcpy(q, d.kernarg, sizeof(*q));
    return q->M == M && q->cols && !(q->cols % vjsol::quant_cols) && d.grid_y == q->M &&
           uint64_t(d.grid_x) == uint64_t(q->cols / vjsol::quant_cols) * vjsol::quant_threads;
}
// Offset of the consumer's DualArgs whose x/xs are exactly the quant's q/scale (SIZE_MAX = not a consumer).
template <class Dispatch> size_t consumer_offset(const Dispatch& d, const Kernels& k, const vjsol::Quant& q) {
    size_t off = SIZE_MAX;
    if (!d.kernel_object) return off;
    if (k.wobar && d.kernel_object == k.wobar) off = sizeof(vjds41split::ArArgs);
    for (uint64_t c : k.consumers)
        if (c && d.kernel_object == c) off = 0;
    if (off == SIZE_MAX || d.kernarg_bytes < off + sizeof(vjsol::DualArgs)) return SIZE_MAX;
    vjsol::DualArgs a{};
    std::memcpy(&a, d.kernarg + off, sizeof a);
    const bool four = vjmega::four(q);
    if (a.x != q.q || a.xs != q.scale || a.M != q.M || a.cols != q.cols || a.format != q.format || a.flags ||
        a.x_tok_bytes != (four ? q.cols / 2u : q.cols) || a.xs_tok_bytes != q.cols / (four ? 4u : 8u))
        return SIZE_MAX;
    return off;
}

inline bool overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    if (!a || !b || !an || !bn) return false;
    return a <= b ? (b - a) < an : (a - b) < bn;
}
// Every write of the fused dispatch (FP32 o_a image, q', scale') is disjoint from every read (wo_a Q8 input,
// weights + scales, the FP32 image read back by other WGs is only its own rows) and from each other, and
// q'/scale' are disjoint from the consumer's outputs. Everything must lie inside its known extent.
inline bool disjoint(const Args& f, uint32_t groups, const vjsol::DualArgs& c, const Kernels& k) {
    const auto& g = f.woa.base;
    const uint64_t M = g.m, nb = g.dg / 32u;
    const uint64_t out_n = (M - 1u) * g.out_stride * 4ull + uint64_t(groups) * g.rows * 4ull;
    const uint64_t w_n = uint64_t(groups) * g.rows * (g.dg / 2u) + uint64_t(groups) * g.rows * nb * 2u;
    const uint64_t x_n = woa_x_bytes(f.woa, groups);
    const std::pair<uint64_t, uint64_t> reads[] = {{f.woa.scratch, x_n}, {g.weights, w_n}};
    const std::pair<uint64_t, uint64_t> writes[] = {{g.out, out_n}, {f.q.q, q_bytes(f.q)}, {f.q.scale, scale_bytes(f.q)}};
    for (const auto& w : writes) {
        for (const auto& r : reads)
            if (overlap(w.first, w.second, r.first, r.second)) return false;
        for (const auto& v : writes)
            if (&v != &w && overlap(w.first, w.second, v.first, v.second)) return false;
    }
    const auto ytok = [M](uint64_t y, uint64_t stride, uint64_t rows) { return y ? (M - 1u) * stride + rows * 4u : 0u; };
    const std::pair<uint64_t, uint64_t> outs[] = {{c.y_a, ytok(c.y_a, c.y_a_tok_bytes, c.rows_a)},
                                                  {c.y_b, ytok(c.y_b, c.y_b_tok_bytes, c.rows_b)}};
    for (const auto& o : outs)
        if (overlap(o.first, o.second, f.q.q, q_bytes(f.q)) || overlap(o.first, o.second, f.q.scale, scale_bytes(f.q)))
            return false;
    const uint64_t end = k.scratch + k.scratch_bytes;
    return f.woa.scratch >= k.scratch && f.woa.scratch + x_n <= end && f.q.q >= k.scratch &&
           f.q.scale + scale_bytes(f.q) <= end && f.q.q + q_bytes(f.q) <= f.q.scale;
}

struct Stats {
    uint32_t fused = 0;
    uint32_t removed() const { return fused; }
};

// Fuse every eligible triple in ds[begin..]. `patches` index packets relative to `begin` (as in
// vjwar6::fuse_run) and are remapped. Returns the number of removed packets (0 = nothing changed).
template <class Dispatch, class Patch, class IsCoprune>
uint32_t fuse_run(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>* patches, const Kernels& k, uint32_t M,
                  IsCoprune is_coprune) {
    if (begin >= ds.size() || !M || M > 6u || !k.any()) return 0;
    static_assert(sizeof(Args) <= sizeof(Dispatch::kernarg), "fused kernarg fits the inline packet");
    const size_t n = ds.size() - begin;
    // patched[i]: any patch; xs_patched[i]: a patch whose bytes may touch a consumer x/xs field.
    std::vector<uint8_t> patched(n, 0);
    std::vector<std::vector<uint32_t>> patch_offsets(n);
    if (patches)
        for (const auto& p : *patches) {
            if (p.packet < n) {
                patched[p.packet] = 1;
                patch_offsets[p.packet].push_back(p.offset);
            }
            if (is_coprune(p) && p.down_packet < n) {
                patched[p.down_packet] = 1;
                patch_offsets[p.down_packet].push_back(UINT32_MAX);  // unknown field: refuse as consumer
            }
        }
    const auto xs_patched = [&](size_t i, size_t off) {
        for (uint32_t o : patch_offsets[i])
            if (o == UINT32_MAX || (o + 8u > off + offsetof(vjsol::DualArgs, x) && o < off + offsetof(vjsol::DualArgs, xs) + 8u))
                return true;
        return false;
    };
    std::vector<size_t> remap(n, 0);
    std::vector<Dispatch> out;
    out.reserve(n);
    uint32_t removed = 0;
    for (size_t i = 0; i < n;) {
        Args f{};
        size_t coff = SIZE_MAX;
        bool ok = i + 2u < n && !patched[i] && !patched[i + 1u] && woa_member(ds[begin + i], k, M, &f.woa) &&
                  quant_member(ds[begin + i + 1u], k, M, &f.q);
        const uint32_t groups = ok ? ds[begin + i].grid_y : 0u;
        vjsol::DualArgs c{};
        if (ok) {
            coff = consumer_offset(ds[begin + i + 2u], k, f.q);
            ok = coff != SIZE_MAX && !xs_patched(i + 2u, coff);
        }
        if (ok) {
            std::memcpy(&c, ds[begin + i + 2u].kernarg + coff, sizeof c);
            const uint64_t base = f.woa.scratch + woa_x_bytes(f.woa, groups);
            f.q.q = (base + 255u) & ~uint64_t(255u);
            f.q.scale = f.q.q + q_bytes(f.q);
            ok = supported(f, groups) && disjoint(f, groups, c, k);
        }
        if (!ok) {
            remap[i] = out.size();
            out.push_back(ds[begin + i]);
            ++i;
            continue;
        }
        Dispatch fused = ds[begin + i];  // keep barrier / fence fields of the wo_a packet (plain, barriered)
        fused.kernel_object = k.fused;
        fused.wg_x = kThreads; fused.wg_y = 1u; fused.wg_z = 1u;
        fused.grid_x = grid_x(f) * kThreads; fused.grid_y = groups; fused.grid_z = 1u;
        fused.barrier = true;
        std::memset(fused.kernarg, 0, sizeof(fused.kernarg));
        std::memcpy(fused.kernarg, &f, sizeof(f));
        fused.kernarg_bytes = sizeof(f);
        Dispatch consumer = ds[begin + i + 2u];
        c.x = f.q.q;
        c.xs = f.q.scale;
        std::memcpy(consumer.kernarg + coff, &c, sizeof c);
        consumer.barrier = true;
        remap[i] = remap[i + 1u] = out.size();
        out.push_back(fused);
        remap[i + 2u] = out.size();
        out.push_back(consumer);
        ++removed;
        i += 3u;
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
} // namespace vjmega
