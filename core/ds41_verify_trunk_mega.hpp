// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_short.hpp"
#include "core/ds41_trunk_mega_env.hpp"
#include "ops/kernels/vj_ds41_verify_trunk_mega.hpp"
#include <cmath>
#include <string>

namespace vjtm {
inline constexpr const char* wire_conflict =
    "VJ_DS41_VERIFY_TRUNK_MEGA is incompatible with VJ_DS41_VERIFY_BAR0_INT8 and VJ_DS41_MOE_EP3";
inline constexpr bool post_cols(unsigned cols) {
    return cols == 2048 || cols == 3072 || cols == 4096;
}
inline constexpr const char* kObjects[] = {"vj_ds41_verify_trunk_mega_pre.hsaco",
                                           "vj_ds41_verify_trunk_mega_post.hsaco"};

template <class Rank> uint64_t lookup(const Rank& rank, const char* name) {
    auto it = rank.ds41_verify_k.find(name);
    return it == rank.ds41_verify_k.end() ? 0 : it->second;
}

// Setup is the only device write. Do not publish even a counter until both
// symbols and the initial zero are known good. No build/prewarm uploads.
template <class Rank, class Bind, class Alloc, class Upload>
bool setup(Rank& rank, unsigned r, Bind bind, Alloc alloc, Upload upload, std::string& why) {
    std::string reason;
    auto fail = [&](const std::string& op, uint64_t va, size_t bytes) {
        why = "MEGA " + op + " rank=" + std::to_string(r) + " VA=" + std::to_string(va) +
              " bytes=" + std::to_string(bytes) + ": " + reason;
        return false;
    };
    uint64_t pre = 0, post = 0;
    if (!bind(kPreSymbol, &pre, &reason) || !pre) return fail(kPreSymbol, pre, 0);
    if (!bind(kPostSymbol, &post, &reason) || !post) return fail(kPostSymbol, post, 0);
    const uint32_t zero[16]{};
    uint64_t va = alloc(sizeof zero);
    if (!va || va % 64) {
        reason = va ? "unaligned allocation" : "arena exhausted";
        return fail("counter allocation", va, sizeof zero);
    }
    if (!upload(va, zero, sizeof zero, &reason)) return fail("counter upload", va, sizeof zero);
    rank.ds41_verify_k[kPreSymbol] = pre;
    rank.ds41_verify_k[kPostSymbol] = post;
    rank.ds41_verify_trunk_mega_sync = va;
    rank.seq_regions.push_back({va, sizeof zero});
    return true;
}

inline bool plane(uint64_t va, uint64_t bytes, unsigned align = 4, unsigned m = 1, unsigned stride = 0) {
    uint64_t n = uint64_t(m - 1) * stride + bytes;
    return va && !(va % align) && !(stride % align) && (m == 1 || stride >= bytes) && n <= 0x7fffffffu &&
           va <= UINT64_MAX - n;
}
inline bool rows(const vjmicro::Row& r, unsigned m) {
    const auto& b = r.base;
    if (!std::isfinite(b.eps) || b.eps <= 0 || !plane(b.w, b.cols * 4) || !plane(b.x, b.cols * 4, 4, m, r.x))
        return false;
    if (b.out ? !plane(b.out, b.cols * 4, 4, m, r.out) : b.mode != 1 || r.out) return false;
    if (b.mode == 2) return !b.q && !b.sc && !r.q && !r.sc;
    return b.mode < 2 && plane(b.q, b.mode ? b.cols : b.cols / 2, 4, m, r.q) &&
           plane(b.sc, b.cols / 32 * (b.mode ? 4 : 8), 4, m, r.sc);
}

struct Span { uint64_t va, bytes; };
inline Span pitched(uint64_t va, unsigned m, unsigned pitch, unsigned bytes) {
    return {va, uint64_t(m - 1) * pitch + bytes};
}
// Only read/read sharing is harmless. overlap ignores null optional outputs.
template <size_t W, size_t R>
bool separate_planes(const Span (&writes)[W], const Span (&reads)[R]) {
    for (size_t i = 0; i < W; ++i) {
        const auto& w = writes[i];
        for (size_t j = 0; j < i; ++j)
            if (vjwar6::overlap(w.va, w.bytes, writes[j].va, writes[j].bytes)) return false;
        for (const auto& r : reads)
            if (vjwar6::overlap(w.va, w.bytes, r.va, r.bytes)) return false;
    }
    return true;
}

// Dense outputs are also the RMS input planes. Count each only once.
inline bool separate(const Pre& f, unsigned m) {
    const auto& q = f.rms.rows[0];
    const auto& kv = f.rms.rows[1];
    const auto& d = f.dense;
    const Span writes[] = {
        pitched(q.base.x, m, q.x, 5120), pitched(kv.base.x, m, kv.x, 2048),
        pitched(q.base.out, m, q.out, 5120), pitched(kv.base.out, m, kv.out, 2048),
        pitched(q.base.q, m, q.q, q.base.mode ? 1280 : 640),
        pitched(q.base.sc, m, q.sc, q.base.mode ? 160 : 320), {f.counter, 64}};
    const Span reads[] = {
        {d.x, m * 5120}, {d.xs, m * 640}, {d.w_a, 1280 * 2560}, {d.ws_a, 1280 * 320},
        {d.w_b, 512 * 2560}, {d.ws_b, 512 * 320}, {q.base.w, 5120}, {kv.base.w, 2048}};
    return separate_planes(writes, reads);
}

template <class Dispatch, class Rank>
bool match_hc_pre(const Dispatch& d, const Rank& rank, unsigned m, vjds41split::CombinedArgs& pre) {
    namespace sp = vjds41split;
    if (m < 2 || m > 12 || !d.kernel_object || d.system_collective || d.bar0_collective || d.bar0_tropical ||
        d.kernarg_bytes != sizeof(pre) || d.wg_x != 256 || d.wg_y != 1 || d.wg_z != 1 || d.grid_z != 1)
        return false;
    auto shape = [&](const char* name, unsigned x, unsigned y) {
        return d.kernel_object == lookup(rank, name) && d.grid_x == x * 256 && d.grid_y == y;
    };
    if (!shape(m > 6 ? vjburst::pre : vjsol::pre, sp::kMixBlocks, m) &&
        !shape(vjpmc::pre(m), m > 6 ? sp::kSuperBlocks : sp::kPmcBlocks, m > 6 ? m : sp::pmc_grid_y(m)) &&
        !(m <= 6 && (shape(vjpmc::pre6_v2, vjpmc::v2_blocks(m), 1) ||
                     shape(vjflat::pre6, vjflat::hc_blocks, vjflat::hc_grid_y(m)))) &&
        !((m <= 6 || m == 12) &&
          shape(m == 12 ? vjmacro::moe_pre12 : vjmacro::moe_pre6, vjflat::hc_blocks, vjflat::hc_grid_y(m))))
        return false;
    std::memcpy(&pre, d.kernarg, sizeof pre);
    const auto& a = pre.hc;
    // HC itself is not replaced: a null absorbed gamma stays null.
    return a.M == m && a.flags == (1u << 2) && plane(a.hc, m * 81920, 16) && plane(a.hc_fn, 24 * 81920, 16) &&
           plane(a.hc_scale, 12) && plane(a.hc_base, 96) && plane(a.pre_in, m * 16, 16) &&
           (!a.norm_w || plane(a.norm_w, 20480, 16)) && plane(a.pre, m * 16) && plane(a.post, m * 16) &&
           plane(a.comb, m * 64) && plane(a.yq8, m * 5120, 16) && plane(a.yq8s, m * 640) && !a.y && !a.ybf16 &&
           !a.yq1 && plane(a.scratch, m * 128, 128) && plane(pre.arrivals, m * 4) && std::isfinite(a.hc_eps) &&
           std::isfinite(a.norm_eps) && a.hc_eps > 0 && a.norm_eps > 0;
}

template <class Dispatch, class Rank, class Patch>
unsigned fold_pre(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                  std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M) {
    auto match = [](const Dispatch& producer, const Dispatch& d, const Dispatch& next,
                    const Rank& rank, unsigned m, Pre& f) {
        vjds41split::CombinedArgs pre{};
        if (!lookup(rank, kPreSymbol) || !plane(rank.ds41_verify_trunk_mega_sync, 64, 64) ||
            !vjshort::match<Dispatch, Rank, false, true, true>(d, next, rank, m, f) ||
            !match_hc_pre(producer, rank, m, pre))
            return false;
        f.counter = rank.ds41_verify_trunk_mega_sync;
        const auto& a = f.dense;
        return a.x == pre.hc.yq8 && a.xs == pre.hc.yq8s && a.x_tok_bytes == 5120 && a.xs_tok_bytes == 640 &&
               plane(a.w_a, 1280 * 2560, 16) && plane(a.ws_a, 1280 * 320, 2) && plane(a.w_b, 512 * 2560, 16) &&
               plane(a.ws_b, 512 * 320, 2) && rows(f.rms.rows[0], m) && rows(f.rms.rows[1], m) && separate(f, m) &&
               !vjwar6::overlap(a.x, m * 5120, a.xs, m * 640);
    };
    return vjrq::fold_pairs<Pre, 12, true>(ds, ranks, patches, cuts, M, match, kPreSymbol, false);
}

// Keep the v5 quant producer; require its exact packed image, not just a
// plausible input pitch. The fused packet inherits AR metadata and offset 120.
template <class Dispatch, class Rank>
bool produced(const Dispatch& d, const Rank& rank, const Post& a) {
    if (!d.kernel_object || d.kernel_object != lookup(rank, vjsol::prep) || !d.barrier ||
        d.system_collective || d.bar0_collective || d.bar0_tropical || d.kernarg_bytes != sizeof(vjsol::Quant) ||
        d.wg_x != vjsol::quant_threads || d.wg_y != 1 || d.wg_z != 1 || d.grid_z != 1) return false;
    vjsol::Quant q{};
    std::memcpy(&q, d.kernarg, sizeof q);
    auto image = a;
    image.x = q.src;
    image.x_tok_bytes = q.stride;
    const auto expected = vjsol::prepare(image, a.x);
    const auto grid = vjsol::quant_grid(expected);
    return d.grid_x == grid.x * d.wg_x && d.grid_y == grid.y &&
           !std::memcmp(&q, &expected, sizeof q) && !std::memcmp(&a, &image, sizeof a) &&
           plane(q.src, q.cols * 4, 16, q.M, q.stride) && plane(q.q, q.M * q.cols * 3 / 4, 16) &&
           !vjwar6::overlap(q.src, uint64_t(q.M - 1) * q.stride + q.cols * 4, q.q, q.M * q.cols * 3 / 4);
}

template <class Patch>
bool epoch_mirror(const std::vector<Patch>& patches, size_t i, bool cacheable) {
    unsigned n = 0;
    for (const auto& p : patches) {
        if (p.kind == Patch::Coprune && p.down_packet == i) return false;
        if (p.packet != i) continue;
        if (p.kind != Patch::Bar0 || !p.mirror_epoch || p.offset != offsetof(vjds41split::ArArgs, epoch)) return false;
        ++n;
    }
    return n == 1 || (!cacheable && !n);
}

// Run templates index from begin; full templates index from zero. Check both
// publication sites, including unfused V5 fallback packets.
template <class Dispatch, class Rank, class Patch>
bool cache_epochs(const std::vector<Dispatch>& ds, size_t begin, const Rank& rank, const std::vector<Patch>& patches) {
    const auto v5 = lookup(rank, vjds41split::kArV5Kernel);
    const auto opt = lookup(rank, vjds41split::kArV5OptKernel);
    const auto post = lookup(rank, kPostSymbol);
    for (size_t i = begin; i < ds.size(); ++i) {
        const auto& d = ds[i];
        if (!d.kernel_object || (d.kernel_object != v5 && d.kernel_object != opt && d.kernel_object != post)) continue;
        if (!d.bar0_collective || d.bar0_epoch_stream || !d.bar0_epoch ||
            d.kernarg_bytes != (d.kernel_object == post ? sizeof(vjwar6::Args) : sizeof(vjds41split::ArArgs)) ||
            !epoch_mirror(patches, i - begin, true)) return false;
        if (d.kernel_object == post) {
            vjwar6::Args fused{};
            std::memcpy(&fused, d.kernarg, sizeof fused);
            if (!post_cols(fused.d.cols)) return false;
        }
        uint32_t epoch;
        std::memcpy(&epoch, d.kernarg + offsetof(vjds41split::ArArgs, epoch), sizeof epoch);
        if (epoch != d.bar0_epoch) return false;
    }
    return true;
}

template <class Dispatch, class Rank, class Patch>
unsigned select_post(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                     std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts,
                     unsigned m, bool cacheable = true) {
    namespace sp = vjds41split;
    if (m < 2 || m > 12 || ranks.size() != 3 || ds.size() != 3 || patches.size() != 3 || ds[0].size() != ds[1].size() ||
        ds[0].size() != ds[2].size() || cuts.size() != 3)
        return 0;
    const size_t n = ds[0].size();
    std::vector<bool> split(n);
    for (const auto& row : cuts) for (auto c : row) if (c < n) split[c] = true;
    vjwar6::Args args[3]{};
    auto valid = [&](unsigned r, size_t i, size_t dst) {
        const auto& rank = ranks[r];
        const auto& d = ds[r][i];
        const auto& collective = ds[r][i + 1];
        if (!collective.bar0_collective || collective.bar0_epoch_stream || d.kernarg_bytes != sizeof(Post) || !d.barrier ||
            !lookup(rank, kPostSymbol) || !epoch_mirror(patches[r], i + 1, cacheable)) return false;
        for (const auto& p : patches[r])
            if (p.packet == i || p.packet == i - 1 ||
                (p.kind == Patch::Coprune && (p.down_packet == i || p.down_packet == i - 1))) return false;
        vjwar6::Kernels k{};
        constexpr unsigned fmt = vjdensev3::kW4A4;
        k.dense = lookup(rank, m > 6 ? vjburst::dense[fmt] : vjsol::dense[m > 4][fmt]);
        if (m == 2 && d.kernel_object == lookup(rank, vjsol::dense_m2[fmt])) k.dense = d.kernel_object;
        if (m == 3 && d.kernel_object == lookup(rank, vjultra::dense3[fmt])) k.dense = d.kernel_object;
        k.ar = lookup(rank, sp::kArV5Kernel);
        k.ar_opt = lookup(rank, sp::kArV5OptKernel);
        auto& f = args[r];
        auto& a = f.d;
        auto& ar = f.ar;
        if (!vjwar6::dense_wob(d, k, &a) || !vjwar6::ar_post(ds[r][i + 1], k, &ar) || ar.M != m ||
            !post_cols(a.cols) || !vjwar6::supported(f, m) ||
            !produced(ds[r][dst - 1], rank, a) || !sp::ar_v5_supported(ar) || ar.me != r || !ar.epoch ||
            ar.epoch != ds[0][i + 1].bar0_epoch ||
            collective.bar0_epoch != ar.epoch || collective.bar0_va != ar.partial || !plane(ar.scratch, vjwar6::kTiles * 4, 128) ||
            ar.rx != ar.peer_rx[r] || ar.flag != ar.peer_flag[r] || !plane(ar.hc, m * 81920, 16) ||
            !plane(ar.post, m * 16) || !plane(ar.comb, m * 64) || !plane(ar.status, 4))
            return false;
        constexpr unsigned flags = 3 * 4096;
        const unsigned rx_bytes = 2 * 3 * m * 5120 * 2;
        // Local RX/flag are the me entries above. Include every peer in the
        // same write set so even cross-index flag/payload collisions fail.
        Span writes[10] = {{ar.hc, m * 81920}, {ar.partial, m * 20480},
                           {ar.status, 4}, {ar.scratch, vjwar6::kTiles * 4}};
        for (unsigned j = 0; j < 3; ++j) {
            if (!plane(ar.peer_flag[j], flags) || !plane(ar.peer_rx[j], rx_bytes, 16) ||
                ar.peer_flag[j] != args[0].ar.peer_flag[j] || ar.peer_rx[j] != args[0].ar.peer_rx[j]) return false;
            writes[4 + j] = {ar.peer_flag[j], flags};
            writes[7 + j] = {ar.peer_rx[j], rx_bytes};
        }
        const Span reads[] = {
            pitched(a.x, m, a.x_tok_bytes, a.cols / 2), pitched(a.xs, m, a.xs_tok_bytes, a.cols / 4),
            {a.w_a, 5120ull * a.cols / 2}, {a.ws_a, 5120ull * a.cols / 16},
            {ar.post, m * 16}, {ar.comb, m * 64}};
        return plane(a.w_a, 5120ull * a.cols / 2, 16) && plane(a.ws_a, 5120ull * a.cols / 16, 2) &&
               plane(a.x, a.cols / 2, 16, m, a.x_tok_bytes) && plane(a.xs, a.cols / 4, 4, m, a.xs_tok_bytes) &&
               plane(a.y_a, 20480, 16, m, a.y_a_tok_bytes) && separate_planes(writes, reads);
    };
    static_assert(sizeof(args[0]) <= sizeof(Dispatch::kernarg));
    std::vector<size_t> remap(n + 1);
    size_t dst = 0;
    for (size_t i = 0; i < n; ++i, ++dst) {
        remap[i] = dst;
        const bool fuse = dst && i + 1 < n && !split[i + 1] &&
                          valid(0, i, dst) && valid(1, i, dst) && valid(2, i, dst);
        if (fuse) remap[++i] = dst;
        for (unsigned r = 0; r < 3; ++r) {
            auto& out = ds[r][dst];
            if (dst != i) out = ds[r][i];
            if (!fuse) continue;
            out.kernel_object = lookup(ranks[r], kPostSymbol);
            out.wg_x = vjwar6::kThreads;
            out.grid_x = vjwar6::kTiles * out.wg_x;
            out.kernarg_bytes = sizeof(args[r]);
            std::memcpy(out.kernarg, &args[r], sizeof(args[r]));
        }
    }
    remap[n] = dst;
    for (unsigned r = 0; r < 3; ++r) {
        ds[r].resize(dst);
        for (auto& c : cuts[r]) if (c <= n) c = remap[c];
        for (auto& p : patches[r]) {
            if (p.packet < n) p.packet = remap[p.packet];
            if (p.kind == Patch::Coprune && p.down_packet < n) p.down_packet = remap[p.down_packet];
        }
    }
    return n - dst;
}
} // namespace vjtm
