// SPDX-License-Identifier: AGPL-3.0-only
// CPU packet capture: constructed 40-layer plan, not a checkpoint replay.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_prefill_trunk.hpp"
#include "core/vj_preflight_guards.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)
namespace vegajet::vmengine {
namespace {
constexpr uint32_t M = 256, D = 5120;
constexpr uint64_t V = 0x10000000, B = 0x100000000ull, W = 0x300000000ull;
constexpr uint64_t hc = V, pre = V + 0x20000, post = pre + 16, comb = pre + 32, prev = pre + 96;
constexpr uint64_t x = V + 0x30000, xs = x + D, qa = V + 0x40000, kv = qa + 8192, qn = qa + 16384, kvn = qn + 8192,
                   qq = qn + 16384, qs = qq + 1024;
constexpr uint64_t qh = V + 0x50000, ob = V + 0x60000, oa = V + 0x70000, mo = V + 0x80000, fr = V + 0x90000,
                   fo = V + 0xa0000;
constexpr uint64_t lg = V + 0xb0000, ids = lg + 2048, wt = ids + 24, fp = wt + 24, fc = fp + 16, fn = fc + 64,
                   cmp = V + 0xc0000;
constexpr uint64_t rx(unsigned t) {
    return W + 0x10000000ull * (t + 1);
}
struct Capture : MockBackend {
    Capture() : MockBackend(3, 8ull << 30, [](const auto&) { return 0; }) {}
    static constexpr uint64_t general_router = 51;
    unsigned router_mode = 0;
    std::array<unsigned, 3> count{}, ar{}, last{}, selectors{};
    std::map<std::string, uint64_t> names;
    std::map<uint64_t, unsigned> hist;
    std::map<std::pair<unsigned, uint64_t>, vmar::ArTileDesc> ads;
    bool missing = false;
    bool kernel(uint32_t t, const std::string& n, uint64_t* k, std::string*) override {
        if (missing && t == 2 && n == vjds41verifyattn::kCsaAttnMSymbol) return false;
        *k = names.emplace(n, names.size() + 1000).first->second;
        return true;
    }
    bool upload(uint32_t t, uint64_t va, const void* src, size_t n, std::string*) override {
        if (n == sizeof(vmar::ArTileDesc)) std::memcpy(&ads[{t, va}], src, n);
        return va != 0;
    }
    bool download(uint32_t, void* p, uint64_t va, size_t n, std::string*) override {
        std::memset(p, 0, n);
        if (va == B + (ids - V) * M)
            for (size_t i = 0; i < n / 4; i++)
                static_cast<int*>(p)[i] = int(i % 136);
        if (va == B + (wt - V) * M)
            for (size_t i = 0; i < n / 4; i++)
                static_cast<float*>(p)[i] = 0.25f;
        return va != 0;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_batch_dispatches(uint32_t t, const std::vector<BatchDispatch>& ds, std::string*) override {
        CHECK(ds.size() <= preflight_guards::kAqlChunkCapPackets);
        for (auto& d : ds) {
            ++count[t];
            if (!t) ++hist[d.kernel_object];
            CHECK(d.barrier && d.grid_x && d.grid_y && d.grid_z && d.grid_x % d.wg_x == 0);
            if (d.kernel_object == general_router) {
                ++selectors[t];
                CHECK(d.kernarg_bytes == 76);
                uint32_t tokens, shape;
                std::memcpy(&tokens, d.kernarg + 40, 4);
                std::memcpy(&shape, d.kernarg + 44, 4);
                CHECK(tokens == (router_mode == 2 ? 1u : M));
                CHECK(shape == (router_mode == 3 ? (384u << 16) | 136u : 136u));
                CHECK(d.wg_x == 192 && d.wg_y == 1 && d.wg_z == 1);
                CHECK(d.grid_x == tokens * 192 && d.grid_y == 1 && d.grid_z == 1);
            }
            if (d.bar0_collective) {
                ++ar[t];
                CHECK(d.system_collective && d.bar0_epoch > last[t] && d.bar0_tiles <= 64);
                last[t] = d.bar0_epoch;
                if (d.kernel_object == 42) {
                    const auto& a = ads.at({t, d.bar0_va});
                    CHECK(a.epoch == last[t] && a.rows == D * M && a.partial == a.out &&
                          a.reserved[0] == vmar::kArFlagFp16Wire);
                    CHECK(a.partial == B + ((d.bar0_va == W + 0x80000 ? fo : mo) - V) * M);
                }
            }
            if (d.kernel_object == names[vjidx::symbols[vjidx::Score]]) {
                vjidx::Args a{};
                CHECK(d.kernarg_bytes == sizeof a);
                std::memcpy(&a, d.kernarg, sizeof a);
                CHECK(d.grid_x == 256u * std::max(1u, a.visible(d.grid_y - 1)));
                CHECK(d.grid_y == ds41pf::score_rows && a.base[3] == B + 0x100000 * M && a.stride[3] == 4096);
                CHECK(a.base[0] == B + (cmp + 16384 - V) * M + uint64_t(a.pos0 - 127) * 8192);
            }
            if (d.kernel_object == names[vjidx::symbols[vjidx::Select]]) {
                vjidx::Args a{};
                std::memcpy(&a, d.kernarg, sizeof a);
                CHECK(d.grid_y == ds41pf::score_rows && a.base[0] == B + 0x100000 * M && a.stride[0] == 4096);
                CHECK(a.base[1] == W + 0xa000000 + uint64_t(a.pos0 - 127) * 2048);
                CHECK(a.base[2] == W + 0xb000000 + uint64_t(a.pos0 - 127) * 1024);
            }
            if (d.kernel_object == names[vjds41verifyattn::kCsaAttnMSymbol]) {
                vjds41verifyattn::CsaAttnMArgs a{};
                std::memcpy(&a, d.kernarg, sizeof a);
                CHECK(d.grid_z == 128 && a.undo == W + 0x100000 && a.csa.pos >= 127);
                CHECK(a.csa.qh == B + (qh - V) * M + uint64_t(a.csa.pos - 127) * a.q_stride);
            }
        }
        return true;
    }
};
} // namespace
struct Ds41PrefillSafetyTest {
    // 0 = padded DPP, 1 = compact R3/K6, 2/3 = undersized scratch / padded R3/K6.
    static void run(bool wide, bool missing = false, bool chain = false, int router = 0, unsigned layers = 40) {
        using namespace vmds41;
        using namespace vjds41spec;
        ::setenv("VJ_DS41_BATCH_TRUNK", wide ? "1" : "0", 1);
        VmEngine e;
        auto be = std::make_shared<Capture>();
        e.be_ = be;
        be->missing = missing;
        be->router_mode = router;
        char tmp[] = "trunk-XXXXXX";
        e.emb_fd_ = ::mkstemp(tmp);
        CHECK(e.emb_fd_ >= 0);
        ::unlink(tmp);
        float z = 0;
        CHECK(::write(e.emb_fd_, &z, 4) == 4);
        e.emb_cols_ = 1;
        e.emb_rows_ = 1;
        e.emb_rb_ = 4;
        e.emb_type_ = 0;
        Replica r;
        r.ranks = {0, 1, 2};
        r.st.resize(3);
        for (unsigned t = 0; t < 3; t++) {
            auto& s = r.st[t];
            s.ds41_prefill = true;
            if (layers == 39) {
                s.ds41_verify = true;
                s.dspark_ids.push_back(W);
            }
            s.io = W + 512;
            s.batch_M = M;
            s.values = V;
            s.wide_row_bytes = 0x100000;
            s.wide_score_bytes = 4096;
            s.values_bytes = s.wide_row_bytes + s.wide_score_bytes;
            s.batch_values = B;
            s.rx = rx(t);
            s.flag = s.rx + 0x2000000;
            s.rx_bytes = 16u << 20;
            s.batch_ar_va = W + 0x90000;
            s.batch_k.batch_ar = 42;
            s.batch_k.gemm_q4 = 43;
            s.batch_k.gemm_w4a8_lds = 44;
            s.batch_k.quant_batch = 45;
            s.ds41_moe_act_va = W + 0x100000;
            s.ds41_moe_act_bytes = 48u << 20;
            s.ds41_moe_ar_va = W + 0x80000;
            s.ds41_moe_prep_va = W + 0x4000000;
            s.ds41_moe_csr_va = W + 0x5000000;
            s.ds41_moe_csr_bytes = 4u << 20;
            s.ds41_moe_dim = s.ds41_moe_drows = D;
            s.ds41_moe_inter = 768;
            s.ds41_moe_top_k = 7;
            s.ds41_moe_routed_k = 6;
            s.ds41_moe_experts = 136;
            s.ds41_moe_limit = 10;
            s.fast_desc_va = W + 0x6000000;
            s.fast_desc_bytes = 65536;
            for (const char* n : {"vj_prefill_moe_q3_prep", "vj_prefill_moe_q3_gu4", "vj_prefill_moe_q3_gu8",
                                  "vj_prefill_moe_q3_dn4", "vj_prefill_moe_q3_dn8", "vj_prefill_moe_q3_dns4",
                                  "vj_prefill_moe_q3_dns8", "vj_prefill_moe_q3_combine"})
                s.fast_kernels.push_back({n, 50});
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            const uint32_t heads = t == 1 ? 16 : 24, cols = heads / 8 * 1024;
            for (int L = 0; L < 40; L++) {
                const auto add = [&](const char* tag, const char* symbol, const auto& a,
                                     std::vector<std::pair<uint64_t, uint64_t>> spans,
                                     bool collective = false) -> RankState::StandaloneDispatch& {
                    auto& d = s.standalone.emplace_back();
                    d.launch = s.standalone.size() - 1;
                    d.layer = L;
                    d.symbol = symbol;
                    d.value_spans = std::move(spans);
                    d.kernel_object = 2;
                    d.grid_x = d.wg_x = 256;
                    d.kernarg_bytes = sizeof a;
                    auto p = reinterpret_cast<const uint8_t*>(&a);
                    s.standalone_args->emplace_back(p, p + sizeof a);
                    if (!t) {
                        auto& l = e.plan_.launches.emplace_back();
                        l.tag = tag;
                        l.layer = L;
                        l.kernel = vmplan::Kernel::Ds41Aux;
                        l.ops = {collective ? vm::ArTile : vm::ConvertF32ToF16};
                        if (l.tag == kTagK7Gu) l.attrs["fuse_q"] = 1;
                        if (l.tag == kTagK7Down) l.attrs["k7_hc_post"] = 1;
                    }
                    if (collective) {
                        auto& a = s.ar_host.emplace_back();
                        a.n = 3;
                        a.me = t;
                        a.rows = D;
                        a.tile_rows = 256;
                        a.rx = s.rx;
                        a.flag = s.flag;
                        for (unsigned u = 0; u < 3; u++) {
                            a.peer_rx[u] = rx(u);
                            a.peer_flag[u] = rx(u) + 0x2000000;
                        }
                        d.bar0_ar_tiles = 20;
                        d.bar0_va = W + 1024;
                        d.bar0_epoch_off = 236;
                        s.ar_epoch_mirror_host.emplace_back(d.launch, 236);
                    }
                    return d;
                };
                // These scalar-only taps must not be dispatched even inside a live layer.
                if (layers == 39 && L >= 37) add("mtp_main_tap", "unused_tap", uint32_t{0}, {});
                vjhcv2::VjDs41HcPreV2Args hp{hc, W,  W, W, prev, W, pre, post, comb, 0,     0,
                                             x,  xs, 0, W, W,    1, D,   20,   4,    1e-6f, 1e-20f};
                add(kTagHcPreFused, kHcPreV2Symbol, hp,
                    {{hc, 16 * D}, {prev, 16}, {pre, 16}, {post, 16}, {comb, 64}, {x, D}, {xs, D / 8}});
                vjds41trunk_b::TrunkGemvDualArgs dual{W, W, W, W, x, xs, qa, kv, 2048, 512, D, 256, 64, 2, 0};
                add(kTagTrunkGemvDual, "dual", dual, {{x, D}, {xs, D / 8}, {qa, 8192}, {kv, 2048}});
                RmsQuantPairArgs pair{{qa, W, qn, qq, qs, 2048, 0, 1e-20f, 0, 0},
                                      {kv, W, kvn, 0, 0, 512, 2, 1e-20f, 0, 0}};
                add(kTagRmsQuantPair, "rms", pair,
                    {{qa, 8192}, {kv, 2048}, {qn, 8192}, {kvn, 2048}, {qq, 1024}, {qs, 512}});
                struct Trunk {
                    ds41pf::Gemm g;
                    uint64_t pad;
                };
                if (!chain) {
                    add(kTagTrunkGemv, "qb", Trunk{{W, W, qq, qs, qh, heads * 512, 2048, 0, 0}, 0},
                        {{qq, 1024}, {qs, 512}, {qh, heads * 2048}});
                } else {
                    struct Pool {
                        uint64_t x, g, w, p, y;
                        uint32_t pos, ratio, dim;
                        float eps;
                    };
                    auto& pool = add(kTagCsaPool, "vj_ds41_pool",
                                     Pool{cmp + 2048, cmp + 4096, W, W + 0x10000, cmp, 0, 2, 512, 1e-20f},
                                     {{cmp + 2048, 2048}, {cmp + 4096, 2048}, {cmp, 2048}});
                    s.pos_patches.push_back({pool.launch, 40, 0, 1});
                }
                RopeRingFusedArgs rr{};
                rr.ring_dst = W + 0x7000000;
                rr.m = 1;
                rr.D = 512;
                rr.ring_slots = 128;
                rr.fmt = 1;
                rr.ring_task = 1;
                rr.rope.n = 2;
                auto& q = rr.rope;
                q.x[0] = qh;
                q.x[1] = kvn;
                q.rows[0] = heads;
                q.rows[1] = 1;
                q.dim[0] = q.dim[1] = 512;
                q.sign[0] = q.sign[1] = 1;
                q.table[0] = q.table[1] = W;
                if (chain) {
                    q.n = 1;
                    q.x[0] = kvn;
                    q.rows[0] = 1;
                    rr.ring_task = 0;
                    auto& ca =
                        add(kTagAttnChain, "vj_ds41_attn_chain", AttnChainArgs{W, W, qq, qs, qh, heads * 512, 2048, rr},
                            {{qq, 1024}, {qs, 512}, {qh, heads * 2048}, {kvn, 2048}});
                    for (unsigned o : {168u, 240u})
                        s.pos_patches.push_back({ca.launch, o});
                } else {
                    auto& rope =
                        add(kTagCsaRopeRingFused, "vj_ds41_rope_ring_fused", rr, {{qh, heads * 2048}, {kvn, 2048}});
                    rope.grid_x = (heads / 8 + 1) * 256;
                    for (unsigned o : {120u, 124u, 192u})
                        s.pos_patches.push_back({rope.launch, o});
                }
                struct Fp4 {
                    uint64_t x, y;
                    uint32_t n, d, mode, stride;
                };
                auto& f =
                    add(kTagCsaFp4, "vj_ds41_fp4_row_fast", Fp4{cmp, W + 0x8000000, 1, 512, 1, 288}, {{cmp, 2048}});
                s.pos_patches.push_back({f.launch, 8, 3, 2, W + 0x8000000, 288});
                MlaLatentArgs a{};
                a.qh = qh;
                a.win = rr.ring_dst;
                a.oq = ob;
                a.heads = 64;
                a.lat = 512;
                a.rope_dim = 64;
                a.win_slots = a.window = 128;
                a.win_stride = 528;
                a.flags = kMlaFlagBf16Out | (heads << kMlaHeadsShift);
                a.sink = a.rope = a.sel = a.cmp = a.status = W;
                a.cmp_stride = 288;
                a.softmax_scale = 0.04419417f;
                if (chain) {
                    constexpr uint64_t score = V + 0x100000, iq = cmp + 16384, iw = cmp + 32768;
                    struct Score {
                        uint64_t iq, ik, iw, out;
                        uint32_t n, h, d;
                    };
                    auto& sc = add(kTagCsaScore, "vj_ds41_idx_score", Score{iq, W, iw, score, 0, 16, 128},
                                   {{iq, 8192}, {iw, 64}, {score, 4096}});
                    sc.grid_x = 1024 * 256;
                    sc.kernarg_bytes = 44;
                    s.standalone_args->back().resize(44);
                    s.pos_patches.push_back({sc.launch, 32, 1, 2});
                    struct Select {
                        uint64_t score, sel, mask;
                        uint32_t n, flags, block, top;
                    };
                    a.sel = W + 0x9000000;
                    a.cmp = W + 0x8000000;
                    a.n_sel = 512;
                    a.pad = 2;
                    s.ds41_tok_state[a.sel] = {L, 2048};
                    s.ds41_tok_state_va[a.sel] = W + 0xa000000;
                    constexpr uint64_t mask = W + 0x9100000;
                    s.ds41_tok_state[mask] = {L, 1024};
                    s.ds41_tok_state_va[mask] = W + 0xb000000;
                    auto& sel = add(kTagCsaSelect, "vj_ds41_idx_select_fast", Select{score, a.sel, mask, 0, 1, 8, 64},
                                    {{score, 4096}});
                    s.pos_patches.push_back({sel.launch, 24, 1, 2});
                }
                auto& c = add(kTagCsaAttn, kCsaUltraSymbol, a, {{qh, heads * 2048}, {ob, 65536}});
                s.pos_patches.push_back({c.launch, offsetof(MlaLatentArgs, pos)});
                vjverify::v3::WoABaseArgs wa{ob, W, oa, 1, 1024, 4096, 32768, cols, kFlagOutF32};
                add(kTagWoA, kWoAW4V2Symbol, wa, {{ob, 65536}, {oa, cols * 4}}).object = kWoAW4V2Object;
                add(kTagTrunkGemv, "wo_b", Trunk{{W, W, oa, 0, mo, D, cols, 0, 1}, 0}, {{oa, cols * 4}, {mo, D * 4}});
                HcBoundaryArgs h{};
                h.partial = mo;
                h.ar_post = post;
                h.ar_comb = comb;
                h.hc = hc;
                h.hc_fn = h.hc_scale = h.hc_base = h.norm_w = W;
                h.pre_in = pre;
                h.pre_out = fn;
                h.post_out = fp;
                h.comb_out = fc;
                h.y = fr;
                h.dim = D;
                h.nranks = 3;
                h.me = t;
                h.rx = s.rx;
                h.flag = s.flag;
                h.iters = 20;
                h.flags = 1;
                h.epoch = 1;
                add(kTagHcBoundaryFused, "vj_ds41_hc_boundary_mega", h,
                    {{mo, D * 4},
                     {post, 16},
                     {comb, 64},
                     {hc, 16 * D},
                     {pre, 16},
                     {fn, 16},
                     {fp, 16},
                     {fc, 64},
                     {fr, 4 * D}},
                    true);
                const unsigned stride = router == 1 || router == 2 ? 136 : 384;
                add(kTagRouterLogits, "vj_ds41_router_logits", RouterLogitsArgs{fr, W, lg, W, D, 136, 1, 0},
                    {{fr, 4 * D}, {lg, stride * 4}})
                    .grid_x = 240 * 256;
                struct Router {
                    uint64_t x, b, i, w;
                    int m, k;
                    float temp, scale;
                };
                if (!router) {
                    auto& top = add(kTagRouter, "vj_ds41_router_top6_136_kernel", Router{lg, W, ids, wt, 1, 6, 1, 1.5f},
                                    {{lg, 384 * 4}, {ids, 24}, {wt, 24}});
                    top.grid_x = top.wg_x = 64;
                } else {
                    struct General {
                        uint64_t x, b, i, w, keff;
                        int n, experts, k, stride;
                        float temp, scale, p;
                        int min_k, renorm;
                    };
                    const uint64_t keff = W + 0x20000;
                    s.ds41_keff_scratch[L] = {keff, router == 2 && t == 2 ? 256u : M * 4};
                    auto& top = add(kTagRouter, "vj_router_sqrtsf_topp_r3k6",
                                    General{lg, W, ids, wt, keff, 1, 136, 6, 6, 1, 1.5f, 0, 1, 0},
                                    {{lg, stride * 4}, {ids, 24}, {wt, 24}});
                    top.kernel_object = Capture::general_router;
                    top.grid_x = top.wg_x = 192; // R3K6: three waves per token.
                    top.kernarg_bytes = 76;
                    s.standalone_args->back().resize(76);
                }
                s.ds41_router_ids_va[L] = ids;
                s.ds41_router_wt_va[L] = wt;
                s.ds41_fr_va[L] = fr;
                s.ds41_fo_va[L] = fo;
                for (auto role : {"gate_exps", "up_exps", "down_exps", "gate_shexp", "up_shexp", "down_shexp"}) {
                    auto& w = s.weights.emplace_back();
                    w.name = "blk." + std::to_string(L) + ".ffn_" + role + ".weight";
                    w.experts = 136;
                    w.row_il_va = W;
                }
                add(kTagK7Gu, "gu", K7GuArgs{}, {});
                K7DownArgs kd{};
                kd.ar.rows = D;
                kd.ar.out = fo;
                kd.post = fp;
                kd.comb = fc;
                kd.hc = hc;
                add(kTagK7Down, "down", kd, {{fo, D * 4}, {fp, 16}, {fc, 64}, {hc, 16 * D}}, true);
            }
        }
        int32_t tok[M]{};
        std::string why;
        if (!e.prefill_chunk(r, tok, 127, M, &why, nullptr, false, false, 0, nullptr, layers)) {
            std::fprintf(stderr, "%s\n", why.c_str());
            CHECK(false);
        }
        std::printf("wide=%d missing_rank2=%d router=%d dispatches/rank=%u AR/rank=%u\n",
                    wide, missing, router, be->count[0], be->ar[0]);
        if (wide) {
            CHECK(be->hist[44] == 2 * layers && be->hist[43] == 2 * layers && be->hist[45] == layers);
            CHECK(be->hist[be->names[vjds41verifyattn::kCsaAttnMSymbol]] == (missing ? 0u : 2 * layers));
        }
        if (wide && chain) CHECK(be->hist[be->names["vj_ds41_idx_select_fast_m"]] == M / ds41pf::score_rows * layers);
        for (unsigned t = 0; t < 3; t++) {
            CHECK(be->ar[t] == layers * (wide ? 2 : 257));
            const unsigned expected = chain ? (wide ? 27 + 2 * (M / ds41pf::score_rows) : 3336) : wide ? (missing ? 788 : 26) : 2569;
            if (router) CHECK(be->selectors[t] == layers * (router == 2 ? M : 1u));
            CHECK(be->count[t] == layers * (expected + (router == 2 ? M - 1 : 0)));
        }
    }
};
} // namespace vegajet::vmengine
int main() {
    using vegajet::vmengine::Ds41PrefillSafetyTest;
    Ds41PrefillSafetyTest::run(false);
    Ds41PrefillSafetyTest::run(true);
    // Early CED chunk: no decoder packets or collectives on any rank.
    Ds41PrefillSafetyTest::run(true, false, false, 0, 21);
    Ds41PrefillSafetyTest::run(true, false, false, 0, 39); // DSpark loaded; no tap packets
    Ds41PrefillSafetyTest::run(true, true);
    Ds41PrefillSafetyTest::run(false, false, true);
    Ds41PrefillSafetyTest::run(true, false, true);
    for (int mode : {1, 2, 3})
        Ds41PrefillSafetyTest::run(true, false, false, mode);
}
