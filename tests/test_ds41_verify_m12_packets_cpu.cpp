// SPDX-License-Identifier: AGPL-3.0-only
// No device: numerical replay, plus a 40-layer pack-backed TP3 packet capture.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_idx.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/ds41_verify_tree.hpp"
#include "core/ds41_verify_collapse.hpp"
#include "core/ds41_verify_wob_ar_v6.hpp"
#include "core/ds41_verify_mega_fuse.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include "ops/kernels/vj_ds41_engram_math.hpp"
#include "ops/kernels/vj_ds41_engram_batch_gather.hpp"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "ops/kernels/vj_router_math.h"
#define VJ_VERIFY_M12
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include "ops/kernels/vj_ds41_verify_macro.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#undef VJ_VERIFY_M12
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <set>

namespace {
using F = std::vector<float>;
std::mt19937 rng(4901);
template<class T> uint64_t va(T* p) { return reinterpret_cast<uintptr_t>(p); }
template<class T> void exact(const std::vector<T>& a, const std::vector<T>& b) {
    VJ_CHECK(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}
void fill(F& v) { for (float& x : v) x = (int(rng() % 2049) - 1024) / 1024.f; }

void router(unsigned M) {
    constexpr unsigned D = 5120, E = 136, S = 384;
    F x(M*D), bias(E), lg(M*S, -9), ref(lg), weights(6*M), wr(weights);
    std::vector<int> ids(6*M), ir(ids), ke(M, -1);
    std::vector<uint16_t> w(E*D);
    for (auto& h : w) h = (rng() & 0x807f) | 0x3c00;
    fill(x); fill(bias);
    std::fill_n(x.end()-D, D, 0.f);
    std::fill_n(bias.begin(), 9, 1.f); // tied last row, lower IDs win
    unsigned count = 0;
    vjds41verifyonepass::Args a{va(x.data()), va(w.data()), va(lg.data()), va(bias.data()), va(ids.data()),
        va(weights.data()), va(ke.data()), va(&count), M, E, D, S, 6, 0, 1.f, 1.5f};
    VJ_CHECK(vj_ds41_verify_router_onepass_cpu_run(a) && !count);
    for (unsigned m = 0; m < M; ++m) {
        vjds41spec::RouterLogitsArgs q{va(&x[m*D]), a.w, va(&ref[m*S]), 0, D, E, 1, 0};
        VJ_CHECK(vj_ds41_router_logits_cpu_run(q, 240, &ref[m*S]));
        const int n = vj_router_wave_host<3,6>(&ref[m*S], bias.data(), E, 6, 1.f, 1.5f, 0, 1, 0, &ir[m*6], &wr[m*6]);
        VJ_CHECK(n == 6 && ke[m] == n);
    }
    exact(lg, ref); exact(ids, ir); exact(weights, wr);
    ids.back() ^= 1;
    VJ_CHECK(ids != ir);
}

// Same stream arithmetic; compare independent M=1 row launches with reverse WG order.
void engram(unsigned M) {
    constexpr unsigned D = 5120;
    F x(M*4*D), kv(M*5*D), q(4*D);
    fill(x); fill(kv); fill(q);
    auto ref = x;
    const auto stream = [&](float* h, const float* k, const float* v, const float* w) {
        float a[3][256]{};
        for (unsigned i = 0; i < D; ++i) {
            unsigned t = i % 256;
            a[0][t] = fmaf(h[i], h[i], a[0][t]);
            a[1][t] = fmaf(k[i], k[i], a[1][t]);
            a[2][t] = fmaf(h[i]*w[i], k[i], a[2][t]);
        }
        for (auto& s : a) {
            for (unsigned j = 32; j; j /= 2)
                for (unsigned t = 0; t < 256; t += 64)
                    for (unsigned l = 0; l < j; ++l) s[t+l] += s[t+l+j];
            for (unsigned t = 64; t < 256; t += 64) s[0] += s[t];
        }
        float gate = vj_ds41::engram_gate(vj_ds41::engram_dot(a[2][0], a[0][0], a[1][0], D, 1e-20f));
        for (unsigned i = 0; i < D; ++i) h[i] = vj_ds41::engram_delta(h[i], gate, v[i]);
    };
    for (unsigned m = 0; m < M; ++m)
        for (unsigned c = 0; c < 4; ++c)
            stream(&ref[(4*m+c)*D], &kv[(5*m+c)*D], &kv[(5*m+4)*D], &q[c*D]);
    for (unsigned g = 4*M; g--;) {
        unsigned token = g >> 2, c = g & 3;
        stream(&x[g*D], &kv[(token*5+c)*D], &kv[(token*5+4)*D], &q[c*D]);
    }
    exact(x, ref);
}

void indexer(unsigned M, unsigned ratio, unsigned start) {
    constexpr unsigned D = 512, H = 4, K = 128;
    const unsigned N = (start + M) / ratio + 2;
    F x(M*D), gate(M*D), norm(D), pool(ratio*2*D), keys(N*K), iw(M*H);
    for (auto* v : {&x, &gate, &norm, &pool, &keys, &iw}) fill(*v);
    F lat(M*D,-7), q(M*D), score(M*N,-9), undo(M*2*D,-1);
    std::vector<uint8_t> cmp(N*288,0xa5), mask(M*N);
    std::vector<int> sel(M*512);
    auto rp = pool, rl = lat, rq = q, rs = score, ru = undo;
    auto rc = cmp, rm = mask;
    auto ri = sel;
    std::vector<F> prefix{rp};
    for (unsigned m = 0; m < M; ++m) {
        unsigned pos = start+m, n = (pos+1)/ratio;
        if (ratio > 1 && pos >= ratio) std::copy_n(&rp[(pos%ratio)*2*D], 2*D, &ru[m*2*D]);
        vj_ds41_cpu_pool(&x[m*D], &gate[m*D], norm.data(), rp.data(), &rl[m*D], pos, ratio, D, 1e-20f);
        prefix.push_back(rp);
        vj_ds41_cpu_fp4_row(&rl[m*D], &rc[(pos/ratio)*288], 1, D, 1, 288);
        vj_ds41_cpu_fp4_row(&x[m*D], &rq[m*D], H, K, 0, 0);
        vj_ds41_cpu_idx_score(&rq[m*D], keys.data(), &iw[m*H], &rs[m*N], n, H, K);
        vj_ds41_cpu_idx_select(&rs[m*N], &ri[m*512], &rm[m*N], n, 1, 8, 32);
    }
    // Feed the production packer one scalar pointer image per token, just as the engine probes at pos=0.
    const auto pack = [&](vjidx::Op op, vjidx::Args src, unsigned div, unsigned append = 0) {
        vjidx::Args dst{};
        unsigned gy = 0;
        const auto probe = [&](unsigned m, unsigned, uint64_t* ptr, unsigned n, uint32_t* params) {
            for (unsigned i = 0; i < n; ++i) ptr[i] = src.row(i,m);
            std::copy_n(src.param, 4, params);
            return true;
        };
        VJ_CHECK(vjidx::pack(op, M, start, div, append, probe, dst, gy));
        VJ_CHECK(gy == (op == vjidx::Pool && ratio > 1 ? 1u : M));
        VJ_CHECK(!vjidx::pack(op, 13, start, div, append, probe, dst, gy));
        return dst;
    };
    auto p = pack(vjidx::Pool, {{va(x.data()),va(gate.data()),va(norm.data()),va(pool.data()),va(lat.data())},
                                 {4*D,4*D,0,0,4*D},{0,ratio,D},0,0}, 1);
    vjidx::PoolArgs state{p, ratio > 1 ? va(undo.data()) : 0};
    auto f = pack(vjidx::Fp4, {{va(x.data()),va(q.data())},{4*D,4*D},{H,K},0,0}, 0);
    auto c = pack(vjidx::Fp4, {{va(lat.data()),va(cmp.data())},{4*D,0},{1,D,1,288},0,0}, ratio, 288);
    auto s = pack(vjidx::Score, {{va(q.data()),va(keys.data()),va(iw.data()),va(score.data())},
                                 {4*D,0,4*H,4*N},{0,H,K},0,0}, ratio);
    auto t = pack(vjidx::Select, {{va(score.data()),va(sel.data()),va(mask.data())},{4*N,2048,N},{0,1,8,32},0,0}, ratio);
    const auto row = [](const vjidx::Args& a, unsigned i, unsigned m) { return reinterpret_cast<float*>(a.row(i,m)); };
    for (unsigned m = 0; m < p.param[0]; ++m) {
        if (state.undo && p.pos0+m >= ratio)
            std::memcpy(reinterpret_cast<void*>(state.saved(m)), reinterpret_cast<void*>(state.live(m)), 8*D);
        vj_ds41_cpu_pool(row(p,0,m), row(p,1,m), row(p,2,m), row(p,3,m), row(p,4,m), p.pos0+m, p.param[1], D, 1e-20f);
    }
    for (unsigned m = M; m--;) {
        if (c.publish(m,M)) vj_ds41_cpu_fp4_row_fast(row(c,0,m), reinterpret_cast<void*>(c.destination(m)), 1,D,1,288);
        vj_ds41_cpu_fp4_row_fast(row(f,0,m), reinterpret_cast<void*>(f.destination(m)), H,K,0,0);
        vj_ds41_cpu_idx_score(row(s,0,m),row(s,1,m),row(s,2,m),row(s,3,m),s.visible(m),H,K);
        vj_ds41_cpu_idx_select_fast(row(t,0,m),reinterpret_cast<int*>(t.row(1,m)),
            reinterpret_cast<uint8_t*>(t.row(2,m)), t.visible(m),1,8,32);
    }
    exact(pool,rp); exact(undo,ru); exact(lat,rl); exact(cmp,rc); exact(q,rq);
    exact(score,rs); exact(sel,ri); exact(mask,rm);
    if (state.undo && start >= ratio) for (unsigned m = M; m--;) {
        std::memcpy(reinterpret_cast<void*>(state.live(m)), reinterpret_cast<void*>(state.saved(m)), 8*D);
        exact(pool, prefix[m]);
    }
}
} // namespace

namespace vegajet::vmengine {
using Histogram = std::map<std::string, unsigned>;
struct Capture final : MockBackend {
    Capture() : MockBackend(3, 305ull * (1ull << 30) / 10, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32);
        *flag = *rx + bytes;
        return true;
    }
    bool download(uint32_t, void* dst, uint64_t, size_t bytes, std::string*) override {
        std::memset(dst, 0, bytes);
        return true;
    }
    std::map<uint64_t,kfd::LoadedKernel> kernels;
    std::vector<kfd::AqlPrebakedDispatch> last[3];
    uint64_t key[3]{};
    unsigned chunks[3]{};
    bool reuse[3]{};
    std::vector<BatchDispatch> packets[3];
    bool submit_batch_dispatches_verify_chunk_profiled(uint32_t rank, const std::vector<BatchDispatch>& ds,
            uint64_t chunk_key, std::vector<VerifyAqlReport>&, double&, std::string* why) override {
        return submit_batch_dispatches_verify_chunk(rank, ds, chunk_key, why);
    }
    bool submit_batch_dispatches_verify_chunk(uint32_t rank, const std::vector<BatchDispatch>& ds,
                                               uint64_t chunk_key, std::string* why) override {
        if (!preflight_batch_dispatches_verify(ds, 1, why)) return false;
        VJ_CHECK(ds.size() < 2048);
        ++chunks[rank];
        std::vector<kfd::AqlPrebakedDispatch> next;
        for (const auto& d : ds) {
            auto& k = kernels[d.kernel_object];
            k.kd_gpu_va = d.kernel_object;
            next.push_back({&k,d.grid_x,d.grid_y,d.grid_z,d.wg_x,d.wg_y,d.wg_z,nullptr,
                            d.kernarg_bytes,0,d.barrier,d.system_collective});
        }
        // Real AQL signature comparison; no assumption that matching packet counts imply reuse.
        reuse[rank] = key[rank] == chunk_key && last[rank] == next;
        key[rank] = chunk_key;
        last[rank] = std::move(next);
        packets[rank].insert(packets[rank].end(), ds.begin(), ds.end());
        return true;
    }
};
struct Ds41VerifyPacketsTest {
    static void run(const std::string& pack, bool historical) {
        const bool macro = std::getenv("VJ_DS41_VERIFY_MACRO_FUSE") && !std::strcmp(std::getenv("VJ_DS41_VERIFY_MACRO_FUSE"), "1");
        // VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1: ticket-chained dense fusion is fenced; collapse stays false.
        const bool collapse = ds41hot::ds41_verify_collapse_on();
        // VJ_DS41_VERIFY_DENSE_TILE_FUSE=1: raw-FP32 quant absorbed into the dense
        // consumer (zero sync) and adjacent independent dense tiles merged.
        const bool tile_fuse = ds41hot::ds41_verify_dense_tile_fuse_on();
        // VJ_DS41_VERIFY_AR_V6=1: every layer's [W4A4 wo_b][ar_post_v5] pair becomes one fused BAR0 packet.
        const bool ar_v6 = vjwar6::env_on();
        // VJ_DS41_VERIFY_MEGA_FUSE=1: every layer's [WoA][wo_b quant] pair becomes one vj_woa_w4_verify_v3_q (M<=6).
        const bool mega = vjmega::env_on();
        // Exercise both the six-slot and the wide engine's loader/scratch paths.
        const unsigned capacity = macro && historical ? 6 : 12;
        setenv("VEGAJET_DS41_VERIFY", capacity == 6 ? "6" : "12", 1);
        setenv("VJ_DS41_VERIFY_SOL_V2", historical ? "0" : "1", 1);
        setenv("VJ_DS41_SHARD_ENGRAM_KV", historical ? "0" : "1", 1);
        apply_ds41_promoted_defaults();
        // Read after the promoted defaults: VJ_DS41_VERIFY_AR_OPT is promoted (explicit =0 still wins).
        const bool ar_opt = ds41hot::ds41_verify_ar_opt_on();
        bringup::Options bo;
        // Optional DSpark/MTP pack overlay exercise: VJ_DS41_PACK_TEST_MTP=1
        // keeps the historical baseline untouched and drives the live wide
        // plan (previously 956 dispatches) through the same packet capture.
        const char* pmtp = std::getenv("VJ_DS41_PACK_TEST_MTP");
        const bool pack_mtp = !historical && pmtp && std::strcmp(pmtp, "0");
        if (pack_mtp) ::setenv("VJ_DS41_DSPARK", "1", 1);
        bo.tp = 3; bo.layers = "all"; bo.mtp = pack_mtp ? "all" : "none";
        bringup::Result result;
        std::string err;
        const auto check = [&](bool ok) {
            if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
            VJ_CHECK(ok);
        };
        check(bringup::open_and_plan(pack, bo, &result, &err) && result.ok());
        std::vector<bringup::SourceTensor> overrides;
        check(bringup::resolve_source_overrides(result, &overrides, &err));
        auto ex = bringup::build_executor(result, overrides, &err);
        check(bool(ex));
        auto be = std::make_shared<Capture>();
        Options vo;
        vo.tp = 3; vo.dp = 1; vo.ctx = 2048; vo.max_batch_slots = 1;
        vo.upload_weights = false;
        vo.plan_override = std::make_shared<const vmplan::TokenPlan>(result.plan);
        vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1,2,3}; };
        vo.detokenize = [](int32_t) { return std::string(); };
        auto e = VmEngine::create(*ex, be, vo, &err);
        check(bool(e));
        auto& r = *e->replicas()[0];
        // Sizing skips the loader's BF16 detection. Decode ONLY the gate matrices
        // and prove the same lossless low-bit predicate before modeling that ABI.
        WeightStreamer reader;
        check(reader.open(pack, &err));
        std::set<std::string> checked;
        Histogram tags;
        for (auto& st : r.st) {
            VJ_CHECK(st.ds41_verify && st.hybrid_verify_rows == capacity);
            for (size_t i = 0; i < st.standalone.size(); ++i) {
                auto& sd = st.standalone[i];
                const auto& l = e->plan_.launches[sd.launch];
                if (&st == &r.st.front()) ++tags[l.tag + "/" + sd.symbol];
                if (sd.symbol != "vj_ds41_router_logits") continue;
                auto& bytes = st.standalone_args->at(i);
                vjds41spec::RouterLogitsArgs a;
                VJ_CHECK(bytes.size() == sizeof a);
                std::memcpy(&a, bytes.data(), sizeof a);
                auto it = std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& w){return w.va == a.w;});
                VJ_CHECK(it != st.weights.end() && it->name.find("ffn_gate_inp.weight") != std::string::npos);
                if (checked.insert(it->name).second) {
                    TensorImage image;
                    check(reader.image(it->name, ex->formats().dense, false, 0, a.rows, &image, &err));
                    VJ_CHECK(image.bytes.size() == 4ull*a.rows*a.dim);
                    for (size_t j = 0; j < image.bytes.size(); j += 4)
                        VJ_CHECK(!image.bytes[j] && !image.bytes[j+1]);
                }
                a.w_fmt = 1;
                std::memcpy(bytes.data(), &a, sizeof a);
            }
        }
        VJ_CHECK(checked.size() == 40);
        if (!historical) for (auto& [k,c] : tags) printf("plan %s %u\n",k.c_str(),c);
        std::map<uint64_t, std::string> symbols;
        for (auto& [name, ko] : be->state()[0].kernels) symbols[ko] = name;
        auto run = [&](unsigned m, unsigned pos, bool warm, bool revisit = false, bool selector = false) {
            for (auto& p : be->packets) p.clear();
            std::fill_n(be->chunks,3,0);
            Ds41VerifyPass pass{};
            pass.cp.enabled = selector;
            int32_t tokens[12]{}, preds[12]{};
            check(e->prefill_chunk(r, tokens, pos, m, &err, preds, true, false, 0, &pass));
            Histogram hist;
            for (auto& d : be->packets[0]) ++hist[symbols.at(d.kernel_object)];
            if (!warm && !revisit && pos == 106 && (m == 6 || m == 12))
                for (auto& [k,c] : hist) printf("%s M%u %s %u\n",historical ? "legacy" : "current",m,k.c_str(),c);
            const size_t total = be->packets[0].size();
            const bool batch = !historical && ds41hot::ds41_batch_engram_on();
            const unsigned gathers = historical ? 0u : (batch ? 2u : 2u*m);
            VJ_CHECK(hist["vj_ds41_engram_gather"] == (batch ? 0u : gathers));
            VJ_CHECK(hist[engram_gather::kBatchSymbol] == (batch ? 2u : 0u));
            for (const auto& d : be->packets[0]) {
                if (symbols.at(d.kernel_object) != engram_gather::kBatchSymbol) continue;
                engram_gather::BatchArgs a{};
                VJ_CHECK(d.kernarg_bytes == sizeof a && d.barrier && d.bar0_collective && d.system_collective);
                std::memcpy(&a, d.kernarg, sizeof a);
                VJ_CHECK(a.M == m && d.bar0_epoch && d.bar0_epoch == a.ar.epoch && d.bar0_tiles == 34 &&
                         d.grid_x == 34*256 && d.grid_y == 1 && d.wg_x == 256 && d.bar0_va == a.ar.out);
            }
            printf("%s pos=%u M=%u total=%zu chunks=%u mock_reuse=%d full_hit=%d\n",historical ? "legacy" : "current",
                   pos,m,total,be->chunks[0],be->reuse[0],pass.full_template_hit);
            for (unsigned t = 0; t < 3; ++t) {
                VJ_CHECK(be->packets[t].size() == total && total <= 950 && be->chunks[t] == 1);
                if (warm) VJ_CHECK(be->reuse[t]);
                VJ_CHECK(pass.full_template_hit == (warm || revisit));
            }
            if (!warm && !revisit && pos == 106 && (m == 6 || m == 12)) {
                // FFN post (write_out) delimits the layer even with Engram gathers.
                unsigned layer = 0, start = 0;
                for (auto& d : be->packets[0]) {
                    const auto& name = symbols.at(d.kernel_object);
                    if (std::getenv("VJ_DS41_PACKET_DETAIL"))
                        printf("packet %u %u %s %u %u %u %u\n",m,layer,name.c_str(),d.kernarg_bytes,d.grid_x,d.grid_y,d.grid_z);
                    ++start;
                    if (name == vjmacro::ar || name == "vj_ds41_verify_combine_v5" ||
                        name == "vj_ds41_verify_combine_v5_opt" || name == vjsol::combine ||
                        (name == "vj_ds41_verify_ar_post_m" && d.kernarg[offsetof(vjds41split::ArArgs,write_out)])) {
                        printf("layer M%u L%u %u\n", m, layer++, start);
                        start = 0;
                    }
                }
                if (!pack_mtp) VJ_CHECK(layer == 40 && start == 3u);
                printf("tail M%u %u layer=%u\n",m,start,layer);
            }
            // M = 7..12 must never use a narrow fused symbol.
            if (m > 6) VJ_CHECK(!hist[vjwar6::kSymbols[0]] && !hist[vjwar6::kSymbols[1]]);
            if (m <= 6) {
                // Promoted live layout, macro env or not: 14 packets/layer
                // [pmc_pre6][W4A8 qkv][micro_rms][chain][attn|reduce][WoA][quant][W4A4 wo_b][ar_post_v5]
                // [pmc_hc6][router][pmc_gu6][pmc_down6][combine_v5]. The legacy capture keeps Engram KV unsharded.
                // The ratio-two pool gather across the 128 cut adds a reduce/undo packet per layer; the selector replaces
                // nothing and adds one per layer. Collapse removes 2 (WoA+quant head) + 40 micro tails (-80+-40) and
                // the 6 remaining quant heads and micro-RMS tails outside the layer loop.
                const bool split = pos + m > 128;
                const bool tf = tile_fuse;
                // AR_V6 only fuses the plain (unfused-quant) W4A4 wo_b: tile-fuse's _fq wo_b is declined.
                const unsigned v6 = ar_v6 && !collapse && !tf ? 40u : 0u;
                // MEGA_FUSE needs the standalone quant packet (declined under collapse / tile-fuse).
                const unsigned mf = mega && !collapse && !tf ? 40u : 0u;
                const unsigned removed = (collapse ? 126u : (tf ? 45u : 0u)) + v6 + mf;
                VJ_CHECK(total == 601u + gathers + (pack_mtp ? 18u : 0u) +
                                 (split ? 40u : 0u) + (selector ? 40u : 0u) - removed);
                if (pack_mtp) {
                    VJ_CHECK(hist["vj_ds41_verify_main_tap"] == 3 && hist["vj_ds41_verify_rope_ring_long_m"] == 3);
                    VJ_CHECK(hist["vj_dspark_tile_norm"] == 4 && hist["vj_dspark_tile_quant"] == 4 &&
                             hist["vj_dspark_tile_q8_wave"] == 1 && hist["vj_dspark_tile_w4a8"] == 3);
                }
                VJ_CHECK(hist[vjmacro::chain] == 40 && hist[split ? vjmacro::reduce : vjmacro::attn] == 40);
                const unsigned attn_ar = 40u - v6;
                if (ar_opt) {
                    VJ_CHECK(hist["vj_ds41_verify_ar_post_v5_opt"] == attn_ar &&
                             hist["vj_ds41_verify_combine_v5_opt"] == 40);
                    VJ_CHECK(!hist["vj_ds41_verify_ar_post_v5"] && !hist["vj_ds41_verify_combine_v5"]);
                } else {
                    VJ_CHECK(hist["vj_ds41_verify_ar_post_v5"] == attn_ar && hist["vj_ds41_verify_combine_v5"] == 40);
                    VJ_CHECK(!hist["vj_ds41_verify_ar_post_v5_opt"] && !hist["vj_ds41_verify_combine_v5_opt"]);
                }
                VJ_CHECK(hist[vjwar6::symbol(m)] == v6 && !hist[vjwar6::symbol(m <= 4 ? 6 : 4)]);
                if (v6) {
                    // Every fused packet: 40 x 1024, {ArArgs, DualArgs}, the AR packet's collective metadata,
                    // launch predicate true, epoch patched in place; epochs stay strictly increasing.
                    uint32_t last_epoch = 0, fused = 0;
                    for (const auto& d : be->packets[0]) {
                        if (!d.bar0_collective || d.bar0_epoch_stream) continue;
                        VJ_CHECK(d.bar0_epoch > last_epoch);
                        last_epoch = d.bar0_epoch;
                        if (symbols.at(d.kernel_object) != vjwar6::symbol(m)) continue;
                        ++fused;
                        vjwar6::Args a{};
                        VJ_CHECK(d.kernarg_bytes == sizeof a && d.grid_x == 40u * 1024u && d.wg_x == 1024u &&
                                 d.grid_y == 1u && d.barrier && d.system_collective && d.bar0_tiles == 40u);
                        std::memcpy(&a, d.kernarg, sizeof a);
                        VJ_CHECK(vjwar6::supported(a, m <= 4 ? 4u : 6u) && vjwar6::disjoint(a));
                        VJ_CHECK(a.ar.epoch == d.bar0_epoch && a.ar.M == m && !a.ar.write_out && a.ar.hc &&
                                 a.d.y_a == a.ar.partial && d.bar0_va == a.ar.partial);
                    }
                    VJ_CHECK(fused == 40u);
                }
                VJ_CHECK(!hist["vj_verify_down_v5_combine"]);
                const char* w = m <= 4 ? "m4" : "m6";
                const auto sym = [&](const char* f, bool fx) {
                    return std::string("vj_verify_dense_v5_") + w + "_" + f + (fx ? "_fx" : "");
                };
                if (collapse) {
                    VJ_CHECK(!hist[vjsol::prep] && !hist[vjmicro::kRmsSymbol] && !hist[vjverify::v3::kWoASymbol]);
                    VJ_CHECK(!hist[sym("w4a4", false)] && hist[sym("w4a4", true)] == 40);
                    VJ_CHECK(!hist[sym("w4a8", false)] && hist[sym("w4a8", true)] == 41);
                    VJ_CHECK(hist[sym("q8", false)] == 7 && hist[sym("q8", true)] == 5);
                } else if (tf) {
                    VJ_CHECK(!hist[vjsol::prep]);
                    VJ_CHECK(hist[vjmicro::kRmsSymbol] == 44 && hist[vjverify::v3::kWoASymbol] == 40);
                    VJ_CHECK(hist[sym("w4a4", false)] == 0 && hist[sym("w4a4_fq", false)] == 40);
                    VJ_CHECK(hist[sym("w4a8", false)] == 40 && hist[sym("w4a8_fq", false)] == 1);
                    // L2/L8/L14 each have two independent Q8 tiles merged into one launch.
                    VJ_CHECK(hist[sym("q8", false)] == 8 && hist[sym("q8_fq", false)] == 1);
                } else {
                    VJ_CHECK(hist[vjsol::prep] == 42u - mf && hist[vjmicro::kRmsSymbol] == 44 &&
                             hist[vjverify::v3::kWoASymbol] == 40u - mf && hist[vjmega::kSymbol] == mf);
                    if (mf) {
                        // Every fused packet: launch predicate true, 32 rows x 512 threads, its quant output
                        // relocated past the wo_a Q8 input, and the very next packet (wo_b W4A4 dense or
                        // wob_ar_v6) reads exactly that relocated q / scale.
                        unsigned fused = 0;
                        const auto& pk = be->packets[0];
                        for (size_t i = 0; i < pk.size(); ++i) {
                            if (symbols.at(pk[i].kernel_object) != vjmega::kSymbol) continue;
                            ++fused;
                            vjmega::Args a{};
                            VJ_CHECK(pk[i].kernarg_bytes == sizeof a && pk[i].wg_x == vjmega::kThreads && pk[i].barrier);
                            std::memcpy(&a, pk[i].kernarg, sizeof a);
                            VJ_CHECK(vjmega::supported(a, pk[i].grid_y) &&
                                     pk[i].grid_x == vjmega::grid_x(a) * vjmega::kThreads && a.woa.base.m == m);
                            VJ_CHECK(a.q.q >= a.woa.scratch + vjmega::woa_x_bytes(a.woa, pk[i].grid_y) &&
                                     a.q.format == vjdensev3::kW4A4);
                            VJ_CHECK(i + 1 < pk.size() && pk[i + 1].barrier);
                            const auto& cn = symbols.at(pk[i + 1].kernel_object);
                            const size_t off = cn == vjwar6::symbol(m) ? sizeof(vjds41split::ArArgs) : 0u;
                            VJ_CHECK(off || cn == sym("w4a4", false));
                            vjsol::DualArgs c{};
                            std::memcpy(&c, pk[i + 1].kernarg + off, sizeof c);
                            VJ_CHECK(c.x == a.q.q && c.xs == a.q.scale && c.cols == a.q.cols && c.M == m);
                            if (std::getenv("VJ_DS41_PACKET_DETAIL") && fused == 1)
                                printf("mega M%u rows=%u groups=%u dg=%u grid=%ux%u q_off=%llu\n", m, a.woa.base.rows,
                                       pk[i].grid_y, a.woa.base.dg, vjmega::grid_x(a), pk[i].grid_y,
                                       (unsigned long long)(a.q.q - a.woa.scratch));
                        }
                        VJ_CHECK(fused == 40u);
                    }
                    VJ_CHECK(hist[sym("w4a4", false)] == 40u - v6 && hist[sym("w4a8", false)] == 41 && hist[sym("q8", false)] == 12);
                    for (const auto& [name,n] : hist) VJ_CHECK(name.find("_fx") == std::string::npos);
                }
                if (tf) {
                    // Fused-quant dense packets carry the raw-FP32 x stride and flags=kFuseQ;
                    // merged Q8 pairs are a single DualArgs launch with rows_a/rows_b = 512.
                    for (const auto& d : be->packets[0]) {
                        const auto& name = symbols.at(d.kernel_object);
                        if (name.find("_fq") == std::string::npos) continue;
                        vjsol::DualArgs a{};
                        VJ_CHECK(d.kernarg_bytes == sizeof a);
                        std::memcpy(&a, d.kernarg, sizeof a);
                        VJ_CHECK(a.flags == vjdensev3::kFuseQ && a.xs == 0u && a.xs_tok_bytes == 0u);
                        VJ_CHECK(a.x_tok_bytes >= 4u * a.cols && !((a.x | a.x_tok_bytes) & 15u));
                        VJ_CHECK(d.grid_x == vjsol::grid(a) * vjsol::threads && d.wg_x == vjsol::threads && d.grid_y == 1);
                    }
                    unsigned merged_q8 = 0;
                    for (const auto& d : be->packets[0]) {
                        if (symbols.at(d.kernel_object) != sym("q8", false)) continue;
                        vjsol::DualArgs a{};
                        VJ_CHECK(d.kernarg_bytes == sizeof a);
                        std::memcpy(&a, d.kernarg, sizeof a);
                        if (a.rows_b) {
                            VJ_CHECK(a.rows_a == 512 && a.rows_b == 512 && a.format == vjdensev3::kQ8);
                            ++merged_q8;
                        }
                    }
                    VJ_CHECK(merged_q8 == 3);
                    for (const auto& [name,n] : hist) VJ_CHECK(name.find("_fx") == std::string::npos && name.find("_pair_") == std::string::npos);
                }
                for (const auto& [name,n] : hist) VJ_CHECK(name.find("m12") == std::string::npos || name.find("vj_ds41_") == 0);
                // Every rank: fused launches are plain AGENT-scope packets on one 16-byte sync block, barriered on
                // both sides; BAR0 / SYSTEM collectives are untouched.
                for (auto& rank : be->packets) {
                    uint64_t sync = 0;
                    unsigned fused = 0, bar0 = 0;
                    for (size_t j = 0; j < rank.size(); ++j) {
                        const auto& d = rank[j];
                        const auto& name = symbols.at(d.kernel_object);
                        if (d.bar0_collective) {
                            ++bar0;
                            VJ_CHECK(d.system_collective);
                        }
                        if (name.find("_fx") == std::string::npos) continue;
                        ++fused;
                        vjfx::Args f;
                        VJ_CHECK(d.kernarg_bytes == sizeof f && d.kernarg_bytes == vjfx::kKernargBytes);
                        std::memcpy(&f, d.kernarg, sizeof f);
                        const auto ph = vjfx::phases(f);
                        VJ_CHECK(ph.ok && d.grid_x == ph.total() * vjsol::threads && d.wg_x == vjsol::threads);
                        VJ_CHECK(d.grid_y == 1 && d.grid_z == 1 && d.barrier && !d.system_collective && !d.bar0_collective);
                        VJ_CHECK(f.d.M == m && name == vjfx::dense[m > 4][f.d.format]);
                        VJ_CHECK(j + 1 < rank.size() && rank[j + 1].barrier);
                        if (!sync) sync = f.sync;
                        VJ_CHECK(f.sync && f.sync == sync);
                    }
                    // 40 ar_post_v5 + 40 combine_v5 + head + the Engram BAR0 handoffs.
                    VJ_CHECK(fused == (collapse ? 86u : 0u) && bar0 == 81u + gathers);
                }
            } else {
                // The wide engine keeps its own objects; collapse never applies above M=6.
                // With the M=12 compact-seed/combine_v5/PMC-GU-prep promotions the
                // per-layer packet count matches M<=6; only scalar gathers scale with M.
                const unsigned v6 = ar_v6 ? 40u : 0u;
                VJ_CHECK(hist[vjwar6::symbol(m)] == v6);
                VJ_CHECK(total == 601 + gathers + 40*(pos + m > 128) + (pack_mtp ? 18 : 0) - v6);
                for (const auto& [name,n] : hist) VJ_CHECK(name.find("_fx") == std::string::npos);
                VJ_CHECK(hist["vj_verify_dense_v5_m12_w4a4"] == 40 - v6 && hist["vj_verify_dense_v5_m12_w4a8"] == 41 &&
                         hist["vj_verify_dense_v5_m12_q8"] == 12 && hist["vj_verify_dense_v5_quant"] == 42);
                VJ_CHECK(hist["vj_verify_pmc_pre12"] == 40 && hist["vj_verify_pmc_gu12"] == 40 &&
                         hist["vj_verify_pmc_down12"] == 40 && hist["vj_verify_pmc_hc12"] == 40);
                const bool split = pos + m > 128;
                VJ_CHECK(hist["vj_woa_w4_verify_v3_m12"] == 40 && hist["vj_verify_macro_chain"] == 40 &&
                         hist[split ? "vj_verify_macro_reduce" : "vj_verify_macro_attn"] == 40);
                if (pack_mtp) {
                    VJ_CHECK(hist["vj_ds41_verify_main_tap"] == 3 && hist["vj_ds41_verify_rope_ring_long_m"] == 3);
                    VJ_CHECK(hist["vj_ds41_verify_seed_norm12"] == 4 && hist["vj_ds41_verify_seed_quant12"] == 4 &&
                             hist["vj_ds41_verify_seed_q8wave12"] == 1 && hist["vj_ds41_verify_seed_w4a8_12"] == 3);
                    VJ_CHECK(!hist["vj_dspark_tile_norm"] && !hist["vj_dspark_tile_quant"] &&
                             !hist["vj_dspark_tile_q8_wave"] && !hist["vj_dspark_tile_w4a8"]);
                }
                if (ar_opt) {
                    VJ_CHECK(hist["vj_ds41_verify_ar_post_v5_opt"] == 40 - v6 &&
                             hist["vj_ds41_verify_combine_v5_opt"] == 40);
                    VJ_CHECK(!hist["vj_ds41_verify_ar_post_v5"] && !hist["vj_ds41_verify_combine_v5"]);
                } else {
                    VJ_CHECK(hist["vj_ds41_verify_ar_post_v5"] == 40 - v6 &&
                             hist["vj_ds41_verify_combine_v5"] == 40);
                    VJ_CHECK(!hist["vj_ds41_verify_ar_post_v5_opt"] && !hist["vj_ds41_verify_combine_v5_opt"]);
                }
                VJ_CHECK(!hist["vj_verify_down_v5_combine"]);
                VJ_CHECK(hist["vj_verify_macro_router"] == 40 && !hist[vjburst::router] && !hist["vj_ds41_router_logits"]);
                VJ_CHECK(hist["vj_ds41_verify_seed_bf16"] == 1);
                VJ_CHECK(hist["vj_ds41_head_batch_m12"] == 1);
                VJ_CHECK(!hist["vj_verify_pmc_prep12"]);  // folded into macro_router
                VJ_CHECK(hist["vj_ds41_engram"] == 2);
                VJ_CHECK(hist["vj_ds41_micro_rms"] == 44 && hist["vj_ds41_micro_aux"] == 4);
                VJ_CHECK(!hist["kfd_memcpy_u32"]);
                unsigned expected[] = {8,4,0,0};  // VJ_DS41_SKIP_IDX_SHORT (promoted): no indexer chain below 512
                for (unsigned i=0; i<4; ++i) VJ_CHECK(hist[vjidx::wide_symbols[i]] == expected[i]);
                for (auto& d : be->packets[0]) {
                    const auto& name = symbols.at(d.kernel_object);
                    if (name == "vj_ds41_engram") {
                        uint32_t rows;
                        std::memcpy(&rows, d.kernarg + 24, sizeof rows);
                        VJ_CHECK(rows == m && d.grid_x == m*4*256);
                    }
                    if (name == "vj_verify_macro_router") {
                        vjmacro::Router r;
                        VJ_CHECK(d.kernarg_bytes == sizeof r);
                        std::memcpy(&r, d.kernarg, sizeof r);
                        const auto& a = r.route;
                        VJ_CHECK(a.M == m && a.n_experts == 136 && a.logits_stride == 384 && a.slot_stride == 6);
                        VJ_CHECK(a.count && a.k_eff && d.grid_x == vjds41verifyonepass::macro_grid_wgs(136, m)*256);
                        VJ_CHECK(r.scratch && d.grid_z == 1);
                    }
                    for (auto k : vjidx::wide_symbols) if (name == k) {
                        vjidx::Args a;
                        std::memcpy(&a, d.kernarg, sizeof a);
                        VJ_CHECK(a.pos0 == pos);
                        if (name == vjidx::wide_symbols[vjidx::Pool]) {
                            vjidx::PoolArgs p;
                            VJ_CHECK(d.kernarg_bytes == sizeof p);
                            std::memcpy(&p,d.kernarg,sizeof p);
                            VJ_CHECK(a.param[0] == m && (a.param[1] > 1) == bool(p.undo));
                        }
                    }
                }
            }
        };
        if (pack_mtp) {
            // Keep the optional DSpark/MTP overlay focused on the reported
            // M=6/M=12 fused-dispatch path; M=2..5 keep their own plan shape.
            for (unsigned m : {6u, 12u}) {
                run(m,106,false);
                run(m,107,true);
                run(m,130-m,false);
            }
            return;
        }
        for (unsigned m=2; m<=6; ++m) {
            run(m,106,false);
            if (macro) {
                run(m,107,true);
                run(m,130,false);
                run(m,131,true);
            }
        }
        if (macro) {
            run(6,108,false,false,true);
            run(6,109,true,false,true);
            run(6,110,false,true);
        }
        if (historical) return;
        for (unsigned m=12; m>=7; --m) {
            run(m,106,false); run(m,107,true);
            run(m,130-m,false);
            // Replay across the cut, then rebuild from the same mock epochs.
            // Every patched position, undo pointer and collective must agree.
            uint32_t epochs[3], handoff[3];
            for (unsigned t=0; t<3; ++t) {
                epochs[t] = r.st[t].epoch;
                handoff[t] = r.st[t].handoff_epoch;
            }
            run(m,130,true);
            std::vector<BatchDispatch> cached[3];
            for (unsigned t=0; t<3; ++t) {
                cached[t].swap(be->packets[t]);
                r.st[t].epoch = epochs[t];
                r.st[t].handoff_epoch = handoff[t];
            }
            auto warmed = std::move(r.ds41_verify_templates);
            run(m,130,false);
            r.ds41_verify_templates = std::move(warmed);
            for (unsigned t=0; t<3; ++t) {
                VJ_CHECK(be->reuse[t]);
                for (size_t j=0; j<cached[t].size(); ++j) {
                    const auto& a = cached[t][j];
                    const auto& b = be->packets[t][j];
                    VJ_CHECK(a.bar0_epoch == b.bar0_epoch && !std::memcmp(a.kernarg,b.kernarg,a.kernarg_bytes));
                }
            }
        }
        // Unlike the high kernarg slots, the host LRU must retain all widths
        // and both attention regimes even when interleaved.
        for (unsigned m=7; m<=12; ++m) {
            run(m,108,false,true);
            run(m,142,false,true);
        }
    }
    // W88 tree verify on the real pack plan (DSpark V3 + VJ_DS41_VERIFY_TREE=1): every rank arms the tree, and
    // M=6 Top2M6 passes at short, select-twin and long positions plan as tree twins only (no linear attention /
    // compressor / indexer symbol, no ring save copy), with the exact branch-scratch report of the live geometry.
    static void tree(const std::string& pack) {
        setenv("VEGAJET_DS41_VERIFY", "6", 1);
        setenv("VJ_DS41_VERIFY_SOL_V2", "1", 1);
        setenv("VJ_DS41_SHARD_ENGRAM_KV", "1", 1);
        setenv("VJ_DS41_DSPARK", "1", 1);
        setenv("VJ_DS41_DSPARK_ULTRA_V3", "1", 1);
        setenv("VJ_DS41_FUSE_ROPE_RING", "1", 1);
        setenv("VJ_DS41_VERIFY_BATCH_ATTN", "1", 1);
        setenv("VJ_DS41_VERIFY_TREE", "1", 1);
        apply_ds41_promoted_defaults();
        bringup::Options bo;
        bo.tp = 3; bo.layers = "all"; bo.mtp = "all";
        bringup::Result result;
        std::string err;
        const auto check = [&](bool ok) {
            if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
            VJ_CHECK(ok);
        };
        check(bringup::open_and_plan(pack, bo, &result, &err) && result.ok());
        std::vector<bringup::SourceTensor> overrides;
        check(bringup::resolve_source_overrides(result, &overrides, &err));
        auto ex = bringup::build_executor(result, overrides, &err);
        check(bool(ex));
        auto be = std::make_shared<Capture>();
        Options vo;
        vo.tp = 3; vo.dp = 1; vo.ctx = 2048; vo.max_batch_slots = 1;
        vo.upload_weights = false;
        vo.plan_override = std::make_shared<const vmplan::TokenPlan>(result.plan);
        vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1,2,3}; };
        vo.detokenize = [](int32_t) { return std::string(); };
        auto e = VmEngine::create(*ex, be, vo, &err);
        check(bool(e));
        auto& r = *e->replicas()[0];
        for (auto& st : r.st) {
            VJ_CHECK(st.ds41_verify && st.ds41_tree.ready);
            std::printf("tree rank: %zu live caches, %llu B scratch, Markov twins %u, b slot %d\n",
                        st.ds41_tree.commits.size(), (unsigned long long)st.ds41_tree.scratch_bytes,
                        st.dspark_tree_twins, int(st.dspark_tree_b_va != 0));
        }
        std::map<uint64_t, std::string> symbols;
        for (auto& [name, ko] : be->state()[0].kernels) symbols[ko] = name;
        const uint64_t anc = 0x2b150b050301ull;
        for (const unsigned pos : {106u, 125u, 600u, 1500u}) {
            for (auto& p : be->packets) p.clear();
            std::fill_n(be->chunks, 3, 0);
            Ds41VerifyPass pass{};
            pass.tree_anc = anc;
            int32_t tokens[6]{11, 12, 13, 14, 15, 16}, preds[6]{};
            const bool ok = e->prefill_chunk(r, tokens, pos, 6, &err, preds, true, false, 0, &pass);
            if (!ok) std::fprintf(stderr, "tree pass pos=%u: %s (refused=%d)\n", pos, err.c_str(), int(pass.tree_refused));
            VJ_CHECK(ok && !pass.tree_refused);
            Histogram hist;
            for (auto& d : be->packets[0]) ++hist[symbols.count(d.kernel_object) ? symbols.at(d.kernel_object) : "?"];
            std::printf("tree pos=%u total=%zu chunks=%u:", pos, be->packets[0].size(), be->chunks[0]);
            for (const char* k : {vjds41tree::kRopeRingSymbol, vjds41tree::kCsaSplitKvSymbol, vjds41tree::kCsaSplitKvReduceSymbol,
                                  vjds41tree::kPoolSymbol, vjds41tree::kFp4Symbol, vjds41tree::kScoreSymbol,
                                  vjds41tree::kSelectSymbol})
                std::printf(" %s=%u", k, hist[k]);
            std::printf("\n");
            if (std::getenv("VJ_DS41_PACKET_DETAIL"))
                for (auto& [k, c] : hist) std::printf("  tree pos=%u %s %u\n", pos, k.c_str(), c);
            for (unsigned t = 0; t < 3; ++t) VJ_CHECK(be->packets[t].size() == be->packets[0].size());
            VJ_CHECK(hist[vjds41tree::kRopeRingSymbol] == 40 && hist[vjds41tree::kCsaSplitKvSymbol] == 40 &&
                     hist[vjds41tree::kCsaSplitKvReduceSymbol] == 40);
            VJ_CHECK(hist[vjds41tree::kPoolSymbol] > 0 && hist[vjds41tree::kFp4Symbol] > 0);
            for (const auto& [k, c] : hist) {
                const bool linear_state = k == "vj_ds41_verify_csa_splitkv_m" || k == "vj_ds41_verify_csa_splitkv_reduce_m" ||
                                          k == "vj_ds41_pool_m" || k == "vj_ds41_fp4_row_fast_m" || k == "vj_ds41_idx_score_m" ||
                                          k == "vj_ds41_idx_select_fast_m" || k.find("memcpy") != std::string::npos;
                if (linear_state) std::fprintf(stderr, "tree pos=%u still dispatches %s x%u\n", pos, k.c_str(), c);
                VJ_CHECK(!linear_state);
            }
            // The winning-path commit for each acceptance depth packs on every rank.
            for (uint32_t L = 1; L <= 3; ++L) {
                ds41tree::Acceptance acc;
                acc.accepted = L;
                for (uint32_t e2 = 1; e2 <= L; ++e2) {
                    acc.rows[e2] = uint8_t(e2 == 1 ? 1 : e2 == 2 ? 3 : 5);
                    acc.path |= uint32_t(acc.rows[e2]) << (3u * (e2 - 1u));
                }
                for (auto& st : r.st) {
                    BatchDispatch d{};
                    VJ_CHECK(ds41hot::ds41_tree_commit_dispatch(st, pos, acc, d) && d.grid_x == st.ds41_tree.commits.size() * 256u);
                }
            }
        }
    }
};
} // namespace vegajet::vmengine
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--math") {
        for (unsigned m=7; m<=12; ++m) {
            router(m); engram(m);
            indexer(m,1,520); indexer(m,2,1041); indexer(m,2,0); indexer(m,16,8335);
            indexer(m,1,3070); // cached and uncached keys in the same window
        }
        std::puts("M7..12 scalar replay: router, Engram, pool/undo, FP4, score and select exact");
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--tree") {
        const char* tp = argc > 2 && *argv[2] ? argv[2] : std::getenv("VJ_DS41_PACK");
        if (!tp || !vegajet::bringup::is_pack_dir(tp)) return 77;
        vegajet::vmengine::Ds41VerifyPacketsTest::tree(tp);
        std::puts("W88 real-pack tree plan: every stateful launch is a tree twin");
        return 0;
    }
    const char* pack = argc > 1 && *argv[1] ? argv[1] : std::getenv("VJ_DS41_PACK");
    if (!pack || !vegajet::bringup::is_pack_dir(pack)) return 77;
    const char* pmtp_env = std::getenv("VJ_DS41_PACK_TEST_MTP");
    if (pmtp_env && std::strcmp(pmtp_env, "0")) ::setenv("VJ_DS41_DSPARK", "1", 1);
    vegajet::vmengine::Ds41VerifyPacketsTest::run(pack, true);
    vegajet::vmengine::Ds41VerifyPacketsTest::run(pack, false);
}
