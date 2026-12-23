// SPDX-License-Identifier: AGPL-3.0-only
// CPU arithmetic/wire replay and actual host verify emission on a synthetic 40-layer TP=3 plan.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_router_dpp.hip"
#define VJ_VERIFY_DENSE_CPU_EMU
#include "ops/kernels/vj_ds41_verify_fast_dense_tile.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
namespace b = vjds41batch;
namespace mg = vjhcmega;
constexpr uint32_t D = b::kDim, H = 4*D, L = 40, Stride = 384;
constexpr float HEps = 1e-6f, REps = 1e-20f;
using Floats = std::vector<float>;
using Ranks = std::array<Floats,b::kTp>;
using Mix = std::array<float,24>;

struct Rng {
    uint32_t s = 37;
    float get() { s = s*1664525u+1013904223u; return static_cast<float>(s >> 8u)*0x1p-23f - 1.f; }
    void fill(Floats& x) { for (auto& f : x) f = get(); }
};

// Mega oracle: original columns-per-logical-thread, four FMA chains, then
// eight logical half-wave XOR trees. The batched path collects the eight
// partials within one WG instead of merging global half-WG partials.
float dot(const float* x, const float* w, uint32_t n, bool batched) {
    float halfwarp[8];
    for (uint32_t hw = 0; hw < 8; ++hw) {
        float lane[32];
        for (uint32_t l = 0; l < 32; ++l) {
            float p[4]{};
            const uint32_t tid = batched ? hw*32+l : mg::logical_tid(hw/4,(hw%4)*32+l);
            for (uint32_t c = tid*4; c < n; c += 4*b::kThreads)
                for (uint32_t j = 0; j < 4; ++j) p[j] = std::fma(x[c+j],w[c+j],p[j]);
            lane[l] = (p[0]+p[1])+(p[2]+p[3]);
        }
        if (batched) {
            for (uint32_t s = 16; s; s >>= 1)
                for (uint32_t i = 0; i < s; ++i) lane[i] += lane[i^s];
            halfwarp[hw] = lane[0];
        } else halfwarp[hw] = vjf::hc_dot_tree_host(lane);
    }
    return mg::ordered8(halfwarp[0],halfwarp[1],halfwarp[2],halfwarp[3],halfwarp[4],halfwarp[5],halfwarp[6],halfwarp[7]);
}

// Poison both banks initially. Epoch e must not read e-1 (different bank)
// or e-2 (same bank). Each dest rank sees an independent [sender][64] UC ring.
struct Wire {
    uint32_t pitch;
    std::array<std::vector<uint32_t>,b::kTp> rx;
    uint32_t flags[b::kTp][b::kTp][64]{};
    explicit Wire(uint32_t M) : pitch(M * D/2) {
        for (auto& r : rx) r.assign(2*b::kTp*pitch,0x7e007e00u);
    }
    size_t off(uint32_t e, uint32_t rank, uint32_t elem) const {
        return ((e & 1u)*b::kTp + rank)*pitch + elem/2;
    }
    void put(uint32_t e, uint32_t src, uint32_t tile, uint32_t M, uint32_t tile_cols, const float* partial) {
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < tile_cols; j += 2) {
                const uint32_t col = m*D + tile*tile_cols+j;
                const uint32_t pair = uint32_t(vjf::f2h(partial[col])) | (uint32_t(vjf::f2h(partial[col+1])) << 16);
                for (auto& dest : rx) dest.at(off(e,src,col)) = pair;
            }
        for (auto& dest : flags) dest[src][tile] = e;
    }
    float reduce(uint32_t e, uint32_t dest, uint32_t tile, uint32_t col) const {
        float f = 0;
        for (uint32_t src = 0; src < b::kTp; ++src) {
            VJ_CHECK(vegajet::bar0::epoch_reached(flags[dest][src][tile],e));
            f += vjf::h2f(static_cast<uint16_t>(rx[dest].at(off(e,src,col)) >> (16*(col & 1u))));
        }
        return f;
    }
};
struct Image {
    Floats y = Floats(D), scale = Floats(D/32);
    std::array<uint16_t,D> bf{};
    std::array<int8_t,D> q8{};
    struct Q1 { int8_t qs[32]; uint16_t d,s; };
    static_assert(sizeof(Q1) == 36);
    std::array<Q1,D/32> q1{};
    Mix mixes{};
};

void collect_mix(const float* h, const float* fn, b::RowScratch& scratch, bool batched) {
    scratch.x2 = dot(h,h,H,batched);
    for (uint32_t r = 0; r < mg::kMix; ++r) scratch.dot[r] = dot(h,fn+r*H,H,batched);
}

Image finish(const float* h, const float* pre, const float* gamma, const Mix& base,
             const b::RowScratch& scratch, bool batched) {
    const float sc[] = {0.4f,0.6f,0.8f};
    Mix u;
    const float inv = 1.f/std::sqrt(scratch.x2/H+REps);
    for (uint32_t r = 0; r < mg::kMix; ++r) u[r] = scratch.dot[r]*inv;
    Image a;
    vj_ds41::hc_split_sinkhorn(u.data(),sc,base.data(),a.mixes.data(),a.mixes.data()+4,a.mixes.data()+8,20,HEps);
    Floats raw(D);
    const auto collapse = [&](uint32_t c) {
        if (batched) return vjf::hc_verify_collapse(pre[0],pre[1],pre[2],pre[3],h[c],h[D+c],h[2*D+c],h[3*D+c]);
        return (pre[0]*h[c]+pre[1]*h[D+c])+(pre[2]*h[2*D+c]+pre[3]*h[3*D+c]);
    };
    for (uint32_t c = 0; c < D; ++c) raw[c] = collapse(c);
    const float rms = 1.f/std::sqrt(dot(raw.data(),raw.data(),D,batched)/D+REps);
    for (uint32_t c = 0; c < D; ++c) {
        if (batched) raw[c] = collapse(c); // streaming second pass
        a.y[c] = raw[c]*rms;
        if (gamma) raw[c] = a.y[c] = a.y[c]*gamma[c];
        a.bf[c] = vjf::f2bf(a.y[c]);
    }
    for (uint32_t blk = 0; blk < D/32; ++blk) {
        float mx = 0;
        for (uint32_t j = 0; j < 32; ++j) mx = std::max(mx,std::fabs(raw[blk*32+j]));
        const float sc8 = vjf::q8_scale(mx);
        a.scale[blk] = gamma ? sc8 : sc8*rms;
        int sum = 0;
        for (uint32_t j = 0; j < 32; ++j) sum += a.q8[blk*32+j] = a.q1[blk].qs[j] = vjf::q8_code(raw[blk*32+j],mx);
        a.q1[blk].d = vjf::f2h(a.scale[blk]);
        a.q1[blk].s = vjf::f2h(a.scale[blk]*sum);
    }
    return a;
}

template <class A, class B> float max_err(const A& x, const B& y) {
    VJ_CHECK(x.size() == y.size());
    float e = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        VJ_CHECK(std::isfinite(x[i]) && std::isfinite(y[i]));
        e = std::max(e,std::fabs(x[i]-y[i]));
    }
    return e;
}

bool equal_image(const Image& a, const Image& r) {
    return max_err(a.y,r.y) <= 1e-5f && max_err(a.mixes,r.mixes) <= 1e-5f && a.bf == r.bf && a.q8 == r.q8 &&
           a.scale == r.scale && std::memcmp(a.q1.data(),r.q1.data(),sizeof a.q1) == 0;
}

void hc_parity(Rng& rng, uint32_t M) {
    Wire batch(M), scalar(1);
    Floats fn(24*H), gamma(D), row_ar(M*16), post(M*4), pre(M*4);
    Mix base;
    for (auto& x : base) x = rng.get();
    rng.fill(fn); rng.fill(gamma); rng.fill(row_ar); rng.fill(post); rng.fill(pre);
    Ranks partial, hn;
    for (uint32_t r = 0; r < b::kTp; ++r) {
        partial[r].resize(M*D); hn[r].resize(M*H); rng.fill(hn[r]);
    }
    std::array<b::Scratch,b::kTp> scratch{};
    for (uint32_t epoch = 57; epoch < 60; ++epoch) {
        for (auto& p : partial) rng.fill(p);
        for (uint32_t t = b::kTiles; t-- > 0;) {
            for (uint32_t r = b::kTp; r-- > 0;) batch.put(epoch,r,t,M,b::kTile,partial[r].data());
        }
        Ranks hs = hn; // preserve consecutive epochs' updated H in the batch arm
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t se = epoch*M + m;
            for (uint32_t t = 0; t < D/mg::kTile; ++t)
                for (uint32_t r = 0; r < b::kTp; ++r) scalar.put(se,r,t,1,mg::kTile,partial[r].data()+m*D);
            for (uint32_t r = 0; r < b::kTp; ++r) {
                auto* h = hn[r].data()+m*H;
                auto* ref = hs[r].data()+m*H;
                for (uint32_t c = 0; c < D; ++c) {
                    const float fb = batch.reduce(epoch,r,c/b::kTile,m*D+c);
                    const float fs = scalar.reduce(se,r,c/mg::kTile,c);
                    float direct = 0;
                    for (const auto& sr : partial) direct += vjf::h2f(vjf::f2h(sr[m*D+c]));
                    VJ_CHECK(fs == direct && fb == fs);
                    const float old[] = {h[c],h[D+c],h[2*D+c],h[3*D+c]};
                    for (uint32_t k = 0; k < 4; ++k) {
                        const float* cb = row_ar.data()+m*16+k;
                        const float a0 = ((0.f + cb[0]*old[0]) + cb[4]*old[1]) + cb[8]*old[2];
                        h[k*D+c] = post[m*4+k]*fb + (a0 + cb[12]*old[3]);
                        float acc = 0;
                        for (uint32_t j = 0; j < 4; ++j) acc += cb[j*4]*old[j];
                        ref[k*D+c] = post[m*4+k]*fs + acc;
                    }
                }
                VJ_CHECK(std::equal(h,h+H,ref));
            }
        }
        for (uint32_t r = 0; r < b::kTp; ++r) {
            Floats out(M*D);
            // Permit later rows to arrive at the gather before earlier rows
            // have finished. Sharing scratch between rows would corrupt this replay.
            for (uint32_t m = M; m-- > 0;)
                collect_mix(hn[r].data()+m*H,fn.data(),scratch[r].row[m],true);
            for (uint32_t m = 0; m < M; ++m) {
                const auto* g = (epoch & 1u) ? gamma.data() : nullptr;
                b::RowScratch ref_tmp{};
                collect_mix(hs[r].data()+m*H,fn.data(),ref_tmp,false);
                const auto a = finish(hn[r].data()+m*H,pre.data()+m*4,g,base,scratch[r].row[m],true);
                const auto ref = finish(hs[r].data()+m*H,pre.data()+m*4,g,base,ref_tmp,false);
                VJ_CHECK(equal_image(a,ref));
                std::copy(a.y.begin(),a.y.end(),out.begin()+m*D);
                // Compare the downstream W4A4 FP32 -> Sub4 image (the boundary
                // produces FP32, not W4A4 directly).
                vjfastdense::VerifyDenseTileArgs qa{}, qr{};
                qa.format = qr.format = vjfastdense::kW4A4;
                qa.flags = qr.flags = vjfastdense::kFlagFuseQ;
                qa.x_tok_bytes = qr.x_tok_bytes = 4*D;
                qa.x = uintptr_t(out.data()); qr.x = uintptr_t(ref.y.data());
                for (uint32_t j = 0; j < D/32; ++j) {
                    const auto w = vjfastdense::dt_act_block(qa,m,j), v = vjfastdense::dt_act_block(qr,0,j);
                    VJ_CHECK(w.scale == v.scale && std::memcmp(&w.xlo,&v.xlo,sizeof w.xlo) == 0);
                }
                if (r == 0 && m == 0) {
                    auto corrupted = a;
                    corrupted.q8[D-1] ^= 1;
                    VJ_CHECK(!equal_image(corrupted,ref));
                    const auto aliased = finish(hn[r].data(),pre.data(),g,base,scratch[r].row[1],true);
                    VJ_CHECK(!equal_image(aliased,ref));
                }
            }
        }
        const uint32_t good = batch.flags[0][2][0];
        batch.flags[0][2][0] = epoch - 1;
        VJ_CHECK(!vegajet::bar0::epoch_reached(batch.flags[0][2][0],epoch));
        batch.flags[0][2][0] = good;
    }
}

void router_parity(Rng& rng, uint32_t M) {
    Floats x(M*D), lg(M*Stride,INFINITY), ref(b::kExperts), bias(b::kExperts);
    std::vector<uint16_t> w(b::kExperts*D);
    rng.fill(x); rng.fill(bias);
    for (auto& h : w) h = vjf::f2bf(rng.get()/16);
    b::RouterLogitsMArgs a{};
    a.logits = {uintptr_t(x.data()),uintptr_t(w.data()),uintptr_t(lg.data()),0,D,b::kExperts,1,0};
    a.logits_stride = Stride; a.M = M;
    std::vector<int32_t> ids(M*6,-1); Floats weights(M*6);
    for (uint32_t m = 0; m < M; ++m) {
        const auto row = b::logits_row(a,m);
        VJ_CHECK(vj_ds41_router_logits_cpu_run(row,240,reinterpret_cast<float*>(row.y)));
    }
    VJ_CHECK(!vj_ds41_verify_router_top6_136_cpu_run(lg.data(),bias.data(),M,6,Stride,0.8f,1.5f,ids.data(),weights.data()));
    for (uint32_t m = 0; m < M; ++m) {
        auto s = a.logits;
        s.x = uintptr_t(x.data()+m*D); s.y = uintptr_t(ref.data());
        VJ_CHECK(vj_ds41_router_logits_cpu_run(s,240,ref.data()));
        VJ_CHECK(std::equal(ref.begin(),ref.end(),lg.begin()+m*Stride));
        VJ_CHECK(std::all_of(lg.begin()+m*Stride+b::kExperts,lg.begin()+(m+1)*Stride,[](float f){ return f==INFINITY; }));
        int32_t rid[6]; float rw[6];
        VJ_CHECK(!vj_ds41_router_dpp_cpu_run(b::kExperts,6,ref.data(),bias.data(),1,6,0.8f,1.5f,rid,rw));
        VJ_CHECK(std::equal(rid,rid+6,ids.begin()+m*6));
        VJ_CHECK(std::memcmp(rw,weights.data()+m*6,sizeof rw) == 0);
        // Independent selection oracle for promoting the uncapped general R3K6.
        std::array<std::pair<float,uint32_t>,b::kExperts> keys{};
        std::array<float,b::kExperts> raw{};
        for (uint32_t j = 0; j < b::kExperts; ++j) {
            raw[j] = vj_rtr::sqrtsoftplus(ref[j]/0.8f);
            keys[j] = {raw[j]+bias[j],j};
        }
        std::partial_sort(keys.begin(),keys.begin()+6,keys.end(),[](auto u,auto v) {
            return u.first == v.first ? u.second < v.second : u.first > v.first;
        });
        float sum = 0;
        for (uint32_t j = 0; j < 6; ++j) sum += raw[keys[j].second];
        for (uint32_t j = 0; j < 6; ++j) {
            VJ_CHECK(keys[j].second == uint32_t(rid[j]));
            VJ_CHECK((raw[keys[j].second]/(sum+1e-20f))*1.5f == rw[j]);
        }
    }
    std::vector<int32_t> wrong(M*6,-1);
    VJ_CHECK(!vj_ds41_verify_router_top6_136_cpu_run(lg.data(),bias.data(),M,6,b::kExperts,0.8f,1.5f,wrong.data(),weights.data()));
    VJ_CHECK(wrong != ids);
}
} // namespace

namespace vegajet::vmengine {
namespace {
constexpr uint64_t V = 0x100000, B = 0x800000, IO = 0xa000, PAIRS = 0xb000, WORK = 0xc000;
constexpr uint64_t kBoundary = 31, kLogits = 32, kTop = 33, kOldBoundary = 41, kOldLogits = 42, kOldTop = 43;
constexpr uint64_t rx(uint32_t r) { return 0x10000000ull + r*0x100000ull; }
constexpr uint64_t batch_rx(uint32_t r) { return rx(r)+0x80000; }
constexpr uint64_t flag(uint32_t r) { return rx(r)+0xf0000; }
constexpr uint64_t bva(uint64_t scalar) { return B+(scalar-V)*b::kMaxM; }
constexpr uint64_t P = V, HC = V+0x8000, APOST = V+0x1c000, ACOMB = APOST+64, PRE = APOST+128,
                   PREO = APOST+192, POSTO = APOST+256, COMBO = APOST+320, Y = V+0x20000, LG = V+0x26000,
                   IDS = V+0x27000, WT = V+0x27100;
using kfd::AqlPrebakedDispatch;
struct Capture final : MockBackend {
    Capture() : MockBackend(3,4096,[](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    std::array<std::vector<BatchDispatch>,b::kTp> packets;
    std::array<size_t,b::kTp> chunks{};
    bool download(uint32_t, void* dst, uint64_t va, size_t n, std::string*) override {
        VJ_CHECK(va == IO || va == PAIRS);
        std::memset(dst,0,n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_batch_dispatches_verify(uint32_t rank,const std::vector<BatchDispatch>& ds,std::string*) override {
        VJ_CHECK(ds.size() <= preflight_guards::kAqlVerifyChunkCapPackets);
        ++chunks[rank];
        std::vector<AqlPrebakedDispatch> spec(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) {
            VJ_CHECK(ds[i].kernarg_bytes <= sizeof(ds[i].kernarg));
            spec[i].kernargs = ds[i].kernarg; spec[i].kernarg_bytes = ds[i].kernarg_bytes;
            spec[i].barrier = ds[i].barrier; spec[i].system_collective = ds[i].system_collective;
        }
        const auto heads = kfd::prebaked_dispatch_headers(spec.data(),spec.size(),true);
        for (size_t i = 0; i < heads.size(); ++i) {
            const auto scope = ds[i].bar0_collective ? kfd::kFenceScopeSystem : kfd::kFenceScopeAgent;
            VJ_CHECK(heads[i] == kfd::make_aql_header(kfd::kPacketTypeKernelDispatch,true,scope,scope));
        }
        packets[rank].insert(packets[rank].end(),ds.begin(),ds.end());
        return true;
    }
};

struct Count { size_t total = 0, bar0 = 0, chunks = 0; };
} // namespace

struct Ds41VerifyBatchBoundaryTest {
    static auto run(uint32_t M, const char* setting, bool noisy_rank = false, bool general = false, bool capped = false) {
        ::setenv("VJ_DS41_FAST_VERIFY","1",1);
        if (setting) ::setenv("VJ_DS41_VERIFY_BATCH_BOUNDARY",setting,1);
        else ::unsetenv("VJ_DS41_VERIFY_BATCH_BOUNDARY");
        if (!general) ::setenv("VJ_DS41_ROUTER_DPP_136","1",1);
        const bool on = setting && std::strcmp(setting,"1") == 0;
        VmEngine e;
        auto be = std::make_shared<Capture>();
        e.be_ = be;
        char file[] = "verify-batch-emb-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        VJ_CHECK(e.emb_fd_ >= 0);
        ::unlink(file);
        const float emb = 0;
        VJ_CHECK(::write(e.emb_fd_,&emb,sizeof emb) == sizeof emb);
        e.emb_rows_ = e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_type_ = 0;
        Replica r;
        r.ranks = {0,1,2}; r.st.resize(3);
        r.st[0].ds41_verify = r.st[0].hy4_hybrid = true;
        for (auto& s : r.st) {
            s.ds41_verify = s.hy4_hybrid = s.hy4_verify = s.batch_eligible = true;
            s.batch_M = b::kMaxM; s.values = V; s.values_bytes = 0x28000; s.batch_values = B;
            s.ds41_verify_layout.bytes_per_token = s.values_bytes;
            s.io = IO; s.batch_toks_va = PAIRS; s.batch_k.memcpy_u32 = 91; s.batch_k.quant_batch = 92;
            s.ds41_verify_k = {{b::kBoundary,kBoundary},{b::kLogits,kLogits},{b::kTop6,kTop}};
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
        }
        for (uint32_t t = 0; t < b::kTp; ++t) {
            auto& s = r.st[t];
            s.rx = rx(t); s.flag = flag(t); s.rx_bytes = batch_rx(t)-rx(t);
            s.ds41_verify_boundary_rx = batch_rx(t); s.ds41_verify_boundary_scratch = WORK;
        }
        if (noisy_rank) r.st[1].ds41_verify_boundary_scratch = 0;
        const auto span = [](uint64_t va, uint64_t n) { return ds41rows::Span{va,n,va-V}; };
        const auto add = [&](int32_t layer, const char* tag, bool standalone) {
            auto& l = e.plan_.launches.emplace_back();
            l.layer = layer; l.tag = tag; l.kernel = standalone ? vmplan::Kernel::Ds41Aux : vmplan::Kernel::Ffn;
            l.ops = {standalone ? vm::RmsF32 : vm::QuantizeF32};
            const uint32_t li = static_cast<uint32_t>(e.plan_.launches.size()-1);
            for (auto& s : r.st) {
                s.op_launch.push_back(li);
                auto& op = s.prog_host.emplace_back();
                op.opcode = l.ops[0]; op.flags = vm::BarrierAfter;
                s.ds41_verify_layout.launches.emplace_back();
            }
            return li;
        };
        const auto put = [&](RankState& s, uint32_t li, uint64_t ko, vmling::Dispatch&& d,
                             std::initializer_list<ds41rows::Span> spans, uint32_t ep = UINT32_MAX, uint32_t tiles = 0) {
            s.ds41_verify_layout.launches[li] = spans;
            if (tiles) s.ar_epoch_mirror_host.push_back({s.standalone.size(),ep});
            auto& sd = s.standalone.emplace_back();
            sd.launch = li; sd.kernel_object = ko; sd.symbol = d.symbol; sd.grid_x = d.grid_x;
            sd.grid_y = d.grid_y; sd.wg_x = d.wg_x; sd.kernarg_bytes = d.kernarg_bytes;
            sd.bar0_epoch_off = ep; sd.bar0_ar_tiles = tiles; sd.bar0_va = tiles ? P : 0;
            s.standalone_args->push_back(std::move(d.args));
        };
        std::string why;
        const auto opaque = [&](int32_t layer, uint32_t wrap) {
            const uint32_t li = add(layer,"causal",true);
            for (auto& s : r.st) {
                vmling::Dispatch d;
                d.grid_x = d.wg_x = 256; d.kernarg_bytes = 8; d.args.resize(8);
                put(s,li,51,std::move(d),{});
                if (wrap) s.ds41_undo.emplace(li,ds41rows::CircularWrite{0x31000000,0x32000000,wrap,4});
            }
        };
        for (uint32_t l = 0; l < L; ++l) {
            opaque(l,128); // the causal prefix (before the boundary); adds M saves after wrap
            const uint32_t hc = add(l,vmds41::kTagHcBoundaryFused,true), lg = add(l,vmds41::kTagRouterLogits,true),
                           top = add(l,vmds41::kTagRouter,true), other = add(l,"other_ar",true);
            for (uint32_t t = 0; t < b::kTp; ++t) {
                auto& s = r.st[t];
                vmling::Dispatch d;
                vmds41::HcBoundaryIn h{};
                h.dim = D; h.mega = true; h.me = t; h.rx = rx(t); h.flag = flag(t);
                for (uint32_t j = 0; j < b::kTp; ++j) { h.peer_rx[j] = rx(j); h.peer_flag[j] = flag(j); }
                h.scratch = WORK+0x1000; h.scratch_bytes = mg::kScratchBytes; h.status = IO+offsetof(IoBlock,status);
                h.partial = P; h.partial_bytes = 4*D; h.hc = HC; h.hc_bytes = 16*D;
                h.ar_post = APOST; h.ar_comb = ACOMB; h.pre_in = PRE; h.pre_out = PREO; h.post_out = POSTO;
                h.comb_out = COMBO; h.ar_post_bytes = h.pre_in_bytes = h.pre_out_bytes = h.post_out_bytes = 16;
                h.ar_comb_bytes = h.comb_out_bytes = 64;
                h.hc_fn = 0x21000000; h.hc_scale = 0x22000000; h.hc_base = 0x23000000;
                h.y = Y; h.y_bytes = 4*D; h.flags = vjds41spec::kHcBoundaryOutF32;
                uint32_t ep;
                VJ_CHECK(vmds41::pack_hc_boundary_fused(h,&d,&ep,&why));
                put(s,hc,kOldBoundary,std::move(d),{span(P,4*D),span(HC,16*D),span(APOST,16),span(ACOMB,64),
                    span(PRE,16),span(PREO,16),span(POSTO,16),span(COMBO,64),span(Y,4*D)},ep,D/mg::kTile);
                vmds41::RouterLogitsIn in{};
                in.x = Y; in.x_bytes = 4*D; in.y = LG; in.y_bytes = Stride*4; in.status = h.status;
                in.dim = D; in.rows = b::kExperts; in.w = 0x24000000; in.w_bytes = 2*D*b::kExperts; in.w_bf16 = true;
                VJ_CHECK(vmds41::pack_router_logits(in,&d,&why));
                put(s,lg,kOldLogits,std::move(d),{span(Y,4*D),span(LG,Stride*4)});
                vmds41::RouterIn route{};
                route.n_experts = b::kExperts; route.top_k = 6; route.logits = LG; route.logits_bytes = Stride*4;
                route.bias = 0x25000000; route.ids = IDS; route.weights = WT; route.ids_bytes = route.weights_bytes = 24;
                route.dpp = !general; route.max_experts = capped ? 5 : 0; route.k_eff = 0x26000000;
                s.ds41_keff_scratch[l] = {route.k_eff,256};
                VJ_CHECK(vmds41::pack_router(route,&d,&why));
                put(s,top,kOldTop,std::move(d),{span(LG,Stride*4),span(IDS,24),span(WT,24)});
                // A second scalar collective per layer is not promoted by this feature.
                d.grid_x = d.wg_x = 256; d.kernarg_bytes = 8; d.args.assign(8,0);
                put(s,other,52,std::move(d),{},0,1);
            }
            opaque(l,l < 4 ? 1 : 0);
            opaque(l,0);
        }
        for (unsigned j = 0; j < 3; ++j) opaque(L,0);
        // Unaffected traffic: fixed promotions and enough scalar work to exercise
        // the AQL split. The inventory matches Lane 3's 2036 / 2276 M6 example;
        // it does not claim that a particular live pack emits those counts.
        for (unsigned j = 0; j < 314; ++j) {
            const uint32_t li = add(L,"batch",false);
            for (auto& s : r.st) {
                auto& op = s.prog_host.back();
                op.cols = 32; op.ptr0 = P; op.ptr1 = APOST; op.ptr2 = ACOMB;
                s.ds41_verify_layout.launches[li] = {span(P,128),span(APOST,32),span(ACOMB,4)};
            }
        }
        for (auto& s : r.st) s.body_op_end = {static_cast<uint32_t>(s.prog_host.size())};
        uint32_t prev_epoch = 0;
        uint64_t signature = 14695981039346656037ull;
        Count cnt[2];
        for (unsigned window = 0; window < 2; ++window) {
            be->chunks = {};
            for (auto& p : be->packets) p.clear();
            int32_t toks[b::kMaxM]{}, preds[b::kMaxM]{};
            if (!e.prefill_chunk(r,toks,128-M+window*M,M,&why,preds,true)) {
                std::fprintf(stderr,"prefill_chunk: %s\n",why.c_str()); VJ_CHECK(false);
            }
            const auto n = be->packets[0].size();
            size_t bar0 = 0;
            for (uint32_t t = 0; t < b::kTp; ++t) {
                uint32_t epoch = prev_epoch;
                const auto& p = be->packets[t];
                VJ_CHECK(p.size() == n && be->chunks[t] == be->chunks[0]);
                size_t hc = 0, lg = 0, top = 0;
                for (size_t i = 0; i < n; ++i) {
                    const auto& d = p[i];
                    const auto& rr = be->packets[0][i];
                    VJ_CHECK(d.kernel_object == rr.kernel_object && d.bar0_epoch == rr.bar0_epoch);
                    if (d.bar0_collective) VJ_CHECK(d.system_collective && d.barrier && d.bar0_epoch == ++epoch);
                    if (d.kernel_object == kBoundary) {
                        b::HcBoundaryMArgs a;
                        std::memcpy(&a,d.kernarg,sizeof a);
                        VJ_CHECK(d.kernarg_bytes == sizeof a && d.bar0_tiles == b::kTiles && d.bar0_collective &&
                            a.hc.epoch == d.bar0_epoch && a.hc.partial == d.bar0_va && a.M == M && a.hc.me == t &&
                            a.hc.rx == batch_rx(t) && a.hc.scratch == WORK && a.hc.partial == bva(P) && a.hc.hc == bva(HC) &&
                            a.hc.pre_in == bva(PRE) && a.hc.pre_out == bva(PREO) && a.hc.y == bva(Y) &&
                            a.hc.status == IO+offsetof(IoBlock,status) && d.grid_x == b::kTiles*b::kThreads &&
                            a.hc.tile_rows == b::kTile && d.wg_x == b::kThreads && d.grid_y == 1);
                        for (uint32_t j = 0; j < b::kTp; ++j) VJ_CHECK(a.hc.peer_rx[j] == batch_rx(j) && a.hc.peer_flag[j] == flag(j));
                        ++hc;
                    } else if (d.kernel_object == kLogits) {
                        b::RouterLogitsMArgs a;
                        std::memcpy(&a,d.kernarg,sizeof a);
                        VJ_CHECK(a.logits_stride == Stride && a.logits.x == bva(Y) && a.logits.y == bva(LG) &&
                                 d.grid_y == M && a.M == M && d.kernarg_bytes == sizeof a);
                        ++lg;
                    } else if (d.kernel_object == kTop) {
                        b::RouterTop6Args a;
                        std::memcpy(&a,d.kernarg,sizeof a);
                        VJ_CHECK(a.logits_stride == Stride && a.logits == bva(LG) && a.ids == bva(IDS) && a.weights == bva(WT) &&
                                 d.grid_x == M*64 && d.wg_x == 64 && a.M == int32_t(M) && d.kernarg_bytes == sizeof a);
                        ++top;
                    }
                    if (!t) {
                        const auto mix = [&](uint64_t x) { signature = (signature ^ x)*1099511628211ull; };
                        for (auto x : {d.kernel_object,uint64_t(d.grid_x),uint64_t(d.grid_y),uint64_t(d.wg_x),
                                       uint64_t(d.bar0_epoch),uint64_t(d.system_collective),uint64_t(d.barrier)}) mix(x);
                        for (uint32_t j = 0; j < d.kernarg_bytes; ++j) mix(d.kernarg[j]);
                    }
                }
                if (hc != ((on && !noisy_rank) ? L : 0u) || lg != (on ? L : 0u) || top != ((on && !capped) ? L : 0u)) {
                    std::fprintf(stderr,"M%u opt=%s rank=%u boundary/logits/top6=%zu/%zu/%zu (general=%d capped=%d missing=%d)\n",
                        M,setting ? setting : "unset",t,hc,lg,top,general,capped,noisy_rank);
                    VJ_CHECK(false);
                }
                bar0 = epoch-prev_epoch;
            }
            prev_epoch += bar0;
            cnt[window] = {n,bar0,be->chunks[0]};
        }
        return std::make_pair(std::array<Count,2>{cnt[0],cnt[1]},signature);
    }
};
} // namespace vegajet::vmengine

int main() {
    using vegajet::vmengine::Ds41VerifyBatchBoundaryTest;
    Rng rng;
    for (uint32_t m = 2; m <= 6; ++m) {
        hc_parity(rng,m);
        router_parity(rng,m);
    }
    for (uint32_t m : {4u,6u}) {
        const auto [legacy,h0] = Ds41VerifyBatchBoundaryTest::run(m,nullptr);
        const auto [off,h1] = Ds41VerifyBatchBoundaryTest::run(m,"0");
        const auto [batch,h2] = Ds41VerifyBatchBoundaryTest::run(m,"1");
        VJ_CHECK(h0 == h1 && h0 != h2);
        for (uint32_t w = 0; w < 2; ++w) {
            VJ_CHECK(off[w].total == legacy[w].total && legacy[w].total - batch[w].total == 3*L*(m-1));
            VJ_CHECK(legacy[w].bar0 == 2*L*m && batch[w].bar0 == L*(m+1));
            VJ_CHECK(batch[w].chunks == 1 && batch[w].total < 1983);
            std::printf("M=%u %s: %zu -> %zu launches/rank, %zu -> %zu SYSTEM collectives, %zu -> %zu chunks\n",
                m,w ? "wrap" : "pre-wrap",legacy[w].total,batch[w].total,legacy[w].bar0,batch[w].bar0,legacy[w].chunks,batch[w].chunks);
        }
    }
    Ds41VerifyBatchBoundaryTest::run(4,"1",true); // one rank missing scratch: all ranks keep scalar HC
    Ds41VerifyBatchBoundaryTest::run(4,"1",false,true); // general unpruned selector is equivalent
    Ds41VerifyBatchBoundaryTest::run(4,"1",false,true,true); // capped selector is not
}
