// SPDX-License-Identifier: AGPL-3.0-only
// CPU numerical replay and real host expansion/template replay; no GPU opens.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "tests/test_common.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unistd.h>

namespace {
namespace d3 = vjverify::downv3;
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace gu3 = vjverify::v3;
constexpr uint32_t K = d3::kBlocks, R = d3::kRouted, S = d3::kSlots, D = d3::kDim;
constexpr uint32_t E = 40, Shared = E;
using Acc = std::array<float, 8>;

struct WBlock { uint32_t q[4]; uint16_t scale, zp; };
struct XBlock { int8_t a[32], staged[32]; float scale; int32_t sum; };
using WRow = std::array<WBlock, K>;
using XRow = std::array<XBlock, K>;

float sum8(Acc a) {
    for (uint32_t off : {4u, 2u, 1u})
        for (uint32_t i = 0; i < off; ++i) a[i] += a[i + off];
    return a[0];
}

// Scalar oracle: unfurl using the original element order, not the packed SDOT4 order.
float reference_dot(bool shared, const WRow& w, const XRow& act) {
    Acc a{};
    for (uint32_t lane = 0; lane < 8; ++lane) {
        for (uint32_t k = lane; k < K; k += 8) {
            int32_t dot = 0;
            const auto& q = w[k].q;
            for (uint32_t e = 0; e < 32; ++e) {
                const int32_t code = shared ? vjverify::q4_code(q[e/8], e) : vjverify::q3_code(q[0], q[1], q[2], e);
                dot += code * act[k].a[e];
            }
            const float zp = vjverify::f16_to_f32(w[k].zp);
            const float x = shared ? float(dot) : float(dot) - zp * float(act[k].sum);
            a[lane] = std::fma(vjverify::f16_to_f32(w[k].scale) * act[k].scale, x, a[lane]);
        }
    }
    return sum8(a);
}

// V3 replay: decode one weight stripe, then consume just the compact LDS
// owners. The two FP32 scale products and the reduction retain k7 order.
void accumulate(bool shared, WBlock w, const std::array<XRow, 6>& lds, uint32_t n, uint32_t k,
                std::array<Acc, 6>& acc) {
    uint32_t stripes[8]{};
    if (shared) {
        for (uint32_t j = 0; j < 8; ++j)
            stripes[j] = ((w.q[j/2] ^ 0x88888888u) >> ((j%2)*4)) & 0x0f0f0f0fu;
    } else vjverify::q3_lanes(w.q[0], w.q[1], w.q[2], stripes);
    for (uint32_t o = 0; o < n; ++o) {
        const auto& x = lds[o][k];
        int32_t dot = 0;
        for (uint32_t j = 0; j < 32; ++j)
            dot += int32_t((stripes[j/4] >> (8*(j%4))) & 255) * x.staged[j];
        const float corrected = shared ? float(dot - 8*x.sum) : float(dot) - vjverify::f16_to_f32(w.zp)*float(x.sum);
        acc[o][k%8] = std::fma(vjverify::f16_to_f32(w.scale)*x.scale, corrected, acc[o][k%8]);
    }
}

struct Group {
    uint32_t expert, count;
    std::array<uint16_t, 6> owners{};
};

void parity() {
    uint32_t random = 0x1234fedcu;
    const auto rng = [&] { random = random * 1664525u + 1013904223u; return random ^ (random >> 11); };
    std::array<XRow, 6*S> x{};
    for (size_t s = 0; s < x.size(); ++s) {
        for (auto& block : x[s]) {
            block.scale = (1 + (rng()%200)) * 0.000061f;
            for (uint32_t e = 0; e < 32; ++e) {
                const int8_t byte = static_cast<int8_t>(int(rng()%255)-127);
                block.a[e] = byte;
                block.staged[s%S == R ? vjverify::perm_nibble(e) : vjverify::perm_stripe(e)] = byte;
                block.sum += byte;
            }
        }
    }
    constexpr uint32_t samples = 3*d3::kRows;
    std::vector<std::array<WRow, E+1>> weights(samples);
    for (auto& row : weights)
        for (auto& ws : row)
            for (uint32_t k = 0; k < K; ++k) {
                auto& w = ws[k];
                for (auto& q : w.q) q = rng();
                // Q3 metadata is shared by adjacent blocks in the row image.
                w.scale = k%2 ? ws[k-1].scale : uint16_t(0x2c00u + rng()%1024);
                w.zp = k%2 ? ws[k-1].zp : uint16_t(0x4200u + rng()%512);
            }

    std::array<bool, 7> seen_n{};
    for (uint32_t M = 1; M <= 6; ++M) {
        bool some_renorm = false;
        for (uint32_t cap : {0u, 8u, 10u}) {
            std::vector<int32_t> ids;
            std::vector<float> raw;
            for (uint32_t m = 0; m < M; ++m) {
                // n=M,3,2,1; repeated slots of e0 within token 0 deliberately
                // point to different activations (first-admitted-slot wins).
                for (int32_t e : {0, m < 3 ? 1 : 3, m < 2 ? 2 : int(12+m), m == 0 ? 0 : int(18+m),
                                  m%2 ? -1 : int(24+m), int(32+m)}) ids.push_back(e);
                for (float w : {0.520f, 0.39f, 0.201f + m*0.003f, 0.13f, 0.0f, 0.032f}) raw.push_back(w);
            }
            vjcoprune::Config cp;
            cp.enabled = cap != 0; cp.k_min = 2; cp.max_unique = cap; cp.w_min = cap == 8 ? 0.10f : 0.04f;
            vjcoprune::HostOutput route;
            VJ_CHECK(vjcoprune::select_host(ids.data(), raw.data(), E, R, M, cp, route));
            const auto active = [&](uint32_t p) { return route.admitted[p] && (cp.enabled || raw[p] != 0.0f); };
            std::array<float, 6*R> rw{};
            for (uint32_t m = 0; m < M; ++m) {
                float sum = 0, kept = 0;
                for (uint32_t s = 0; s < R; ++s) {
                    const uint32_t p = m*R+s;
                    if (ids[p] >= 0) sum += raw[p];
                    if (active(p)) kept += raw[p];
                }
                const float f = cp.enabled && kept > 0 ? sum / kept : 1.0f;
                some_renorm |= f > 1;
                for (uint32_t s = 0; s < R; ++s) rw[m*R+s] = raw[m*R+s] * f;
            }
            uint64_t remaining = 0;
            for (uint32_t p = 0; p < M*R; ++p)
                if (active(p)) remaining |= 1ull << p;
            std::vector<Group> groups;
            while (remaining) {
                Group g{uint32_t(ids[__builtin_ctzll(remaining)]), 0};
                uint64_t pairs = 0;
                for (uint32_t p = 0; p < M*R; ++p)
                    if (active(p) && uint32_t(ids[p]) == g.expert) pairs |= 1ull << p;
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t n = d3::compact(pairs, m, g.owners.data());
                    if (!m) g.count = n;
                    VJ_CHECK(g.count == n);
                }
                seen_n[g.count] = true;
                groups.push_back(g);
                remaining &= ~pairs;
            }
            Group shared{Shared, M};
            for (uint32_t m = 0; m < M; ++m) shared.owners[m] = d3::owner(m, 1u << R);
            groups.push_back(shared);

            std::vector<float> got(d3::partial_bytes(M)/sizeof(float), NAN), want(got);
            for (uint32_t tile : {0u, d3::kGrid/2, d3::kGrid-1}) {
                const uint32_t sample0 = (tile == 0 ? 0u : (tile == d3::kGrid/2 ? 1u : 2u))*d3::kRows;
                float ed[6][S][d3::kRows]{};
                for (const auto& g : groups) {
                    std::array<XRow, 6> lds{};
                    for (uint32_t o = 0; o < g.count; ++o) lds[o] = x[d3::activation_slot(g.owners[o])];
                    for (uint32_t r = 0; r < d3::kRows; ++r) {
                        std::array<Acc, 6> acc{};
                        const auto& w = weights[sample0+r][g.expert];
                        for (uint32_t k = 0; k < 8; ++k) {
                            auto current = w[k], next = w[k+8];
                            for (uint32_t kc = 0; kc < 3; ++kc) {
                                accumulate(g.expert == Shared, current, lds, g.count, k+8*kc, acc);
                                current = next;
                                if (!kc) next = w[k+16];
                            }
                        }
                        for (uint32_t o = 0; o < g.count; ++o) {
                            const uint16_t owner = g.owners[o];
                            const uint32_t m = d3::token_of(owner);
                            for (uint32_t s = 0; s < S; ++s)
                                if ((d3::slots_of(owner) >> s) & 1u)
                                    ed[m][s][r] = sum8(acc[o]) * (s < R ? rw[m*R+s] : 1.0f);
                        }
                    }
                }
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < d3::kRows; ++r) {
                        float ref[S]{};
                        for (uint32_t s = 0; s < R; ++s) {
                            const auto p = m*R+s;
                            if (!active(p)) continue;
                            const int32_t e = ids[p];
                            uint32_t first = 0;
                            while (!active(m*R+first) || ids[m*R+first] != e) ++first;
                            ref[s] = reference_dot(false, weights[sample0+r][e], x[m*S+first]) *
                                     (cp.enabled ? route.w_hat[p] : raw[p]);
                        }
                        ref[R] = reference_dot(true, weights[sample0+r][Shared], x[m*S+R]);
                        const size_t dst = m*D + tile*d3::kRows + r;
                        want[dst] = ref[0];
                        for (uint32_t s = 1; s < S; ++s) want[dst] += ref[s];
                        got[dst] = vjverify::combine7(ed[m][0][r], ed[m][1][r], ed[m][2][r], ed[m][3][r],
                                                      ed[m][4][r], ed[m][5][r], ed[m][6][r]);
                    }
                }
            }
            VJ_CHECK(!std::memcmp(got.data(), want.data(), d3::partial_bytes(M)));
            // Deliberate last-tile corruption must not pass the comparison.
            uint32_t bits;
            std::memcpy(&bits, &got.back(), sizeof bits);
            bits ^= 1u;
            std::memcpy(&got.back(), &bits, sizeof bits);
            VJ_CHECK(std::memcmp(got.data(), want.data(), d3::partial_bytes(M)) != 0);
        }
        if (M > 1) VJ_CHECK(some_renorm);
    }
    VJ_CHECK(seen_n[1] && seen_n[2] && seen_n[3] && seen_n[6]);
}
} // namespace

namespace vegajet::vmengine {
namespace {
constexpr uint64_t V = 0x100000, B = 0x800000, IO = 0xa000, PAIRS = 0xb000;
constexpr uint64_t X = V, XS = V+0x8000, XSUM = XS+1024, IDX = XSUM+1024, W = IDX+64,
                   EAQ = V+0x9000, EAS = EAQ+8192, EASUM = EAS+1024,
                   FO = V+0xc000, HC = V+0x12000, POST = HC+0x16000, COMB = POST+64;
constexpr uint64_t Rx(uint32_t r) { return 0x10000000ull + r*0x200000ull; }
constexpr uint64_t SplitRx(uint32_t r) { return Rx(r)+0x100000; }
constexpr uint64_t Flag(uint32_t r) { return Rx(r)+0x1f0000; }
constexpr uint64_t Partial(uint32_t r) { return 0x50000000ull + r*0x100000ull; }
constexpr uint64_t batch_va(uint64_t scalar) { return B+(scalar-V)*6; }
constexpr uint64_t Gu = 30, GuPrep = 31, FusedDown = 41, Gemv = 42, Post = 43;
using Trace = std::array<std::vector<BatchDispatch>, b::kTp>;

struct Capture final : MockBackend {
    Capture() : MockBackend(b::kTp, 4096, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool download(uint32_t, void* dst, uint64_t va, size_t n, std::string*) override {
        VJ_CHECK(va == IO || va == PAIRS);
        std::memset(dst, 0, n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string*) override {
        VJ_CHECK(ds.size() <= preflight_guards::kAqlVerifyChunkCapPackets);
        std::vector<kfd::AqlPrebakedDispatch> spec(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) {
            spec[i].kernargs = ds[i].kernarg; spec[i].kernarg_bytes = ds[i].kernarg_bytes;
            spec[i].barrier = ds[i].barrier; spec[i].system_collective = ds[i].system_collective;
        }
        const auto heads = kfd::prebaked_dispatch_headers(spec.data(), spec.size(), true);
        for (size_t i = 0; i < heads.size(); ++i) {
            const auto scope = ds[i].kernel_object == FusedDown || ds[i].kernel_object == Post ?
                               kfd::kFenceScopeSystem : kfd::kFenceScopeAgent;
            VJ_CHECK(heads[i] == kfd::make_aql_header(kfd::kPacketTypeKernelDispatch,true,scope,scope));
        }
        packets[rank].insert(packets[rank].end(), ds.begin(), ds.end());
        return true;
    }
    Trace packets;
};

template <class A> A unpack(const BatchDispatch& d) {
    VJ_CHECK(d.kernarg_bytes == sizeof(A));
    A a;
    std::memcpy(&a, d.kernarg, sizeof a);
    return a;
}

template <class A> void check_cp(const A& a, bool enabled, uint32_t cap, float wmin) {
    VJ_CHECK(a.coprune_flags == (enabled ? vjcoprune::kFlagEnabled : 0u));
    VJ_CHECK(a.coprune_kmin == 2 && a.coprune_max_unique == cap && a.coprune_wmin == wmin);
}
} // namespace

struct Ds41VerifyDownV3Test {
    static void run(uint32_t M, bool gu_v3, bool ar_v3 = false, bool v4 = false, bool q2 = false, bool sol = false) {
        ::setenv("VJ_DS41_Q2_MOE_LAYERS", q2 ? "2" : "", 1);
        ::setenv("VJ_DS41_Q2_DOWN", q2 ? "1" : "0", 1);
        ::unsetenv("VJ_DS41_VERIFY_SOL_V2");
        ::unsetenv("VJ_DS41_VERIFY_DOWN_V3");
        ::unsetenv("VJ_DS41_VERIFY_DOWN_V4");
        namespace d4 = vjverify::downv4;
        const auto* down_objects = v4 ? d4::kObjects : d3::kObjects;
        const char* gemv_symbol = sol ? vjsol::down : v4 ? (M <= 4 ? d4::kM4Symbol : d4::kM6Symbol) :
                                       (M <= 4 ? d3::kM4Symbol : d3::kM6Symbol);
        constexpr uint32_t Layers = 2;
        const char* ar_sym = ar_v3 ? sp::kArV3Kernel : sp::kArKernel;
        const char* ar_obj = ar_v3 ? sp::kArV3Object : sp::kObjects[0];
        const uint32_t ar_tiles = ar_v3 ? sp::kArV3Tiles : b::kTiles;
        const uint32_t ar_threads = ar_v3 ? sp::kArV3Threads : sp::kArThreads;
        ::setenv("VJ_DS41_VERIFY_AR_POST_V3", ar_v3 ? "1" : "0", 1);
        ::unsetenv("VJ_DS41_VERIFY_AR_POST_V2");
        ::setenv("VJ_DS41_VERIFY_HOST_FAST", "1", 1);
        ::setenv("VJ_DS41_VERIFY_MRI", "1", 1);
        ::setenv("VJ_DS41_VERIFY_GU_WOA_V3", gu_v3 ? "1" : "0", 1);
        ::unsetenv("VJ_DS41_FAST_VERIFY");
        ::unsetenv("VJ_DS41_VERIFY_MOE_V2");
        ::unsetenv("VJ_DS41_VERIFY_AR_POST_SPLIT");
        ::unsetenv("VJ_DS41_VERIFY_BATCH_BOUNDARY");
        ::unsetenv("VJ_DS41_VERIFY_BATCH_ROUTER");
        VmEngine e;
        auto mock = std::make_shared<Capture>();
        e.be_ = mock;
        char file[] = "verify-down-emb-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        VJ_CHECK(e.emb_fd_ >= 0);
        ::unlink(file);
        const float token = 0;
        VJ_CHECK(::write(e.emb_fd_, &token, sizeof(token)) == sizeof(token));
        e.emb_rows_ = e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_type_ = 0;
        e.plan_.n_layers = 16;
        Replica r;
        r.ranks = {0, 1, 2}; r.st.resize(b::kTp);
        for (uint32_t t = 0; t < b::kTp; ++t) {
            auto& s = r.st[t];
            s.ds41_verify = s.hy4_hybrid = s.hy4_verify = s.batch_eligible = true;
            s.batch_M = 6; s.values = V; s.values_bytes = 0x30000; s.batch_values = B;
            s.ds41_verify_layout.bytes_per_token = s.values_bytes;
            s.io = IO; s.batch_toks_va = PAIRS;
            s.ds41_verify_k = {{M <= 4 ? vjverify::kVjVerifyGuM4Symbol : vjverify::kVjVerifyGuM6Symbol, Gu},
                               {M <= 4 ? vjverify::kVjVerifyDownM4Symbol : vjverify::kVjVerifyDownM6Symbol, FusedDown},
                               {M <= 4 ? gu3::kGuM4Symbol : gu3::kGuM6Symbol, Gu},
                               {M <= 4 ? gu3::kGuPrepM4Symbol : gu3::kGuPrepM6Symbol, GuPrep},
                               {gemv_symbol, Gemv}, {ar_sym, Post}};
            if (q2) {
                s.ds41_verify_k[vjverify::compact::gu(M, true)] = Gu;
                s.ds41_verify_k[vjverify::compact::prep(M)] = GuPrep;
                s.ds41_verify_k[vjverify::compact::down(M)] = Gemv + 100;
            }
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            s.rx = Rx(t); s.flag = Flag(t); s.rx_bytes = SplitRx(t)-Rx(t);
            s.ds41_verify_boundary_rx = SplitRx(t);
            s.ds41_verify_v3_scratch = Partial(t);
            s.ds41_verify_v3_scratch_bytes = sol ? vjsol::down_bytes(M) : d3::partial_bytes(M);
            if (sol) s.ds41_verify_k[vjsol::combine] = 44;
        }
        const auto span = [](uint64_t va, uint64_t n) { return ds41rows::Span{va,n,va-V}; };
        const auto append = [&](RankState& s, const auto& a, uint32_t li) {
            s.op_launch.push_back(li);
            s.prog_host.emplace_back().opcode = vm::RmsF32;
            auto& sd = s.standalone.emplace_back();
            sd.launch = li; sd.kernel_object = 99; sd.grid_x = sd.wg_x = 256; sd.grid_y = 1;
            sd.kernarg_bytes = sizeof a;
            const auto* p = reinterpret_cast<const uint8_t*>(&a);
            s.standalone_args->emplace_back(p, p+sizeof a);
        };
        for (uint32_t l = 0; l < Layers; ++l) {
            constexpr uint32_t Q3 = K*14, W4 = K*18;
            auto& g = e.plan_.launches.emplace_back();
            g.layer = l+2; g.tag = l ? vmds41::kTagK7Q2 : vmds41::kTagK7Gu;
            g.kernel = vmplan::Kernel::Ds41K7; g.ops = {vm::ActMulQ8};
            if (!l && q2) g.attrs["q2_moe"] = 1;
            auto& d = e.plan_.launches.emplace_back();
            if (!l && q2) d.attrs["q2_down"] = 1;
            d.layer = l+2; d.tag = vmds41::kTagK7Down; d.kernel = vmplan::Kernel::Ds41K7; d.ops = {vm::ArTile};
            for (uint32_t t = 0; t < b::kTp; ++t) {
                auto& s = r.st[t];
                vjds41spec::K7GuArgs gu{};
                gu.gate_img = 0x22000000; gu.up_img = 0x23000000; gu.expert_stride = D*Q3;
                gu.sh_gate_img = 0x24000000; gu.sh_up_img = 0x25000000;
                gu.xq = X; gu.xs = XS; gu.xsum = XSUM; gu.idx = IDX;
                gu.eaq = EAQ; gu.eas = EAS; gu.easum = EASUM; gu.status = IO+offsetof(IoBlock,status);
                gu.dim = D; gu.inter = K*32; gu.q3_stride = D/32*14; gu.w4_stride = D/32*18;
                gu.experts = E; gu.swiglu_limit = 10;
                // Q2's producer remains per-token; only the token-local
                // rebasing matters to the mock backend.
                if (l) append(s, uint64_t{EAQ}, 2*l);
                else if (q2) {
                    vjds41spec::K7GuFusedArgs f{};
                    f.gate_img = gu.gate_img; f.up_img = gu.up_img; f.expert_stride = D*K*10;
                    f.sh_gate_img = gu.sh_gate_img; f.sh_up_img = gu.sh_up_img;
                    f.x = X; f.idx = IDX; f.eaq = EAQ; f.eas = EAS; f.easum = EASUM; f.status = gu.status;
                    f.dim = D; f.inter = K*32; f.q3_stride = D/32*10; f.w4_stride = D/32*18;
                    f.experts = E; f.swiglu_limit = 10;
                    append(s, f, 2*l);
                } else append(s, gu, 2*l);
                s.ds41_verify_layout.launches.push_back({span(X,q2 && !l ? D*4 : D),span(XS,D/8),span(XSUM,D/8),span(IDX,R*4),
                    span(EAQ,S*K*32),span(EAS,S*K*4),span(EASUM,S*K*4)});
                vjds41spec::K7DownArgs dn{};
                dn.down_img = 0x26000000; dn.sh_down_img = 0x35000000; dn.expert_stride = D*Q3;
                dn.eaq = EAQ; dn.eas = EAS; dn.easum = EASUM; dn.idx = IDX; dn.w = W; dn.status = gu.status;
                dn.inter = K*32; dn.q3_stride = Q3; dn.w4_stride = W4; dn.experts = E;
                if (q2 && !l) { dn.q3_stride = K*10; dn.expert_stride = D*K*10; }
                if (!l) { dn.hc = HC; dn.post = POST; dn.comb = COMB; }
                dn.ar.out = dn.ar.partial = FO; dn.ar.rx = Rx(t); dn.ar.flag = Flag(t);
                dn.ar.n = b::kTp; dn.ar.me = t; dn.ar.rows = D; dn.ar.tile_rows = 88;
                for (uint32_t j = 0; j < b::kTp; ++j) { dn.ar.peer_rx[j] = Rx(j); dn.ar.peer_flag[j] = Flag(j); }
                append(s, dn, 2*l+1);
                s.ds41_verify_layout.launches.push_back({span(EAQ,S*K*32),span(EAS,S*K*4),span(EASUM,S*K*4),
                    span(IDX,R*4),span(W,R*4),span(FO,D*4),span(HC,D*16),span(POST,16),span(COMB,64)});
            }
        }
        for (auto& s : r.st) s.body_op_end = {static_cast<uint32_t>(s.prog_host.size())};

        // Flip within the same replica/shape, revisit both cache keys, and
        // change CoPrune on a hit so stale captured bytes cannot pass.
        const char* values[] = {nullptr, "0", "1", "1", "0", "1"};
        Trace old{};
        uint32_t previous = 0;
        char log_name[] = "verify-down-log-XXXXXX";
        const int log = ::mkstemp(log_name), saved = ::dup(STDERR_FILENO);
        VJ_CHECK(log >= 0 && saved >= 0);
        ::unlink(log_name);
        VJ_CHECK(::dup2(log, STDERR_FILENO) >= 0);
        int32_t toks[6]{}, preds[6]{};
        std::string why;
        for (uint32_t w = 0; w < std::size(values); ++w) {
            const char* env = sol ? "VJ_DS41_VERIFY_SOL_V2" : v4 ? "VJ_DS41_VERIFY_DOWN_V4" : "VJ_DS41_VERIFY_DOWN_V3";
            if (values[w]) ::setenv(env, values[w], 1);
            else ::unsetenv(env);
            if (v4 && w == 3) ::setenv("VJ_DS41_VERIFY_DOWN_V3", "1", 1); // v4 takes precedence
            else if (v4) ::unsetenv("VJ_DS41_VERIFY_DOWN_V3");
            else ::unsetenv("VJ_DS41_VERIFY_DOWN_V4");
            const bool split = q2 || w == 2 || w == 3 || w == 5;
            Ds41VerifyPass pass;
            pass.cp.enabled = w == 2 || w == 3;
            pass.cp.max_unique = w == 2 ? 8 : w == 3 ? 10 : 0;
            pass.cp.w_min = w == 2 ? 0.1f : w == 3 ? 0.04f : 0.f;
            VJ_CHECK(vmds41::verify_down_split_on() == split);
            VJ_CHECK(vmds41::verify_down_v4_on() == (v4 && split));
            const auto objects = vmds41::verify_split_objects(false);
            if (split) {
                VJ_CHECK(objects[0] && std::strcmp(objects[0], ar_obj) == 0);
                if (sol) VJ_CHECK(!objects[3] && !objects[4]);
                else {
                    VJ_CHECK(objects[3] && std::strcmp(objects[3], down_objects[0]) == 0);
                    VJ_CHECK(objects[4] && std::strcmp(objects[4], down_objects[1]) == 0);
                }
            } else for (const char* o : objects) VJ_CHECK(!o);
            VJ_CHECK(!objects[1] && !objects[2]);
            const auto both = vmds41::verify_split_objects(true);
            for (size_t j = 0; j < std::size(sp::kObjects); ++j)
                VJ_CHECK(both[j] && std::strcmp(both[j], j ? sp::kObjects[j] : ar_obj) == 0);
            mock->packets = {};
            if (!e.prefill_chunk(r, toks, 8+w*M, M, &why, preds, true, false, 0, &pass)) {
                ::dup2(saved, STDERR_FILENO);
                std::fprintf(stderr,"prefill_chunk: %s\n",why.c_str()); VJ_CHECK(false);
            }
            VJ_CHECK(pass.pruned == pass.cp.enabled);
            const uint32_t extra = unsigned(split) * (sol ? 2 : 1);
            const uint32_t k7_count = 2u + unsigned(gu_v3) + extra;
            const uint32_t q2_count = M + 1u + extra;
            for (uint32_t t = 0; t < b::kTp; ++t) {
                VJ_CHECK(mock->packets[t].size() == k7_count+q2_count);
                for (uint32_t l = 0; l < Layers; ++l) {
                    const uint32_t base = l ? k7_count : 0u, stride = l ? q2_count : k7_count;
                    const auto* ds = &mock->packets[t][base];
                    if (l) {
                        for (uint32_t m = 0; m < M; ++m)
                            VJ_CHECK(ds[m].kernel_object == 99 && unpack<uint64_t>(ds[m]) == batch_va(EAQ)+m*S*K*32);
                    } else {
                        VJ_CHECK(ds[0].kernel_object == (gu_v3 ? GuPrep : Gu));
                        const auto g = gu_v3 ? unpack<gu3::GuArgs>(ds[0]).gu : unpack<vjverify::VerifyGuMArgs>(ds[0]);
                        check_cp(g, pass.cp.enabled, pass.cp.max_unique, pass.cp.w_min);
                        if (gu_v3) {
                            VJ_CHECK(ds[1].kernel_object == Gu);
                            if (q2) {
                                VJ_CHECK(ds[1].grid_x == vjverify::compact::kGrid*256 && ds[1].wg_x == 256);
                                VJ_CHECK(g.q3_stride == 1600 && g.M == M && g.flags == vjverify::kVerifyGuInputFp32);
                            }
                            VJ_CHECK(unpack<gu3::GuArgs>(ds[1]).gu.coprune_flags == 0);
                        }
                    }
                    const auto& ar = ds[stride-1];
                    VJ_CHECK(ar.bar0_epoch == previous+l+1 && ar.bar0_va == batch_va(FO));
                    VJ_CHECK(ar.bar0_collective && ar.system_collective && ar.barrier);
                    for (uint32_t i = 0; i < stride; ++i) {
                        const auto& a = ds[i]; const auto& root = mock->packets[0][base+i];
                        VJ_CHECK(a.kernel_object == root.kernel_object && a.grid_x == root.grid_x && a.grid_y == root.grid_y &&
                                 a.wg_x == root.wg_x && a.barrier == root.barrier && a.kernarg_bytes == root.kernarg_bytes &&
                                 a.bar0_tiles == root.bar0_tiles && a.bar0_epoch == root.bar0_epoch &&
                                 a.bar0_collective == root.bar0_collective && a.system_collective == root.system_collective);
                    }
                    if (split) {
                        if (sol) {
                            const auto& reduce = ds[stride-2];
                            VJ_CHECK(reduce.kernel_object == 44 && reduce.barrier && !reduce.system_collective);
                            VJ_CHECK(reduce.grid_x == M*D/4 && reduce.wg_x == 64 && unpack<d3::Args>(reduce).partial == Partial(t));
                        }
                        const auto& gemv = ds[stride-2-unsigned(sol)];
                        VJ_CHECK(gemv.kernel_object == (q2 && !l ? Gemv+100 : Gemv) && gemv.wg_x == d3::kThreads &&
                                 gemv.grid_x == (sol ? vjsol::workers : d3::kGrid)*d3::kThreads && !gemv.system_collective && gemv.barrier);
                        const auto a = unpack<d3::Args>(gemv);
                        check_cp(a, !l && pass.cp.enabled, l ? 0u : pass.cp.max_unique, l ? 0.f : pass.cp.w_min);
                        VJ_CHECK(a.M == M && a.partial == Partial(t) && a.idx == batch_va(IDX) && a.w == batch_va(W) &&
                                 a.eaq == batch_va(EAQ) && a.eas == batch_va(EAS) && a.easum == batch_va(EASUM));
                        VJ_CHECK(ar.kernel_object == Post && ar.bar0_tiles == ar_tiles && ar.wg_x == ar_threads &&
                                 ar.grid_x == ar_tiles*ar_threads);
                        const auto p = unpack<sp::ArArgs>(ar);
                        VJ_CHECK(p.write_out && p.M == M && p.me == t && p.epoch == ar.bar0_epoch &&
                                 p.rx == SplitRx(t) && p.flag == Flag(t) && p.partial == a.partial && p.out == batch_va(FO));
                        VJ_CHECK(p.hc == (!l ? batch_va(HC) : 0) && p.post == (!l ? batch_va(POST) : 0) &&
                                 p.comb == (!l ? batch_va(COMB) : 0));
                        for (uint32_t j = 0; j < b::kTp; ++j)
                            VJ_CHECK(p.peer_rx[j] == SplitRx(j) && p.peer_flag[j] == Flag(j));
                    } else {
                        VJ_CHECK(ar.kernel_object == FusedDown && ar.wg_x == 1024 &&
                                 ar.grid_x == vjverify::verify_down_grid()*1024);
                        auto dn = unpack<vjverify::VerifyDownMArgs>(ar);
                        VJ_CHECK(ar.bar0_epoch == dn.ar.epoch && dn.ar.rx == Rx(t) && dn.ar.partial == dn.ar.out);
                        if (w) {
                            const auto& ref = old[t][base+stride-1];
                            dn.ar.epoch = unpack<vjverify::VerifyDownMArgs>(ref).ar.epoch;
                            VJ_CHECK(!std::memcmp(&dn, ref.kernarg, sizeof dn));
                        }
                    }
                }
            }
            if (!w) old = mock->packets;
            previous += Layers;
        }
        std::fflush(stderr);
        VJ_CHECK(::dup2(saved, STDERR_FILENO) >= 0);
        ::close(saved);
        const auto len = ::lseek(log, 0, SEEK_END);
        VJ_CHECK(len > 0);
        std::string mri(size_t(len), '\0');
        VJ_CHECK(::pread(log, mri.data(), mri.size(), 0) == len);
        ::close(log);
        const auto hit = mri.find("[ds41-verify-mri] pos=" + std::to_string(8+3*M) + " M=" + std::to_string(M) + " route=");
        VJ_CHECK(hit != std::string::npos &&
                 mri.substr(hit, mri.find('\n', hit)-hit).find("template_hits=6 template_builds=0") != std::string::npos);

        // Incompatible rank-local allocations must fail before any rank submits.
        ::setenv("VJ_DS41_VERIFY_HOST_FAST", "0", 1);
        ::unsetenv("VJ_DS41_VERIFY_MRI");
        mock->packets = {};
        r.st[1].ds41_verify_v3_scratch = batch_va(FO);
        VJ_CHECK(!e.prefill_chunk(r, toks, 40, M, &why, preds, true));
        VJ_CHECK(why.find("aliases a live operand") != std::string::npos);
        for (const auto& rank : mock->packets) VJ_CHECK(rank.empty());
        r.st[1].ds41_verify_v3_scratch = Partial(1);
        r.st[1].ds41_verify_v3_scratch_bytes -= sizeof(float);
        VJ_CHECK(!e.prefill_chunk(r, toks, 40, M, &why, preds, true));
        VJ_CHECK(why.find("undersized FP32 partial scratch") != std::string::npos);
        for (const auto& rank : mock->packets) VJ_CHECK(rank.empty());
    }
};
} // namespace vegajet::vmengine

int main() {
    parity();
    vegajet::vmengine::Ds41VerifyDownV3Test::run(4, false);
    vegajet::vmengine::Ds41VerifyDownV3Test::run(6, true);
    vegajet::vmengine::Ds41VerifyDownV3Test::run(6, true, true);
    vegajet::vmengine::Ds41VerifyDownV3Test::run(4, false, false, true);
    vegajet::vmengine::Ds41VerifyDownV3Test::run(6, true, true, true);
    for (unsigned m : {4u, 6u}) vegajet::vmengine::Ds41VerifyDownV3Test::run(m, true, true, true, true, false);
    for (unsigned m = 2; m <= 6; ++m) vegajet::vmengine::Ds41VerifyDownV3Test::run(m, true, true, false, false, true);
    std::puts("verify down: bit-exact CPU partials M=1..6; v3/v4/q2/SOL TP=3 dispatch + template replay");
}
