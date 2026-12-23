// SPDX-License-Identifier: AGPL-3.0-only
// clang++ -std=c++17 -O2 -ffp-contract=off -I. -Iinclude tests/test_ds41_verify_combine_rq_cpu.cpp
#include "core/ds41_verify_short.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s:%d %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)
namespace {
namespace sp = vjds41split;
namespace v5 = sp::v5;
constexpr unsigned D = v5::D, H = 4*D;
using Vec = std::vector<float>;
std::mt19937 rng(12345);
Vec sample(unsigned n) {
    Vec x(n);
    for (auto& f : x) f = (int(rng()%65537)-32768) / 32768.f;
    return x;
}
template<class T> bool equal_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size()*sizeof(T));
}
// Reference: one 256-lane workgroup, four independent accumulators per lane.
float reference(const float* x, const float* w, unsigned n) {
    float a[256];
    for (unsigned t = 0; t < 256; ++t) {
        float c[4]{};
        for (unsigned j = 0; j < 4; ++j)
            for (unsigned i = t*4+j; i < n; i += 1024) c[j] = std::fma(x[i], w[i], c[j]);
        a[t] = (c[0]+c[1])+(c[2]+c[3]);
    }
    for (unsigned s = 16; s; s /= 2)
        for (unsigned i = 0; i < 256; ++i) if (i%32 < s) a[i] += a[i+s];
    float sum = a[0];
    for (unsigned i = 32; i < 256; i += 32) sum += a[i];
    return sum;
}
float stripe(const float* x, const float* w, unsigned n, unsigned k) {
    float lane[32];
    for (unsigned t = 0; t < 32; ++t) {
        float d[4]{};
        for (unsigned i = 128*k+4*t; i < n; i += 1024)
            for (unsigned j = 0; j < 4; ++j) d[j] = std::fma(x[i+j], w[i+j], d[j]);
        lane[t] = (d[0]+d[1])+(d[2]+d[3]);
    }
    for (unsigned s = 16; s; s /= 2)
        for (unsigned t = 0; t < s; ++t) lane[t] += lane[t^s];
    return lane[0];
}
float finish(const float* p) { return vjhcmega::ordered8(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]); }
void replay(unsigned M, bool gamma, bool zeros) {
    unsigned N = M*D;
    auto init = sample(4*N), post = sample(4*M), comb = sample(16*M), pre = sample(4*M);
    auto w = sample(24*H), g = sample(D);
    std::array<Vec,3> planes{sample(7*N),sample(7*N),sample(7*N)};
    if (zeros) std::fill(pre.begin(),pre.end(),0.f);
    Vec ref(4*N), hc = init, out(N), sum(N);
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned r = 0; r < 3; ++r) {
            float v = planes[r][i];
            for (unsigned j = 1; j < 7; ++j) v += planes[r][i+j*N];
            float wire = vjf::h2f(vjf::f2h(v));
            sum[i] = r ? sum[i]+wire : wire;
        }
        unsigned m = i/D, j = m*H+i%D;
        for (unsigned k = 0; k < 4; ++k) {
            auto c = comb.data()+m*16+k;
            float v = std::fma(c[0],init[j],c[4]*init[j+D]);
            v = std::fma(c[8],init[j+2*D],v);
            v = std::fma(c[12],init[j+3*D],v);
            ref[j+k*D] = std::fma(post[4*m+k],sum[i],v);
        }
    }
    std::array<std::vector<uint32_t>,3> rx;
    sp::ArArgs a{};
    for (unsigned r = 0; r < 3; ++r) {
        rx[r].resize(3*N);
        a.peer_rx[r] = uintptr_t(rx[r].data());
    }
    a.M = M; a.epoch = 2+gamma; a.write_out = 1; a.rx = a.peer_rx[1];
    a.hc = uintptr_t(hc.data()); a.out = uintptr_t(out.data());
    v5::Weights mix[24];
    for (unsigned j = 0; j < 4*M; ++j) mix[j] = v5::weights(comb.data(),post.data(),j);
    unsigned tiles[40], ready[8]{}, done[6]{};
    std::iota(tiles,tiles+40,0); std::shuffle(tiles,tiles+40,rng);
    Vec part(M*25*8);
    for (auto tile : tiles) {
        for (unsigned r = 0; r < 3; ++r) {
            a.me = r; a.partial = uintptr_t(planes[r].data());
            for (unsigned t = 0; t < 32*M; ++t) v5::push_opt<true>(a,tile,t);
        }
        for (unsigned t = 0; t < 256; ++t) v5::finish_opt_t<true>(a,tile,t,true,mix);
        unsigned k = tile%8;
        if (++ready[k] != 5) continue;
        for (unsigned t = 0; t < M; ++t) {
            unsigned m = (t+k)%M;
            auto h = hc.data()+m*H;
            for (unsigned r = 0; r < 25; ++r)
                part[(25*m+r)*8+k] = stripe(h,r == 24 ? h : w.data()+r*H,H,k);
            ++done[m];
        }
    }
    CHECK(equal_bits(sum,out) && equal_bits(ref,hc));
    Vec dots, want, scale, scales;
    std::vector<int8_t> codes, q8;
    for (unsigned m = 0; m < M; ++m) {
        CHECK(done[m] == 8);
        auto x = ref.data()+m*H, h = hc.data()+m*H, p = pre.data()+m*4;
        // All inputs to unchanged sinkhorn() must match bit for bit.
        for (unsigned r = 0; r < 25; ++r) {
            want.push_back(reference(x,r == 24 ? x : w.data()+H*r,H));
            dots.push_back(finish(part.data()+(25*m+r)*8));
        }
        Vec z(D), raw(D);
        for (unsigned i = 0; i < D; ++i) {
            z[i] = (p[0]*x[i]+p[1]*x[i+D])+(p[2]*x[i+2*D]+p[3]*x[i+3*D]);
            raw[i] = vjf::hc_verify_collapse(p[0],p[1],p[2],p[3],h[i],h[i+D],h[i+2*D],h[i+3*D]);
        }
        float red[8];
        for (unsigned k = 0; k < 8; ++k) red[k] = stripe(raw.data(),raw.data(),D,k);
        float iv = 1.f/std::sqrt(reference(z.data(),z.data(),D)/D+1e-20f);
        float got = 1.f/std::sqrt(finish(red)/D+1e-20f);
        CHECK(equal_bits(z,raw) && !std::memcmp(&iv,&got,4));
        for (unsigned i = 0; i < D; i += 32) {
            float mx = 0, quad[8]{};
            for (unsigned j = i; j < i+32; ++j) {
                if (gamma) { z[j] = z[j]*iv*g[j]; raw[j] = raw[j]*got*g[j]; }
                mx = std::max(mx,std::fabs(z[j]));
                auto& v = quad[(j-i)/4]; v = std::max(v,std::fabs(raw[j]));
            }
            for (unsigned s = 4; s; s /= 2)
                for (unsigned j = 0; j < s; ++j) quad[j] = std::max(quad[j],quad[j^s]);
            scale.push_back(mx*(1.f/127.f)*(gamma ? 1.f : iv));
            scales.push_back(vjf::q8_scale(quad[0])*(gamma ? 1.f : got));
            for (unsigned j = i; j < i+32; ++j) {
                codes.push_back(int8_t(std::clamp(std::rint(z[j]*(mx ? 127.f/mx : 0.f)),-127.f,127.f)));
                q8.push_back(vjf::q8_code(raw[j],quad[0]));
            }
        }
    }
    CHECK(equal_bits(dots,want) && equal_bits(scale,scales) && equal_bits(q8,codes));
    q8[N/2] ^= 1; CHECK(!equal_bits(q8,codes));
}

struct Packet {
    uint64_t kernel_object = 0;
    unsigned grid_x = 40*256, grid_y = 1, grid_z = 1, wg_x = 256, wg_y = 1, wg_z = 1;
    bool barrier = true, system_collective = true, bar0_collective = true, bar0_tropical = false;
    unsigned bar0_tiles = 40, kernarg_bytes = 128;
    unsigned char kernarg[288]{};
};
struct Rank {
    std::map<std::string,uint64_t> ds41_verify_k{{vjcompact::combine_opt,1},{vjsol::pre,2},{vjrq::symbol,3},{vjshort::rq,4}};
    uint64_t ds41_verify_arrivals = 256, ds41_verify_split_scratch = 512;
};
struct Patch { enum Kind { Epoch, Coprune } kind; size_t packet, down_packet; };
void short_test(unsigned M) {
    std::vector<Rank> ranks(3);
    std::vector<std::vector<Packet>> ds(3);
    std::vector<std::vector<Patch>> patches(3,{{Patch::Coprune,80,81}});
    std::vector<std::vector<uint32_t>> cuts(3,{82});
    for (unsigned r = 0; r < 3; ++r) {
        auto& k = ranks[r].ds41_verify_k;
        k[(M == 1 ? vjsol::dense_m1 : vjsol::dense_m2)[vjdensev3::kW4A8]] = 10;
        k[vjmicro::kRmsSymbol] = 11;
        k[vjshort::rms[M-1]] = 12+r;
        vjsol::DualArgs a{};
        a.M = M; a.format = vjdensev3::kW4A8; a.cols = 5120;
        a.rows_a = 1280; a.rows_b = 512; a.y_a = 65536; a.y_b = 131072;
        a.y_a_tok_bytes = 5120; a.y_b_tok_bytes = 2048; a.x = 8192; a.xs = 32768;
        vjmicro::Args b{};
        b.rows[0].base.x = a.y_a; b.rows[0].x = a.y_a_tok_bytes; b.rows[0].base.cols = a.rows_a;
        b.rows[1].base.x = a.y_b; b.rows[1].x = a.y_b_tok_bytes; b.rows[1].base.cols = a.rows_b;
        Packet d; d.system_collective = d.bar0_collective = false;
        d.kernel_object = 10; d.wg_x = vjsol::threads; d.grid_x = d.wg_x*vjsol::grid(a);
        d.kernarg_bytes = sizeof a; std::memcpy(d.kernarg,&a,sizeof a);
        Packet n = d; n.kernel_object = 11; n.wg_x = 256; n.grid_x = 256*vjmicro::kRmsWorkgroups; n.grid_y = M;
        n.kernarg_bytes = sizeof b; std::memcpy(n.kernarg,&b,sizeof b);
        for (unsigned i = 0; i < 40; ++i) ds[r].insert(ds[r].end(), {d,n});
        ds[r].resize(82);
    }
    auto fold = [&] { return vjshort::fold(ds,ranks,patches,cuts,M); };
    ranks[1].ds41_verify_arrivals = 0; CHECK(!fold()); ranks[1].ds41_verify_arrivals = 256;
    cuts[0].push_back(1); patches[1].push_back({Patch::Epoch,2,0}); ds[2][5].grid_y++;
    CHECK(fold() == 37);
    for (unsigned r = 0; r < 3; ++r) {
        CHECK(ds[r][6].kernel_object == 12+r && cuts[r][0] == 45);
        CHECK(patches[r][0].packet == 43 && patches[r][0].down_packet == 44);
        vjshort::Args f; std::memcpy(&f,ds[r][6].kernarg,sizeof f);
        CHECK(f.counter == 256+vjshort::offset && f.dense.M == M && f.rms.rows[1].base.x == f.dense.y_b);
    }
}
void packet_test(unsigned M, bool prep) {
    std::vector<Rank> ranks(3);
    if (prep) for (auto& r : ranks) {
        r.ds41_verify_k.erase(vjsol::pre);
        r.ds41_verify_k[vjmacro::moe_pre6] = 2;
    }
    std::vector<std::vector<Packet>> ds(3,std::vector<Packet>(4));
    std::vector<std::vector<Patch>> patches(3,{{Patch::Epoch,0,0},{Patch::Coprune,2,3}});
    std::vector<std::vector<uint32_t>> cuts(3,{3,UINT32_MAX});
    for (auto& d : ds) {
        sp::ArArgs a{}; a.M = M; a.write_out = 1; a.epoch = 42;
        a.hc = a.partial = a.rx = a.out = a.post = a.comb = a.status = 16;
        for (auto& p : a.peer_rx) p = 32;
        d[0].kernel_object = 1; std::memcpy(d[0].kernarg,&a,sizeof a);
        sp::CombinedArgs b{}; auto& h = b.hc; h.hc = a.hc; h.M = M; h.flags = 4;
        b.arrivals = 256; h.scratch = 512;
        h.pre = h.post = h.comb = h.hc_fn = h.hc_scale = h.hc_base = h.pre_in = h.yq8 = h.yq8s = 64;
        d[1].kernel_object = 2; d[1].grid_x = (prep ? 26 : 25)*256; d[1].grid_y = M;
        d[1].system_collective = d[1].bar0_collective = false;
        d[1].kernarg_bytes = sizeof b; std::memcpy(d[1].kernarg,&b,sizeof b);
    }
    auto fold = [&] { return vjrq::fold(ds,ranks,patches,cuts,M); };
    ds[1][1].grid_x -= 256; CHECK(!fold()); ds[1][1].grid_x += 256;
    ds[2][1].kernel_object = 0; CHECK(!fold()); ds[2][1].kernel_object = 2;
    cuts[0][0] = 1; CHECK(!fold()); cuts[0][0] = 3;
    CHECK(fold() == 1);
    for (unsigned r = 0; r < 3; ++r) {
        CHECK(ds[r].size() == 3 && ds[r][0].kernel_object == (M <= 2 ? 4u : 3u) && ds[r][0].kernarg_bytes == 280);
        CHECK(cuts[r][0] == 2 && patches[r][1].packet == 1 && patches[r][1].down_packet == 2);
        vjrq::Args f; std::memcpy(&f,ds[r][0].kernarg,sizeof f); CHECK(f.ar.epoch == 42);
    }
}
}
int main() {
    setenv("VJ_DS41_VERIFY_SHORT", "1", 1);
    short_test(1); short_test(2); packet_test(1, false);
    packet_test(4, false);
    for (unsigned m = 2; m <= 6; ++m) packet_test(m, true);
    for (unsigned m = 1; m <= 6; ++m)
        for (bool gamma : {false,true}) for (bool zero : {false,true}) replay(m,gamma,zero);
    std::puts("PASS: TP3 packet fold/fallback; M=1..6, 84 rows, residual, 25 statistics, collapse, RMS, Q8 and scales bit-exact; corruption rejected");
}
