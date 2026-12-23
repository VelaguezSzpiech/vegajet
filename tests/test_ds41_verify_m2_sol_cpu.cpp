// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v5.hip"
#include "ops/kernels/vj_ds41_verify_m2_sol.hip"
#include "ops/kernels/vj_ds41_rms_quant.hip"
#include "core/ds41_verify_short.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <map>
#include <random>

namespace {
struct Packet {
    uint64_t kernel_object = 0;
    unsigned grid_x = 1, grid_y = 1, grid_z = 1, wg_x = 1, wg_y = 1, wg_z = 1;
    bool barrier = true, system_collective = false, bar0_collective = false, bar0_tropical = false;
    unsigned kernarg_bytes = 0;
    unsigned char kernarg[288]{};
};
struct Rank {
    std::map<std::string,uint64_t> ds41_verify_k{{vjsol::dense_m2[vjdensev3::kW4A8],1},
                                               {vjmicro::kRmsSymbol,2},{vjshort::m2_sol,3}};
    uint64_t ds41_verify_arrivals = 256;
};
struct Patch { enum Kind { Epoch, Coprune } kind; unsigned packet, down_packet; };
void dispatch() {
    vjsol::DualArgs a{};
    a.M = 2; a.format = vjdensev3::kW4A8; a.cols = 5120;
    a.rows_a = 1280; a.rows_b = 512; a.y_a = 65536; a.y_b = 131072;
    a.y_a_tok_bytes = a.x_tok_bytes = 5120; a.y_b_tok_bytes = 2048; a.xs_tok_bytes = 640;
    a.x = 8192; a.xs = 32768; a.w_a = a.ws_a = a.w_b = a.ws_b = 1048576;
    vjmicro::Args b{};
    b.rows[0].base.x = a.y_a; b.rows[0].x = a.y_a_tok_bytes; b.rows[0].base.cols = a.rows_a;
    b.rows[1].base.x = a.y_b; b.rows[1].x = a.y_b_tok_bytes; b.rows[1].base.cols = a.rows_b;
    Packet d, n;
    d.kernel_object = 1; d.wg_x = vjsol::threads; d.grid_x = d.wg_x*vjsol::grid(a);
    d.kernarg_bytes = sizeof a; std::memcpy(d.kernarg,&a,sizeof a);
    n.kernel_object = 2; n.wg_x = 256; n.grid_x = 256*vjmicro::kRmsWorkgroups; n.grid_y = 2;
    n.kernarg_bytes = sizeof b; std::memcpy(n.kernarg,&b,sizeof b);
    std::vector<Rank> ranks(3);
    std::vector<std::vector<Packet>> ds(3);
    std::vector<std::vector<Patch>> patches(3,{{Patch::Coprune,80,81}});
    std::vector<std::vector<uint32_t>> cuts(3,{82});
    for (auto& v : ds) {
        for (unsigned i = 0; i < 40; ++i) v.insert(v.end(), {d,n});
        v.resize(505);
    }
    auto fold = [&](unsigned m) { return vjshort::fold_sol(ds,ranks,patches,cuts,m); };
    VJ_CHECK(!fold(1) && !fold(3));
    ranks[1].ds41_verify_arrivals = 0; VJ_CHECK(!fold(2)); ranks[1].ds41_verify_arrivals = 256;
    const auto original = ds;
    cuts[0].push_back(1); patches[1].push_back({Patch::Epoch,2,0}); ds[2][5].grid_y++;
    VJ_CHECK(fold(2) == 37);
    ds = original; cuts.assign(3,{82}); patches.assign(3,{{Patch::Coprune,80,81}});
    VJ_CHECK(fold(2) == 40 && !fold(2));
    for (unsigned r = 0; r < 3; ++r) {
        VJ_CHECK(ds[r].size() == 465 && cuts[r][0] == 42 && patches[r][0].down_packet == 41);
        const auto& p = ds[r][39];
        VJ_CHECK(p.kernel_object == 3 && p.wg_x == 384 && p.grid_x == 384*vjsol::grid(a));
        vjshort::Args f; std::memcpy(&f,p.kernarg,sizeof f);
        VJ_CHECK(f.counter == 256+vjshort::offset && f.rms.rows[1].base.x == f.dense.y_b);
    }
}

template<class T> uint64_t va(std::vector<T>& v) { return reinterpret_cast<uintptr_t>(v.data()); }
void replay(unsigned n, unsigned mode, unsigned hw) {
    namespace tb = vjds41trunk_b;
    constexpr unsigned K = 160, F = vjdensev3::kW4A8;
    std::mt19937 rng(718+n);
    std::vector<unsigned> w(n*K*4), x(2*K*8);
    std::vector<uint16_t> ws(n*K);
    std::vector<float> xs(2*K), ref(2*n), got(2*n), norm(n,1.f);
    for (auto& v : w) v = rng();
    for (auto& v : x) v = rng();
    for (auto& v : ws) v = 0x2400 + rng()%1024;
    for (auto& v : xs) v = (1+rng()%1024)/8192.f;
    vjdensev3::Args a{va(w),va(ws),va(x),va(xs),va(ref),n,5120,F,0,2,5120,640,n*4};
    auto dual = vjsol::single(a);
    auto cache = x;
    for (unsigned i = 0; i < cache.size(); i += 2) vjm2sol::perm8(cache[i],cache[i+1]);
    for (unsigned row = 0; row < n; ++row) {
        float gold[8][2]{}, split[8][2]{};
        for (unsigned i = 0; i < K; i += vjsol::span<F>) {
            vjsol::Tile<2,F> tile{};
            for (unsigned t = 0; t < 192; ++t) vjsol::stage(tile,dual,t,i);
            for (unsigned j = 0; j < 8; ++j)
                vjsol::product(tile,tb::tb_make_srd(va(w)),tb::tb_make_srd(va(ws)),row*K+i+j,j,gold[j],K-i);
        }
        for (unsigned k = 0; k < K; ++k) for (unsigned m = 0; m < 2; ++m) {
            unsigned p = row*K+k;
            int dot = 0;
            for (unsigned h = 0; h < 2; ++h) {
                auto u = &cache[(m*K+k)*8+h*4];
                dot += vjm2sol::half_dot(w[p*4+h*2],w[p*4+h*2+1],u[0],u[1],u[2],u[3]);
            }
            auto& lane = split[k%8][m];
            lane = std::fma(float(dot),tb::tb_f16(ws[p])*xs[m*K+k],lane);
        }
        for (unsigned m = 0; m < 2; ++m) {
            for (unsigned r = 4; r; r /= 2) for (unsigned j = 0; j < r; ++j) {
                gold[j][m] += gold[j+r][m]; split[j][m] += split[j+r][m];
            }
            ref[m*n+row] = gold[0][m]; got[m*n+row] = split[0][m];
        }
    }
    VJ_CHECK(!std::memcmp(ref.data(),got.data(),ref.size()*4));
    for (unsigned m = 0; m < 2; ++m) {
        std::vector<float> o(n), s(n/16), oo(n), ss(n/16);
        std::vector<int8_t> q(n), qq(n);
        vjrmsq::vj_ds41_rms_quant_cpu({va(ref)+4*m*n,va(norm),va(o),va(q),va(s),n,mode,1e-20f,0,0});
        vjrmsq::vj_ds41_rms_quant_cpu({va(got)+4*m*n,va(norm),va(oo),va(qq),va(ss),n,mode,1e-20f,0,0});
        std::vector<unsigned> owners(n/32);
        for (unsigned h = 0; h < hw; ++h) for (unsigned b = h; b < n/32; b += hw) ++owners[b];
        for (auto count : owners) VJ_CHECK(count == 1);
        VJ_CHECK(q == qq && !std::memcmp(s.data(),ss.data(),s.size()*4) && !std::memcmp(o.data(),oo.data(),4*n));
        VJ_CHECK(std::max_element(o.begin(),o.end())-o.begin() == std::max_element(oo.begin(),oo.end())-oo.begin());
        qq[0] ^= 1; VJ_CHECK(q != qq);
    }
}
} // namespace
int main() {
    dispatch(); replay(1280,0,4); replay(512,2,2); replay(1280,1,4);
    return 0;
}
