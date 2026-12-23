// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only. Single-card local GEMVs, no peer access, no AR or HC.
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "tools/vj_bench_raw_common.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace {
using namespace vjverify;
using namespace vjrawbench;
constexpr unsigned D = kVerifyDim, I = kVerifyInter, U = 10, ring = 4;
constexpr unsigned shared = D*I/32*18;
struct Image {
    unsigned code, stride, plane, bytes;
    std::vector<uint32_t> data;
    explicit Image(bool q2) : code(q2 ? 8 : 12), stride(D*I/32*(code+2)), plane(U*stride),
                            bytes(3*(plane+shared)), data(bytes/4) {
        std::mt19937 rng(419);
        for (unsigned p = 0; p < 3; ++p) for (unsigned e = 0; e <= U; ++e) {
            const unsigned B = (p == 2 ? I : D)/32, rows = p == 2 ? D : I;
            const bool sh = e == U;
            const unsigned words = B*(sh ? 16 : code)/4, row = words+B/2;
            auto* start = data.data()+base(p,e)/4;
            // Repeated 32-row motifs allow a full scalar CPU oracle without
            // replaying an entire layer on the host. Distinct banks per role.
            for (unsigned r = 0; r < 32; ++r) {
                auto* w = start + r*row;
                for (unsigned j = 0; j < words; ++j)
                    w[j] = p ? rng() : (sh ? 0x77777777u : 0xffffffffu);
                const unsigned scale = !p ? 0x2800 : p == 1 ? 0x0800 : 0x1c00;
                const unsigned z = sh ? scale : q2 ? 0x3e00 : 0x4300;
                std::fill(w+words, w+row, scale | (z<<16));
            }
            for (unsigned r = 32; r < rows; r += 32)
                std::memcpy(start + r*row, start, 32*row*4);
        }
    }
    unsigned base(unsigned p, unsigned e) const { return p*(plane+shared) + e*stride; }
    // Decode the row directly, without stripe unpack or GPU dot helpers.
    float dot(unsigned p, unsigned e, unsigned r, const int8_t* x, const float* scale) const {
        const unsigned B = (p == 2 ? I : D)/32, lanes = p == 2 ? 8 : 32;
        const bool sh = e == U;
        const unsigned n = sh ? 4 : code/4;
        const auto* row = data.data()+base(p,e)/4 + r*(B*n+B/2);
        float a[32]{};
        for (unsigned b = 0; b < B; ++b) {
            const unsigned meta = row[B*n+b/2];
            const float s = f16_to_f32(uint16_t(sh && (b&1) ? meta>>16 : meta));
            const auto* w = row + b*n;
            int d = 0, sum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const int c = sh ? q4_code(w[j/8],j) : n == 3 ? int(q3_code(w[0],w[1],w[2],j)) : int((w[j/16]>>(2*(j%16)))&3);
                const int v = x[32*b+j];
                d += c*v; sum += v;
            }
            float& acc = a[b%lanes];
            acc = std::fma(s*(scale ? scale[b] : 1.f), sh ? float(d) : std::fma(-f16_to_f32(meta>>16),float(sum),float(d)), acc);
        }
        for (unsigned d = lanes/2; d; d >>= 1) for (unsigned j = 0; j < d; ++j) a[j] += a[j+d];
        return a[0];
    }
};
void verify(const Image& img, const std::vector<float>& x, const std::vector<int>& ids, const std::vector<float>& route,
            const Buffer& act, const Buffer& y, unsigned M) {
    const unsigned codes = 7*M*I;
    std::vector<uint8_t> expected(act.bytes);
    std::vector<float> out(M*D);
    for (unsigned m = 0; m < M; ++m) {
        std::vector<int8_t> in(x.begin()+m*D,x.begin()+(m+1)*D);
        for (unsigned s = 0; s < 7; ++s) {
            const unsigned e = s == 6 ? U : ids[m*6+s];
            float v[32], mx = 0;
            for (unsigned j = 0; j < 32; ++j) {
                v[j] = vswiglu(img.dot(0,e,j,in.data(),nullptr), img.dot(1,e,j,in.data(),nullptr),10);
                mx = std::max(mx,std::abs(v[j]));
            }
            const float sc = q8_scale(mx);
            std::vector<float> scales(I/32,sc);
            std::vector<int8_t> q(I);
            for (unsigned b = 0; b < I/32; ++b) {
                const unsigned index = (m*7+s)*(I/32)+b;
                int sum = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    const int c = q8_round(v[j], q8_inv(mx));
                    q[b*32+j] = int8_t(c); sum += c;
                    expected[index*32+(s == 6 ? perm_nibble(j) : perm_stripe(j))] = uint8_t(c);
                }
                std::memcpy(expected.data()+codes+4*index,&sc,4);
                std::memcpy(expected.data()+codes+codes/8+4*index,&sum,4);
            }
            for (unsigned j = 0; j < 32; ++j) {
                const float val = img.dot(2,e,j,q.data(),scales.data())*(s == 6 ? 1.f : route[m*6+s]);
                for (unsigned r = j; r < D; r += 32) out[m*D+r] += val;
            }
        }
    }
    if (expected != act.read()) throw std::runtime_error("GU code/scale/sum mismatch vs CPU");
    if (std::memcmp(out.data(),y.read().data(),y.bytes)) throw std::runtime_error("down FP32 mismatch vs CPU");
}
struct Result { double us, gb; };
Result run(const char* dir, bool q2, unsigned M) {
    const bool raw = M == 1;
    const char* obj = q2 ? "vj_ds41_k7_q2_moe.hsaco" : vjds41k7v3::kV2Object;
    const char* compact_obj = M <= 4 ? "vj_ds41_verify_gu_m4_compact.hsaco" : "vj_ds41_verify_gu_m6_compact.hsaco";
    const std::string down_obj = "vj_ds41_verify_down_m" + std::to_string(M) + (q2 ? "_q2.hsaco" : "_v4.hsaco");
    Kernel prep(dir,compact_obj,compact::prep(M));
    Kernel gu(dir,raw ? obj : compact_obj, raw ? (q2 ? "vj_ds41_k7_gu_q2" : vjds41k7v3::kGuV2Symbol) : compact::gu(M,q2));
    Kernel down(dir,raw ? (q2 ? obj : "vj_ds41_k7_compute_bench.hsaco") : down_obj.c_str(),
                raw ? (q2 ? "vj_ds41_k7_down_q2_compute" : vjds41k7v3::kDownV2ComputeSymbol) :
                      (q2 ? compact::down(M) : M == 4 ? downv4::kM4Symbol : downv4::kM6Symbol));
    Image img(q2);
    const unsigned codes = M*7*I;
    Buffer weights(size_t(ring)*img.bytes), x(M*D*4), idx(M*24), w(M*24), act(codes*5/4), y(M*D*4), status(4), scratch(sizeof(v3::GuScratch));
    for (unsigned l = 0; l < ring; ++l) weights.upload(img.data,size_t(l)*img.bytes);
    std::vector<float> input(M*D), route(M*6);
    std::vector<int> ids(M*6);
    // Exact Q8 inputs (scale=1). Positive gate saturates at +10, avoiding
    // host/device transcendental ambiguity; up and down retain random signs.
    for (unsigned i = 0; i < M*D; ++i) input[i] = i%32 ? 1+(i*7+i/D)%11 : 127;
    for (unsigned i = 0; i < M*6; ++i) { ids[i] = i%U; route[i] = (1+i%6)/16.f; }
    x.upload(input); idx.upload(ids); w.upload(route); act.fill(0x55); y.fill(0xaa); status.fill(0);
    auto launch = [&](unsigned l) {
        const uint64_t base = weights + size_t(l%ring)*img.bytes;
        const uint64_t sc = act+codes, sum = sc+codes/8;
        if (raw) {
            vjds41spec::K7GuFusedArgs g{};
            g.gate_img = base; g.up_img = base+img.base(1,0); g.expert_stride = img.stride;
            g.sh_gate_img = base+img.base(0,U); g.sh_up_img = base+img.base(1,U);
            g.x = x; g.idx = idx; g.eaq = act; g.eas = sc; g.easum = sum; g.status = status;
            g.dim = D; g.inter = I; g.q3_stride = img.stride/I; g.w4_stride = shared/I; g.experts = U; g.swiglu_limit = 10;
            gu.launch(g,7*I/32,512);
            vjds41spec::K7DownArgs d{};
            d.down_img = base+img.base(2,0); d.sh_down_img = base+img.base(2,U); d.expert_stride = img.stride;
            d.eaq = act; d.eas = sc; d.easum = sum; d.idx = idx; d.w = w; d.status = status;
            d.inter = I; d.q3_stride = img.stride/D; d.w4_stride = shared/D; d.experts = U;
            d.ar.out = y; d.ar.rows = D; d.ar.tile_rows = vjds41k7v3::v2_tile_rows(D);
            down.launch(d,(D+d.ar.tile_rows-1)/d.ar.tile_rows,512);
        } else {
            v3::GuArgs a{};
            a.scratch = scratch;
            auto& g = a.gu;
            g.M = M; g.gate_img = base; g.up_img = base+img.base(1,0); g.expert_stride = img.stride;
            g.sh_gate_img = base+img.base(0,U); g.sh_up_img = base+img.base(1,U);
            g.flags = kVerifyGuInputFp32; g.xq = x; g.idx = idx; g.eaq = act; g.eas = sc; g.easum = sum; g.status = status;
            g.dim = D; g.inter = I; g.q3_stride = img.stride/I; g.w4_stride = shared/I; g.experts = U; g.swiglu_limit = 10;
            prep.launch(a,v3::gu_prep_grid(M),256); gu.launch(a,compact::kGrid,256);
            downv3::Args d{base+img.base(2,0),img.stride,base+img.base(2,U),act,sc,sum,idx,w,status,y,M,U,0,0,0,0,0};
            down.launch(d,downv3::kGrid,downv3::kThreads);
        }
    };
    launch(0); status_ok(status);
    verify(img,input,ids,route,act,y,M);
    const double us = vjrawbench::time(launch,.45)*1000/layers;
    status_ok(status);
    return {us,3.*((raw ? 6 : U)*img.stride+shared)/(1000*us)};
}
}
int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr,"usage: vj_bench_q2_moe HSACO_DIR\n"); return 2; }
    check(hipSetDevice(0));
    for (unsigned m : {1u,4u,6u}) {
        auto a = run(argv[1],false,m), b = run(argv[1],true,m);
        std::printf("M=%u GU+down local CPU parity=exact Q3=%.2fus %.1f GB/s Q2=%.2fus %.1f GB/s speedup=%.3fx target_1.4x=%s\n",
                    m,a.us,a.gb,b.us,b.gb,a.us/b.us,a.us >= 1.4*b.us ? "yes" : "no");
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
