// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: run under the rig queue on one leased card. No peer access.
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_gu_v6.hpp"
#include "tools/vj_bench_raw_common.hpp"
#include <random>

namespace {
using namespace vjverify;
using namespace vjrawbench;
constexpr unsigned B = v3::kGuBlocks, stride = kVerifyInter*B*14, shared = kVerifyInter*B*18;
constexpr unsigned plane = 24*stride, bytes = 2*(plane + shared), ring = 4;

void bench(const std::string& dir, unsigned M, const Buffer& weights) {
    const bool small = M == 4;
    const std::string stem = "vj_ds41_verify_gu_m" + std::to_string(M) + "_";
    Kernel prep(dir, (stem+"v3.hsaco").c_str(), small ? v3::kGuPrepM4Symbol : v3::kGuPrepM6Symbol);
    Kernel v5gu(dir, (stem+"v5.hsaco").c_str(), small ? v5::kGuM4Symbol : v5::kGuM6Symbol);
    Kernel v6gu(dir, (stem+"v6.hsaco").c_str(), small ? v6::kGuM4Symbol : v6::kGuM6Symbol);
    Kernel cp(dir, (stem+"compact.hsaco").c_str(), compact::prep(M));
    Kernel gu(dir, (stem+"compact.hsaco").c_str(), compact::gu(M,false));
    const unsigned codes = M*kVerifySlots*kVerifyInter;
    Buffer x(M*kVerifyDim*4), idx(M*6*4), scratch(sizeof(v3::GuScratch)), status(4);
    Buffer ref(codes*5/4), got(ref.bytes);
    std::mt19937 rng(614+M);
    std::vector<float> f(M*kVerifyDim);
    for (auto& v : f) v = (int(rng()%2048)-1024)/2048.f;
    x.upload(f); status.fill(0);
    v3::GuArgs a{};
    a.scratch = scratch;
    auto& g = a.gu;
    g.M = M; g.dim = kVerifyDim; g.inter = kVerifyInter; g.swiglu_limit = 10;
    g.flags = kVerifyGuInputFp32; g.xq = x; g.idx = idx; g.status = status;
    g.expert_stride = stride; g.q3_stride = B*14; g.w4_stride = B*18; g.experts = 24;
    const auto run = [&](const Kernel& p, const Kernel& k, Buffer& out, unsigned l, bool just_prep=false) {
        g.gate_img = weights + size_t(l%ring)*bytes; g.up_img = g.gate_img + plane;
        g.sh_gate_img = g.up_img + plane; g.sh_up_img = g.sh_gate_img + shared;
        g.eaq = out; g.eas = out + codes; g.easum = g.eas + codes/8;
        p.launch(a, v3::gu_prep_grid(M), 256);
        if (!just_prep) k.launch(a, &k == &gu ? compact::kGrid : verify_gu_grid(M), &k == &v6gu ? 1024 : 256);
    };
    for (unsigned n : {10u,12u,18u,24u}) {
        std::vector<int> ids(M*6);
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i%n;
        idx.upload(ids);
        ref.fill(0x55); run(prep,v5gu,ref,0);
        got.fill(0xaa); run(prep,v6gu,got,0); exact(ref,got,"v5/v6");
        got.fill(0xaa); run(cp,gu,got,0); exact(ref,got,"v5/compact"); status_ok(status);
        const auto us = [&](const Kernel& p, const Kernel& k, bool just_prep=false) {
            return vjrawbench::time([&](unsigned l){ run(p,k,got,l,just_prep); }, .035)*1000/layers;
        };
        const double old5 = us(prep,v5gu), old6 = us(prep,v6gu), candidate = us(cp,gu), setup = us(cp,gu,true);
        status_ok(status);
        std::printf("M=%u U=%u parity=exact incl_prep_us v5=%.2f v6=%.2f compact=%.2f prep_only=%.2f "
                    "v6/compact=%.3fx effective=%.1f GB/s target_2x=%s\n", M,n,old5,old6,candidate,setup,
                    old6/candidate,2.*(n*stride+shared)/(1000*candidate), old6 >= 2*candidate ? "yes" : "no");
    }
}
}
int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr,"usage: vj_bench_verify_gu HSACO_DIR\n"); return 2; }
    check(hipSetDevice(0));
    Buffer weights(size_t(bytes)*ring);
    std::mt19937 rng(614);
    std::vector<uint32_t> image(bytes/4);
    for (auto& v : image) v = rng();
    for (unsigned r = 0; r < 48*kVerifyInter; ++r)
        for (unsigned i = 0; i < B/2; ++i) image[(r*B*14 + B*12)/4 + i] = 0x42002400;
    for (unsigned r = 0; r < 2*kVerifyInter; ++r)
        for (unsigned i = 0; i < B/2; ++i) image[(2*plane + r*B*18 + B*16)/4 + i] = 0x24002400;
    for (unsigned l = 0; l < ring; ++l) {
        image[0] = rng();
        weights.upload(image,size_t(l)*bytes);
    }
    for (unsigned m : {4u,6u}) bench(argv[1],m,weights);
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
