// SPDX-License-Identifier: AGPL-3.0-only
// CPU only: compile the actual kernel bodies with byte-addressable Buf and
// cooperative lane contexts. Compare to the existing scalar grouped oracle.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <ucontext.h>
#include <vector>
#include "ops/kernels/vj_moe_q3_grouped_abi.hpp"
using std::max;
using std::min;
namespace {
struct Dim {
    unsigned x;
} threadIdx, blockIdx, gridDim;
struct uint4 {
    unsigned x, y, z, w;
};
struct Buf {
    uint64_t va;
    explicit Buf(uint64_t a) : va(a) {}
    template <class T> T get(unsigned o) const {
        T r;
        memcpy(&r, (void*)(va + o), sizeof r);
        return r;
    }
    float f32(unsigned o) const { return get<float>(o); }
    unsigned u32(unsigned o) const { return get<unsigned>(o); }
    unsigned u16(unsigned o) const { return get<uint16_t>(o); }
    uint4 v4(unsigned o) const { return get<uint4>(o); }
    void st32(unsigned o, unsigned v) const { memcpy((void*)(va + o), &v, 4); }
    void stf32(unsigned o, float v) const { memcpy((void*)(va + o), &v, 4); }
    void st8(unsigned o, unsigned v) const { *(uint8_t*)(va + o) = v; }
};
unsigned cu32(uint64_t a, unsigned o) {
    return Buf(a).u32(o);
}
uint64_t cu64(uint64_t a, unsigned o) {
    return Buf(a).get<uint64_t>(o);
}
float cf32(uint64_t a, unsigned o) {
    return Buf(a).f32(o);
}
void refuse(uint64_t a, unsigned b) {
    if (!threadIdx.x) Buf(a).st32(0, b);
}
int __float2int_rn(float x) {
    return int(nearbyintf(x));
}
using Kernel = void (*)(vjq3::Args);
Kernel kernel;
vjq3::Args args;
ucontext_t scheduler, lane[1024];
char stacks[1024][16384];
bool done[1024];
void enter() {
    kernel(args);
    done[threadIdx.x] = true;
}
void yield() {
    unsigned i = threadIdx.x;
    swapcontext(&lane[i], &scheduler);
}
void launch(Kernel k, unsigned wgs, unsigned threads) {
    kernel = k;
    gridDim.x = wgs;
    for (blockIdx.x = 0; blockIdx.x < wgs; ++blockIdx.x) {
        for (unsigned i = 0; i < threads; ++i) {
            done[i] = false;
            getcontext(&lane[i]);
            lane[i].uc_stack.ss_sp = stacks[i];
            lane[i].uc_stack.ss_size = sizeof stacks[i];
            lane[i].uc_link = &scheduler;
            makecontext(&lane[i], enter, 0);
        }
        unsigned live;
        do {
            live = 0;
            for (unsigned i = 0; i < threads; ++i)
                if (!done[i]) {
                    threadIdx.x = i;
                    swapcontext(&scheduler, &lane[i]);
                    live += !done[i];
                }
        } while (live);
    }
}
float red4_sum(float);
} // namespace
#define VJ_MOE_TURBO_ONLY
#define __device__
#define __forceinline__ inline
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define main legacy_oracle_main
#include "test_ds41_prefill_m256_oracle.cpp"
#undef main
namespace {
template <unsigned N, class T> T reduce(T x, T (*f)(const T*)) {
    static T group[1024];
    const unsigned i = threadIdx.x;
    group[i] = x;
    yield();
    T result = f(group + (i & ~(N - 1)));
    yield();
    return result;
}
float red4_sum(float x) {
    return reduce<4, float>(x, red4_sum);
}
float red8_sum(float x) {
    return reduce<8, float>(x, red8_sum);
}
int red32_sum_i(int x) {
    return reduce<32, int>(x, red32_sum_i);
}
float red32_max(float x) {
    return reduce<32, float>(x, [](const float* p) { return *std::max_element(p, p + 32); });
}
} // namespace
#define __global__
#define __launch_bounds__(a, b)
#define __shared__ static
#define __syncthreads() yield()
#include "ops/kernels/vj_prefill_moe_q3_turbo.hip"

void scene(unsigned M, unsigned k, unsigned E, bool compute, bool skew = false) {
    const bool wide = M == 2;
    auto in = make_inputs(M, k + 1, E, wide ? 5120 : 512, wide ? 768 : 128, wide ? 5120 : 512, 8, 121 + M);
    std::vector<int> ids;
    std::vector<float> wt;
    for (unsigned m = 0; m < M; ++m)
        for (unsigned j = 0; j < k; ++j) {
            unsigned a = m * (k + 1) + j;
            if (skew) in.ids[a] = 0;
            ids.push_back(in.ids[a]);
            wt.push_back(in.wts[a]);
        }
    ids[0] = -1;
    in.ids[0] = 0;
    in.wts[0] = 0;
    if (M * k > 1) {
        ids[1] = E + 1;
        in.ids[1 + 1 / k] = 0;
        in.wts[1 + 1 / k] = wt[1] = 0;
    }
    auto& ref = in.csr;
    CHECK(build_csr(in.ids.data(), in.wts.data(), M, k + 1, E, 8, ref));
    vjq3::GroupedQ3Desc d{};
    vjq3::Csr got{};
    unsigned status = 0;
    d.idx = uintptr_t(ids.data());
    d.wts = uintptr_t(wt.data());
    d.dim = in.dim;
    d.inter = in.inter;
    d.drows = in.drows;
    d.top_k = k + 1;
    d.experts = E;
    d.ntiles = min(M * (k + 1), E + M * k / 8 + (M + 7) / 8);
    d.tile = 8;
    d.swiglu_limit = 10;
    d.token_off = uintptr_t(got.token_off);
    d.expert_ids = uintptr_t(got.expert_ids);
    d.slot_of = uintptr_t(got.slot_of);
    d.token_idx = uintptr_t(got.token_idx);
    d.token_wts = uintptr_t(got.token_wts);
    d.tile_meta = uintptr_t(got.tile_meta);
    args = {uintptr_t(&d), M, 0, uintptr_t(&status)};
    launch(vj_moe_csr_build, 1, 256);
    auto equal = [&]() {
        return !memcmp(got.expert_ids, ref.expert_ids, ref.nb * 4) &&
               !memcmp(got.token_off, ref.token_off, (ref.nb + 1) * 4) &&
               !memcmp(got.slot_of, ref.slot_of, ref.total * 4) &&
               !memcmp(got.token_idx, ref.token_idx, ref.total * 4) &&
               !memcmp(got.token_wts, ref.token_wts, ref.total * 4) &&
               !memcmp(got.tile_meta, ref.tile_meta, ref.ntiles * 16);
    };
    if (!equal()) {
        auto diff = [](auto* a, auto* b, unsigned n, const char* s) {
            for (unsigned j = 0; j < n; ++j)
                if (memcmp(&a[j], &b[j], 4)) {
                    printf("%s[%u]: %g vs %g\n", s, j, double(a[j]), double(b[j]));
                    break;
                }
        };
        diff(got.expert_ids, ref.expert_ids, ref.nb, "eid");
        diff(got.token_off, ref.token_off, ref.nb + 1, "off");
        diff(got.token_idx, ref.token_idx, ref.total, "tok");
        diff(got.token_wts, ref.token_wts, ref.total, "wt");
        diff(got.slot_of, ref.slot_of, ref.total, "slot");
        diff(got.tile_meta, ref.tile_meta, ref.ntiles * 4, "tile");
    }
    CHECK(!status && equal() && got.token_off[1024] + (M + 7) / 8 == ref.ntiles && ref.ntiles <= d.ntiles);
    got.slot_of[0] ^= 1;
    CHECK(!equal());
    got.slot_of[0] ^= 1;
    printf("CSR M=%u k=%u E=%u tiles=%u skew=%d failures=%d\n", M, k, E, ref.ntiles, skew, g_fails);
    if (!compute) {
        ids[0] = E;
        wt[0] = 1;
        launch(vj_moe_csr_build, 1, 256);
        CHECK(status);
        return;
    }
    Outputs o, gold;
    run_pipeline(in, false, gold);
    sim_prep(in, false, o);
    d.gu_w1 = uintptr_t(in.gu_w1.data());
    d.gu_w3 = uintptr_t(in.gu_w3.data());
    d.sh_w1 = uintptr_t(in.sh_w1.data());
    d.sh_w3 = uintptr_t(in.sh_w3.data());
    d.sh_w2 = uintptr_t(in.sh_w2.data());
    d.dn_w2 = uintptr_t(in.dn_w2.data());
    d.gu_row_stride = in.gu_row;
    d.gu_expert_stride = in.gu_exp;
    d.sh_gu_stride = in.sh_gu_row;
    d.dn_row_stride = in.dn_row;
    d.dn_expert_stride = in.dn_exp;
    d.sh_dn_stride = in.sh_dn_row;
    d.xq_stripe = uintptr_t(o.xq_stripe.data());
    d.xq_nibble = uintptr_t(o.xq_nibble.data());
    d.xs = uintptr_t(o.xs.data());
    d.xsum = uintptr_t(o.xsum.data());
    d.x = uintptr_t(in.x.data());
    std::vector<uint8_t> act(gold.eaq.size() + gold.eas.size() + 4 * gold.ed.size(), 0xa5);
    d.eaq = uintptr_t(act.data());
    d.eas = d.eaq + gold.eaq.size();
    d.ed = d.eas + gold.eas.size();
    d.rel_offsets = make_rel_offsets(d.eas - d.eaq, d.ed - d.eaq);
    o.out.resize(gold.out.size());
    d.out = uintptr_t(o.out.data());
    vegajet::prefill_stage::MoeLaunches l;
    std::string err;
    CHECK(make_grouped_moe_launches(d, args.desc, args.status, M, &l, &err));
    CHECK(turbo_geometry(d, M, l, &err));
    CHECK(l.csr.wgs_x == 1 && l.csr.wg_x == 256 && l.gu.wg_x == 1024);
    if (M == 256) CHECK(l.dns.wgs_x == 224);
    launch(vj_moe_gu32, l.gu.wgs_x, l.gu.wg_x);
    launch(vj_moe_dn8, l.dn.wgs_x, l.dn.wg_x);
    launch(vj_moe_dns8, l.dns.wgs_x, l.dns.wg_x);
    o.eaq.assign(act.begin(), act.begin() + gold.eaq.size());
    o.eas.assign(act.begin() + gold.eaq.size(), act.begin() + gold.eaq.size() + gold.eas.size());
    o.ed.resize(gold.ed.size());
    memcpy(o.ed.data(), (void*)d.ed, 4 * o.ed.size());
    sim_combine(in, false, o.ed, o);
    CHECK(!status && same_planes(gold, o, "turbo", M, 8));
    o.eaq[0] ^= 1;
    CHECK(memcmp(o.eaq.data(), gold.eaq.data(), gold.eaq.size()) != 0);
    reinterpret_cast<uint8_t*>(o.ed.data())[0] ^= 1;
    CHECK(memcmp(o.ed.data(), gold.ed.data(), 4 * o.ed.size()) != 0);
    printf("GU/DN M=%u shared_WGs=%u token outputs=%zu failures=%d\n", M, l.dns.wgs_x, o.out.size(), g_fails);
}
int main(int argc, char** argv) {
    if (argc == 2) return vegajet::prefill_stage::turbo_moe() != (std::atoi(argv[1]) != 0);
    scene(1, 1, 1, false);
    scene(256, 6, 136, false);
    scene(512, 7, 256, false);
    scene(512, 7, 256, false, true);
    scene(2, 2, 1, true);
    scene(35, 2, 3, true);
    scene(256, 6, 136, true);
    printf("failures=%d\n", g_fails);
    return g_fails != 0;
}
