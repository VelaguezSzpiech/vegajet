// SPDX-License-Identifier: AGPL-3.0-only
// clang++ -std=c++17 -O2 -ffp-contract=off -I. tests/test_ds41_verify_moe_prep_cpu.cpp -o prep_cpu
#define VJ_VERIFY_M12
#include "core/ds41_verify_macro.hpp"
#include "ops/kernels/vj_ds41_verify_router_onepass.hip"
#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace vjds41verifyonepass;
using vjverify::v3::Slot;
namespace sp = vjds41split;
constexpr unsigned D = 5120, S = 384;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
template<class T> bool equal_bits(const std::vector<T>& x, const std::vector<T>& y) {
    return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(T));
}
unsigned bits(float f) { unsigned i; std::memcpy(&i, &f, 4); return i; }
float fp(unsigned i) { float f; std::memcpy(&f, &i, 4); return f; }

// Reference stores all raw quads to scratch. Fused CTAs cache stripes 0,1
// and recompute 2..4. Compare the RMS tree and each normalized output bit.
void collapse(const float* x, const float* p, const float* norm, float* y, bool fused) {
    float tmp[D], red[256];
    const auto raw = [&](unsigned i) {
        if (fused) return sp::collapse(p[0],p[1],p[2],p[3],x[i],x[D+i],x[2*D+i],x[3*D+i]);
        return fmaf(p[0],x[i],p[1]*x[D+i]) + fmaf(p[2],x[2*D+i],p[3]*x[3*D+i]);
    };
    for (unsigned t = 0; t < 256; ++t) {
        float q[4]{};
        for (unsigned i = t*4; i < D; i += 1024) for (unsigned j = 0; j < 4; ++j) {
            float z = raw(i+j);
            if (!fused || i < 2048) tmp[i+j] = z;
            q[j] = fmaf(z,z,q[j]);
        }
        red[t] = (q[0]+q[1])+(q[2]+q[3]);
    }
    for (unsigned h = 16; h; h /= 2)
        for (unsigned t = 0; t < 256; ++t) if (!(t & h)) red[t] += red[t+h];
    float sum = red[0];
    for (unsigned t = 32; t < 256; t += 32) sum += red[t];
    const float inv = 1.f/sqrtf(sum/D + 1.e-6f);
    for (unsigned i = 0; i < D; ++i)
        y[i] = (fused && i >= 2048 ? raw(i) : tmp[i]) * inv * (norm ? norm[i] : 1.f);
}

// Ballot masks, canonical lanes and stable owner-count scan, independent
// of the insertion-sort CPU reference in vjverify::compact::schedule.
std::vector<Slot> buckets(const std::vector<int>& ids) {
    std::vector<Slot> s(1);
    for (unsigned i = 0; i < ids.size(); ++i)
        if (ids[i] < 0) s[0].pairs[i / 18] |= 1u << (i % 18);
    for (unsigned n = 6; n; --n) for (unsigned j = 0; j < ids.size(); ++j) {
        if (ids[j] < 0) continue;
        uint64_t mask = 0;
        unsigned owners = 0;
        for (unsigned l = 0; l < ids.size(); ++l) if (ids[l] == ids[j]) {
            mask |= 1ull << l;
            owners |= 1u << (l/6);
        }
        if (!(mask & ((1ull << j)-1)) && unsigned(__builtin_popcount(owners)) == n)
            s.push_back({ids[j], {unsigned(mask & 0x3ffff), unsigned(mask >> 18)}, owners});
    }
    s[0].pad = s.size();
    return s;
}

// Independent first-seen schedule, including routes 64..71 outside a ballot.
void wide_schedule(const std::vector<int>& ids) {
    using namespace vjburst;
    std::vector<Group> ref(1), candidates(pairs + 1);
    ref[0].owners = (1u << width) - 1;
    for (unsigned i = 0; i < pairs; ++i) {
        if (ids[i] < 0) {
            ref[0].masks[i / 6] |= 1u << (i % 6);
            continue;
        }
        unsigned j = 1;
        while (j < ref.size() && ref[j].expert != ids[i]) ++j;
        if (j == ref.size()) { ref.emplace_back(); ref[j].expert = ids[i]; }
        ref[j].owners |= 1u << (i / 6);
        ref[j].masks[i / 6] |= 1u << (i % 6);
    }
    std::stable_sort(ref.begin()+1, ref.end(), [](const Group& a, const Group& b) {
        return __builtin_popcount(a.owners) > __builtin_popcount(b.owners);
    });
    for (unsigned i = 0; i <= pairs; ++i) collect(ids.data(), pairs, i, candidates[i]);
    std::vector<Group> got(vjburst::rank(candidates.data(), pairs, pairs));
    for (unsigned i = 0; i <= pairs; ++i) if (candidates[i].owners)
        got.at(i == pairs ? 0 : vjburst::rank(candidates.data(), pairs, i)) = candidates[i];
    CHECK(equal_bits(ref,got));
    got.back().masks[11] ^= 1;
    CHECK(!equal_bits(ref,got));
}

void wide_pack(const std::vector<float>& x, const std::vector<float>& y) {
    using namespace vjverify;
    constexpr unsigned B = v3::kGuBlocks, N = vjburst::width * B;
    std::vector<v3::Q8Block> ref(2*N), got(2*N);
    auto pack = [](auto& dst, unsigned b, const float* p) {
        float mx = 0;
        for (unsigned j = 0; j < 32; ++j) mx = std::max(mx, fabsf(p[j]));
        int sum = 0;
        for (unsigned j = 0; j < 32; ++j) {
            int code = q8_round(p[j], q8_inv(mx));
            dst[b].q[perm_stripe(j)] = dst[b+N].q[perm_nibble(j)] = code;
            sum += code;
        }
        dst[b].sum = dst[b+N].sum = sum;
        dst[b].scale = dst[b+N].scale = q8_scale(mx);
    };
    for (unsigned b = 0; b < N; ++b) pack(ref,b,&x[b*32]);
    for (unsigned m = 0; m < 12; ++m) for (unsigned g = 0; g < 4; ++g)
        for (unsigned k = 0; k < 5; ++k) for (unsigned t = 0; t < 256; t += 32)
            pack(got,m*B+k*32+g*8+t/32,&y[m*D+k*1024+g*256+t]);
    CHECK(equal_bits(ref,got));
    got.back().q[31] ^= 1;
    CHECK(!equal_bits(ref,got));
}

void trial(unsigned M, unsigned E, bool tie) {
    std::mt19937 gen(M*E + tie);
    auto randf = [&]() { return (int(gen()%20001)-10000)*0.0001f; };
    std::vector<float> h(4*M*D), p(M*4), norm(D), x(M*D), y(M*D), bias(E);
    std::vector<uint16_t> w(E*D);
    for (auto v : {&h,&p,&norm,&bias}) for (auto& f : *v) f = randf();
    if (tie) std::fill(bias.begin(), bias.end(), 0.f);
    for (auto& b : w) b = tie ? 0 : bits(randf()*0.1f) >> 16;
    for (unsigned m = 0; m < M; ++m) {
        auto nw = M%2 ? nullptr : norm.data();
        collapse(&h[4*m*D], &p[4*m], nw, &x[m*D], false);
        collapse(&h[4*m*D], &p[4*m], nw, &y[m*D], true);
    }
    CHECK(equal_bits(x,y));
    unsigned cnt = 0;
    std::vector<float> logits(M*S), got(M*S), refwt(M*6), wt(M*6);
    std::vector<int> refids(M*6), ids(M*6);
    Args a{};
    a.M = M; a.dim = D; a.n_experts = E; a.logits_stride = S; a.slot_stride = 6;
    a.gate_temp = 0.73f; a.route_scale = 1.75f;
    a.count = uintptr_t(&cnt); a.x = uintptr_t(x.data()); a.w = uintptr_t(w.data());
    a.bias = uintptr_t(bias.data()); a.ids = uintptr_t(refids.data());
    a.weights = uintptr_t(refwt.data()); a.logits = uintptr_t(logits.data());
    CHECK(vj_ds41_verify_router_onepass_cpu_run(a));
    for (unsigned m = 0; m < M; ++m) {
        std::vector<unsigned> rank;
        std::vector<float> sigma(E);
        for (unsigned g = 0; g < (E+3)/4; ++g) for (unsigned wave = 0; wave < 4; ++wave) {
            const unsigned r = g*4 + wave;
            if (r >= E) continue;
            float acc[64]{};
            for (unsigned k = 0; k < 5; ++k) for (unsigned j = 0; j < 2; ++j)
                for (unsigned l = 0; l < 64; ++l) for (unsigned b = 0; b < 8; ++b) {
                    unsigned c = k*1024+j*512+l*8+b;
                    acc[l] = fmaf(fp(unsigned(w[r*D+c])<<16), y[m*D+c], acc[l]);
                }
            for (unsigned t = 32; t; t /= 2) for (unsigned i = 0; i < t; ++i) acc[i] += acc[i+t];
            got[m*S+r] = acc[0];
            float z = acc[0] / a.gate_temp;
            sigma[r] = sqrtf(z > 20.f ? z : log1pf(expf(z)));
            rank.push_back(r);
        }
        std::stable_sort(rank.begin(),rank.end(),[&](unsigned i, unsigned j) {
            return sigma[i]+bias[i] > sigma[j]+bias[j];
        });
        float sum = 0;
        for (unsigned i = 0; i < 6; ++i) sum += sigma[rank[i]];
        for (unsigned i = 0; i < 6; ++i) {
            ids[m*6+i] = rank[i];
            wt[m*6+i] = (sigma[rank[i]]/(sum + 1.e-20f))*a.route_scale;
        }
    }
    if (M == 12) {
        CHECK(equal_bits(logits,got) && equal_bits(refids,ids) && equal_bits(refwt,wt));
        wide_schedule(ids);
        wide_pack(x,y);
        return;
    }
    std::vector<Slot> table(37);
    table.resize(vjverify::compact::schedule(refids.data(), M, table.data()));
    auto slots = buckets(ids);
    CHECK(equal_bits(logits,got)); CHECK(equal_bits(refids,ids)); CHECK(equal_bits(refwt,wt)); CHECK(equal_bits(table,slots));
    got[0] = fp(bits(got[0])^1); wt[0] = fp(bits(wt[0])^1); ids[0] ^= 1; slots[1].pairs[0] ^= 1;
    CHECK(!equal_bits(logits,got) && !equal_bits(refids,ids) && !equal_bits(refwt,wt) && !equal_bits(table,slots));
}

void stress_buckets(unsigned M) {
    std::mt19937 rng(4100 + M);
    std::vector<int> ids(6 * M);
    for (unsigned n = 0; n < 1024; ++n) {
        for (unsigned i = 0; i < ids.size(); ++i)
            ids[i] = n == 0 ? -1 : n == 1 ? 0 : n == 2 ? int(i) : int(rng() % (2 + n % 192)) - 1;
        if (M == 12) wide_schedule(ids);
        else {
            std::vector<Slot> ref(37);
            ref.resize(vjverify::compact::schedule(ids.data(), M, ref.data()));
            auto got = buckets(ids);
            CHECK(equal_bits(ref, got));
            got.back().pairs[1] ^= 1;
            CHECK(!equal_bits(ref, got));
        }
    }
}

void fold(unsigned M) {
    struct Packet {
        uint64_t kernel_object = 0;
        unsigned grid_x = 0, grid_y = 1, grid_z = 1, wg_x = 256, kernarg_bytes = 0;
        bool barrier = false, system_collective = false, bar0_collective = false, bar0_tropical = false;
        unsigned char kernarg[288]{};
    } hc, rt;
    std::map<std::string,uint64_t> ko{{vjpmc::hc(6),1},{vjmacro::router,2},{vjmacro::moe_prep,3}};
    ko[vjpmc::hc(12)] = 4;
    ko[vjmacro::moe_prep12] = 5;
    sp::CombinedArgs h{};
    auto& c = h.hc;
    c.M = M; c.flags = 1; c.hc = c.hc_fn = c.hc_scale = c.hc_base = c.norm_w = c.pre_in = 16;
    c.y = c.status = c.scratch = c.pre = c.post = c.comb = h.arrivals = 32;
    vjmacro::Router r{};
    r.scratch = 64;
    auto& a = r.route;
    a.M = M; a.n_experts = 136; a.dim = D; a.logits_stride = S; a.slot_stride = 6;
    a.x = c.y; a.gate_temp = 1; a.bias = a.w = a.logits = a.ids = a.weights = a.count = 48;
    hc.kernel_object = 1; hc.kernarg_bytes = sizeof h; std::memcpy(hc.kernarg,&h,sizeof h);
    rt.kernel_object = 2; rt.kernarg_bytes = sizeof r; std::memcpy(rt.kernarg,&r,sizeof r);
    unsetenv("VJ_DS41_VERIFY_MOE_PREP_FUSE");
    CHECK(!vjmacro::fold_hc_router(hc, rt, ko, M));
    if (M == 1) ko[vjmacro::router_m1] = 2;
    else setenv("VJ_DS41_VERIFY_MOE_PREP_FUSE","1",1);
    hc.system_collective = true;
    CHECK(!vjmacro::fold_hc_router(hc, rt, ko, M));
    hc.system_collective = false;
    if (M == 12) {
        CHECK(!vjmacro::fold_hc_router(hc, rt, ko, M));
        hc.kernel_object = 4;
        ko[vjmacro::moe_prep12] = 0;
        CHECK(!vjmacro::fold_hc_router(hc, rt, ko, M));
        ko[vjmacro::moe_prep12] = 5;
    }
    // A pruned 136-row gate used to allocate only logits, preventing
    // the HC/router fold once per layer. Never accept that short buffer.
    a.logits_stride = a.n_experts;
    std::memcpy(rt.kernarg,&r,sizeof r);
    CHECK(!vjmacro::fold_hc_router(hc, rt, ko, M));
    a.logits_stride = vjmacro::router_stride(a.n_experts);
    CHECK(a.logits_stride == S);
    if (M == 2 || M == 3) {
        // ULTRA promotes the padded router to v2 before the HC fold.
        ko[vjmacro::router_v2] = 6;
        rt.kernel_object = 6;
    }
    std::memcpy(rt.kernarg,&r,sizeof r);
    const bool expect = M >= 1 && M <= 6;
    CHECK(vjmacro::fold_hc_router(hc, rt, ko, M) == expect);
    if (!expect) {
        CHECK(rt.kernel_object == 2 && rt.kernarg_bytes == sizeof r && !std::memcmp(rt.kernarg,&r,sizeof r));
    } else {
        CHECK(rt.kernel_object == 3);
        CHECK(rt.grid_x == (34*M + 25*((M+2)/3))*256 && rt.barrier && rt.kernarg_bytes == 272);
        CHECK(!std::memcmp(rt.kernarg,&r,sizeof r) && !std::memcmp(rt.kernarg+112,&h,sizeof h));
    }
}
} // namespace
int main() {
    static_assert(vjmacro::router_stride(0) == 0 && vjmacro::router_stride(192) == S &&
                  vjmacro::router_stride(193) == 193 && vjmacro::router_stride(384) == 384);
    fold(7);
    for (unsigned m : {1u,2u,3u,4u,5u,6u,12u}) {
        fold(m);
        stress_buckets(m);
        for (unsigned e : {16u,135u,136u,192u}) for (bool tie : {false,true}) trial(m,e,tie);
    }
    std::puts("PASS: CPU M=1..6/12, 6144 bucket stress cases + 56 router cases / 264 tokens, wide Q8 planes and schedule, FP32 collapse, logits, IDs, weights, compact slots, negative controls and packet fold");
}
