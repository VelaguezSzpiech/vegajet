// SPDX-License-Identifier: AGPL-3.0-only
// Offline parity, plan/count and real host bind/AQL capture. No device backend.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DS41_RMS_QUANT_CPU_EMU
#include "ops/kernels/vj_ds41_dual_qkv_rms.hip"
#define VJ_DS41_RMS_QUANT_FAST_CPU_EMU
#include "ops/kernels/vj_ds41_rms_quant_fast.hip"
#include "core/vm_engine.hpp"
#include "tests/ds41_attn_bind_fixture.hpp"
#include "tests/ds41_plan_fixture.hpp"

#include <array>
#include <numeric>
#include <random>
#include <tuple>

namespace vegajet::vmengine {
struct Ds41PrefillSafetyTest {
    static bool step(VmEngine& engine, std::string* why) {
        int32_t next = -1;
        return engine.step(*engine.replicas()[0], 7, 0, &next, why) && next == 11;
    }
};
}

namespace {
using namespace vegajet;
using namespace vmplan;
namespace ve = vmengine;
namespace tb = vjds41trunk_b;
namespace vd = vmds41;
using ds41_attn_test::kTp;

template <class T> uint64_t va(T* p) { return reinterpret_cast<uintptr_t>(p); }
template <class T> bool identical(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
template <class T> T read_args(const std::vector<uint8_t>& bytes) {
    VJ_CHECK(bytes.size() == sizeof(T));
    T a{};
    std::memcpy(&a, bytes.data(), sizeof a);
    return a;
}

void parity(uint32_t fmt, uint32_t mode, bool narrow = false) {
    if (narrow) setenv("VJ_DS41_FUSE_QKV_RMS", "1", 1);
    else unsetenv("VJ_DS41_FUSE_QKV_RMS");
    constexpr uint32_t qr = 1280, kv = 512, k = 5120;
    const uint32_t row = fmt == vd::kTrunkW4A8 ? k / 2 : k;
    std::mt19937 rng(542u + fmt + mode);
    std::vector<uint8_t> wa(qr * row), wb(kv * row), x(k);
    std::vector<uint16_t> sa(qr * k / 32), sb(kv * k / 32);
    std::vector<float> xs(k / 32), qg(qr), kg(kv);
    for (auto* p : {&wa, &wb}) for (auto& c : *p) c = uint8_t(rng());
    for (auto* p : {&sa, &sb}) for (auto& c : *p) c = uint16_t(0x2400 + rng() % 4096);
    for (auto* p : {&xs, &qg, &kg}) for (auto& c : *p) c = float(1 + rng() % 97) / 128.f;
    struct Out {
        std::vector<float> a, b, qn, kvn, scale;
        std::vector<uint8_t> code;
        explicit Out(uint32_t mode) : a(qr), b(kv), qn(qr), kvn(kv), scale(qr / 32 * (mode == 0 ? 2 : 1)), code(qr) {}
    } ref(mode), got(mode);
    alignas(tb::kDualRmsCounterStride) std::array<uint32_t, tb::kDualRmsScratchBytes / 4> counters{};
    const auto pack = [&](Out& o, vd::TrunkGemvDualIn& g, vd::RmsQuantPairIn& rms) {
        g.w_a = va(wa.data()); g.ws_a = va(sa.data()); g.w_b = va(wb.data()); g.ws_b = va(sb.data());
        g.x = va(x.data()); g.x_bytes = x.size(); g.xs = va(xs.data()); g.xs_bytes = xs.size() * 4;
        g.y_a = va(o.a.data()); g.y_a_bytes = qr * 4; g.y_b = va(o.b.data()); g.y_b_bytes = kv * 4;
        g.cols = k; g.rows_a = qr; g.rows_b = kv; g.fmt = fmt;
        rms.q.x = g.y_a; rms.q.x_bytes = g.y_a_bytes; rms.q.w = va(qg.data()); rms.q.cols = qr;
        rms.q.out = va(o.qn.data()); rms.q.out_bytes = qr * 4; rms.q.mode = mode;
        if (mode != vd::kRmsF32Only) {
            rms.q.q = va(o.code.data()); rms.q.q_bytes = o.code.size();
            rms.q.sc = va(o.scale.data()); rms.q.sc_bytes = o.scale.size() * 4;
        }
        rms.kv.x = g.y_b; rms.kv.x_bytes = g.y_b_bytes; rms.kv.w = va(kg.data()); rms.kv.cols = kv;
        rms.kv.out = va(o.kvn.data()); rms.kv.out_bytes = kv * 4; rms.kv.mode = vd::kRmsF32Only;
        rms.q.eps = rms.kv.eps = 1e-20f;
    };
    vd::TrunkGemvDualIn rg, gg;
    vd::RmsQuantPairIn rr, gr;
    pack(ref, rg, rr); pack(got, gg, gr);
    vmling::Dispatch gd, rd, fd;
    rg.ultra = narrow;
    VJ_CHECK(vd::pack_trunk_gemv_dual(rg, &gd, nullptr));
    VJ_CHECK(vd::pack_dual_qkv_rms(gg, gr, va(counters.data()), &fd, nullptr));
    const uint32_t rows_per_wg = narrow ? 4u : tb::kRowsPerWg;
    VJ_CHECK(fd.wg_x == (narrow ? 128u : 256u) && fd.grid_x == gd.grid_x && fd.grid_y == 1 && fd.grid_z == 1);
    VJ_CHECK(fd.symbol == (narrow ? tb::kDualQkvRmsV2Symbol : tb::kDualQkvRmsSymbol));
    const auto fused = read_args<tb::DualQkvRmsArgs>(fd.args);
    const auto gemv = read_args<tb::TrunkGemvDualArgs>(gd.args);
    VJ_CHECK(gemv.grid_a == qr / rows_per_wg && gemv.grid_b == kv / rows_per_wg);
    VJ_CHECK(!vd::pack_dual_qkv_rms(gg, gr, va(counters.data()) + 4, &fd, nullptr));
    auto alias = gr;
    alias.kv.out = gr.q.out + 128;  // overlapping subspans, not equal pointers
    VJ_CHECK(!vd::pack_dual_qkv_rms(gg, alias, va(counters.data()), &fd, nullptr));
    alias = gr;
    alias.q.out = va(counters.data());
    VJ_CHECK(!vd::pack_dual_qkv_rms(gg, alias, va(counters.data()), &fd, nullptr));

    vjds41spec::RmsQuantPairArgs reference{};
    if (mode == vd::kRmsF32Only) {
        VJ_CHECK(vd::pack_rms_quant(rr.q, &rd, nullptr)); reference.q = read_args<vjds41spec::RmsQuantArgs>(rd.args);
        VJ_CHECK(vd::pack_rms_quant(rr.kv, &rd, nullptr)); reference.kv = read_args<vjds41spec::RmsQuantArgs>(rd.args);
    } else {
        VJ_CHECK(vd::pack_rms_quant_pair(rr, &rd, nullptr));
        reference = read_args<vjds41spec::RmsQuantPairArgs>(rd.args);
    }
    std::vector<uint32_t> order(gemv.grid_a + gemv.grid_b);
    std::iota(order.begin(), order.end(), 0u);
    // Q first, KV first, then shuffled arrivals and changed activations. Reuse
    // both actual counter locations without a host reset across all six tokens.
    for (uint32_t token = 0; token < 6; ++token) {
        for (auto& c : x) c = uint8_t(rng());
        tb::vj_ds41_trunk_gemv_dual_cpu(gemv, rows_per_wg);
        if (narrow) vjrmqfast::pair_cpu(reference);
        else vjrmsq::vj_ds41_rms_quant_pair_cpu(reference);
        if (token == 1) std::reverse(order.begin(), order.end());
        if (token >= 2) std::shuffle(order.begin(), order.end(), rng);
        for (auto* v : {&got.a, &got.b, &got.qn, &got.kvn, &got.scale}) std::fill(v->begin(), v->end(), 999.f);
        std::fill(got.code.begin(), got.code.end(), 0x80);
        std::array<uint32_t, 2> epilogues{};
        for (const uint32_t wg : order) {
            tb::vj_ds41_trunk_gemv_dual_cpu(fused.gemv, rows_per_wg, wg);
            const uint32_t side = tb::dual_rms_side(fused.gemv, wg);
            auto& word = counters[side * tb::kDualRmsCounterStride / 4u];
            auto& out = side ? got.kvn : got.qn;
            VJ_CHECK(out.front() == 999.f && epilogues[side] == 0);
            if (tb::dual_rms_last(word++, side ? gemv.grid_b : gemv.grid_a)) {
                const auto row_args = tb::dual_rms_row(fused, side != 0);
                if (narrow) vjrmqfast::row_cpu(row_args);
                else vjrmsq::vj_ds41_rms_quant_cpu(row_args);
                ++epilogues[side];
                word = 0;
            }
        }
        VJ_CHECK(epilogues[0] == 1 && epilogues[1] == 1);
        VJ_CHECK(std::all_of(counters.begin(), counters.end(), [](auto c) { return c == 0; }));
        if (mode == vd::kRmsF32Only) {
            VJ_CHECK(std::all_of(got.code.begin(), got.code.end(), [](auto c) { return c == 0x80; }));
            VJ_CHECK(std::all_of(got.scale.begin(), got.scale.end(), [](auto c) { return c == 999.f; }));
        } else {
            if (mode == vd::kRmsSub4) std::fill(ref.code.begin() + qr / 2, ref.code.end(), 0x80);
            VJ_CHECK(identical(got.code, ref.code) && identical(got.scale, ref.scale));
            got.code[0] ^= 1u;
            VJ_CHECK(!identical(got.code, ref.code));  // negative control
        }
        VJ_CHECK(identical(got.a, ref.a) && identical(got.b, ref.b));
        VJ_CHECK(identical(got.qn, ref.qn) && identical(got.kvn, ref.kvn));
        got.kvn.back() = 999.f;
        VJ_CHECK(!identical(got.kvn, ref.kvn));
    }
    unsetenv("VJ_DS41_FUSE_QKV_RMS");
}

auto launch_fields(const Launch& l) {
    return std::tie(l.kernel, l.layer, l.ops, l.roles, l.io, l.activation_layout, l.flags, l.tag, l.attrs);
}

void plan40() {
    namespace pt = ds41_plan_test;
    auto spec = pt::fixture();
    const auto make = [&](const char* knob) {
        if (knob) ::setenv("VJ_DS41_FUSE_DUAL_QKV_RMS", knob, 1);
        else ::unsetenv("VJ_DS41_FUSE_DUAL_QKV_RMS");
        spec.toggles.fuse_dual_qkv_rms = ds41_toggles_from_env().fuse_dual_qkv_rms;
        VJ_CHECK(bool(vd::dual_qkv_rms_object_if_enabled()) == spec.toggles.fuse_dual_qkv_rms);
        return lower_ds41(spec, pt::recipe, kTp);
    };
    const auto base = make(nullptr), off = make("0"), on = make("1");
    unsetenv("VJ_DS41_FUSE_DUAL_QKV_RMS");
    setenv("VJ_DS41_FUSE_QKV_RMS", "1", 1);
    spec.toggles.fuse_dual_qkv_rms = false;
    spec.toggles.fuse_dual_rms_v2 = ds41_toggles_from_env().fuse_dual_rms_v2;
    VJ_CHECK(spec.toggles.fuse_dual_rms_v2 && vd::dual_qkv_rms_v2_object_if_enabled());
    const auto narrow = lower_ds41(spec, pt::recipe, kTp);
    VJ_CHECK(narrow.complete() && narrow.dispatches() == on.dispatches() && pt::count(narrow, vd::kTagDualQkvRms) == 40);
    unsetenv("VJ_DS41_FUSE_QKV_RMS");
    spec.toggles.fuse_dual_rms_v2 = false;
    VJ_CHECK(base.complete() && off.complete() && base.dispatches() == off.dispatches());
    for (size_t i = 0; i < base.launches.size(); ++i)
        VJ_CHECK(launch_fields(base.launches[i]) == launch_fields(off.launches[i]));
    const auto report = analyze_ds41(spec, on, pt::recipe, kTp, 160);
    VJ_CHECK(on.complete() && report.bad_descriptors == 0 && report.generic_fallbacks == 0);
    VJ_CHECK(on.dispatches() + 40 == base.dispatches() && pt::count(on, vd::kTagDualQkvRms) == 40);
    VJ_CHECK(pt::count(on, vd::kTagTrunkGemvDual) == 0 && pt::count(on, vd::kTagRmsQuantPair) == 0);
    for (const auto& layer : report.layers) VJ_CHECK(layer.kernel_gaps == 0);
    size_t i = 0;
    const auto append_ops = [](const Launch& l, auto& ops) {
        for (size_t j = 0; j < l.ops.size(); ++j)
            if (l.ops[j] != vm::GridBarrier) ops.emplace_back(l.ops[j], l.roles[j], l.io[j], l.flags[j]);
    };
    for (const auto& l : on.launches) {
        const auto& b = base.launches.at(i++);
        if (l.tag != vd::kTagDualQkvRms) {
            VJ_CHECK(launch_fields(l) == launch_fields(b));
            continue;
        }
        const auto& r = base.launches.at(i++);
        VJ_CHECK(b.tag == vd::kTagTrunkGemvDual && r.tag == vd::kTagRmsQuantPair && b.layer == l.layer && r.layer == l.layer);
        std::vector<std::tuple<vm::Opcode, std::string, std::string, uint32_t>> old_ops, new_ops;
        append_ops(b, old_ops); append_ops(r, old_ops); append_ops(l, new_ops);
        VJ_CHECK(old_ops == new_ops && r.attrs == l.attrs);
    }
    VJ_CHECK(i == base.launches.size());
    VJ_CHECK(pt::count(make("on"), vd::kTagDualQkvRms) == 0);  // only the literal 1 opts in
    spec.toggles.fuse_qkv = false;
    VJ_CHECK(pt::count(make("1"), vd::kTagDualQkvRms) == 0);
    spec.toggles.fuse_qkv = true;
    spec.toggles.rms_quant = false;
    VJ_CHECK(pt::count(make("1"), vd::kTagDualQkvRms) == 0);
    std::printf("40L metadata: %u -> %u launches; 0 fallbacks, 0 bad descriptors\n", base.dispatches(), on.dispatches());
}

struct Capture {
    std::array<std::vector<uint8_t>, kTp> packets_and_args;
    std::array<std::map<std::string, uint64_t>, kTp> kernels;
    uint32_t launches = 0;
};
Capture bind(const ds41_attn_test::Fixture& f, const char* knob, bool narrow = false) {
    using namespace ds41_attn_test;
    ::unsetenv("VJ_DS41_FUSE_DUAL_QKV_RMS");
    ::unsetenv("VJ_DS41_FUSE_QKV_RMS");
    if (knob) ::setenv(narrow ? "VJ_DS41_FUSE_QKV_RMS" : "VJ_DS41_FUSE_DUAL_QKV_RMS", knob, 1);
    const auto plan = plan_of();
    const bool fused = knob && std::strcmp(knob, "1") == 0;
    const char* object = vd::dual_qkv_rms_object_if_enabled();
    VJ_CHECK(fused ? object && std::strcmp(object, vd::kDualQkvRmsObject) == 0 : object == nullptr);
    universal::FormatDecision formats;
    formats.dense = kQ8; formats.expert = quant::NativeFormat::VJ_Q3_DOT8;
    auto ex = universal::make_pack_executor(f.path, f.desc, f.model, f.tensors, formats, kArena);
    auto be = std::make_shared<ve::MockBackend>(kTp, kArena, [](const auto&) { return 11; });
    ve::Options o;
    o.tp = kTp; o.ctx = kCtx; o.plan_override = std::make_shared<const TokenPlan>(plan);
    o.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{7}; };
    o.detokenize = [](int32_t) { return std::string(); };
    std::string why;
    auto engine = ve::VmEngine::create(*ex, be, o, &why);
    if (!engine) std::fprintf(stderr, "bind: %s\n", why.c_str());
    VJ_CHECK(engine);
    const bool stepped = ve::Ds41PrefillSafetyTest::step(*engine, &why);
    if (!stepped) std::fprintf(stderr, "step: %s\n", why.c_str());
    VJ_CHECK(stepped);
    Capture cap;
    cap.launches = plan.dispatches();
    for (uint32_t rank = 0; rank < kTp; ++rank) {
        const auto& s = engine->replicas()[0]->st[rank];
        const auto& mock = be->state()[rank];
        cap.kernels[rank] = mock.kernels;
        const auto* symbol = narrow ? tb::kDualQkvRmsV2Symbol : tb::kDualQkvRmsSymbol;
        VJ_CHECK(bool(mock.kernels.count(symbol)) == fused);
        VJ_CHECK(s.launches.size() == cap.launches && mock.packets == cap.launches + 1);
        unsigned seen = 0;
        for (size_t i = 0; i < s.launches.size(); ++i) {
            const auto& l = s.launches[i];
            auto& dst = cap.packets_and_args[rank];
            const auto* pkt = reinterpret_cast<const uint8_t*>(&mock.ring[i]);
            dst.insert(dst.end(), pkt, pkt + sizeof(mock.ring[i]));
            if (l.direct_bytes) dst.insert(dst.end(), l.direct_kernarg, l.direct_kernarg + l.direct_bytes);
        }
        for (size_t i = 0; i < s.standalone.size(); ++i) {
            const auto& sd = s.standalone[i];
            if (sd.symbol != symbol) continue;
            ++seen;
            const auto a = read_args<tb::DualQkvRmsArgs>(s.standalone_args->at(i));
            const uint32_t wg = narrow ? 128u : 256u, groups = narrow ? 448u : 224u;
            VJ_CHECK(sd.wg_x == wg && sd.grid_x == groups * wg && sd.grid_y == 1);
            VJ_CHECK(a.gemv.rows_a == 1280 && a.gemv.rows_b == 512 && a.q_mode == 0);
            VJ_CHECK(a.counters < s.values || a.counters >= s.values + s.values_bytes);
            VJ_CHECK(a.counters < s.io || a.counters >= s.io + sizeof(ve::IoBlock));
            std::array<uint8_t, tb::kDualRmsScratchBytes> zero{};
            VJ_CHECK(mock.mem.at(a.counters) == std::vector<uint8_t>(zero.begin(), zero.end()));
            uint32_t hidden = 0;
            VJ_CHECK(be->read(rank, sd.kernarg_va + sizeof a, &hidden, sizeof hidden) && hidden == groups);
        }
        VJ_CHECK(seen == (fused ? kLayers : 0u));
    }
    return cap;
}
}  // namespace

#ifdef VJ_TEST_CSA_FAST
void ds41_qkv_rms_cpu_test() {
#else
int main() {
#endif
    ::unsetenv("VJ_DS41_RMS_PAIR_FAST");
    for (uint32_t fmt : {vd::kTrunkQ8, vd::kTrunkW4A8})
        for (uint32_t mode : {vd::kRmsSub4, vd::kRmsQ8, vd::kRmsF32Only}) parity(fmt, mode);
    for (uint32_t mode : {vd::kRmsSub4, vd::kRmsQ8, vd::kRmsF32Only}) parity(vd::kTrunkW4A8, mode, true);
    std::puts("Q8/W4A8 GEMV + Sub4/Q8/F32 RMS: bit-exact CPU replay, reversed/shuffled arrivals, reset across six tokens");
    plan40();
    ::setenv("VJ_DS41_SHARD_ATTN_TP3", "1", 1);
    ::setenv("VJ_DS41_FUSE_QKV", "1", 1);
    ::setenv("VJ_DS41_RMS_QUANT", "1", 1);
    ds41_attn_test::Fixture fixture;
    const auto base = bind(fixture, nullptr), off = bind(fixture, "0"), on = bind(fixture, "1");
    const auto narrow = bind(fixture, "1", true);
    VJ_CHECK(base.kernels == off.kernels && base.packets_and_args == off.packets_and_args);
    VJ_CHECK(base.launches == off.launches && on.launches + ds41_attn_test::kLayers == base.launches);
    VJ_CHECK(narrow.launches == on.launches);
    ::unsetenv("VJ_DS41_FUSE_QKV_RMS");
    std::printf("TP3 mock bind: %u -> %u launches/rank; unset/0 packets, kernargs and kernel requests identical\n",
                base.launches, on.launches);
}
