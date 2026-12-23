// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v2.hip"
#include "ops/kernels/vj_ds41_verify_dense_v3.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"

#include <algorithm>
#include <array>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace dv = vjdensev2;
namespace tb = vjds41trunk_b;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
template <uint32_t MaxM>
void replay(const dv::Args& a) {
    CHECK(dv::compatible(a));
    switch (a.format) {
        case dv::kW4A4: dv::replay<MaxM, dv::kW4A4>(a); break;
        case dv::kW4A8: dv::replay<MaxM, dv::kW4A8>(a); break;
        default: dv::replay<MaxM, dv::kQ8>(a); break;
    }
}

template <typename T>
uint64_t va(const std::vector<T>& v) { return reinterpret_cast<uintptr_t>(v.data()); }

void parity(uint32_t N, uint32_t K, uint32_t format, bool fused) {
    const uint32_t nb = K / 32u;
    const uint32_t stride = (fused ? 4u * K : format == dv::kW4A4 ? K / 2u : K) + 32u;
    const uint32_t sstride = nb * (format == dv::kW4A4 ? 8u : 4u) + 16u;
    const uint32_t ystride = N + 5u;
    std::mt19937 rng(N ^ (K << 8) ^ format);
    // Native row-major planes: packed 2's complement nibbles (W4), signed
    // bytes (Q8), finite half scales. Exercise the entire signed code range.
    std::vector<uint4> w(size_t(N) * (format == dv::kQ8 ? K : K / 2) / 16);
    std::vector<uint4> x(6u * stride / 16u);
    std::vector<float> raw(6u * stride / 4u);
    std::vector<uint16_t> ws(size_t(N) * nb);
    std::vector<float> xs(6u * sstride / 4u);
    for (auto& v : w) v = make_uint4(rng(), rng(), rng(), rng());
    for (auto& v : x) v = make_uint4(rng(), rng(), rng(), rng());
    for (auto& v : raw) v = float(int(rng() % 129u) - 64) / 64.0f;
    std::fill_n(raw.begin(), 32, 0.0f); // zero fused quant block
    for (auto& v : ws) v = uint16_t(0x2400u + rng() % 2048u);
    for (auto& v : xs) v = float(rng() % 301u) / 32768.0f;

    constexpr float canary = -99999.0f;
    std::vector<float> ref(6u * ystride, canary), got(ref);
    dv::Args a{va(w), va(ws), fused ? va(raw) : va(x), fused ? 0u : va(xs), va(got),
               N, K, format, fused ? dv::kFuseQ : 0u, 6u, stride, fused ? 0u : sstride, ystride * 4u};
    for (uint32_t m = 0; m < 6; ++m) {
        const tb::TrunkGemvBArgs b{a.w, a.ws, a.x + m * a.x_tok_bytes, a.xs + m * a.xs_tok_bytes,
                                  va(ref) + m * a.y_tok_bytes, N, K, format, a.flags, 0};
        tb::vj_ds41_trunk_gemv_b_cpu(b, 0);
    }
    for (a.M = 2; a.M <= 6; ++a.M) {
        std::fill(got.begin(), got.end(), canary);
        if (a.M <= 4) replay<4>(a); else replay<6>(a);
        double max_abs = 0.0;
        for (uint32_t m = 0; m < 6; ++m) {
            for (uint32_t r = 0; r < ystride; ++r) {
                const size_t i = size_t(m) * ystride + r;
                if (m >= a.M || r >= N) CHECK(got[i] == canary);
                else {
                    CHECK(std::isfinite(got[i]) && std::isfinite(ref[i]));
                    max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
                }
            }
        }
        CHECK(max_abs == 0.0);
        CHECK(std::memcmp(got.data(), ref.data(), size_t(a.M) * ystride * sizeof(float)) == 0);
        std::printf("N=%u K=%u M=%u fmt=%u fused=%u WGs=%u max_abs=%g (bit-exact)\n",
                    N, K, a.M, format, fused, dv::grid(N), max_abs);
    }
    // Negative control: make the entire first row weightless; it must no
    // longer match the scalar oracle. Leave the input and activation scales intact.
    std::fill_n(ws.begin(), nb, 0u);
    a.M = 2;
    replay<4>(a);
    CHECK(got[0] == 0.0f && std::abs(got[0] - ref[0]) > 1e-4f);
}
} // namespace

namespace vegajet::vmengine {
struct Ds41VerifyDenseV2Test {
    static constexpr uint64_t kScalarKo = 0x1000, kV2Ko = 0x2000, kLegacyKo = 0x3000, kV3Ko = 0x5000;
    static constexpr uint64_t kValues = 0x100000, kBatch = 0x400000, kIo = 0x10000, kPairs = 0x20000;
    static constexpr uint64_t kX = kValues, kXS = kValues + 0x6000, kY = kValues + 0x8000, kYB = kValues + 0x10000;
    static constexpr uint32_t kDenseSites = 109, kSites = kDenseSites + 2, kSlots = 6;
    using Schedule = std::vector<BatchDispatch>;

    struct Capture final : MockBackend {
        Capture() : MockBackend(3, 1ull << 20, [](const auto&) { return 0; }) {}
        std::array<Schedule, 3> schedules;
        bool computes() const override { return true; }
        bool wait(uint32_t, std::string*) override { return true; }
        bool download(uint32_t, void* dst, uint64_t addr, size_t bytes, std::string*) override {
            CHECK(addr == kIo || addr == kPairs);
            std::memset(dst, 0, bytes);
            return true;
        }
        bool submit_tokens(const TokenSubmission*, size_t, size_t, std::string*) override {
            CHECK(false); // must not take the generic oversized-arg path
            return false;
        }
        bool submit_batch_dispatches_verify(uint32_t rank, const Schedule& ds, std::string*) override {
            for (const auto& d : ds) CHECK(d.kernarg_bytes <= sizeof(d.kernarg) && d.kernarg_bytes <= 288);
            schedules.at(rank).insert(schedules.at(rank).end(), ds.begin(), ds.end());
            return true;
        }
    };

    static void same(const Schedule& a, const Schedule& b) {
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(a[i].kernel_object == b[i].kernel_object && a[i].grid_x == b[i].grid_x &&
                  a[i].grid_y == b[i].grid_y && a[i].grid_z == b[i].grid_z && a[i].wg_x == b[i].wg_x &&
                  a[i].barrier == b[i].barrier && a[i].system_collective == b[i].system_collective &&
                  a[i].kernarg_bytes == b[i].kernarg_bytes);
            CHECK(!std::memcmp(a[i].kernarg, b[i].kernarg, a[i].kernarg_bytes));
        }
    }

    static Schedule schedule(uint32_t M, const char* env, bool reg, bool bad_dual = false,
                             const char* env3 = nullptr, bool composed = false, const char* env4 = nullptr) {
        if (env4) ::setenv("VJ_DS41_VERIFY_DENSE_V4", env4, 1);
        else ::unsetenv("VJ_DS41_VERIFY_DENSE_V4");
        if (env) ::setenv("VJ_DS41_VERIFY_DENSE_V2", env, 1);
        else ::unsetenv("VJ_DS41_VERIFY_DENSE_V2");
        if (env3) ::setenv("VJ_DS41_VERIFY_DENSE_V3", env3, 1);
        else ::unsetenv("VJ_DS41_VERIFY_DENSE_V3");
        for (const char* flag : {"VJ_DS41_VERIFY_HOST_FAST", "VJ_DS41_VERIFY_AR_POST_SPLIT",
                                 "VJ_DS41_VERIFY_BATCH_ATTN", "VJ_DS41_VERIFY_GU_WOA_V3"})
            ::setenv(flag, composed ? "1" : "0", 1);
        ::setenv("VJ_DS41_VERIFY_REG_TILE", reg ? "1" : "0", 1);
        ::setenv("VJ_DS41_FAST_VERIFY", "1", 1);
        const auto variant = vmds41::verify_dense_from_env();
        const bool v3 = env3 && !std::strcmp(env3, "1");
        const bool sol = vmds41::verify_sol_v2_on();
        const bool v4 = sol || (env4 && !std::strcmp(env4, "1"));
        const bool armed = v4 || v3 || (env && !std::strcmp(env, "1"));
        CHECK(variant == (v4 ? vmds41::VerifyDense::V4 : v3 ? vmds41::VerifyDense::V3 :
                          armed ? vmds41::VerifyDense::V2 : vmds41::VerifyDense::Off));
        const char* obj = vmds41::verify_dense_object(variant);
        CHECK(armed ? obj && !std::strcmp(obj, v4 ? vjdensev4::kObject : v3 ? vjdensev3::kObject : dv::kObject) : !obj);
        VmEngine e;
        const auto be = std::make_shared<Capture>();
        e.be_ = be;
        char file[] = "dense-v2-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        CHECK(e.emb_fd_ >= 0);
        ::unlink(file);
        const float emb = 0.0f;
        CHECK(::write(e.emb_fd_, &emb, sizeof emb) == sizeof emb);
        e.emb_rows_ = e.emb_cols_ = 1;
        e.emb_rb_ = 4;
        e.emb_type_ = 0;

        Replica r;
        r.ranks = {0, 1, 2};
        r.st.resize(3);
        auto& st = r.st[0];
        st.ds41_verify = st.hy4_verify = st.hy4_hybrid = st.batch_eligible = st.head_sharded = true;
        st.ds41_verify_dense = variant;
        if (sol) {
            st.ds41_verify_v3_scratch = 0x1700000;
            st.ds41_verify_v3_scratch_bytes = vjsol::quant_bytes;
            st.ds41_verify_k[vjsol::prep] = 0x6000;
            for (unsigned f=0; f<3; ++f) st.ds41_verify_k[vjsol::dense[M>4][f]] = 0x6100 + f;
        }
        st.ds41_verify_reg_tile = reg && !armed;
        st.batch_M = kSlots;
        st.values = kValues; st.values_bytes = 0x20000; st.batch_values = kBatch;
        st.ds41_verify_layout.bytes_per_token = st.values_bytes;
        st.io = kIo; st.batch_toks_va = kPairs;
        st.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
        st.ds41_verify_k[M <= 4 ? "vj_verify_fast_dense_tile_m4" : "vj_verify_fast_dense_tile_m6"] = kLegacyKo;
        for (uint32_t fmt : {dv::kW4A4, dv::kQ8, dv::kW4A8}) {
            st.ds41_verify_k[dv::symbol(M, fmt)] = kV2Ko + fmt;
            st.ds41_verify_k[vjdensev3::symbol(M, fmt)] = kV3Ko + fmt;
            st.ds41_verify_k[vjdensev4::symbol(M, fmt)] = kV3Ko + 16 + fmt;
        }

        const auto span = [](uint64_t va, uint64_t bytes) { return ds41rows::Span{va, bytes, va - kValues}; };
        const auto add = [&](uint32_t i, const char* tag, const char* role, uint32_t fmt, vmling::Dispatch&& d,
                             std::vector<ds41rows::Span> spans) {
            const auto op = fmt == dv::kW4A4 ? vm::GemvQ4Dot8 : fmt == dv::kW4A8 ? vm::GemvQ4A8 : vm::GemvQ8Dp4a;
            vmplan::Launch l;
            l.layer = i % 40; l.kernel = vmplan::Kernel::Ds41Aux; l.tag = tag;
            l.roles.push_back(role); l.ops.push_back(op);
            e.plan_.launches.push_back(std::move(l));
            st.op_launch.push_back(i);
            st.prog_host.emplace_back().opcode = op;
            st.ds41_verify_layout.launches.push_back(std::move(spans));
            auto& sd = st.standalone.emplace_back();
            sd.launch = i; sd.symbol = d.symbol; sd.object = d.object;
            sd.kernel_object = kScalarKo + i; sd.grid_x = d.grid_x; sd.grid_y = d.grid_y;
            sd.wg_x = d.wg_x; sd.kernarg_bytes = d.kernarg_bytes; sd.bar0_epoch_off = UINT32_MAX;
            st.standalone_args->push_back(std::move(d.args));
        };
        // Construct the audited count of 109 using real packers and representative
        // geometry/role mixes. This is not a loader replay of the live model.
        for (uint32_t i = 0; i < kDenseSites; ++i) {
            vmds41::TrunkGemvIn in{};
            in.w = 0x8000000ull + uint64_t(i) * 0x4000000u;
            in.ws = in.w + 0x2000000u;
            in.x = kX; in.xs = kXS; in.y = kY;
            in.rows = i < 40 ? 5120 : i < 80 ? 1280 : i < 96 ? 1707 : 1536;
            in.cols = i < 40 || i >= 96 ? 5120 : 1024;
            in.fmt = i < 96 ? dv::kW4A4 : i & 1u ? dv::kW4A8 : dv::kQ8;
            in.fuse_q = i % 7 == 0;
            in.x_bytes = in.fuse_q ? 4u * in.cols : in.fmt == dv::kW4A4 ? in.cols / 2u : in.cols;
            in.xs_bytes = (in.cols / 32u) * (in.fmt == dv::kW4A4 ? 8u : 4u);
            in.y_bytes = 4u * in.rows;
            if (i == 97) {
                in.partials = 0x1000000; in.counters = 0x1100000;
                in.partials_bytes = vmds41::kTrunkSplitPartialsStride;
                in.counters_bytes = vmds41::kTrunkSplitCountersBytes;
            } else in.split_k = 1;
            vmling::Dispatch d;
            CHECK(vmds41::pack_trunk_gemv(in, &d, nullptr));
            CHECK(d.kernarg_bytes == (i == 97 ? 80u : 64u));
            add(i, vmds41::kTagTrunkGemv, i < 40 ? "attn_o_b.weight" : i < 80 ? "attn_q_b.weight" :
                i < 96 ? "indexer.attn_q_b.weight" : "engram_kv.weight", in.fmt, std::move(d),
                {span(kX, in.x_bytes), span(kXS, in.xs_bytes), span(kY, in.y_bytes)});
        }
        for (uint32_t i = kDenseSites; i < kSites; ++i) {
            vmds41::TrunkGemvDualIn in{};
            in.w_a = 0x1800000; in.ws_a = 0x1900000; in.w_b = 0x1a00000; in.ws_b = 0x1b00000;
            in.x = kX; in.xs = kXS; in.y_a = kY; in.y_b = kYB;
            in.rows_a = 1280; in.rows_b = 512; in.cols = 5120; in.ultra = true;
            in.fmt = i == kDenseSites ? dv::kQ8 : dv::kW4A8;
            in.x_bytes = in.cols; in.xs_bytes = in.cols / 8u;
            in.y_a_bytes = in.rows_a * 4u; in.y_b_bytes = in.rows_b * 4u;
            vmling::Dispatch d;
            CHECK(vmds41::pack_trunk_gemv_dual(in, &d, nullptr) && d.wg_x == 128);
            CHECK(d.symbol == "vj_ds41_trunk_gemv_dual_ultra");
            add(i, vmds41::kTagTrunkGemvDual, "attn_q_a.weight", in.fmt, std::move(d),
                {span(kX, in.x_bytes), span(kXS, in.xs_bytes), span(kY, in.y_a_bytes), span(kYB, in.y_b_bytes)});
            e.plan_.launches.back().roles.push_back("attn_kv.weight");
            e.plan_.launches.back().ops.push_back(e.plan_.launches.back().ops.front());
        }
        r.st[1] = r.st[2] = st;
        if (bad_dual) {
            auto& s2 = r.st[2];
            s2.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(*st.standalone_args);
            // Correct first half, misaligned second weight plane on rank 2;
            // fall back on every rank without emitting any half-promoted steps.
            s2.standalone_args->back()[offsetof(tb::TrunkGemvDualArgs, w_b)] = 8;
        }
        int32_t tokens[kSlots]{}, preds[kSlots]{};
        std::string why;
        if (!e.prefill_chunk(r, tokens, 3, M, &why, preds, true)) {
            std::fprintf(stderr, "%s\n", why.c_str());
            CHECK(false);
        }
        same(be->schedules[0], be->schedules[1]);
        if (!bad_dual) same(be->schedules[0], be->schedules[2]);
        else for (size_t j = 0; j < be->schedules[0].size(); ++j) {
            CHECK(be->schedules[2].size() == be->schedules[0].size());
            CHECK(be->schedules[0][j].kernel_object == be->schedules[2][j].kernel_object);
        }
        if (sol) {
            const auto& ds = be->schedules[0];
            size_t pos = 0;
            for (unsigned i=0; i<kSites; ++i) {
                bool raw = i<kDenseSites && i%7==0;
                if (raw) {
                    const auto& p = ds.at(pos++);
                    vjsol::Quant q{};
                    CHECK(p.kernel_object==0x6000 && p.kernarg_bytes==sizeof q && p.barrier);
                    std::memcpy(&q,p.kernarg,sizeof q);
                    CHECK(q.src==kBatch && q.q==st.ds41_verify_v3_scratch && q.M==M);
                    CHECK(p.grid_y==M && p.wg_x==32 && p.grid_x==q.cols/8);
                }
                const auto& p = ds.at(pos++);
                vjsol::DualArgs a{};
                CHECK(p.kernarg_bytes==sizeof a && p.barrier && !p.system_collective);
                std::memcpy(&a,p.kernarg,sizeof a);
                CHECK(a.M==M && !a.flags && p.kernel_object==0x6100+a.format);
                CHECK(p.wg_x==vjsol::threads && p.grid_x==vjsol::grid(a)*p.wg_x);
                CHECK(a.x==(raw?st.ds41_verify_v3_scratch:kBatch) && a.rows_b==(i<kDenseSites?0u:512u));
            }
            CHECK(ds.size()==pos);
        } else if (armed) {
            const auto& ds = be->schedules[0];
            CHECK(ds.size() == kDenseSites + (bad_dual ? 2 + M : 4));
            uint32_t max_args = 0;
            for (uint32_t j = 0; j < ds.size(); ++j) {
                max_args = std::max(max_args, ds[j].kernarg_bytes);
                if (bad_dual && j >= kDenseSites + 2) {
                    CHECK(ds[j].kernel_object == kScalarKo + kSites - 1);
                    continue;
                }
                dv::Args a;
                CHECK(ds[j].kernarg_bytes == sizeof(a));
                std::memcpy(&a, ds[j].kernarg, sizeof(a));
                const uint32_t wg = v4 ? vjdensev4::threads(a.rows) : v3 ? vjdensev3::kThreads : dv::kThreads;
                const uint32_t grid = v4 ? vjdensev4::grid(a.rows) : v3 ? vjdensev3::grid(a.rows) : dv::grid(a.rows);
                CHECK(dv::compatible(a) && a.M == M && ds[j].kernel_object == (v4 ? kV3Ko + 16 : v3 ? kV3Ko : kV2Ko) + a.format);
                CHECK(ds[j].grid_x == grid * wg && ds[j].wg_x == wg);
                CHECK(a.x == kBatch && a.y == kBatch + (kY - kValues) * kSlots +
                    ((j >= kDenseSites && j % 2 == 0) ? (kYB - kY) * kSlots : 0));
                CHECK(ds[j].barrier && !ds[j].system_collective);
            }
            std::printf("schedule M=%u bad_dual=%u: 109 singles + %u dual sites promoted per rank; max kernarg=%u\n",
                        M, bad_dual, bad_dual ? 1u : 2u, max_args);
        } else if (!reg) {
            CHECK(be->schedules[0].size() == kSites * M);
        }
        return be->schedules[0];
    }

    static void run_v4() {
        ::setenv("VJ_DS41_VERIFY_SOL_V2", "1", 1);
        for (uint32_t m=2; m<=6; ++m) schedule(m, nullptr, false, false, nullptr, true);
        ::setenv("VJ_DS41_VERIFY_SOL_V2", "true", 1);
        CHECK(!vmds41::verify_sol_v2_on());
        ::unsetenv("VJ_DS41_VERIFY_SOL_V2");
        for (uint32_t M = 2; M <= 6; ++M) {
            const auto v4 = schedule(M, nullptr, false, false, nullptr, false, "1");
            same(v4, schedule(M, "1", true, false, "1", true, "1"));
        }
        same(schedule(4, nullptr, false), schedule(4, nullptr, false, false, nullptr, false, "true"));
        schedule(6, "1", false, true, "1", true, "1");
    }

    static void run_v3() {
        for (uint32_t M = 2; M <= 6; ++M) {
            const auto v3 = schedule(M, nullptr, false, false, "1");
            same(v3, schedule(M, "1", true, false, "1", true));
        }
        same(schedule(4, "1", false), schedule(4, "1", false, false, "0"));
        same(schedule(4, nullptr, false), schedule(4, nullptr, false, false, "true"));
        schedule(6, "1", false, true, "1", true);
        std::puts("schedule: V3 precedence, default-off selection, compose flags, TP=3 all-or-none fallback verified");
    }

    static void run() {
        for (uint32_t M = 2; M <= 6; ++M) schedule(M, "1", false);
        same(schedule(4, "1", false), schedule(4, "1", true));
        same(schedule(4, nullptr, false), schedule(4, "0", false));
        same(schedule(4, nullptr, true), schedule(4, "0", true));
        schedule(4, "1", false, true);
        std::puts("schedule: V2 precedence, unset/0 A/B and TP=3 all-or-none fallback verified");
    }
};
} // namespace vegajet::vmengine

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--v4")) {
        vegajet::vmengine::Ds41VerifyDenseV2Test::run_v4();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--v3")) {
        vegajet::vmengine::Ds41VerifyDenseV2Test::run_v3();
        return 0;
    }
    vegajet::vmengine::Ds41VerifyDenseV2Test::run();
    constexpr uint32_t shapes[][2] = {{1707, 1024}, {1280, 5120}, {5120, 1024}, {1536, 5120},
                                      {1024, 512}, {9, 3104}}; // partial WG and K tail on one half-wave
    for (const auto& nk : shapes)
        for (uint32_t fmt : {dv::kW4A4, dv::kW4A8, dv::kQ8})
            for (bool fused : {false, true}) parity(nk[0], nk[1], fmt, fused);
    return 0;
}
