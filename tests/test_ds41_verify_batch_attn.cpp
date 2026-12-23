// SPDX-License-Identifier: AGPL-3.0-only
// Offline packet capture of the real verify scheduler, plus CSA/RoPE CPU replay.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "tests/ds41_olora_emu_shim.h"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include "ops/kernels/vj_ds41_verify_rope_ring_m.hiph"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
using csa_gci32 = const int32_t;
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
float csa_e4m3_scaled8(uint32_t c) { return vj_csa::e4m3_dec(uint8_t(c)) * (1.0f / 256.0f); }
float csa_exp_le0(float f) { return f < -87.0f ? 0.0f : std::exp(f); }
void csa_load_row8(csa_gcu8* row, bool win, uint32_t lane, const float* e4, const float* e2, float* kv) {
    const float s = win ? vj_csa::e8m0_dec(row[512u + lane / 4u])
                        : vj_csa::e4m3_dec(row[256u + lane / 2u]);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t d = lane * 8u + k;
        kv[k] = (win ? e4[row[d]] * 256.0f : e2[(row[d / 2u] >> (4u * (d & 1u))) & 15u]) * s;
    }
}
}
namespace vjmla {
// Wave-local synchronization: different waves may skip different selections.
float wave_sum64(float v) {
    static VjEmuBarrier b0(64), b1(64), b2(64), b3(64);
    VjEmuBarrier* const bar[] = {&b0, &b1, &b2, &b3};
    const uint32_t t = threadIdx.x, lane = t & 63u;
    auto& b = *bar[t / 64u];
    vj_emu_shfl[t] = v;
    b.wait();
    if (!lane) {
        float* p = vj_emu_shfl + t;
        for (uint32_t mask : {16u, 8u, 4u, 2u, 1u, 32u})
            for (uint32_t i = 0; i < 64; ++i)
                if (!(i & mask)) {
                    const float x = p[i], y = p[i ^ mask];
                    p[i] = x + y;
                    p[i ^ mask] = y + x;
                }
    }
    b.wait();
    const float sum = vj_emu_shfl[t];
    b.wait();
    return sum;
}
}
#undef __launch_bounds__
#define __launch_bounds__(...)
#include "ops/kernels/vj_ds41_csa_attn_ultra.hiph"
#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"

namespace {
using namespace vegajet;
using namespace vjds41verifyattn;
using vjds41spec::MlaLatentArgs;
using vjds41spec::kMlaFlagBf16Out;
using vjds41spec::kRopeMultiMax;
using vmengine::ds41rows::CircularWrite;
constexpr uint32_t kD = 512, kM = 12, kLayers = 40;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

float sample(uint32_t i) { return float(int((i * 193u + i / 23u) % 211u) - 105) / 256.0f; }
uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }

// Prefill reuses one ring-sized undo buffer twice. Check every byte seen
// by every causal query against the scalar ring immediately after its write.
void prefill_wrap(uint32_t start) {
    constexpr uint32_t count = 2 * kSlots;
    std::vector<float> q(count * kD), kv(count * kD);
    for (unsigned i = 0; i < q.size(); ++i) {
        q[i] = sample(i + 111);
        kv[i] = sample(i + 432);
    }
    auto sq = q, sk = kv;
    std::array<float, 32> freq{};
    for (unsigned i = 0; i < 32; ++i) freq[i] = 0.125f / (i + 1);
    std::vector<uint8_t> batch(kSlots * kWinBytes), undo(batch.size());
    for (unsigned i = 0; i < batch.size(); ++i) batch[i] = uint8_t(i * 19u + 17u);
    auto serial = batch;
    bool caught = false;
    for (unsigned off : {0u, kSlots}) {
        RopeRingLongMArgs p{};
        p.undo = va(undo.data());
        auto& r = p.rope.ring;
        r.m = 1; r.D = kD; r.ring_slots = kSlots; r.fmt = 1; r.ring_task = 1;
        r.start_pos = start + off; r.ring_dst = va(batch.data()); r.rope.n = 2;
        for (unsigned i = 0; i < 2; ++i) {
            r.rope.table[i] = va(freq.data()); r.rope.rows[i] = 1; r.rope.dim[i] = kD; r.rope.sign[i] = 1;
            r.rope.x[i] = va((i ? kv : q).data() + off*kD); p.rope.x_stride[i] = 4*kD;
        }
        verify_rope_ring_long_m_cpu(p, kSlots);
        for (unsigned m = 0; m < kSlots; ++m) {
            auto row = r;
            const unsigned pos = start + off + m;
            row.ring_dst = va(serial.data()); row.start_pos = row.rope.pos[0] = row.rope.pos[1] = pos;
            row.rope.x[0] = va(sq.data() + (off+m)*kD); row.rope.x[1] = va(sk.data() + (off+m)*kD);
            CHECK(vj_ds41_cpu_rope_ring_fused(row) == 0);
            for (unsigned t = pos < 127 ? 127-pos : 0; t < kSlots; ++t) {
                auto* expected = serial.data() + ((pos+1+t)%kSlots)*kWinBytes;
                auto* ptr = reinterpret_cast<uint8_t*>(verify_csa_window_va(r.ring_dst, p.undo, pos, m, kSlots, t));
                CHECK(!std::memcmp(ptr, expected, kWinBytes));
                if (!caught && m == 0 && off == kSlots && t == 0) {
                    CHECK(ptr == undo.data()+kWinBytes);
                    ptr[0] ^= 1;
                    caught = std::memcmp(ptr, expected, kWinBytes) != 0;
                    ptr[0] ^= 1;
                }
            }
        }
        CHECK(batch == serial);
    }
    CHECK(caught && q == sq && kv == sk);
}

void numerical(uint32_t pos0, uint32_t M, bool compressed = true, uint32_t wph = 1,
               bool negative_control = true, bool shard = false) {
    std::array<float, 32> freq{};
    for (size_t j = 0; j < freq.size(); ++j) freq[j] = 0.2f / (j + 1);
    alignas(16) std::array<float, kM * kD> q{}, kv{};
    std::array<float, kM * 128> idx{};
    for (size_t j = 0; j < q.size(); ++j) { q[j] = sample(j + 1234) / 4.f; kv[j] = sample(j + 1284); }
    for (size_t j = 0; j < idx.size(); ++j) idx[j] = sample(j + 6789);
    auto qs = q, kvs = kv;
    auto idxs = idx;
    std::array<uint8_t, kSlots * kWinBytes> initial{}, batch{}, serial{};
    std::array<uint8_t, kM * kWinBytes> undo{}, serial_undo{};
    undo.fill(0xca); serial_undo = undo;
    for (size_t p = pos0 > kSlots ? pos0 - kSlots : 0; p < pos0; ++p) {
        for (size_t g = 0; g < 16; ++g) {
            float vals[32];
            for (size_t d = 0; d < 32; ++d) vals[d] = sample(p * kD + g * 32 + d);
            auto* dst = initial.data() + p % kSlots * kWinBytes;
            vj_csa::window_quant_block(vals, dst + g * 32, dst + 512 + g);
        }
    }
    batch = serial = initial;
    const uint32_t heads = shard ? 3u : 1u, row_words = heads * kD / 2u;
    constexpr uint32_t poison = 0x7f801234u;
    std::vector<uint32_t> out(M * row_words, poison), ref = out;
    std::vector<uint8_t> cmp((pos0 / 2 + M + 1u) * 288u);
    for (size_t j = 0; j < cmp.size() / 288; ++j) {
        float vals[kD];
        for (size_t d = 0; d < kD; ++d) vals[d] = sample(j * kD + d + 59);
        vj_ds41_cpu_fp4_row(vals, cmp.data() + j * 288, 1, kD, 1, 288);
    }
    std::array<int32_t, kM * 512> sel{};
    sel.fill(-1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t n = (pos0 + m + 1u) / 2u;
        for (uint32_t j = 0; j < std::min(n, 512u); ++j) {
            if (compressed && n <= 512u) {
                // W72 identity contract: cv <= n_sel selects every visible row in ascending order.
                sel[m * 512 + j] = int32_t(j);
            } else {
                sel[m * 512 + j] = j % 13u == 0 ? int32_t(n) : int32_t((j + m) % n); // includes future/invalid indices
            }
        }
        if (!(compressed && n <= 512u))
            sel[m * 512] = static_cast<int32_t>(n - 1u);  // newest completed row must affect attention
    }
    const float sink[3] = {-0.5f, 0.6f, -0.3f};
    uint32_t status = 0;
    MlaLatentArgs a{};
    a.qh = va(q.data()); a.win = va(batch.data()); a.cmp = va(cmp.data()); a.sel = va(sel.data());
    a.sink = va(sink); a.rope = va(freq.data()); a.oq = va(out.data()); a.status = va(&status);
    a.pos = pos0; a.heads = heads; a.lat = kD; a.rope_dim = 64; a.win_slots = kSlots;
    a.n_sel = compressed ? 512 : 0; a.pad = compressed ? 2 : 0;
    a.win_stride = kWinBytes; a.cmp_stride = 288; a.softmax_scale = 0.04419417382415922f;
    a.flags = kMlaFlagBf16Out; a.window = kSlots;
    if (shard) a.flags |= (1u << vjds41spec::kMlaHead0Shift) | (1u << vjds41spec::kMlaHeadsShift) |
                         (1u << vjds41spec::kMlaClearLeftShift);
    CsaAttnMArgs ca{a, va(undo.data()), kD * 4, row_words * 4u, 512 * 4, 1};
    std::vector<CsaPartial> scratch(M * wph);
    // Poison unused short-row splits. A reducer must neither read nor wait for them.
    std::memset(scratch.data(), 0xff, scratch.size() * sizeof(CsaPartial));
    CsaSplitKvMArgs split{ca, wph, {}};
    split.attn.csa.os = va(scratch.data());
    RopeRingMArgs ra{};
    auto& r = ra.ring;
    r.ring_dst = a.win; r.ring_slots = kSlots; r.m = 1; r.D = kD; r.start_pos = pos0; r.fmt = 1; r.ring_task = 1;
    r.rope.n = 3;
    r.rope.x[0] = a.qh; r.rope.x[1] = va(kv.data()); r.rope.x[2] = va(idx.data());
    for (size_t i = 0; i < 3; ++i) {
        r.rope.rows[i] = 1; r.rope.dim[i] = i == 2 ? 128 : kD;
        r.rope.sign[i] = 1; r.rope.table[i] = a.rope; ra.x_stride[i] = r.rope.dim[i] * 4;
    }
    r.rope.pos[2] = uint32_t(-1);  // compressor uses pos + 1 - ratio
    const CircularWrite b{a.win, ca.undo, kSlots, kWinBytes};
    const CircularWrite s{va(serial.data()), va(serial_undo.data()), kSlots, kWinBytes};
    const auto copy = [](uint64_t dst, uint64_t src) {
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), kWinBytes);
    };
    if (wph > 1u) {
        verify_rope_ring_long_m_cpu(RopeRingLongMArgs{ra, ca.undo, 0}, M);
    } else {
        for (uint32_t m = 0; m < M; ++m)
            if (b.overwrites(pos0 + m)) copy(b.saved(m), b.live(pos0 + m));
        verify_rope_ring_m_cpu(ra, M);
    }
    std::array<std::array<uint8_t, kSlots * kWinBytes>, kM> prefix{};
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t pos = pos0 + m;
        if (s.overwrites(pos)) copy(s.saved(m), s.live(pos));
        auto rr = r;
        rr.ring_dst = s.base; rr.start_pos = pos;
        rr.rope.pos[0] = rr.rope.pos[1] = pos; rr.rope.pos[2] = pos - 1u;
        rr.rope.x[0] = va(qs.data() + m * kD); rr.rope.x[1] = va(kvs.data() + m * kD);
        rr.rope.x[2] = va(idxs.data() + m * 128u);
        CHECK(vj_ds41_cpu_rope_ring_fused(rr) == 0);
        prefix[m] = serial;
        auto ar = a;
        ar.win = s.base; ar.pos = pos; ar.qh = rr.rope.x[0]; ar.sel = va(sel.data() + m * 512);
        ar.oq = va(ref.data() + m * row_words);
        if (pos < kSlots && wph == 1) {
            vj_emu_launch(dim3(1), dim3(256), true, [&] { vj_ds41_csa_attn_ultra(ar); });
        } else {
            CHECK(vj_ds41_cpu_csa_attn_split(ar, pos < kSlots ? 1u : wph, nullptr) == 0);
            // Short ultra only clears the left pad in this shard. The right pad
            // is not in this rank's WoA groups and must remain untouched.
            if (shard && pos < kSlots) std::fill_n(ref.data() + m * row_words + kD, kD / 2, poison);
        }
    }
    CHECK(batch == serial && undo == serial_undo && q == qs && kv == kvs && idx == idxs);
    const auto check_keys = [&](uint32_t m) {
        const uint32_t pos = pos0 + m;
        for (uint32_t t = pos < 127u ? 127u - pos : 0u; t < kSlots; ++t) {
            const uint32_t slot = (pos + 1u + t) % kSlots;
            const auto p = verify_csa_window_va(a.win, ca.undo, pos, m, M, t);
            CHECK(std::memcmp(reinterpret_cast<const void*>(p), prefix[m].data() + slot * kWinBytes, kWinBytes) == 0);
        }
    };
    const auto replay = [&] {
        if (wph == 1) {
            vj_emu_launch(dim3(1, 1, M), dim3(256), true, [&] { vj_ds41_verify_csa_attn_m(ca); });
        } else {
            vj_emu_launch(dim3(1, wph, M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_m(split); });
            vj_emu_launch(dim3(1, 1, M), dim3(256), true, [&] { vj_ds41_verify_csa_splitkv_reduce_m(split); });
        }
        CHECK(status == 0);
    };
    for (uint32_t m = 0; m < M; ++m) check_keys(m);
    replay();
    // Non-split long path accumulates all four waves vs the Split-KV contiguous partition: the identity selection
    // is mathematically identical up to 1 BF16 ULP when row values cancel (the short/split paths stay bit-exact).
    const bool relaxed = wph == 1u && pos0 >= 128u;
    if (relaxed) {
        size_t bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == ref[i]) continue;
            for (uint32_t k = 0; k < 2u; ++k) {
                const uint16_t a = uint16_t(out[i] >> (16u * k)), b = uint16_t(ref[i] >> (16u * k));
                const int da = int(a & 0x7fffu), db = int(b & 0x7fffu);
                if ((a & 0x7f80u) == 0x7f80u || (b & 0x7f80u) == 0x7f80u || std::abs(da - db) > 1 || ((a ^ b) & 0x8000u)) ++bad;
            }
        }
        CHECK(bad == 0u);
    } else {
        CHECK(out == ref);
    }
    const std::vector<uint32_t> expected = relaxed ? out : ref;
    // W72 identity path: with every token cv <= n_sel, stale/poisoned sel must be ignored bit-exactly.
    // M=12 regression guard: verify_csa_attn_m / Split-KV use the same short-idx identity branch as
    // csa_mshared; poison sel even when the query-side indexer select launches are skipped.
    if (compressed && (pos0 + M) / 2u <= 512u) {
        const auto saved_sel = sel;
        std::fill(sel.begin(), sel.end(), -1234567);
        std::fill(out.begin(), out.end(), poison);
        replay();
        CHECK(out == expected);
        sel = saved_sel;
    }
    // M=12 boundary negative control: once cv > n_sel the selection image is authoritative.
    // Poisoning sel with n_sel forced below cv must change the output; otherwise an over-broad
    // short-idx skip would silently mask the selection for long-context M=12 batches.
    if (compressed && M == 12u && pos0 == 20u) {
        const auto saved_sel = sel;
        const auto saved_out = out;
        const uint32_t saved_nsel = ca.csa.n_sel;
        std::fill(sel.begin(), sel.end(), -1234567);
        std::fill(out.begin(), out.end(), poison);
        ca.csa.n_sel = 0u;
        split.attn.csa.n_sel = 0u;
        replay();
        CHECK(out != expected);
        ca.csa.n_sel = saved_nsel;
        split.attn.csa.n_sel = saved_nsel;
        sel = saved_sel;
        out = saved_out;
    }
    // Undo must be the same as serial, including after several partial accepts.
    for (uint32_t acc = 0; acc + 1u < M; ++acc) {
        const auto end = batch;
        for (uint32_t m = M; m-- > acc + 1u;)
            if (b.overwrites(pos0 + m)) copy(b.live(pos0 + m), b.saved(m));
        for (uint32_t t = pos0 + acc < 127u ? 127u - (pos0 + acc) : 0u; t < kSlots; ++t) {
            const uint32_t slot = (pos0 + acc + 1u + t) % kSlots;
            CHECK(std::memcmp(batch.data() + slot * kWinBytes, prefix[acc].data() + slot * kWinBytes, kWinBytes) == 0);
        }
        if (pos0 + acc >= kSlots - 1u) CHECK(batch == prefix[acc]);
        batch = end;
    }
    // Perturb every next token's live KV in turn, and a compressed row not
    // yet visible to query m. Query m must stay bit-identical; its successor
    // must change (positive control that the perturbation actually matters).
    const auto row_equal = [&](uint32_t m) {
        return std::equal(out.data() + m * row_words, out.data() + (m + 1u) * row_words, expected.data() + m * row_words);
    };
    for (uint32_t m = 0; m + 1 < M; ++m) {
        auto* p = reinterpret_cast<uint8_t*>(b.live(pos0 + m + 1u));
        std::fill(p, p + 512, 0x7eu);
        std::fill(p + 512, p + kWinBytes, 132u);
        check_keys(m);
        if (m == 0 && negative_control) {
            replay();
            CHECK(row_equal(m) && !row_equal(m + 1u));
        }
        copy(va(p), s.live(pos0 + m + 1u));
    }
    if (compressed && negative_control) {
        // Separately perturb the next compressed row at a group completion.
        const uint32_t m = pos0 & 1u;  // position is even, successor is odd
        if (m + 1u < M) {
            auto* p = cmp.data() + ((pos0 + m + 1u) / 2u) * 288u;
            std::fill_n(p, 256, 0x77u);
            std::fill_n(p + 256, 32, 0x7eu);
            replay();
            CHECK(row_equal(m) && !row_equal(m + 1u));
        }
    }
    std::printf("CPU replay pos0=%u M=%u wph=%u (%s): exact BF16, RoPE/ring, causal keys, undo\n",
                pos0, M, wph, compressed ? "compressed" : "window only");
}
} // namespace

namespace vegajet::vmengine {
namespace {
constexpr uint64_t kRope = 0x10, kCsaUltra = 0x11, kCsaLong = 0x12, kSide = 0x13, kCopy = 0x14;
constexpr uint64_t kRopeM = 0x20, kCsaM = 0x21, kPartial = 0x22, kReduce = 0x23, kRopeLong = 0x24;
constexpr uint64_t kSplitScratch = 0x31000000;
constexpr uint64_t kQ = 0x100000, kV = 0x140000, kO = 0x150000, kSideValue = 0x160000;
constexpr uint64_t kBatch = 0x2000000, kCmp = 0x10000000, kSel = 0x11000000, kSelM = 0x12000000;
constexpr uint64_t kTable = 0x13000000, kSink = kTable + 128, kStat = kSink + 256;
constexpr uint64_t win(uint32_t layer) { return 0x18000000ull + layer * 0x20000; }
constexpr uint64_t undo(uint32_t layer) { return win(layer) + 0x11000; }
constexpr uint64_t layerspan(uint32_t layer) { return layer * 0x40000ull; }
constexpr uint32_t lh(uint32_t rank) { return rank == 0 ? 22 : 21; }
using Schedules = std::array<std::vector<BatchDispatch>, 3>;

struct Capture final : MockBackend {
    Capture() : MockBackend(3, 1ull << 20u, [](const auto&) { return -1; }) {}
    Schedules schedule;
    bool computes() const override { return true; }
    bool download(uint32_t, void* dst, uint64_t, size_t n, std::string*) override {
        std::memset(dst, 0, n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string*) override {
        schedule.at(rank).insert(schedule.at(rank).end(), ds.begin(), ds.end());
        return true;
    }
};

template<class T> T get(const BatchDispatch& d) {
    CHECK(d.kernarg_bytes == sizeof(T));
    T a{};
    std::memcpy(&a, d.kernarg, sizeof a);
    return a;
}
void same_schedule(const Schedules& a, const Schedules& b, uint32_t t) {
    CHECK(a[t].size() == b[t].size());
    for (size_t j = 0; j < a[t].size(); ++j) {
        const auto& x = a[t][j]; const auto& y = b[t][j];
        CHECK(x.kernel_object == y.kernel_object && x.barrier == y.barrier && x.grid_x == y.grid_x &&
              x.grid_y == y.grid_y && x.grid_z == y.grid_z && x.wg_x == y.wg_x && x.wg_y == y.wg_y &&
              x.wg_z == y.wg_z && x.kernarg_bytes == y.kernarg_bytes && x.system_collective == y.system_collective &&
              x.bar0_collective == y.bar0_collective && x.bar0_tropical == y.bar0_tropical &&
              x.bar0_epoch_stream == y.bar0_epoch_stream && x.bar0_tiles == y.bar0_tiles &&
              x.bar0_epoch == y.bar0_epoch && x.bar0_va == y.bar0_va);
        CHECK(std::memcmp(x.kernarg, y.kernarg, sizeof x.kernarg) == 0);
    }
}
struct Window { uint32_t pos; const char* attn; const char* long_attn = nullptr; uint32_t width = 0; };
} // namespace

struct Ds41VerifyBatchAttnTest {
    static std::vector<Schedules> capture_windows(const std::vector<Window>& windows, uint32_t default_M, bool host_fast,
                                                   bool missing_rank = false, bool split = false,
                                                   bool missing_reduce = false, bool seed = false,
                                                   std::vector<bool>* hits = nullptr, bool setup = false, bool prompt = false) {
        ::setenv("VJ_DS41_VERIFY_HOST_FAST", host_fast ? "1" : "0", 1);
        ::setenv("VJ_DS41_CSA_OLORA_ULTRA", "1", 1);
        // The attention opt-in does not require the separate native RMS/router lever.
        ::setenv("VJ_DS41_FAST_VERIFY", "0", 1);
        CHECK(vmds41::verify_batch_attn_object_enabled(vmds41::kCsaUltraObject));
        VmEngine e;
        auto backend = std::make_shared<Capture>();
        e.be_ = backend;
        char file[] = "verify-attn-XXXXXX";
        e.emb_fd_ = ::mkstemp(file);
        CHECK(e.emb_fd_ >= 0);
        ::unlink(file);
        const float embeddings[kM] = {};
        CHECK(::write(e.emb_fd_, embeddings, sizeof embeddings) == sizeof embeddings);
        e.emb_cols_ = 1; e.emb_rb_ = 4; e.emb_rows_ = kM; e.emb_type_ = 0;
        const auto launch = [&](uint32_t layer, const char* tag, vmplan::Kernel kernel) {
            auto& l = e.plan_.launches.emplace_back();
            l.layer = static_cast<int32_t>(layer); l.tag = tag; l.kernel = kernel;
            l.ops = {vm::ConvertF32ToF16};
        };
        for (uint32_t l = 0; l < kLayers; ++l) {
            launch(l, vmds41::kTagCsaRopeRingFused, vmplan::Kernel::Ds41Csa);
            if (l == 0) launch(l, vmds41::kTagCsaSelect, vmplan::Kernel::Ds41Csa);
            launch(l, vmds41::kTagCsaAttn, vmplan::Kernel::Ds41CsaAttn);
        }
        if (seed) {
            launch(kLayers, "mtp_seed_norm", vmplan::Kernel::Ds41Csa);
            launch(kLayers, vmds41::kTagCsaRope, vmplan::Kernel::Ds41Csa);
            launch(kLayers, vmds41::kTagRingFuse, vmplan::Kernel::Ds41KvRing);
            e.plan_.launches.back().attrs["verify_seed"] = 1;
        }
        Replica r; r.ranks = {0, 1, 2}; r.st.resize(3);
        std::string why;
        for (uint32_t rank = 0; rank < 3; ++rank) {
            auto& s = r.st[rank];
            s.ds41_verify = s.hy4_verify = s.hy4_hybrid = s.batch_eligible = true;
            s.batch_M = kM; s.io = 0x80000; s.csa_status_va = kStat;
            if (prompt) { // Position zero clears IO and fallback barriers via the mock arena.
                s.fb_bar_va = backend->arena(rank).slab.va;
                s.io += s.fb_bar_va;
            }
            s.values = kQ; s.values_bytes = 0x70000;
            s.batch_values = kBatch; s.batch_k.memcpy_u32 = kCopy;
            if (!missing_rank || rank != 2) {
                s.ds41_verify_k = {{kRopeRingMSymbol, kRopeM}, {kCsaAttnMSymbol, kCsaM}, {kCsaSplitKvMSymbol, kPartial},
                                   {kRopeRingLongMSymbol, kRopeLong}};
                if (!missing_reduce || rank != 2) s.ds41_verify_k.emplace(kCsaSplitKvReduceMSymbol, kReduce);
                s.ds41_verify_csa_scratch = kSplitScratch + uint64_t(rank) * 0x400000u;
            }
            if (prompt) s.ds41_verify_k["vj_ds41_fitq_groups"] = 0x777;
            s.ds41_tok_state = {{kSel, {0, 2048}}}; s.ds41_tok_state_va = {{kSel, kSelM}};
            const uint32_t n = e.plan_.launches.size();
            s.body_op_end = {n};
            s.ds41_verify_layout.launches.resize(n);
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            for (uint32_t li = 0; li < n; ++li) {
                const auto& l = e.plan_.launches[li];
                const auto layer = static_cast<uint32_t>(l.layer);
                const uint64_t off = layerspan(layer);
                // Rank-dependent Q width and deliberate padding, with the same
                // scalar VAs reused by every layer in the captured plan.
                const uint32_t q_bytes = lh(rank) * 512u * 4u + 64u;
                auto& spans = s.ds41_verify_layout.launches[li];
                s.op_launch.push_back(li); s.prog_host.emplace_back();
                auto& st = s.standalone.emplace_back();
                st.launch = li; st.layer = l.layer;
                vmling::Dispatch d;
                if (l.tag == vmds41::kTagCsaRopeRingFused) {
                    vmds41::RopeRingFusedIn in;
                    in.rope.n = layer == 0 ? 3 : 2;
                    const uint64_t x[] = {kQ, kV, kSideValue};
                    const uint32_t rows[] = {lh(rank), 1, 1}, dim[] = {512, 512, 128};
                    const uint32_t bytes[] = {q_bytes, 2048, 512};
                    const uint64_t offsets[] = {off, off + 0x20000, off + 0x32000};
                    for (uint32_t i = 0; i < in.rope.n; ++i) {
                        auto& rt = in.rope.t[i];
                        rt.x = x[i]; rt.x_bytes = bytes[i]; rt.table = kTable;
                        rt.rows = rows[i]; rt.dim = dim[i]; rt.sign = 1;
                        spans.push_back({x[i], bytes[i], offsets[i]});
                    }
                    in.ring_dst = win(layer); in.ring_dst_bytes = kSlots * kWinBytes;
                    in.m = 1; in.D = 512; in.ring_slots = kSlots; in.fmt = vmds41::kFmtFp8E4m3; in.ring_task = 1;
                    uint32_t offsets_pos[kRopeMultiMax]{}, start = 0;
                    CHECK(vmds41::pack_rope_ring_fused(in, &d, offsets_pos, &start, &why));
                    for (uint32_t i = 0; i < in.rope.n; ++i)
                        s.pos_patches.push_back({li, offsets_pos[i], i == 2 ? 2u : 0u, 2u});
                    s.pos_patches.push_back({li, start});
                    s.ds41_undo.emplace(li, CircularWrite{win(layer), undo(layer), kSlots, kWinBytes});
                    st.kernel_object = kRope;
                } else if (l.tag == vmds41::kTagCsaRope || l.tag == vmds41::kTagRingFuse) {
                    // Compact seed producer: an additional circular writer with no attention grid.
                    const bool ring = l.tag == vmds41::kTagRingFuse;
                    const uint32_t src[] = {kV, 0, 1, 512, 0, 0, kTable, 0, 1};
                    const uint32_t dst[] = {kV, 0, uint32_t(win(layer)), 0, 1, 512, 0, kSlots, 1};
                    d.symbol = ring ? "vj_ds41_ring_fuse" : "vj_ds41_rope_tail";
                    d.args.resize(sizeof src);
                    std::memcpy(d.args.data(), ring ? dst : src, sizeof src);
                    d.kernarg_bytes = sizeof src; d.grid_x = d.wg_x = 256; d.grid_y = 1;
                    st.kernel_object = kRope;
                    st.bar0_epoch_off = UINT32_MAX;
                    spans = {{kV, 2048, off}};
                    s.pos_patches.push_back({li, ring ? 24u : 16u});
                    if (ring) s.ds41_undo.emplace(li, CircularWrite{win(layer), undo(layer), kSlots, kWinBytes});
                } else if (l.tag == vmds41::kTagCsaSelect || l.tag == "mtp_seed_norm") {
                    // One scalar side op per token; also a placeholder for seed normalization.
                    d.args.resize(8); std::memcpy(d.args.data(), &kSel, 8);
                    d.kernarg_bytes = 8; d.wg_x = d.grid_x = 256; d.grid_y = 1;
                    st.kernel_object = kSide;
                } else {
                    vmds41::CsaAttnIn in;
                    in.qh = kQ; in.qh_bytes = q_bytes; in.oq = kO; in.oq_bytes = 65536;
                    in.win = win(layer); in.cmp = kCmp; in.sel = kSel; in.sink = kSink;
                    in.rope = kTable; in.status = kStat; in.ratio = 2; in.src_layer = 0; in.n_sel = 512;
                    in.head0 = rank == 0 ? 0u : (rank == 1 ? 22u : 43u);
                    in.local_heads = lh(rank); in.ultra_groups = 8;
                    if (split) { in.wph = 4; in.ws = 0x30000000; }
                    uint32_t offset = 0;
                    CHECK(vmds41::pack_csa_attn(in, &d, &offset, &why));
                    CHECK(d.symbol == vmds41::kCsaUltraSymbol);
                    s.pos_patches.push_back({li, offset});
                    st.csa_ultra_patch = s.grid_patches.size();
                    s.grid_patches.push_back({li, li, d.grid_x, d.grid_x * (split ? 4u : 1u), vmds41::kCsaGridPosCut, kCsaUltra, kCsaLong});
                    spans = {{kQ, q_bytes, off}, {kO, 65536, off + 0x22000}};
                    st.kernel_object = kCsaUltra;
                }
                st.symbol = d.symbol; st.grid_x = d.grid_x; st.grid_y = d.grid_y; st.wg_x = d.wg_x;
                st.kernarg_bytes = d.kernarg_bytes;
                s.standalone_args->push_back(std::move(d.args));
            }
        }
        const int32_t toks[kM] = {};
        int32_t preds[kM] = {};
        r.st[0].batch_toks_va = 0x81000;
        std::vector<Schedules> out;
        for (const auto& [pos, env, long_env, width] : windows) {
            const uint32_t M = width ? width : default_M;
            if (env) ::setenv("VJ_DS41_VERIFY_BATCH_ATTN", env, 1);
            else ::unsetenv("VJ_DS41_VERIFY_BATCH_ATTN");
            if (long_env) ::setenv("VJ_DS41_VERIFY_BATCH_ATTN_LONG", long_env, 1);
            else ::unsetenv("VJ_DS41_VERIFY_BATCH_ATTN_LONG");
            // Same pre-probe predicate as the real KFD loader, without opening a device.
            CHECK(vmds41::verify_batch_attn_object_enabled(vmds41::kVerifyCsaSplitKvMObject) ==
                  (env && *env == '1' && long_env && *long_env == '1'));
            CHECK(vmds41::verify_batch_attn_object_enabled(vmds41::kVerifyRopeRingMObject) == (env && *env == '1'));
            CHECK(vmds41::verify_batch_attn_object_enabled(vmds41::kVerifyCsaAttnMObject) == (env && *env == '1'));
            if (setup && out.empty()) {
                const auto start = std::chrono::steady_clock::now();
                e.prewarm_ds41_verify(r);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                std::printf("TP3 setup_ms=%.6f\n", std::chrono::duration<double, std::milli>(elapsed).count());
                for (const auto& ds : backend->schedule) CHECK(ds.empty());
            }
            Ds41VerifyPass pass{};
            if (!e.prefill_chunk(r, toks, pos, M, &why, prompt ? nullptr : preds, !prompt, false, 0,
                                 hits ? &pass : nullptr, 40, prompt)) {
                std::fprintf(stderr, "%s\n", why.c_str());
                CHECK(false);
            }
            if (hits) hits->push_back(pass.full_template_hit);
            out.push_back(std::move(backend->schedule));
            backend->schedule = {};
        }
        return out;
    }
    static Schedules capture(uint32_t pos, uint32_t M, const char* env, bool missing_rank = false, bool split = false) {
        return std::move(capture_windows({{pos, env}}, M, false, missing_rank, split).front());
    }
};

void prompt_schedule() {
    const auto run = [](bool fast, bool split, bool missing) {
        ::setenv("VJ_DS41_PROMPT_SEED_FAST", fast ? "1" : "0", 1);
        return Ds41VerifyBatchAttnTest::capture_windows({{0,"1","1"}, {124,"1","1"}, {128,"1","1"}, {256,"1","1"}},
            12, true, false, split, missing, false, nullptr, false, true);
    };
    const auto ref = run(false, true, false), fast = run(true, true, false), missing = run(true, true, true);
    const auto plain = run(false, false, false), no_snapshot = run(true, false, false);
    ::unsetenv("VJ_DS41_PROMPT_SEED_FAST");
    for (unsigned t = 0; t < 3; ++t) {
        for (size_t j = 0; j < fast.size(); ++j) {
            CHECK(ref[j][t].size() == 12 * (2 * kLayers + 1));
            CHECK(fast[j][t].size() == (j ? 3u : 2u) * kLayers + 12);
            CHECK(fast[j][t].front().kernel_object == (j ? kRopeLong : kRopeM));
            for (const auto& d : fast[j][t]) CHECK(d.kernel_object != kCopy);
            if (j) {
                same_schedule(ref[j], missing[j], t);
                same_schedule(plain[j], no_snapshot[j], t);
            }
        }
    }
}

void schedule(uint32_t pos, uint32_t M) {
    const auto on = Ds41VerifyBatchAttnTest::capture(pos, M, "1");
    const auto off = Ds41VerifyBatchAttnTest::capture(pos, M, "0");
    const auto def = Ds41VerifyBatchAttnTest::capture(pos, M, nullptr);
    const auto missing = Ds41VerifyBatchAttnTest::capture(pos, M, "1", true);
    const auto split = Ds41VerifyBatchAttnTest::capture(pos, M, "1", false, true);
    const auto split_off = Ds41VerifyBatchAttnTest::capture(pos, M, "0", false, true);
    for (uint32_t t = 0; t < 3; ++t) {
        same_schedule(off, def, t);
        same_schedule(off, missing, t);
        if (pos + M > kSlots) same_schedule(split, split_off, t);
        else CHECK(split_off[t].size() - split[t].size() == kLayers * 2 * (M - 1));
        CHECK(off[t].size() - on[t].size() == kLayers * 2u * (M - 1u));
        size_t i = 0, j = 0;
        for (uint32_t l = 0; l < kLayers; ++l) {
            const CircularWrite w{win(l), undo(l), kSlots, kWinBytes};
            for (uint32_t m = 0; m < M; ++m) {
                if (w.overwrites(pos + m)) {
                    CHECK(on[t][i].kernel_object == kCopy && on[t][i].barrier);
                    const auto p = get<std::array<uint64_t, 3>>(on[t][i++]);
                    CHECK(p[0] == w.saved(m) && p[1] == w.live(pos + m) && p[2] == kWinBytes / 4u);
                    CHECK(p == (get<std::array<uint64_t, 3>>(off[t][j++])));
                }
                CHECK(off[t][j++].kernel_object == kRope);
                if (l == 0) CHECK(off[t][j++].kernel_object == kSide);
                CHECK(off[t][j++].kernel_object == (pos + m < kSlots ? kCsaUltra : kCsaLong));
            }
            CHECK(on[t][i].kernel_object == kRopeM && on[t][i].grid_z == M);
            const auto rr = get<RopeRingMArgs>(on[t][i++]);
            CHECK(rr.ring.start_pos == pos && rr.ring.ring_dst == win(l));
            if (l == 0) for (uint32_t m = 0; m < M; ++m) {
                CHECK(on[t][i].kernel_object == kSide);
                CHECK(get<uint64_t>(on[t][i++]) == kSelM + m * 2048u);
            }
            CHECK(on[t][i].kernel_object == kCsaM && on[t][i].grid_z == M && on[t][i].grid_x == lh(t) * 256u);
            const auto aa = get<CsaAttnMArgs>(on[t][i++]);
            CHECK(aa.csa.cmp == kCmp && aa.csa.sel == kSelM && aa.sel_stride == 2048 && aa.csa.src_layer == 0);
            CHECK(aa.csa.win == win(l) && aa.undo == undo(l));
            CHECK(aa.csa.qh == rr.ring.rope.x[0] && aa.q_stride == lh(t) * 2048u + 64u && aa.q_stride == rr.x_stride[0]);
        }
        CHECK(i == on[t].size() && j == off[t].size() && on[t].size() == on[0].size());
        for (size_t k = 0; k < on[t].size(); ++k) {
            const auto& a = on[t][k]; const auto& b = on[0][k];
            CHECK(a.kernel_object == b.kernel_object && a.grid_z == b.grid_z && a.kernarg_bytes == b.kernarg_bytes);
            CHECK(a.barrier && a.kernarg_bytes <= 288 && !a.bar0_collective);
        }
    }
    std::printf("TP3 capture pos0=%u M=%u: %zu -> %zu launches/rank (saved %zu), equal phase order; OFF and rank fallback exact\n",
                pos, M, off[0].size(), on[0].size(), off[0].size() - on[0].size());
}

void split_schedule(uint32_t pos, uint32_t M) {
    const auto runs = Ds41VerifyBatchAttnTest::capture_windows(
        {{pos,"1"}, {pos,"1","0"}, {pos,"1","1"}, {pos,"0","1"}, {pos,"0","0"}}, M, false, false, true);
    const auto missing = Ds41VerifyBatchAttnTest::capture_windows({{pos,"1","1"}}, M, false, false, true, true).front();
    const bool uses_split = pos + M > kSlots;
    for (uint32_t t = 0; t < 3; ++t) {
        same_schedule(runs[0], runs[1], t);  // unset/0 long flag, parent ON
        same_schedule(runs[3], runs[4], t);  // long flag alone has no effect
        same_schedule(runs[0], missing, t);  // missing reducer on rank 2 keeps the original schedule
        if (!uses_split) {
            same_schedule(runs[0], runs[2], t);
            continue;
        }
        same_schedule(runs[0], runs[3], t);  // the existing cliff, with both attention launches serial
        const auto& on = runs[2][t];
        const uint32_t overwrites = pos >= kSlots ? M : pos + M - kSlots;
        CHECK(runs[0][t].size() - on.size() == kLayers * (2 * M - 3 + overwrites));
        CHECK(on.size() == kLayers * 3u + M);  // no per-token snapshots or attention dispatches
        size_t i = 0;
        for (uint32_t l = 0; l < kLayers; ++l) {
            CHECK(on[i].kernel_object == kRopeLong && on[i].grid_z == M && on[i].barrier);
            const auto r = get<RopeRingLongMArgs>(on[i++]);
            const auto& rr = r.rope;
            CHECK(rr.ring.start_pos == pos && rr.ring.ring_dst == win(l) && r.undo == undo(l));
            if (l == 0) for (uint32_t m = 0; m < M; ++m) {
                CHECK(on[i].kernel_object == kSide);
                CHECK(get<uint64_t>(on[i++]) == kSelM + m * 2048u);
            }
            const auto& partial = on[i++];
            const auto& reduce = on[i++];
            CHECK(partial.kernel_object == kPartial && reduce.kernel_object == kReduce);
            CHECK(partial.grid_y == 4 && reduce.grid_y == 1);
            for (const auto* d : {&partial, &reduce}) {
                CHECK(d->barrier && d->grid_x == lh(t) * 256u && d->grid_z == M && d->wg_x == 256u);
                CHECK(d->wg_y == 1 && d->wg_z == 1 && !d->system_collective);
            }
            CHECK(std::memcmp(partial.kernarg, reduce.kernarg, sizeof partial.kernarg) == 0);
            const auto p = get<CsaSplitKvMArgs>(partial);
            const auto& a = p.attn.csa;
            CHECK(a.os == kSplitScratch + uint64_t(t) * 0x400000u && p.wph == 4);
            CHECK(a.pos == pos && a.win == rr.ring.ring_dst && p.attn.undo == undo(l));
            CHECK(a.qh == rr.ring.rope.x[0] && p.attn.q_stride == rr.x_stride[0] && p.attn.out_stride == 65536);
            CHECK(a.cmp == kCmp && a.sel == kSelM && p.attn.sel_stride == 2048 && a.pad == 2);
        }
        CHECK(i == on.size() && on.size() == runs[2][0].size());
    }
    if (uses_split && M == 6u) {
        std::printf("TP3 Split-KV capture pos0=%u M=%u: %zu -> %zu launches/rank (saved %zu)\n",
                    pos, M, runs[0][0].size(), runs[2][0].size(), runs[0][0].size() - runs[2][0].size());
    }
}

void wide_seed_cache() {
    const std::vector<Window> windows{{127,"1","1"}, {139,"1","1"}, {151,"1","1"},
                                      {126,"1","1"}, {127,"1","1"}, {513,"1","1"}};
    ::setenv("VJ_DS41_VERIFY_COMPACT_SEED", "1", 1);
    const auto fresh = Ds41VerifyBatchAttnTest::capture_windows(windows, 12, false, false, true, false, true);
    ::setenv("VJ_DS41_VERIFY_TEMPLATE_CACHE", "1", 1);
    ::setenv("VJ_DS41_VERIFY_HOST_ZERO", "1", 1);
    for (bool seed : {false, true}) {
        std::vector<bool> hits;
        const auto cached = Ds41VerifyBatchAttnTest::capture_windows(windows, 12, true, false, true, false, seed, &hits);
        // Plain split attention folds all long positions. With seed rings retain exact crossing masks.
        CHECK(hits == std::vector<bool>({false, !seed, true, !seed, true, true}));
        if (!seed) continue;
        for (size_t i = 0; i < windows.size(); ++i) for (uint32_t t = 0; t < 3; ++t) {
            same_schedule(fresh[i], cached[i], t);
            const auto& d = cached[i][t].back();
            CHECK(d.kernel_object == kRopeLong && d.grid_z == 12);
            const auto a = get<RopeRingLongMArgs>(d);
            CHECK(a.rope.ring.start_pos == windows[i].pos && a.undo == undo(kLayers));
        }
    }
    ::unsetenv("VJ_DS41_VERIFY_HOST_ZERO");
    ::unsetenv("VJ_DS41_VERIFY_TEMPLATE_CACHE");
    ::unsetenv("VJ_DS41_VERIFY_COMPACT_SEED");
}

// Use the production expansion timer on a TP3 40-layer mock. The optional
// benchmark takes (pos, M) pairs on stdin; no model, device or synthetic timer.
void prewarm_cache(bool bench) {
    std::vector<Window> windows;
    if (bench) {
        uint32_t pos, m;
        while (std::scanf("%u%u", &pos, &m) == 2) {
            CHECK(m && m <= kM);
            windows.push_back({pos,"1","1",m});
        }
        CHECK(!windows.empty());
        ::setenv("VJ_DS41_VERIFY_MRI", "1", 1);
    } else {
        for (uint32_t m = 1; m <= kM; ++m) windows.push_back({31,"1","1",m});
        for (uint32_t pos = kSlots - kM + 1; pos < kSlots; ++pos) windows.push_back({pos,"1","1",kM});
        for (uint32_t m : {12u, 8u, 12u, 3u}) windows.push_back({139,"1","1",m});
        windows.push_back({1024,"1","1",12});
        windows.push_back({127,"1","1",8}); // unprimed tail crossing must miss, then hit
        windows.push_back(windows.back());
        ::setenv("VJ_DS41_VERIFY_PREWARM", "0", 1);
    }
    ::setenv("VJ_DS41_VERIFY_COMPACT_SEED", "1", 1);
    ::setenv("VJ_DS41_VERIFY_ZERO_HOST", "1", 1);
    ::setenv("VJ_DS41_VERIFY_HOST_ZERO", "1", 1);
    ::setenv("VJ_DS41_SKIP_IDX_SHORT", "1", 1);
    const auto run = [&](std::vector<bool>& hits) {
        return Ds41VerifyBatchAttnTest::capture_windows(windows, kM, true, false, true, false, true, &hits, true);
    };
    std::vector<bool> hits;
    const auto lazy = run(hits);
    if (bench) {
        std::printf("steps=%zu full_hits=%zu\n", hits.size(), size_t(std::count(hits.begin(), hits.end(), true)));
        return;
    }
    CHECK(!hits.front());
    ::unsetenv("VJ_DS41_VERIFY_PREWARM");
    hits.clear();
    const auto primed = run(hits);
    for (size_t i = 0; i < windows.size(); ++i) {
        CHECK(hits[i] == (i != windows.size() - 2));
        for (uint32_t t = 0; t < 3; ++t) same_schedule(lazy[i], primed[i], t);
    }
    ::unsetenv("VJ_DS41_SKIP_IDX_SHORT");
    ::unsetenv("VJ_DS41_VERIFY_HOST_ZERO");
    ::unsetenv("VJ_DS41_VERIFY_ZERO_HOST");
    ::unsetenv("VJ_DS41_VERIFY_COMPACT_SEED");
}

void cache_parity(uint32_t M, bool split) {
    const std::vector<Window> windows{{52,"1"}, {58,"1"}, {128,"1"}, {132,"1","0"},
                                      {124,"1","1"}, {126,"1","1"}, {128,"1","1"}, {132,"1","1"},
                                      {256,"1","1"}, {512,"1","1"}, {1150,"1","1"},
                                      {132,"0","1"}, {138,"0","0"}, {52,"1"}};
    const auto fresh = Ds41VerifyBatchAttnTest::capture_windows(windows, M, false, false, split);
    FILE* log = std::tmpfile();
    const int err = ::dup(STDERR_FILENO);
    CHECK(log && err >= 0 && ::dup2(::fileno(log), STDERR_FILENO) >= 0);
    ::setenv("VJ_DS41_VERIFY_MRI", "1", 1);
    const auto cached = Ds41VerifyBatchAttnTest::capture_windows(windows, M, true, false, split);
    ::unsetenv("VJ_DS41_VERIFY_MRI");
    std::fflush(stderr);
    CHECK(::dup2(err, STDERR_FILENO) >= 0);
    ::close(err);
    std::rewind(log);
    char line[2048];
    size_t i = 0;
    while (std::fgets(line, sizeof line, log)) {
        if (!std::strstr(line, "template_hits=")) continue;
        CHECK(i < windows.size());
        const bool warm = i == 1 || i == 3 || (i == 5 && M == 2) || (i >= 7 && i <= 10) || i == 12 || i == 13;
        CHECK(std::strstr(line, warm ? "template_hits=120 template_builds=0" : "template_hits=0 template_builds=120"));
        ++i;
    }
    std::fclose(log);
    CHECK(i == windows.size());
    for (i = 0; i < windows.size(); ++i)
        for (uint32_t t = 0; t < 3; ++t) same_schedule(fresh[i], cached[i], t);
    std::printf("TP3 M=%u Split-KV=%d: byte-exact template replay at short, crossing and wrapped positions\n", M, split);
}

// W72 VJ_DS41_SKIP_IDX_SHORT: the indexer select launch (tag kTagCsaSelect) is omitted from the verify dispatch
// table while pos0+M-1 < 512 and kept byte-identically at the 512 boundary.
void skip_idx_short(uint32_t pos, uint32_t M) {
    ::unsetenv("VJ_DS41_SKIP_IDX_SHORT");
    const auto base = Ds41VerifyBatchAttnTest::capture(pos, M, "1");
    ::setenv("VJ_DS41_SKIP_IDX_SHORT", "1", 1);
    const auto skip = Ds41VerifyBatchAttnTest::capture(pos, M, "1");
    ::unsetenv("VJ_DS41_SKIP_IDX_SHORT");
    const bool short_window = uint64_t(pos) + M - 1u < 512u;
    for (uint32_t t = 0; t < 3; ++t) {
        if (!short_window) {
            same_schedule(skip, base, t);
            continue;
        }
        const auto count_side = [&](const std::vector<BatchDispatch>& v) {
            return std::count_if(v.begin(), v.end(), [](const BatchDispatch& d) { return d.kernel_object == kSide; });
        };
        const size_t side = count_side(base[t]);
        CHECK(side > 0u);
        CHECK(count_side(skip[t]) == 0u);
        CHECK(base[t].size() - skip[t].size() == side);
    }
    std::printf("W72 SKIP_IDX_SHORT pos=%u M=%u (%s): select launch %s\n", pos, M,
                short_window ? "short" : "boundary", short_window ? "skipped" : "kept");
}
} // namespace vegajet::vmengine

int main(int argc, char** argv) {
    if (argc == 2 && (!std::strcmp(argv[1], "--prewarm") || !std::strcmp(argv[1], "--bench-prewarm"))) {
        vegajet::vmengine::prewarm_cache(!std::strcmp(argv[1], "--bench-prewarm"));
        return 0;
    }
    vegajet::vmengine::prompt_schedule();
    for (auto pos : {0u, 127u, 128u, 1025u}) prefill_wrap(pos);
    for (uint32_t M = 2; M <= kM; ++M) {
        numerical(20, M, M != 5);
        for (uint32_t pos : {124u, 126u, 128u, 132u, 256u, 512u, 1150u})
            numerical(pos, M, true, 4, pos == 126u && M == 4u);
        if (M == 4u) numerical(126, M, true, 4, true, true);  // short vs long foreign-head clearing
    }
    numerical(128, 4, false, 4);  // window-only Split-KV
    numerical(132, 4, true, 2);
    numerical(1150, 6, true, 3);  // uneven split boundaries at selection cap
    numerical(132, 4);           // existing non-split long path
    // M=12 short-select regression at both the scalar and Split-KV M=12 paths.
    numerical(20, 12, true);
    numerical(500, 12, true, 4);
    for (uint32_t M : {4u, 6u, 12u}) vegajet::vmengine::schedule(20, M);
    vegajet::vmengine::schedule(126, 4);
    vegajet::vmengine::schedule(128, 4);
    vegajet::vmengine::schedule(132, 6);
    for (uint32_t M = 2; M <= kM; ++M) {
        for (uint32_t pos : {124u, 126u, 128u, 132u, 256u, 512u, 1150u})
            vegajet::vmengine::split_schedule(pos, M);
        vegajet::vmengine::cache_parity(M, true);
    }
    vegajet::vmengine::cache_parity(6, false);
    vegajet::vmengine::wide_seed_cache();
    for (uint32_t M : {4u, 6u}) {
        vegajet::vmengine::skip_idx_short(20, M);
        vegajet::vmengine::skip_idx_short(506, M);
    }
    vegajet::vmengine::skip_idx_short(509, 4);
    vegajet::vmengine::skip_idx_short(512, 4);
    return 0;
}
