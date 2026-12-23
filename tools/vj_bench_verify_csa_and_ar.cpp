// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under the rig queue: vj_bench_verify_csa_and_ar <hsaco-directory>
// 2-second Card-0 cold-L2 loopback benchmark + byte-exact baseline parity for both
// opt-in verify paths:
//   * VJ_DS41_VERIFY_AR_V4=1      (40-WG vj_ds41_verify_ar_post_m vs 60-WG vj_ds41_verify_ar_post_m_v4)
//   * VJ_DS41_VERIFY_CSA_M_SHARED (Split-KV + reduce vs single-launch M-token shared-KV m4/m6)
// Each case rotates kRot non-aliasing image slots (working set > MI50 L2) and checks
// byte-exact output parity against the baseline before timing either arm.
// The AR loopback flag buffer is the FULL 3-peer flag image (kPeerFlagU32Stride u32 per
// peer = 64 tile lines/peer, >= 60 tiles) so all three peer slots satisfy status==0.
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace attn = vjds41verifyattn;
namespace bar0 = vegajet::bar0;
namespace vmar = vegajet::vmar;
using attn::CsaAttnMArgs;
using attn::CsaMSharedMArgs;
using attn::CsaSplitKvMArgs;

constexpr uint32_t D = b::kDim, H = 4 * D;
constexpr uint32_t kRot = 32;              // rotated slots per case -> touched set > 8 MiB L2
constexpr float kTotalBudgetMs = 2000.f;   // total event-measured time across all arms
constexpr uint32_t kCsaD = 512u, kSlots = attn::kSlots, kWinBytes = attn::kWinBytes;
constexpr uint32_t kCsaHeads = 64u, kCsaLh = 22u, kCsaWph = 4u, kCsaPad = 2u;

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
void check(hipError_t err) {
    if (err != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(err)); std::exit(1); }
}
struct Buffer {
    void* ptr{};
    size_t bytes{};
    explicit Buffer(size_t n) : bytes(n ? n : 4) { check(hipMalloc(&ptr, bytes)); }
    ~Buffer() { check(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }
    void put(const void* src, size_t n) { check(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice)); }
    void get_at(size_t off, void* dst, size_t n) const {
        check(hipMemcpy(dst, static_cast<const char*>(ptr) + off, n, hipMemcpyDeviceToHost));
    }
};
struct Kernel {
    hipModule_t mod{};
    hipFunction_t fn{};
    Kernel(const std::string& path, const char* symbol) {
        check(hipModuleLoad(&mod, path.c_str()));
        check(hipModuleGetFunction(&fn, mod, symbol));
    }
    ~Kernel() { check(hipModuleUnload(mod)); }
    void launch_raw(const void* args, size_t bytes, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t wg) const {
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(args),
                         HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        check(hipModuleLaunchKernel(fn, gx, gy, gz, wg, 1, 1, 0, nullptr, nullptr, extra));
    }
};
struct Timer {
    hipEvent_t start{}, stop{};
    Timer() { check(hipEventCreate(&start)); check(hipEventCreate(&stop)); }
    ~Timer() { check(hipEventDestroy(start)); check(hipEventDestroy(stop)); }
    template <class F>
    float batch(F&& fn, unsigned n) const {
        check(hipEventRecord(start));
        for (unsigned i = 0; i < n; ++i) fn();
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// ---- AR/Post: 40-WG baseline vs 60-CU V4 ----
bool bench_ar(const std::string& dir, float arm_budget_ms, double& timed_total_ms) {
    bool passed = true;
    Kernel k40(dir + "vj_ds41_verify_ar_post_m.hsaco", "vj_ds41_verify_ar_post_m");
    Kernel k60(dir + "vj_ds41_verify_ar_post_m_v4.hsaco", sp::kArV4Kernel);
    const Timer timer;
    for (uint32_t M : {4u, 6u}) {
        for (uint32_t wo = 0u; wo <= 1u; ++wo) {
            const uint32_t pitch = M * D / 2, rx_words = 2 * b::kTp * pitch;
            const size_t partial_bytes = size_t(M) * D * 4;
            const size_t hc_bytes = size_t(M) * H * 4;
            const size_t post_bytes = size_t(M) * 4 * 4;
            const size_t comb_bytes = size_t(M) * 16 * 4;
            const size_t result_bytes = wo ? partial_bytes : sizeof(sp::Scratch);
            const size_t rx_bytes = size_t(rx_words) * 4;
            // Full per-peer flag image: 60 tiles x 3 ranks x 64 B (16 u32 line) =
            // 11520 B; allocated at the complete 3 * kPeerFlagU32Stride u32 stride
            // (12288 B) so every tile 0..59 on all three peer slots is valid.
            const size_t flag_bytes = size_t(b::kTp) * vmar::kPeerFlagU32Stride * 4u;
            static_assert(b::kTiles <= sp::kArV4Tiles && sp::kArV4Tiles <= bar0::kFlagTiles);
            static_assert(vmar::kPeerFlagU32Stride == bar0::kFlagTiles * 16u);
            const size_t status_bytes = 64;
            const size_t off_partial = 0;
            const size_t off_hc = align256(off_partial + partial_bytes);
            const size_t off_post = align256(off_hc + hc_bytes);
            const size_t off_comb = align256(off_post + post_bytes);
            const size_t off_result = align256(off_comb + comb_bytes);
            const size_t off_rx = align256(off_result + result_bytes);
            const size_t off_flag = align256(off_rx + rx_bytes);
            const size_t off_status = align256(off_flag + flag_bytes);
            const size_t stride = align256(off_status + status_bytes);
            Buffer pool(stride * kRot);

            std::vector<float> p(M * D), h(M * H), pw(M * 4), cb(M * 16);
            std::mt19937 rng(733 + M * 17 + wo);
            for (auto& v : p) v = (int(rng() % 4096) - 2048) / 1024.f;
            for (auto& v : h) v = (int(rng() % 4096) - 2048) / 1024.f;
            for (auto& v : pw) v = int(rng() % 1024) / 1024.f;
            // Contractive HC mix keeps repeated timed updates finite.
            for (auto& v : cb) v = int(rng() % 1024) / 4096.f;
            // Rank 0 must write its own slice in the active bank. Simulate
            // incoming ranks with distinct data per rank and bank so a wrong
            // stride/bank cannot pass just because the slices are identical.
            std::vector<uint32_t> rxhost(rx_words, 0x7e007e00u);
            for (uint32_t bank = 0; bank < 2; ++bank)
                for (uint32_t r = 1; r < b::kTp; ++r)
                    for (uint32_t w = 0; w < pitch; ++w) {
                        const uint32_t at = (2 * w + 83u * r + 113u * bank) % (M * D);
                        rxhost[(bank * b::kTp + r) * pitch + w] = vjf::f2h(p[at]) |
                            (uint32_t(vjf::f2h(p[(at + 1u) % (M * D)])) << 16u);
                    }
            std::vector<uint8_t> host_all(stride * kRot, 0);
            for (uint32_t slot = 0; slot < kRot; ++slot) {
                uint8_t* dst = host_all.data() + size_t(slot) * stride;
                std::memcpy(dst + off_partial, p.data(), partial_bytes);
                std::memcpy(dst + off_hc, h.data(), hc_bytes);
                std::memcpy(dst + off_post, pw.data(), post_bytes);
                std::memcpy(dst + off_comb, cb.data(), comb_bytes);
                std::memset(dst + off_result, 0x5a, result_bytes);
                std::memcpy(dst + off_rx, rxhost.data(), rx_bytes);
                // flags/status zero from vector init
            }
            const auto reset = [&] { pool.put(host_all.data(), host_all.size()); };
            const auto make_args = [&](uint32_t slot, uint32_t epoch) {
                const uint64_t base = uint64_t(pool.ptr) + uint64_t(slot) * stride;
                sp::ArArgs a{};
                a.partial = base + off_partial;
                a.hc = base + off_hc;
                a.post = base + off_post;
                a.comb = base + off_comb;
                a.rx = base + off_rx;
                a.flag = base + off_flag;
                a.status = base + off_status;
                if (wo) a.out = base + off_result;
                else a.scratch = base + off_result;
                for (uint32_t r = 0; r < b::kTp; ++r) {
                    a.peer_rx[r] = a.rx;  // all pushes target source slice me=0
                    // Transpose the me=0 destinations into the local incoming
                    // flag stripes; this synthesizes the two remote publishes.
                    a.peer_flag[r] = a.flag + uint64_t(r) * vmar::kPeerFlagU32Stride * sizeof(uint32_t);
                }
                a.M = M;
                a.me = 0;
                a.epoch = epoch;
                a.write_out = wo;
                return a;
            };
            const auto launch40 = [&](const sp::ArArgs& a) {
                k40.launch_raw(&a, sizeof a, b::kTiles, 1, 1, sp::kArThreads);
            };
            const auto launch60 = [&](const sp::ArArgs& a) {
                k60.launch_raw(&a, sizeof a, sp::kArV4Tiles, 1, 1, sp::kArV4Threads);
            };
            std::vector<uint8_t> ref_hc(hc_bytes), got_hc(hc_bytes);
            std::vector<uint32_t> local_rx(pitch);
            std::vector<uint32_t> result(wo ? M * D : sizeof(sp::Scratch::failed) / sizeof(uint32_t));
            const auto read_arm = [&](bool is60, uint32_t epoch, std::vector<uint8_t>& hc) {
                reset();
                const auto a = make_args(0, epoch);
                if (is60) launch60(a); else launch40(a);
                check(hipDeviceSynchronize());
                uint32_t st;
                pool.get_at(off_status, &st, sizeof st);
                if (st) {
                    std::fprintf(stderr, "AR M=%u write_out=%u epoch=%u %s status=%u\n",
                                 M, wo, epoch, is60 ? "V4" : "baseline", st);
                    return false;
                }
                pool.get_at(off_hc, hc.data(), hc_bytes);
                const uint32_t bank = (epoch & 1u) * b::kTp * pitch;
                pool.get_at(off_rx + size_t(bank) * sizeof(uint32_t), local_rx.data(), pitch * sizeof(uint32_t));
                for (uint32_t w = 0; w < pitch; ++w) {
                    const uint32_t wire = vjf::f2h(p[2u * w]) | (uint32_t(vjf::f2h(p[2u * w + 1u])) << 16u);
                    if (local_rx[w] != wire) {
                        std::fprintf(stderr, "AR M=%u write_out=%u epoch=%u %s local RX word %u differs\n",
                                     M, wo, epoch, is60 ? "V4" : "baseline", w);
                        return false;
                    }
                }
                pool.get_at(off_result, result.data(), result.size() * sizeof(uint32_t));
                const uint32_t tiles = is60 ? sp::kArV4Tiles : b::kTiles;
                for (uint32_t i = 0; i < result.size(); ++i) {
                    uint32_t expected = i < tiles ? 0u : 0x5a5a5a5au;
                    if (wo) {
                        float f = vjf::h2f(vjf::f2h(p[i]));
                        for (uint32_t r = 1; r < b::kTp; ++r) {
                            const uint32_t word = rxhost[bank + r * pitch + i / 2u];
                            f += vjf::h2f(static_cast<uint16_t>(word >> (16u * (i & 1u))));
                        }
                        expected = vjf::as_u32(f);
                    }
                    if (result[i] != expected) {
                        std::fprintf(stderr, "AR M=%u write_out=%u epoch=%u %s %s[%u]: %08x != %08x\n",
                                     M, wo, epoch, is60 ? "V4" : "baseline", wo ? "out" : "verdict",
                                     i, result[i], expected);
                        return false;
                    }
                }
                return true;
            };
            bool case_ok = true;
            for (uint32_t epoch : {17u, 18u}) {
                if (!read_arm(false, epoch, ref_hc) || !read_arm(true, epoch, got_hc)) {
                    case_ok = false;
                    break;
                }
                if (ref_hc != got_hc) {
                    const size_t byte = std::mismatch(ref_hc.begin(), ref_hc.end(), got_hc.begin()).first - ref_hc.begin();
                    std::fprintf(stderr, "AR M=%u write_out=%u epoch=%u: HC parity failed at float %zu\n",
                                 M, wo, epoch, byte / sizeof(float));
                    case_ok = false;
                    break;
                }
            }
            if (!case_ok) { passed = false; continue; }
            std::printf("AR M=%u write_out=%u: byte-exact HC, %s, status=0 (both RX banks)\n",
                        M, wo, wo ? "byte-exact out" : "all active tile verdicts zero");
            const auto time_arm = [&](bool is60) {
                reset();
                uint32_t idx = 0, ep = 101;
                float t = 0, total = 0;
                unsigned n = 0;
                while (t < arm_budget_ms) {
                    const float dt = timer.batch([&] {
                        const sp::ArArgs a = make_args(idx % kRot, ep++);
                        ++idx;
                        if (is60) launch60(a); else launch40(a);
                    }, 16);
                    t += dt; total += dt; n += 16;
                }
                timed_total_ms += total;
                for (uint32_t slot = 0; slot < std::min(kRot, idx); ++slot) {
                    uint32_t st;
                    pool.get_at(size_t(slot) * stride + off_status, &st, sizeof st);
                    if (st) {
                        std::fprintf(stderr, "AR M=%u write_out=%u %s timed slot=%u status=%u\n",
                                     M, wo, is60 ? "V4" : "baseline", slot, st);
                        return 0.f;
                    }
                }
                return 1000.f * t / n;
            };
            const float u40 = time_arm(false);
            const float u60 = time_arm(true);
            if (!u40 || !u60) { passed = false; continue; }
            std::printf("AR M=%u write_out=%u: 40-WG=%.2f us V4-60WG=%.2f us speedup=%.3fx cold-L2\n",
                        M, wo, double(u40), double(u60), double(u40 / u60));
        }
    }
    return passed;
}

// ---- CSA: Split-KV + reduce vs single-launch M-token shared-KV ----
bool bench_csa(const std::string& dir, float arm_budget_ms, double& timed_total_ms) {
    bool passed = true;
    Kernel kPart(dir + "vj_ds41_verify_csa_splitkv_m.hsaco", attn::kCsaSplitKvMSymbol);
    Kernel kRed(dir + "vj_ds41_verify_csa_splitkv_m.hsaco", attn::kCsaSplitKvReduceMSymbol);
    Kernel km4(dir + attn::kCsaMSharedM4Object, attn::kCsaMSharedM4Symbol);
    Kernel km6(dir + attn::kCsaMSharedM6Object, attn::kCsaMSharedM6Symbol);
    const Timer timer;
    for (uint32_t M : {4u, 6u}) {
        const Kernel& kNew = M <= 4u ? km4 : km6;
        for (uint32_t ctx : {130u, 512u}) {
            const uint32_t pos0 = ctx - M;
            const uint32_t cvmax = (pos0 + M) / kCsaPad + 1u;
            const uint32_t sel_stride = 512u * 4u;
            const uint32_t q_stride = kCsaLh * kCsaD * 4u;
            const uint32_t out_stride = kCsaHeads * kCsaD * 2u;
            const size_t q_bytes = size_t(M) * kCsaLh * kCsaD * 4;
            const size_t win_bytes = size_t(kSlots) * kWinBytes;
            const size_t undo_bytes = size_t(M) * kWinBytes;
            const size_t cmp_bytes = size_t(cvmax) * 288;
            const size_t sel_bytes = size_t(M) * sel_stride;
            const size_t sink_bytes = size_t(kCsaHeads) * 4;
            const size_t rope_bytes = 32 * 4;
            const size_t out_bytes = size_t(M) * out_stride;
            const size_t ws_bytes = size_t(attn::partial_slot(M, kCsaLh, 0, kCsaWph, 0)) * sizeof(attn::CsaPartial);
            const size_t off_q = 0;
            const size_t off_win = align256(off_q + q_bytes);
            const size_t off_undo = align256(off_win + win_bytes);
            const size_t off_cmp = align256(off_undo + undo_bytes);
            const size_t off_sel = align256(off_cmp + cmp_bytes);
            const size_t off_sink = align256(off_sel + sel_bytes);
            const size_t off_rope = align256(off_sink + sink_bytes);
            const size_t off_out = align256(off_rope + rope_bytes);
            const size_t off_ws = align256(off_out + out_bytes);
            const size_t off_status = align256(off_ws + ws_bytes);
            const size_t stride = align256(off_status + 64);
            Buffer pool(stride * kRot);

            std::mt19937 rng(918 + M * 31 + ctx);
            std::vector<float> qh(size_t(M) * kCsaLh * kCsaD), sinks(kCsaHeads, -200.0f), freqs(32);
            for (auto& v : qh) v = (int(rng() % 2048) - 1024) * (1.f / 4096.f);
            for (uint32_t i = 0; i < 32u; ++i) freqs[i] = 0.01f / float(i + 1u);
            std::vector<uint8_t> host_all(stride * kRot, 0);
            std::vector<int32_t> sh(size_t(M) * 512u, -1);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t cv = (pos0 + m + 1u) / kCsaPad;
                const uint32_t n = std::min(512u, cv);
                for (uint32_t j = 0; j < n; ++j) sh[m * 512u + j] = int32_t(j);
            }
            // Exact-parity fixture: every window and compressed KV row in a slot encodes the
            // same 0/1 vector (E4M3 0x38=1.0 scale127; E2M1 2=1.0 scale E4M3 0x38), so all
            // per-row scores match and both accumulation orders produce exact integer counts.
            for (uint32_t slot = 0; slot < kRot; ++slot) {
                uint8_t* dst = host_all.data() + size_t(slot) * stride;
                std::memcpy(dst + off_q, qh.data(), q_bytes);
                for (uint32_t r = 0; r < kSlots; ++r) {
                    uint8_t* row = dst + off_win + size_t(r) * kWinBytes;
                    for (uint32_t j = 0; j < kCsaD; ++j)
                        row[j] = (((j + slot * 13u) % 5u) < 2u) ? 0x38u : 0x00u;
                    for (uint32_t g = 0; g < 16u; ++g) row[kCsaD + g] = 127u;
                }
                for (uint32_t m = 0; m < M; ++m) {
                    uint8_t* row = dst + off_undo + size_t(m) * kWinBytes;
                    for (uint32_t j = 0; j < kCsaD; ++j)
                        row[j] = (((j + slot * 13u) % 5u) < 2u) ? 0x38u : 0x00u;
                    for (uint32_t g = 0; g < 16u; ++g) row[kCsaD + g] = 127u;
                }
                for (uint32_t r = 0; r < cvmax; ++r) {
                    uint8_t* row = dst + off_cmp + size_t(r) * 288u;
                    for (uint32_t p = 0; p < 256u; ++p) {
                        const uint32_t v0 = (((2u * p + slot * 13u) % 5u) < 2u) ? 2u : 0u;
                        const uint32_t v1 = (((2u * p + 1u + slot * 13u) % 5u) < 2u) ? 2u : 0u;
                        row[p] = uint8_t(v0 | (v1 << 4));
                    }
                    for (uint32_t j = 0; j < 32u; ++j) row[256u + j] = 0x38u;
                }
                std::memcpy(dst + off_sel, sh.data(), sel_bytes);
                std::memcpy(dst + off_sink, sinks.data(), sink_bytes);
                std::memcpy(dst + off_rope, freqs.data(), rope_bytes);
                std::memset(dst + off_out, 0x5a, out_bytes);
            }
            const auto reset = [&] { pool.put(host_all.data(), host_all.size()); };
            const auto make_args = [&](uint32_t slot) {
                const uint64_t base = uint64_t(pool.ptr) + uint64_t(slot) * stride;
                CsaAttnMArgs ca{};
                auto& a = ca.csa;
                a.qh = base + off_q;
                a.win = base + off_win;
                a.cmp = base + off_cmp;
                a.sel = base + off_sel;
                a.sink = base + off_sink;
                a.rope = base + off_rope;
                a.oq = base + off_out;
                a.os = base + off_ws;
                a.status = base + off_status;
                a.pos = pos0; a.heads = kCsaHeads; a.lat = kCsaD; a.rope_dim = 64;
                a.win_slots = kSlots; a.n_sel = 512; a.win_stride = kWinBytes; a.cmp_stride = 288;
                a.softmax_scale = 0.04419417382415922f;
                a.flags = vjds41spec::kMlaFlagBf16Out | (kCsaLh << vjds41spec::kMlaHeadsShift);
                a.window = kSlots; a.pad = kCsaPad;
                ca.undo = base + off_undo;
                ca.q_stride = q_stride; ca.out_stride = out_stride;
                ca.sel_stride = sel_stride; ca.ultra_short = 0u;
                return ca;
            };
            const auto read_out = [&](uint32_t slot, std::vector<uint8_t>& got, uint32_t* st) {
                got.resize(out_bytes);
                pool.get_at(size_t(slot) * stride + off_out, got.data(), out_bytes);
                pool.get_at(size_t(slot) * stride + off_status, st, 4);
            };
            // hipModuleLaunchKernel takes a grid in workgroups, unlike the
            // AQL grid_x used by the engine (workitems). Only Split-KV uses
            // grid.z for M, and only the partial pass uses grid.y for wph.
            const auto run_base = [&](const CsaAttnMArgs& ca) {
                const CsaSplitKvMArgs args{ca, kCsaWph, {}};
                kPart.launch_raw(&args, sizeof args, kCsaLh, kCsaWph, M, 256);
                kRed.launch_raw(&args, sizeof args, kCsaLh, 1, M, 256);
            };
            const auto run_new = [&](const CsaAttnMArgs& ca) {
                CsaMSharedMArgs args{ca, M, {}};
                args.attn.csa.os = 0;  // M-shared has no Split-KV workspace
                kNew.launch_raw(&args, sizeof args, kCsaLh, 1, 1, 512);
            };
            std::vector<uint8_t> ref, got;
            uint32_t st = 1;
            reset();
            run_base(make_args(0));
            check(hipDeviceSynchronize());
            read_out(0, ref, &st);
            if (st) {
                std::fprintf(stderr, "CSA M=%u ctx=%u baseline status=%u\n", M, ctx, st);
                passed = false;
                continue;
            }
            reset();
            run_new(make_args(0));
            check(hipDeviceSynchronize());
            read_out(0, got, &st);
            if (st) {
                std::fprintf(stderr, "CSA M=%u ctx=%u M-shared status=%u\n", M, ctx, st);
                passed = false;
                continue;
            }
            if (ref != got) {
                size_t bad = 0;
                for (size_t i = 0; i < ref.size(); ++i) if (ref[i] != got[i]) ++bad;
                std::fprintf(stderr, "CSA M=%u ctx=%u parity failed: %zu/%zu bytes differ\n",
                             M, ctx, bad, ref.size());
                passed = false;
                continue;
            }
            // Equality alone would pass if both arms skipped a write. Check
            // the known unrotated BF16 values and that the RoPE tail was written.
            bool fixture_ok = true;
            for (size_t i = 0; i < ref.size() / sizeof(uint16_t); ++i) {
                uint16_t bits;
                std::memcpy(&bits, ref.data() + i * sizeof(bits), sizeof(bits));
                const uint32_t dim = i % kCsaD, head = i / kCsaD % kCsaHeads;
                if (head < kCsaLh && dim >= kCsaD - 64u) {
                    fixture_ok = bits != 0x5a5au;
                } else {
                    const uint16_t expected = head < kCsaLh && dim % 5u < 2u ? 0x3f80u : 0u;
                    fixture_ok = bits == expected;
                }
                if (!fixture_ok) {
                    std::fprintf(stderr, "CSA M=%u ctx=%u: unexpected BF16 fixture output at element %zu\n", M, ctx, i);
                    break;
                }
            }
            if (!fixture_ok) { passed = false; continue; }
            std::printf("CSA M=%u ctx=%u: M-shared byte-exact vs splitkv+reduce baseline (status=0)\n",
                        M, ctx);
            const auto time_arm = [&](bool is_new) {
                reset();
                uint32_t idx = 0;
                float t = 0, total = 0;
                unsigned n = 0;
                while (t < arm_budget_ms) {
                    const float dt = timer.batch([&] {
                        const CsaAttnMArgs ca = make_args(idx % kRot);
                        ++idx;
                        if (is_new) run_new(ca); else run_base(ca);
                    }, 16);
                    t += dt; total += dt; n += 16;
                }
                timed_total_ms += total;
                return 1000.f * t / n;
            };
            const float ubase = time_arm(false);
            const float unew = time_arm(true);
            std::printf("CSA M=%u ctx=%u: splitkv+reduce=%.2f us M-shared=%.2f us speedup=%.3fx cold-L2\n",
                        M, ctx, double(ubase), double(unew), double(ubase / unew));
        }
    }
    return passed;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s <hsaco-directory> (Card 0, rig queue only)\n", argv[0]); return 2; }
    check(hipSetDevice(0));
    const std::string dir = std::string(argv[1]) + '/';
    constexpr unsigned kArms = 16;  // 4 AR cases x 2 arms + 4 CSA cases x 2 arms
    const float arm_budget_ms = kTotalBudgetMs / float(kArms);
    double timed_total_ms = 0.0;
    std::printf("cold-L2 rotation: %u non-aliasing slots/case, %.1f ms/arm, %.1f s total budget\n",
                kRot, double(arm_budget_ms), double(kTotalBudgetMs) / 1000.0);
    const bool ar_ok = bench_ar(dir, arm_budget_ms, timed_total_ms);
    const bool csa_ok = bench_csa(dir, arm_budget_ms, timed_total_ms);
    std::printf("total cold-L2 timed %.1f ms\n", timed_total_ms);
    return ar_ok && csa_ok ? 0 : 1;
}
