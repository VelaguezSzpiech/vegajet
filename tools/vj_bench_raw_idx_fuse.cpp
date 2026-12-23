// SPDX-License-Identifier: AGPL-3.0-only
// Card-0 cold-L2 parity + speed microbench for VJ_DS41_RAW_IDX_FUSE=1.
//
// Compares baseline (vj_ds41_idx_score + vj_ds41_idx_select_fast, plus
// vj_ds41_fp4_row_fast when the fused arm folds the iq quantiser) against the
// single-launch vj_ds41_raw_idx_score_select across cv=20/128/512/1024.
// Eight non-aliasing key images (>32 MB total) defeat MI50's 8 MB L2. The
// timed loop uses a ~150 ms HIP-event budget per arm (about 1.5-2 s total).
#include "core/vm_ds41_dispatch.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define HIP(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(1); } } while (0)

namespace {
using namespace vegajet;
constexpr uint32_t kSets = 8, kHeads = 32, kDim = 128, kNMax = 4096;
constexpr size_t kIkeyElems = size_t(kNMax) * kDim;  // 4 MiB per set, 32 MiB total

struct Buf {
    void* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t bytes) : n(bytes) { HIP(hipMalloc(&p, bytes ? bytes : 16)); }
    ~Buf() { if (p) (void)hipFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) { if (p) (void)hipFree(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
        return *this;
    }
    operator uint64_t() const { return reinterpret_cast<uint64_t>(p); }
    void upload(const void* src, size_t bytes, size_t off = 0) const {
        HIP(hipMemcpy(static_cast<char*>(p) + off, src, bytes, hipMemcpyHostToDevice));
    }
    void fill(int v) const { HIP(hipMemset(p, v, n)); }
    void download(void* dst, size_t bytes, size_t off = 0) const {
        HIP(hipMemcpy(dst, static_cast<char*>(p) + off, bytes, hipMemcpyDeviceToHost));
    }
};

struct Launcher {
    std::string dir_;
    std::map<std::string, hipModule_t> mods;
    std::map<std::string, std::pair<hipModule_t, hipFunction_t>> fns;
    explicit Launcher(const std::string& dir) : dir_(dir) {}
    ~Launcher() { for (auto& m : mods) (void)hipModuleUnload(m.second); }
    hipFunction_t fn(const char* object, const char* symbol) {
        const std::string key = std::string(object) + ":" + symbol;
        auto it = fns.find(key);
        if (it != fns.end()) return it->second.second;
        hipModule_t m = nullptr;
        auto mit = mods.find(object);
        if (mit == mods.end()) {
            HIP(hipModuleLoad(&m, (dir_ + "/" + object).c_str()));
            mods[object] = m;
        } else m = mit->second;
        hipFunction_t f = nullptr;
        HIP(hipModuleGetFunction(&f, m, symbol));
        fns[key] = {m, f};
        return f;
    }
};

struct Launch {
    hipFunction_t fn = nullptr;
    uint32_t grid = 0, wg = 256;
    std::vector<uint8_t> args;
};

Launch make_launch(Launcher& L, const vmling::Dispatch& d, uint32_t n) {
    Launch a;
    a.fn = L.fn(d.object.c_str(), d.symbol.c_str());
    a.grid = d.grid_x / d.wg_x;
    a.wg = d.wg_x;
    a.args = d.args;
    if (d.symbol == "vj_ds41_idx_score" || d.symbol == "vj_ds41_idx_select_fast" ||
        d.symbol == "vj_ds41_idx_select" || d.symbol == "vj_ds41_raw_idx_score_select") {
        // Kernarg n byte offsets (all explicit by-value ABI, verified by pack_*):
        //   idx_score:            iq,ikey,iw,score = 4 x u64 -> n at 32
        //   idx_select(_fast):    score,sel,cand_mask = 3 x u64 -> n at 24 (flags at 28!)
        //   raw_idx_score_select: 7 x u64 -> n at 56
        // W54B patched 28 here, overwriting flags with cv and leaving the baseline selector at n=0.
        const uint32_t n_off = d.symbol == "vj_ds41_raw_idx_score_select" ? 56u
                               : d.symbol == "vj_ds41_idx_score" ? 32u : 24u;
        if (size_t(n_off) + 4u <= a.args.size()) std::memcpy(a.args.data() + n_off, &n, 4u);
    }
    return a;
}

void run(const Launch& a) {
    size_t bytes = a.args.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<uint8_t*>(a.args.data()),
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
    HIP(hipModuleLaunchKernel(a.fn, a.grid, 1, 1, a.wg, 1, 1, 0, nullptr, nullptr, extra));
}

std::vector<float> rand_floats(size_t n, uint32_t seed, float amp = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (int(seed >> 8) % 2001 - 1000) * (amp / 1000.0f);
    }
    return v;
}

struct Config {
    uint32_t cv, flags;
    bool fuse_fp4;
    const char* name;
};

struct Arms {
    std::vector<Launch> base;  // per set: [fp4?] + score + select
    std::vector<Launch> fused; // per set: one fused launch
};

Arms build_arms(Launcher& L, const Config& c,
                const std::vector<uint64_t>& iq_raw, const std::vector<uint64_t>& iqf,
                const std::vector<uint64_t>& ikey, const std::vector<uint64_t>& iw,
                const std::vector<uint64_t>& score, const std::vector<uint64_t>& sel,
                const std::vector<uint64_t>& mask, std::string* why) {
    Arms arms;
    for (uint32_t s = 0; s < kSets; ++s) {
        if (c.fuse_fp4) {
            vmds41::Fp4RowIn fp{};
            fp.src = iq_raw[s]; fp.dst = iqf[s];
            fp.src_bytes = size_t(kHeads) * kDim * 4u; fp.dst_bytes = fp.src_bytes;
            fp.rows = kHeads; fp.dim = kDim; fp.mode = 0; fp.dst_stride = 0;
            vmling::Dispatch d;
            if (!vmds41::pack_fp4_row(fp, &d, nullptr, why)) { std::fprintf(stderr, "%s\n", why->c_str()); std::exit(1); }
            arms.base.push_back(make_launch(L, d, c.cv));
        }
        {
            vmds41::IdxScoreIn in{};
            in.iq = iqf[s]; in.ikey = ikey[s]; in.iw = iw[s]; in.score = score[s];
            in.ikey_bytes = uint64_t(kNMax) * kDim * 4u; in.score_bytes = uint64_t(kNMax) * 4u;
            // The engine launches idx_score with grid = n_max; use the active row count here so the
            // baseline arm is not padded with thousands of instant-return WGs (conservative A/B).
            in.n_max = std::max(c.cv, 1u); in.heads = kHeads; in.dim = kDim;
            vmling::Dispatch d; uint32_t no = 0;
            if (!vmds41::pack_idx_score(in, &d, &no, why)) { std::fprintf(stderr, "%s\n", why->c_str()); std::exit(1); }
            arms.base.push_back(make_launch(L, d, c.cv));
        }
        {
            vmds41::IdxSelectIn in{};
            in.score = score[s]; in.score_bytes = uint64_t(kNMax) * 4u;
            in.sel = sel[s]; in.sel_bytes = 512ull * 4u; in.cand_mask = mask[s];
            in.n = 0; in.flags = c.flags; in.block_size = 8; in.topk_blocks = 2048;
            vmling::Dispatch d; uint32_t no = 0;
            if (!vmds41::pack_idx_select(in, &d, &no, why)) { std::fprintf(stderr, "%s\n", why->c_str()); std::exit(1); }
            arms.base.push_back(make_launch(L, d, c.cv));
        }
        {
            vmds41::RawIdxScoreSelectIn in{};
            in.iq = iqf[s]; in.ikey = ikey[s]; in.iw = iw[s]; in.score = score[s];
            in.sel = sel[s]; in.cand_mask = mask[s];
            in.iq_bytes = size_t(kHeads) * kDim * 4u;
            in.ikey_bytes = uint64_t(kNMax) * kDim * 4u; in.score_bytes = uint64_t(kNMax) * 4u;
            in.sel_bytes = 512ull * 4u; in.iq_raw = iq_raw[s];
            in.n_max = kNMax; in.heads = kHeads; in.dim = kDim;
            in.flags = c.flags; in.block_size = 8; in.topk_blocks = 2048;
            in.fuse_fp4 = c.fuse_fp4;
            vmling::Dispatch d; uint32_t no = 0;
            if (!vmds41::pack_raw_idx_score_select(in, &d, &no, why)) { std::fprintf(stderr, "%s\n", why->c_str()); std::exit(1); }
            arms.fused.push_back(make_launch(L, d, c.cv));
        }
    }
    return arms;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr, "usage: %s HSACO_DIR\n", argv[0]); return 2; }
    HIP(hipSetDevice(0));
    ::setenv("VJ_DS41_FAST_MISC", "1", 1);
    Launcher L(argv[1]);

    std::vector<uint64_t> iq_raw(kSets), iqf(kSets), ikey(kSets), iw(kSets), score(kSets), sel(kSets), mask(kSets);
    std::vector<Buf> keep;  // owning device buffers
    keep.reserve(kSets * 7);
    auto alloc_buf = [&](size_t bytes, const void* init = nullptr, int fill = -1) -> uint64_t {
        keep.emplace_back(bytes);
        if (init) keep.back().upload(init, bytes);
        else if (fill >= 0) keep.back().fill(fill);
        else HIP(hipMemset(keep.back().p, 0, bytes));
        return keep.back();
    };
    const auto iq_host = rand_floats(size_t(kHeads) * kDim, 101);
    const auto iw_host = rand_floats(kHeads, 202);
    for (uint32_t s = 0; s < kSets; ++s) {
        auto key_host = rand_floats(kIkeyElems, 1000 + s * 17);
        // Make some key rows repeat to exercise mask tie handling.
        if (kNMax >= 8) for (uint32_t d = 0; d < kDim; ++d) key_host[3 * kDim + d] = key_host[d];
        iq_raw[s] = alloc_buf(size_t(kHeads) * kDim * 4u, iq_host.data());
        iqf[s] = alloc_buf(size_t(kHeads) * kDim * 4u, iq_host.data());
        ikey[s] = alloc_buf(kIkeyElems * 4u, key_host.data());
        iw[s] = alloc_buf(size_t(kHeads) * 4u, iw_host.data());
        score[s] = alloc_buf(size_t(kNMax) * 4u, nullptr, 0);
        sel[s] = alloc_buf(512u * 4u, nullptr, 0);
        mask[s] = alloc_buf(size_t(kNMax), nullptr, 0);
    }
    std::vector<std::vector<uint8_t>> mask_init(kSets, std::vector<uint8_t>(kNMax));
    for (uint32_t s = 0; s < kSets; ++s)
        for (uint32_t i = 0; i < kNMax; ++i) mask_init[s][i] = ((i * 37u + s * 11u + 5u) % 100u < 55u) ? 1u : 0u;

    const std::vector<Config> cfgs = {
        {20u, 1u, true, "cv=20 flags=build+fp4"},
        {128u, 2u, true, "cv=128 flags=use+fp4"},
        {512u, 1u, true, "cv=512 flags=build+fp4"},
        {1024u, 1u, true, "cv=1024 flags=build+fp4"},
        {512u, 0u, false, "cv=512 flags=0 score+select"},
    };
    bool any_slower = false;
    for (const Config& c : cfgs) {
        std::string why;
        const Arms arms = build_arms(L, c, iq_raw, iqf, ikey, iw, score, sel, mask, &why);
        auto reset_state = [&]() {
            for (uint32_t s = 0; s < kSets; ++s) {
                HIP(hipMemcpy(reinterpret_cast<void*>(uintptr_t(mask[s])), mask_init[s].data(), kNMax, hipMemcpyHostToDevice));
                HIP(hipMemset(reinterpret_cast<void*>(uintptr_t(score[s])), 0, size_t(kNMax) * 4u));
                HIP(hipMemset(reinterpret_cast<void*>(uintptr_t(sel[s])), 0, 512u * 4u));
                if (c.fuse_fp4) HIP(hipMemset(reinterpret_cast<void*>(uintptr_t(iqf[s])), 0, size_t(kHeads) * kDim * 4u));
            }
        };
        auto run_arm = [&](bool fused, uint32_t max_sets = kSets) {
            const auto& arr = fused ? arms.fused : arms.base;
            if (fused) {
                for (uint32_t s = 0; s < max_sets; ++s) run(arr[s]);
            } else {
                const size_t stride = c.fuse_fp4 ? 3u : 2u;
                for (uint32_t s = 0; s < max_sets; ++s)
                    for (size_t k = 0; k < stride; ++k) run(arr[size_t(s) * stride + k]);
            }
        };
        // Parity on set 0 (both arms start from identical state).
        reset_state();
        run_arm(false, 1u);
        HIP(hipDeviceSynchronize());
        std::vector<int32_t> sel_base(512);
        std::vector<uint8_t> mask_base(kNMax);
        std::vector<float> score_base(kNMax), iqf_base(size_t(kHeads) * kDim), iqf_fused(size_t(kHeads) * kDim);
        HIP(hipMemcpy(sel_base.data(), reinterpret_cast<void*>(uintptr_t(sel[0])), 512u * 4u, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(mask_base.data(), reinterpret_cast<void*>(uintptr_t(mask[0])), kNMax, hipMemcpyDeviceToHost));
        if (c.cv > 512u)
            HIP(hipMemcpy(score_base.data(), reinterpret_cast<void*>(uintptr_t(score[0])), size_t(kNMax) * 4u, hipMemcpyDeviceToHost));
        if (c.fuse_fp4)
            HIP(hipMemcpy(iqf_base.data(), reinterpret_cast<void*>(uintptr_t(iqf[0])), size_t(kHeads) * kDim * 4u, hipMemcpyDeviceToHost));
        reset_state();
        run_arm(true, 1u);
        HIP(hipDeviceSynchronize());
        std::vector<int32_t> sel_fused(512);
        std::vector<uint8_t> mask_fused(kNMax);
        std::vector<float> score_fused(kNMax);
        HIP(hipMemcpy(sel_fused.data(), reinterpret_cast<void*>(uintptr_t(sel[0])), 512u * 4u, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(mask_fused.data(), reinterpret_cast<void*>(uintptr_t(mask[0])), kNMax, hipMemcpyDeviceToHost));
        if (c.cv > 512u)
            HIP(hipMemcpy(score_fused.data(), reinterpret_cast<void*>(uintptr_t(score[0])), size_t(kNMax) * 4u, hipMemcpyDeviceToHost));
        if (c.fuse_fp4)
            HIP(hipMemcpy(iqf_fused.data(), reinterpret_cast<void*>(uintptr_t(iqf[0])), size_t(kHeads) * kDim * 4u, hipMemcpyDeviceToHost));
        bool ok = sel_base == sel_fused && mask_base == mask_fused;
        if (c.cv > 512u) ok = ok && (std::memcmp(score_base.data(), score_fused.data(), size_t(kNMax) * 4u) == 0);
        if (c.fuse_fp4 && (c.cv > 512u || (c.flags & 1u)))
            ok = ok && (std::memcmp(iqf_base.data(), iqf_fused.data(), size_t(kHeads) * kDim * 4u) == 0);
        if (!ok) {
            std::fprintf(stderr, "PARITY FAIL %s\n", c.name);
            return 1;
        }

        auto measure = [&](bool fused, double budget_ms) {
            run_arm(fused, kSets);
            HIP(hipDeviceSynchronize());
            hipEvent_t st, en; HIP(hipEventCreate(&st)); HIP(hipEventCreate(&en));
            double ms = 0.0; unsigned sweeps = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (ms < budget_ms || sweeps < 2u) {
                HIP(hipEventRecord(st, nullptr));
                run_arm(fused, kSets);
                HIP(hipEventRecord(en, nullptr));
                HIP(hipEventSynchronize(en));
                float dt = 0.0f; HIP(hipEventElapsedTime(&dt, st, en));
                ms += dt; ++sweeps;
                if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget_ms + 1000.0)
                    break;
            }
            HIP(hipEventDestroy(st)); HIP(hipEventDestroy(en));
            return (ms / sweeps) / double(kSets);  // ms per call
        };
        const double base_ms = measure(false, 120.0);
        const double fused_ms = measure(true, 120.0);
        const double speedup = base_ms / fused_ms;
        std::printf("raw_idx_fuse  %-32s base=%7.2f us/call  fused=%7.2f us/call  speedup=%5.2fx\n",
                    c.name, base_ms * 1000.0, fused_ms * 1000.0, speedup);
        if (!(speedup > 1.02)) any_slower = true;
    }
    if (any_slower) {
        std::fprintf(stderr, "raw_idx_fuse: at least one configuration was not faster than baseline\n");
        return 1;
    }
    std::puts("raw_idx_fuse benchmark: parity PASS and every fused configuration faster than baseline");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "raw_idx_fuse benchmark failed: %s\n", e.what());
    return 1;
}
