// SPDX-License-Identifier: AGPL-3.0-only
// Card-0 cold-L2 parity + speed microbench for VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 (run under the rig queue).
//
// 8 non-aliasing layer images (>32 MB of rotated weights + >40 MB of rotated index-key state) defeat MI50's 8 MB L2.
// One "layer" is the complete index-source non-core tail:
//   baseline: 4 front GEMV launches + pool/quant/attn_k/rms/2x rope/3x fp4/score/select = 15 launches
//   fused:    vj_ds41_idx_front_fused + vj_ds41_idx_tail_fused = 2 launches
// Both arms execute on the same device images; parity compares every output and mutable state byte-for-byte.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_tail_abi.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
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
namespace vl = vegajet::vjds41tail;
constexpr unsigned kLayers = 8;
constexpr uint32_t kSize = 5120, kQbRows = 4096, kQbCols = 1280;
constexpr uint32_t kCompRows = 512, kProjRows = 32;
constexpr uint32_t kPoolDim = 512, kIdxDim = 128, kIdxHeads = 32;
constexpr uint32_t kRatio = 2, kPos = 8191, kN = 4096, kNMax = 8192;
constexpr uint64_t kFrontScratch = vl::kFrontScratchBytes;

struct Buf {
    void* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t bytes) : n(bytes) { HIP(hipMalloc(&p, bytes ? bytes : 16)); }
    ~Buf() { if (p) (void)hipFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    operator uint64_t() const { return reinterpret_cast<uint64_t>(p); }
    void upload(const void* src, size_t bytes, size_t off = 0) const {
        HIP(hipMemcpy(static_cast<char*>(p) + off, src, bytes, hipMemcpyHostToDevice));
    }
    void fill(int v) const { HIP(hipMemset(p, v, n)); }
    void download(void* dst, size_t bytes, size_t off = 0) const {
        HIP(hipMemcpy(dst, static_cast<char*>(p) + off, bytes, hipMemcpyDeviceToHost));
    }
    std::vector<uint8_t> download(size_t bytes, size_t off = 0) const {
        std::vector<uint8_t> v(bytes);
        download(v.data(), bytes, off);
        return v;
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
Launch make_launch(Launcher& L, const vmling::Dispatch& d) {
    Launch a;
    a.fn = L.fn(d.object.c_str(), d.symbol.c_str());
    a.grid = d.grid_x / d.wg_x;
    a.wg = d.wg_x;
    a.args = d.args;
    return a;
}
void run(const Launch& a) {
    size_t bytes = a.args.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<uint8_t*>(a.args.data()),
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
    HIP(hipModuleLaunchKernel(a.fn, a.grid, 1, 1, a.wg, 1, 1, 0, nullptr, nullptr, extra));
}

template <class T> void patch(std::vector<uint8_t>& a, uint32_t off, T v) {
    if (size_t(off) + sizeof v <= a.size()) std::memcpy(a.data() + off, &v, sizeof v);
}

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) { seed = seed * 1664525u + 1013904223u; b = static_cast<uint8_t>(seed >> 24); }
    return v;
}
std::vector<uint8_t> weight_img(size_t rows, size_t cols, bool w4, uint32_t seed) {
    const size_t p0 = w4 ? rows * (cols / 2u) : rows * cols;
    const size_t sb = rows * (cols / 32u) * 2u;
    auto v = pattern(p0 + sb, seed);
    std::memset(v.data() + p0, 0x38, sb);  // finite 0.5 FP16 scales
    return v;
}
std::vector<uint8_t> act_w4a4(size_t cols, uint32_t seed) {
    const size_t nb = cols / 32u;
    auto v = pattern(cols / 2u + nb * 8u, seed);
    for (size_t b = 0; b < nb; ++b) {
        const float d = 0.01f, sum = 0.0f;
        std::memcpy(v.data() + cols / 2u + b * 8u, &d, 4);
        std::memcpy(v.data() + cols / 2u + b * 8u + 4u, &sum, 4);
    }
    return v;
}
std::vector<uint8_t> act_q8(size_t cols, uint32_t seed) {
    const size_t nb = cols / 32u;
    auto v = pattern(cols + nb * 4u, seed);
    for (size_t b = 0; b < nb; ++b) {
        const float d = 0.01f;
        std::memcpy(v.data() + cols + b * 4u, &d, 4);
    }
    return v;
}

struct Layer {
    // front
    uint64_t w_qb = 0, w_proj = 0, w_ckv = 0, w_cgate = 0;
    uint64_t y_qb = 0, y_proj = 0, y_ckv = 0, y_cgate = 0;
    std::vector<Launch> base_front;
    Launch fused_front;
    // tail
    uint64_t cv = 0, cg = 0, norm_w = 0, pool = 0, lat = 0;
    uint64_t clq = 0, cls = 0, ik = 0, ikn = 0, w_ak = 0, ws_ak = 0, k_norm = 0, rope = 0;
    uint64_t ikey = 0, cmp = 0, iq = 0, iw = 0, iqf = 0, score = 0, sel = 0, cand = 0;
    std::vector<Launch> base_tail;
    Launch fused_tail;
};

struct HostTail {
    std::vector<uint8_t> cv, cg, nw, pool0, lat0, kn, rope, wak, iq, iw, ikey0, cmp0;
};

void fill_host(HostTail& h, uint32_t seed) {
    auto flt = [&](size_t n, uint32_t s) {
        auto b = pattern(n * 4u, s);
        for (size_t i = 0; i < n; ++i) { const float f = float(int(b[i * 4] % 19) - 9) / 64.f; std::memcpy(b.data() + i * 4, &f, 4); }
        return b;
    };
    h.cv = flt(kPoolDim, seed + 1); h.cg = flt(kPoolDim, seed + 2); h.nw = flt(kPoolDim, seed + 3);
    h.pool0.assign(size_t(kRatio) * 2u * kPoolDim * 4u, 0);
    h.lat0 = flt(kPoolDim, seed + 4);
    h.kn = flt(kIdxDim, seed + 5); h.rope = flt(32, seed + 6);
    h.wak = weight_img(kIdxDim, kPoolDim, false, seed + 7);
    h.iq = flt(size_t(kIdxHeads) * kIdxDim, seed + 8);
    h.iw = flt(kIdxHeads, seed + 9);
    const auto kf = flt(size_t(kNMax) * kIdxDim, seed + 10);
    h.ikey0.assign(kf.begin(), kf.end());
    const auto cf = flt(size_t(kNMax) * 288u / 4u, seed + 11);
    h.cmp0.assign(cf.begin(), cf.end());
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr, "usage: %s HSACO_DIR\n", argv[0]); return 2; }
    HIP(hipSetDevice(0));
    ::setenv("VJ_DS41_FAST_MISC", "1", 1);
    Launcher L(argv[1]);
    const size_t qb_img = size_t(kQbRows) * (kQbCols / 2u + kQbCols / 16u);
    const size_t hid_img = size_t(kCompRows) * (kSize + kSize / 16u);
    const size_t proj_img = size_t(kProjRows) * (kSize + kSize / 16u);
    Buf w_qb(kLayers * qb_img), w_proj(kLayers * proj_img), w_ckv(kLayers * hid_img), w_cgate(kLayers * hid_img);
    for (unsigned l = 0; l < kLayers; ++l) {
        const auto a = weight_img(kQbRows, kQbCols, true, 1000 + l);
        const auto p = weight_img(kProjRows, kSize, false, 2000 + l);
        const auto c = weight_img(kCompRows, kSize, false, 3000 + l);
        const auto g = weight_img(kCompRows, kSize, false, 4000 + l);
        w_qb.upload(a.data(), a.size(), l * qb_img);
        w_proj.upload(p.data(), p.size(), l * proj_img);
        w_ckv.upload(c.data(), c.size(), l * hid_img);
        w_cgate.upload(g.data(), g.size(), l * hid_img);
    }
    const auto aqb_host = act_w4a4(kQbCols, 41);
    const auto aq8_host = act_q8(kSize, 42);
    Buf a_qb(aqb_host.size()), a_q8(aq8_host.size());
    a_qb.upload(aqb_host.data(), aqb_host.size());
    a_q8.upload(aq8_host.data(), aq8_host.size());
    Buf y_qb(kLayers * kQbRows * 4u), y_proj(kLayers * kProjRows * 4u), y_ckv(kLayers * kCompRows * 4u), y_cgate(kLayers * kCompRows * 4u);
    Buf desc(kLayers * sizeof(vl::IdxFrontArgs));
    Buf scratch_base(65536), scratch_fused(65536);
    scratch_base.fill(0); scratch_fused.fill(0);

    std::vector<HostTail> hosts(kLayers);
    for (unsigned l = 0; l < kLayers; ++l) fill_host(hosts[l], 5000 + l * 37);

    // Per-layer tail buffers.
    std::array<Layer, kLayers> layers;
    for (unsigned l = 0; l < kLayers; ++l) {
        const auto& h = hosts[l];
        const size_t cmp_bytes = size_t(kNMax) * 288u;
        // Device allocations are released at process teardown; 8 layers * state is ~60 MB total.
        auto alloc_up = [&](const std::vector<uint8_t>& src) -> uint64_t {
            void* p = nullptr; HIP(hipMalloc(&p, src.size() ? src.size() : 16));
            HIP(hipMemcpy(p, src.data(), src.size(), hipMemcpyHostToDevice));
            return uint64_t(reinterpret_cast<uintptr_t>(p));
        };
        Layer& x = layers[l];
        x.w_qb = w_qb + l * qb_img;
        x.w_proj = w_proj + l * proj_img;
        x.w_ckv = w_ckv + l * hid_img;
        x.w_cgate = w_cgate + l * hid_img;
        x.y_qb = y_qb + l * kQbRows * 4u; x.y_proj = y_proj + l * kProjRows * 4u;
        x.y_ckv = y_ckv + l * kCompRows * 4u; x.y_cgate = y_cgate + l * kCompRows * 4u;
        x.cv = alloc_up(h.cv); x.cg = alloc_up(h.cg); x.norm_w = alloc_up(h.nw);
        x.pool = alloc_up(h.pool0); x.lat = alloc_up(h.lat0);
        x.k_norm = alloc_up(h.kn); x.rope = alloc_up(h.rope); x.w_ak = alloc_up(h.wak);
        x.ws_ak = x.w_ak + size_t(kIdxDim) * kPoolDim;
        x.iq = alloc_up(h.iq); x.iw = alloc_up(h.iw);
        x.ikey = alloc_up(h.ikey0); x.cmp = alloc_up(h.cmp0);
        auto dev_zero = [](size_t bytes) -> uint64_t {
            void* p = nullptr; HIP(hipMalloc(&p, bytes ? bytes : 16)); HIP(hipMemset(p, 0, bytes)); return uint64_t(reinterpret_cast<uintptr_t>(p));
        };
        x.clq = dev_zero(kPoolDim); x.cls = dev_zero((kPoolDim / 32u) * 4u);
        x.ik = dev_zero(kIdxDim * 4u); x.ikn = dev_zero(kIdxDim * 4u);
        x.iqf = dev_zero(size_t(kIdxHeads) * kIdxDim * 4u);
        x.score = dev_zero(size_t(kNMax) * 4u);
        x.sel = dev_zero(512u * 4u); x.cand = dev_zero(size_t(kNMax));
        (void)cmp_bytes;

        std::string why;
        // ---------- front baseline ----------
        Layer& fl = layers[l];
        {
            vmds41::TrunkGemvIn in{};
            in.w = fl.w_qb; in.ws = fl.w_qb + size_t(kQbRows) * (kQbCols / 2u);
            in.x = a_qb; in.xs = a_qb + kQbCols / 2u; in.y = fl.y_qb;
            in.x_bytes = kQbCols / 2u; in.xs_bytes = (kQbCols / 32u) * 8u; in.y_bytes = size_t(kQbRows) * 4u;
            in.rows = kQbRows; in.cols = kQbCols; in.fmt = vmds41::kTrunkW4A4;
            vmling::Dispatch d; if (!vmds41::pack_trunk_gemv(in, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            layers[l].base_front.push_back(make_launch(L, d));
        }
        auto add_sk_base = [&](uint64_t w, uint64_t y, uint32_t rows) {
            vmds41::TrunkGemvIn in{};
            in.w = w; in.ws = w + size_t(rows) * kSize;
            in.x = a_q8; in.xs = a_q8 + kSize; in.y = y;
            in.x_bytes = kSize; in.xs_bytes = (kSize / 32u) * 4u; in.y_bytes = size_t(rows) * 4u;
            in.rows = rows; in.cols = kSize; in.fmt = vmds41::kTrunkQ8;
            in.partials = scratch_base; in.partials_bytes = 61184;
            in.counters = scratch_base + 61184; in.counters_bytes = 1024;
            vmling::Dispatch d; if (!vmds41::pack_trunk_gemv(in, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(1); }
            layers[l].base_front.push_back(make_launch(L, d));
        };
        add_sk_base(fl.w_proj, fl.y_proj, kProjRows);
        add_sk_base(fl.w_ckv, fl.y_ckv, kCompRows);
        add_sk_base(fl.w_cgate, fl.y_cgate, kCompRows);
        // ---------- front fused ----------
        vl::IdxFrontArgs fa{};
        fa.w_qb = fl.w_qb; fa.x_qb = a_qb; fa.xs_qb = a_qb + kQbCols / 2u; fa.y_qb = fl.y_qb;
        fa.w_proj = fl.w_proj; fa.x_hid = a_q8; fa.xs_hid = a_q8 + kSize; fa.y_proj = fl.y_proj;
        fa.w_ckv = fl.w_ckv; fa.y_ckv = fl.y_ckv; fa.w_cgate = fl.w_cgate; fa.y_cgate = fl.y_cgate;
        fa.scratch = scratch_fused; fa.cols_qb = kQbCols; fa.cols_hid = kSize;
        fa.rows_pack0 = kQbRows | (kProjRows << 16); fa.rows_pack1 = kCompRows | (kCompRows << 16);
        const auto sp = vmds41::plan_trunk_splitk(kProjRows, kSize);
        const auto sc = vmds41::plan_trunk_splitk(kCompRows, kSize);
        fa.split_pack = sp.split_k | (sc.split_k << 4) | (sc.split_k << 8) | (sp.chunks << 12);
        const uint64_t desc_va = desc + l * sizeof(vl::IdxFrontArgs);
        desc.upload(&fa, sizeof fa, l * sizeof(vl::IdxFrontArgs));
        { vmling::Dispatch d; if (!vmds41::pack_idx_front_fused(fa, desc_va, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
          layers[l].fused_front = make_launch(L, d); }

        // ---------- tail baseline ----------
        const uint64_t ikey_row = fl.ikey + size_t(kPos / kRatio) * kIdxDim * 4u;
        const uint64_t cmp_row = fl.cmp + size_t(kPos / kRatio) * 288u;
        const uint32_t rope_pos = kPos + 1u - kRatio;
        auto push_base = [&](vmling::Dispatch& d, std::vector<uint32_t> patches = {}, std::vector<uint32_t> vals = {}) {
            for (size_t i = 0; i < patches.size(); ++i) patch<uint32_t>(d.args, patches[i], vals[i]);
            layers[l].base_tail.push_back(make_launch(L, d));
        };
        {
            vmds41::PoolIn in{}; in.value = fl.cv; in.value_bytes = kPoolDim * 4u; in.gate = fl.cg;
            in.norm_w = fl.norm_w; in.pool = fl.pool; in.pool_bytes = size_t(kRatio) * 2u * kPoolDim * 4u;
            in.lat = fl.lat; in.lat_bytes = kPoolDim * 4u; in.ratio = kRatio; in.dim = kPoolDim; in.eps = 1e-20f; in.pos = kPos;
            vmling::Dispatch d; uint32_t po = 0; if (!vmds41::pack_pool(in, &d, &po, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d, {po}, {kPos});
        }
        {
            vmds41::QuantF32In in{}; in.x = fl.lat; in.x_bytes = kPoolDim * 4u; in.q = fl.clq; in.q_bytes = kPoolDim;
            in.sc = fl.cls; in.sc_bytes = (kPoolDim / 32u) * 4u; in.cols = kPoolDim; in.sub4 = false;
            vmling::Dispatch d; if (!vmds41::pack_quant_f32_aux(in, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d);
        }
        {
            vmds41::TrunkGemvIn in{}; in.w = fl.w_ak; in.ws = fl.ws_ak; in.x = fl.clq; in.xs = fl.cls; in.y = fl.ik;
            in.x_bytes = kPoolDim; in.xs_bytes = (kPoolDim / 32u) * 4u; in.y_bytes = kIdxDim * 4u;
            in.rows = kIdxDim; in.cols = kPoolDim; in.fmt = vmds41::kTrunkQ8;
            vmling::Dispatch d; if (!vmds41::pack_trunk_gemv(in, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d);
        }
        {
            vmds41::RmsQuantIn in{}; in.x = fl.ik; in.w = fl.k_norm; in.out = fl.ikn; in.cols = kIdxDim; in.mode = vmds41::kRmsF32Only; in.eps = 1e-20f;
            vmling::Dispatch d; if (!vmds41::pack_rms_quant(in, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d);
        }
        auto add_rope = [&](uint64_t x, uint32_t rows, uint32_t dim) {
            vmds41::RopeTailIn in{}; in.x = x; in.x_bytes = size_t(rows) * dim * 4u; in.table = fl.rope; in.rows = rows; in.dim = dim; in.pos = rope_pos; in.sign = 1;
            vmling::Dispatch d; uint32_t po = 0; if (!vmds41::pack_rope_tail(in, &d, &po, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(1); }
            push_base(d, {po}, {rope_pos});
        };
        add_rope(fl.ikn, 1, kIdxDim);
        add_rope(fl.lat, 1, kPoolDim);
        auto add_fp4 = [&](uint64_t src, uint64_t dst, uint32_t rows, uint32_t dim, uint32_t mode) {
            vmds41::Fp4RowIn in{}; in.src = src; in.dst = dst; in.src_bytes = size_t(rows) * dim * 4u;
            in.dst_bytes = mode == 0 ? size_t(rows) * dim * 4u : size_t(rows) * 288u; in.rows = rows; in.dim = dim; in.mode = mode;
            vmling::Dispatch d; if (!vmds41::pack_fp4_row(in, &d, nullptr, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); std::exit(1); }
            push_base(d);
        };
        add_fp4(fl.ikn, ikey_row, 1, kIdxDim, 0);
        add_fp4(fl.lat, cmp_row, 1, kPoolDim, 1);
        add_fp4(fl.iq, fl.iqf, kIdxHeads, kIdxDim, 0);
        {
            vmds41::IdxScoreIn in{}; in.iq = fl.iqf; in.ikey = fl.ikey; in.iw = fl.iw; in.score = fl.score;
            in.ikey_bytes = size_t(kNMax) * kIdxDim * 4u; in.score_bytes = size_t(kNMax) * 4u;
            in.n_max = kNMax; in.heads = kIdxHeads; in.dim = kIdxDim;
            vmling::Dispatch d; uint32_t no = 0; if (!vmds41::pack_idx_score(in, &d, &no, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d, {no}, {kN});
        }
        {
            vmds41::IdxSelectIn in{}; in.score = fl.score; in.score_bytes = size_t(kNMax) * 4u; in.sel = fl.sel; in.sel_bytes = 2048;
            in.flags = 0; in.block_size = 8; in.topk_blocks = 2048;
            vmling::Dispatch d; uint32_t no = 0; if (!vmds41::pack_idx_select(in, &d, &no, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            push_base(d, {no}, {kN});
        }
        // ---------- tail fused ----------
        {
            vl::IdxTailArgs ta{};
            ta.cv = fl.cv; ta.cg = fl.cg; ta.norm_w = fl.norm_w; ta.pool = fl.pool; ta.lat = fl.lat;
            ta.clq = fl.clq; ta.cls = fl.cls; ta.ik = fl.ik; ta.ikn = fl.ikn;
            ta.w_ak = fl.w_ak; ta.ws_ak = fl.ws_ak; ta.k_norm = fl.k_norm; ta.rope_table = fl.rope;
            const uint64_t bar = dev_zero(128), status = dev_zero(64);
            ta.ikey_base = ikey_row; ta.cmp_base = cmp_row;
            ta.iq = fl.iq; ta.iw = fl.iw; ta.iqf = fl.iqf; ta.score = fl.score;
            ta.ikey_src = fl.ikey; ta.sel = fl.sel; ta.cand_mask = 0;
            ta.bar = bar; ta.status = status;
            ta.ikey_stride = kIdxDim * 4u; ta.cmp_stride = 288u;
            ta.ratio = kRatio; ta.pos = kPos; ta.pool_dim = kPoolDim;
            ta.idx_heads = kIdxHeads; ta.idx_dim = kIdxDim; ta.n_max = kNMax; ta.n = kN;
            ta.rows_ak = kIdxDim; ta.cols_ak = kPoolDim;
            ta.flags = 0; ta.block_size = 8; ta.topk_blocks = 2048;
            ta.has_pool = 1; ta.has_index = 1; ta.has_gate = 1; ta.eps = 1e-20f;
            vmling::Dispatch d; if (!vmds41::pack_idx_tail_fused(ta, &d, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
            layers[l].fused_tail = make_launch(L, d);
        }
    }

    auto run_arm = [&](bool fused) {
        for (unsigned l = 0; l < kLayers; ++l) {
            if (fused) { run(layers[l].fused_front); run(layers[l].fused_tail); }
            else {
                for (const auto& a : layers[l].base_front) run(a);
                for (const auto& a : layers[l].base_tail) run(a);
            }
        }
    };
    auto measure = [&](bool fused, double budget_ms = 500.0) {
        run_arm(fused);  // warm
        HIP(hipDeviceSynchronize());
        hipEvent_t s, e; HIP(hipEventCreate(&s)); HIP(hipEventCreate(&e));
        double ms = 0; unsigned sweeps = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (ms < budget_ms || sweeps < 2) {
            HIP(hipEventRecord(s, nullptr));
            run_arm(fused);
            HIP(hipEventRecord(e, nullptr));
            HIP(hipEventSynchronize(e));
            float dt = 0; HIP(hipEventElapsedTime(&dt, s, e));
            ms += dt; ++sweeps;
            if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget_ms + 1000) break;
        }
        HIP(hipEventDestroy(s)); HIP(hipEventDestroy(e));
        return ms / sweeps;  // ms per 8-layer sweep
    };

    auto dev_zero_alloc = [](size_t bytes) -> uint64_t {
        void* p = nullptr; HIP(hipMalloc(&p, bytes ? bytes : 16)); HIP(hipMemset(p, 0, bytes));
        return uint64_t(reinterpret_cast<uintptr_t>(p));
    };
    std::vector<uint64_t> bars(kLayers), statuses(kLayers);
    for (unsigned l = 0; l < kLayers; ++l) {
        bars[l] = dev_zero_alloc(128); statuses[l] = dev_zero_alloc(64);
        memcpy(layers[l].fused_tail.args.data() + offsetof(vl::IdxTailArgs, bar), &bars[l], 8);
        memcpy(layers[l].fused_tail.args.data() + offsetof(vl::IdxTailArgs, status), &statuses[l], 8);
    }

    // Parity: fresh mutable state, one baseline sweep, save all outputs, fresh state, one fused sweep, compare bytes.
    auto reupload_state = [&]() {
        for (unsigned l = 0; l < kLayers; ++l) {
            const auto& h = hosts[l];
            auto up = [](uint64_t dst, const std::vector<uint8_t>& src) {
                HIP(hipMemcpy(reinterpret_cast<void*>(uintptr_t(dst)), src.data(), src.size(), hipMemcpyHostToDevice));
            };
            up(layers[l].cv, h.cv); up(layers[l].cg, h.cg); up(layers[l].norm_w, h.nw);
            up(layers[l].pool, h.pool0); up(layers[l].lat, h.lat0);
            up(layers[l].k_norm, h.kn); up(layers[l].rope, h.rope); up(layers[l].w_ak, h.wak);
            up(layers[l].iq, h.iq); up(layers[l].iw, h.iw);
            up(layers[l].ikey, h.ikey0); up(layers[l].cmp, h.cmp0);
            auto zero = [](uint64_t va, size_t bytes) { HIP(hipMemset(reinterpret_cast<void*>(uintptr_t(va)), 0, bytes)); };
            zero(layers[l].clq, kPoolDim); zero(layers[l].cls, (kPoolDim / 32u) * 4u);
            zero(layers[l].ik, kIdxDim * 4u); zero(layers[l].ikn, kIdxDim * 4u);
            zero(layers[l].iqf, size_t(kIdxHeads) * kIdxDim * 4u);
            zero(layers[l].score, size_t(kNMax) * 4u);
            zero(layers[l].sel, 512u * 4u); zero(layers[l].cand, size_t(kNMax));
            zero(bars[l], 128); zero(statuses[l], 64);
        }
    };
    reupload_state();
    run_arm(false); HIP(hipDeviceSynchronize());
    struct Snap {
        std::vector<uint8_t> y_qb, y_proj, y_ckv, y_cgate;
    } base_snap;
    base_snap.y_qb = y_qb.download(kLayers * kQbRows * 4u);
    base_snap.y_proj = y_proj.download(kLayers * kProjRows * 4u);
    base_snap.y_ckv = y_ckv.download(kLayers * kCompRows * 4u);
    base_snap.y_cgate = y_cgate.download(kLayers * kCompRows * 4u);
    auto dl_vec = [&](uint64_t va, size_t bytes) { std::vector<uint8_t> v(bytes); HIP(hipMemcpy(v.data(), reinterpret_cast<void*>(uintptr_t(va)), bytes, hipMemcpyDeviceToHost)); return v; };
    reupload_state();
    run_arm(true); HIP(hipDeviceSynchronize());
    bool ok = true;
    auto cmp_bytes = [&](const char* what, const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got) {
        if (ref.size() != got.size() || std::memcmp(ref.data(), got.data(), ref.size())) {
            std::fprintf(stderr, "parity mismatch: %s\n", what); ok = false;
        }
    };
    cmp_bytes("front y_qb", base_snap.y_qb, y_qb.download(kLayers * kQbRows * 4u));
    cmp_bytes("front y_proj", base_snap.y_proj, y_proj.download(kLayers * kProjRows * 4u));
    cmp_bytes("front y_ckv", base_snap.y_ckv, y_ckv.download(kLayers * kCompRows * 4u));
    cmp_bytes("front y_cgate", base_snap.y_cgate, y_cgate.download(kLayers * kCompRows * 4u));
    // Baseline mutable-state snapshot for the tail outputs/state:
    reupload_state(); run_arm(false); HIP(hipDeviceSynchronize());
    std::vector<uint8_t> ref_lat, ref_pool, ref_clq, ref_cls, ref_ik, ref_ikn, ref_iqf, ref_score, ref_sel, ref_ikey, ref_cmp;
    for (unsigned l = 0; l < kLayers; ++l) {
        auto app = [](std::vector<uint8_t>& d, const std::vector<uint8_t>& s) { d.insert(d.end(), s.begin(), s.end()); };
        app(ref_lat, dl_vec(layers[l].lat, kPoolDim * 4u));
        app(ref_pool, dl_vec(layers[l].pool, size_t(kRatio) * 2u * kPoolDim * 4u));
        app(ref_clq, dl_vec(layers[l].clq, kPoolDim));
        app(ref_cls, dl_vec(layers[l].cls, (kPoolDim / 32u) * 4u));
        app(ref_ik, dl_vec(layers[l].ik, kIdxDim * 4u));
        app(ref_ikn, dl_vec(layers[l].ikn, kIdxDim * 4u));
        app(ref_iqf, dl_vec(layers[l].iqf, size_t(kIdxHeads) * kIdxDim * 4u));
        app(ref_score, dl_vec(layers[l].score, size_t(kNMax) * 4u));
        app(ref_sel, dl_vec(layers[l].sel, 512u * 4u));
        app(ref_ikey, dl_vec(layers[l].ikey, size_t(kNMax) * kIdxDim * 4u));
        app(ref_cmp, dl_vec(layers[l].cmp, size_t(kNMax) * 288u));
    }
    reupload_state(); run_arm(true); HIP(hipDeviceSynchronize());
    std::vector<uint8_t> got_lat, got_pool, got_clq, got_cls, got_ik, got_ikn, got_iqf, got_score, got_sel, got_ikey, got_cmp;
    for (unsigned l = 0; l < kLayers; ++l) {
        auto app = [](std::vector<uint8_t>& d, const std::vector<uint8_t>& s) { d.insert(d.end(), s.begin(), s.end()); };
        app(got_lat, dl_vec(layers[l].lat, kPoolDim * 4u));
        app(got_pool, dl_vec(layers[l].pool, size_t(kRatio) * 2u * kPoolDim * 4u));
        app(got_clq, dl_vec(layers[l].clq, kPoolDim));
        app(got_cls, dl_vec(layers[l].cls, (kPoolDim / 32u) * 4u));
        app(got_ik, dl_vec(layers[l].ik, kIdxDim * 4u));
        app(got_ikn, dl_vec(layers[l].ikn, kIdxDim * 4u));
        app(got_iqf, dl_vec(layers[l].iqf, size_t(kIdxHeads) * kIdxDim * 4u));
        app(got_score, dl_vec(layers[l].score, size_t(kNMax) * 4u));
        app(got_sel, dl_vec(layers[l].sel, 512u * 4u));
        app(got_ikey, dl_vec(layers[l].ikey, size_t(kNMax) * kIdxDim * 4u));
        app(got_cmp, dl_vec(layers[l].cmp, size_t(kNMax) * 288u));
    }
    cmp_bytes("lat", ref_lat, got_lat);
    cmp_bytes("pool", ref_pool, got_pool);
    cmp_bytes("clq", ref_clq, got_clq);
    cmp_bytes("cls", ref_cls, got_cls);
    cmp_bytes("ik", ref_ik, got_ik);
    cmp_bytes("ikn", ref_ikn, got_ikn);
    cmp_bytes("iqf", ref_iqf, got_iqf);
    cmp_bytes("score", ref_score, got_score);
    cmp_bytes("sel", ref_sel, got_sel);
    cmp_bytes("ikey", ref_ikey, got_ikey);
    cmp_bytes("cmp", ref_cmp, got_cmp);

    const double base_ms = measure(false, 500.0);
    const double fused_ms = measure(true, 500.0);
    const double speedup = fused_ms > 0 ? base_ms / fused_ms : 0.0;
    std::printf("raw tail 8-layer cold-L2: baseline 15 launches/layer %.3f ms/sweep (%.2f us/layer), "
                "fused 2 launches/layer %.3f ms/sweep (%.2f us/layer), speedup %.2fx, parity %s\n",
                base_ms, base_ms * 1000.0 / kLayers, fused_ms, fused_ms * 1000.0 / kLayers, speedup,
                ok ? "byte-exact" : "FAILED");
    if (!ok || speedup < 2.0) return 2;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
