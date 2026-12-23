// SPDX-License-Identifier: AGPL-3.0-only
// Card-0 only, via the coordinator's serialized rig queue. Local loopback
// checks wire bytes, not PCIe latency. 2 seconds of event time, excluding
// setup, reset, correctness downloads and module loads.
#include "ops/kernels/vj_ds41_verify_macro.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<unsigned char>;
namespace v = vjverify;
namespace s = vjsol;
namespace a = vjds41verifyattn;
namespace sp = vjds41split;
namespace b = vjburst;
namespace f = vjmacro;
constexpr unsigned D = 5120, E = 136, H = 22, K = 1280;
constexpr float budget_ms = 2000.f / (2 * 4 * 8); // arms * widths * shapes
float total_ms = 0;
bool faster = true, dense_faster = true;
std::string dir;
std::mt19937 rng(50);
void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}
void check(hipError_t e) {
    require(e == hipSuccess, hipGetErrorString(e));
}
struct Kernel {
    hipModule_t mod{};
    hipFunction_t fn{};
    Kernel(std::string obj, const char* name) {
        check(hipModuleLoad(&mod, (dir + obj).c_str()));
        check(hipModuleGetFunction(&fn, mod, name));
    }
    ~Kernel() { check(hipModuleUnload(mod)); }
    template <class T>
    void operator()(const T& p, unsigned gx, unsigned wg = 256, unsigned gy = 1, unsigned gz = 1) const {
        size_t bytes = sizeof p;
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<T*>(&p), HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                         HIP_LAUNCH_PARAM_END};
        check(hipModuleLaunchKernel(fn, gx, gy, gz, wg, 1, 1, 0, nullptr, nullptr, extra));
    }
};
struct Buffer {
    void* ptr{};
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        check(hipMalloc(&ptr, n));
        fill(0);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(hipFree(ptr)); }
    operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }
    void fill(unsigned c) { check(hipMemset(ptr, c, bytes)); }
    template <class T> void put(const std::vector<T>& data) {
        require(data.size() * sizeof(T) == bytes, "extent");
        check(hipMemcpy(ptr, data.data(), bytes, hipMemcpyHostToDevice));
    }
    void floats(float scale = 1.f) {
        std::vector<float> x(bytes / 4);
        for (auto& i : x)
            i = scale * (int(rng() % 2049) - 1024) / 1024.f;
        put(x);
    }
    Bytes read() const {
        Bytes x(bytes);
        check(hipMemcpy(x.data(), ptr, bytes, hipMemcpyDeviceToHost));
        return x;
    }
};
unsigned images(size_t bytes) {
    return std::max(4u, 1 + unsigned((32u << 20) / bytes));
}
void packed(Buffer& w, unsigned n, unsigned bytes) {
    std::vector<uint16_t> data(w.bytes / 2);
    for (unsigned i = 0; i < n; ++i) {
        unsigned start = i * data.size() / n;
        for (unsigned j = 0; j < data.size() / n; ++j)
            data[start + j] = j < bytes / 2 ? rng() : 0x2100 + rng() % 1024;
    }
    w.put(data);
}
template <class Run, class Reset, class Read>
void bench(const char* label, unsigned M, unsigned n, Run run, Reset reset, Read read, bool control = false) {
    // Reset each arm to identical input; compare intermediate wire/packed
    // scratch too. Different canaries expose a pair of silent no-op launches.
    for (unsigned i : {0u, n - 1}) {
        reset(false);
        run(false, i, 1);
        auto ref = read();
        reset(true);
        run(true, i, 1);
        require(ref == read(), label);
    }
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    float us[2]{};
    Bytes last;
    for (unsigned fused = 0; fused < 2; ++fused) {
        float ms = 0;
        unsigned k = 0;
        do {
            reset(fused);
            check(hipEventRecord(start));
            // Every image is touched once before resetting any mutated input.
            for (unsigned i = 0; i < n; ++i)
                run(fused, i, 1 + (i & 1));
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            float dt;
            check(hipEventElapsedTime(&dt, start, stop));
            ms += dt;
            k += n;
        } while (ms < budget_ms);
        total_ms += ms;
        us[fused] = 1000.f * ms / k;
        if (!fused) last = read();
        else require(last == read(), label);
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
    std::printf("%s%s M=%u images=%u exact %.3f -> %.3f us %.3fx\n", control ? "bench-only " : "", label, M, n,
                us[0], us[1], us[0] / us[1]);
    (control ? dense_faster : faster) &= us[1] < us[0];
}
void dense(unsigned M, unsigned F) {
    const unsigned cols = F == 0 ? 3072 : 5120, rows = 5120, codes = rows * cols / (F == 1 ? 1 : 2),
                   size = codes + rows * cols / 16;
    const unsigned n = images(size);
    Buffer w(n * size), x(M * cols * 4), scratch(2 * s::quant_bytes), out(M * rows * 4);
    packed(w, n, codes);
    x.floats();
    Kernel prep(s::objects[0], s::prep),
        base(M > 6 ? b::objects[0] : s::objects[0], M > 6 ? b::dense[F] : s::dense[M > 4][F]);
    Kernel fused("vj_ds41_verify_macro_dense.hsaco", f::dense[F]);
    bench(
        f::dense[F], M, n,
        [&](bool fuse, unsigned i, unsigned) {
            auto p =
                s::single({w + i * size, w + i * size + codes, x, 0, out, rows, cols, F, 1, M, cols * 4, 0, rows * 4});
            if (!fuse) {
                auto q = s::prepare(p, scratch);
                prep(q, cols / 256, s::quant_threads, M);
            }
            (fuse ? fused : base)(p, s::grid(p), s::threads);
        },
        [&](bool arm) { out.fill(arm ? 0xaa : 0xdd); }, [&] { return out.read(); }, true);
}
void router(unsigned M) {
    constexpr unsigned size = E * D * 2;
    const unsigned n = images(size);
    Buffer w(n * size), x(M * D * 4), bias(E * 4), out(M * (384 + 6 + 6 + 1) * 4), cnt(4), status(4);
    Buffer scratch(M > 6 ? sizeof(b::Scratch) : sizeof(v::v3::GuScratch));
    std::vector<uint16_t> bf(n * size / 2);
    for (auto& h : bf)
        h = vjf::f2bf((int(rng() % 2049) - 1024) / 65536.f);
    w.put(bf);
    x.floats();
    bias.floats(.1f);
    Kernel base(b::objects[5], b::router), fused("vj_ds41_verify_macro_router.hsaco", f::router);
    Kernel prep(M > 6    ? b::objects[1]
                : M <= 4 ? "vj_ds41_verify_gu_m4_compact.hsaco"
                         : "vj_ds41_verify_gu_m6_compact.hsaco",
                M > 6 ? b::prep : v::compact::prep(M));
    bench(
        "router+gu_prep", M, n,
        [&](bool fuse, unsigned i, unsigned) {
            vjds41verifyonepass::Args r{
                x, w + i * size, out, bias, out + M * 1536, out + M * 1560, out + M * 1584, cnt, M, E, D, 384, 6, 0,
                1, 1.5f};
            if (fuse)
                fused(f::Router{r, scratch, 0}, vjds41verifyonepass::macro_grid_wgs(E, M));
            else {
                base(r, E / 4);
                v::v3::GuArgs g{};
                g.scratch = scratch;
                auto& p = g.gu;
                // Prep validates but does not dereference expert weights or GU outputs.
                p.gate_img = p.up_img = p.sh_gate_img = p.sh_up_img = w;
                p.eaq = p.eas = p.easum = out;
                p.expert_stride = 768 * 2240;
                p.q3_stride = 2240;
                p.w4_stride = 2880;
                p.status = status;
                p.idx = r.ids;
                p.w = r.weights;
                p.xq = x;
                p.flags = v::kVerifyGuInputFp32;
                p.M = M;
                p.dim = D;
                p.experts = E;
                p.inter = 768;
                p.swiglu_limit = 10;
                prep(g, v::v3::gu_prep_grid(M));
            }
        },
        [&](bool) {
            out.fill(0);
            scratch.fill(0);
            cnt.fill(0);
            status.fill(0);
        },
        [&] {
            require(status.read() == Bytes(4) && cnt.read() == Bytes(4), "router status");
            auto r = out.read(), p = scratch.read();
            require(r.back() == 0 && r[r.size() - 4] == 6, "router keff");
            r.insert(r.end(), p.begin(), p.end());
            return r;
        });
}
void ar(unsigned M) {
    const unsigned bytes = M * D * 4, size = 7 * bytes, n = (images(size) + 1) & ~1u;
    Buffer input(n * size), partial(n * size), hc(4 * bytes), post(16 * M), comb(64 * M), rx(3 * bytes),
        flags(3 * 4096), status(4), out(bytes);
    input.floats();
    post.floats(.2f);
    comb.floats(.1f);
    Kernel combine(s::objects[1], s::combine), base(sp::kObjects[0], sp::kArKernel),
        fused("vj_ds41_verify_macro_ar.hsaco", f::ar);
    bench(
        "combine+AR(loopback)", M, n,
        [&](bool fuse, unsigned i, unsigned) {
            sp::ArArgs p{};
            p.partial = partial + i * size;
            p.hc = hc;
            p.post = post;
            p.comb = comb;
            p.rx = rx;
            p.flag = flags;
            p.out = out;
            p.status = status;
            p.M = M;
            p.epoch = i + 1;
            p.write_out = 1;
            for (unsigned j = 0; j < 3; ++j) {
                p.peer_rx[j] = rx;
                p.peer_flag[j] = flags + j * 4096;
            }
            if (!fuse) {
                v::downv3::Args g{};
                g.M = M;
                g.partial = p.partial;
                g.status = status;
                combine(g, s::combine_grid(M), 64);
            }
            (fuse ? fused : base)(p, 40, 128);
        },
        [&](bool arm) {
            check(hipMemcpy(partial.ptr, input.ptr, input.bytes, hipMemcpyDeviceToDevice));
            rx.fill(0);
            flags.fill(0);
            hc.fill(0);
            status.fill(0);
            out.fill(arm ? 0xaa : 0xdd);
        },
        [&] {
            require(status.read() == Bytes(4), "AR status");
            auto r = out.read(), h = hc.read(), w = rx.read();
            r.insert(r.end(), h.begin(), h.end());
            r.insert(r.end(), w.begin(), w.end());
            return r;
        });
}
void woa(unsigned M, bool split) {
    constexpr unsigned groups = 3, dg = 4096, rows = 1024, size = groups * rows * dg * 9 / 16, heads = 24;
    const unsigned n = images(size);
    Buffer w(n * size), q(M * H * 512 * 4), win(128 * 528), undo(M * 528), stub(4096), freq(128), status(4);
    Buffer o(M * heads * 1024), ws(a::partial_bytes(M)), scratch(groups * M * 128 * 48), out(M * groups * rows * 4);
    packed(w, n, groups * rows * dg / 2);
    q.floats(.1f);
    freq.floats(.01f);
    Bytes data(win.bytes, 127);
    for (unsigned t = 0; t < 128; ++t)
        for (unsigned j = 0; j < 512; ++j)
            data[t * 528 + j] = rng() % 64;
    win.put(data);
    a::CsaAttnMArgs ca{};
    auto& c = ca.csa;
    c.qh = q;
    c.win = win;
    c.cmp = c.sel = c.sink = stub;
    c.rope = freq;
    c.oq = o;
    c.os = split ? uint64_t(ws) : 0;
    c.status = status;
    c.pos = split ? 127 : 80;
    c.heads = heads;
    c.lat = 512;
    c.rope_dim = 64;
    c.win_slots = c.window = 128;
    c.win_stride = 528;
    c.cmp_stride = 288;
    c.flags = 1 | (H << 16) | (2 << 24);
    c.softmax_scale = .044194174f;
    ca.q_stride = H * 2048;
    ca.out_stride = heads * 1024;
    ca.undo = undo;
    ca.ultra_short = 1;
    Kernel part("vj_ds41_verify_csa_splitkv_m.hsaco", a::kCsaSplitKvMSymbol);
    Kernel base(split ? "vj_ds41_verify_csa_splitkv_m.hsaco" : "vj_ds41_verify_csa_attn_m.hsaco",
                split ? a::kCsaSplitKvReduceMSymbol : a::kCsaAttnMSymbol);
    Kernel fused(split ? "vj_ds41_verify_macro_reduce.hsaco" : "vj_ds41_verify_macro_attn.hsaco",
                 split ? f::reduce : f::attn);
    const char* obj = M > 6 ? b::objects[4] : "vj_ds41_verify_woa_v3.hsaco";
    Kernel prep(obj, M > 6 ? b::woa_prep : v::v3::kWoAPrepSymbol), compute(obj, M > 6 ? b::woa : v::v3::kWoASymbol);
    bench(
        split ? "reduce+prep+WoA" : "CSA+prep+WoA", M, n,
        [&](bool fuse, unsigned i, unsigned) {
            v::v3::WoAArgs p{{o, w + i * size, out, M, rows, dg, heads * 512, groups * rows, 2}, scratch};
            f::WoA side{scratch, 0, 8, groups, 0};
            if (split) {
                a::CsaSplitKvMArgs qkv{ca, 4, {}};
                part(qkv, H, 256, 4, M);
                if (fuse)
                    fused(f::Long{qkv, side}, H, 256, 1, M);
                else
                    base(qkv, H, 256, 1, M);
            } else if (fuse)
                fused(f::Short{ca, side}, H, 256, 1, M);
            else
                base(ca, H, 256, 1, M);
            if (!fuse) prep(p, v::v3::woa_prep_grid(128, M), 256, groups);
            compute(p, rows / 8, 256, groups);
        },
        [&](bool arm) {
            status.fill(0);
            o.fill(arm ? 0xaa : 0xdd);
            scratch.fill(0);
            out.fill(arm ? 0xaa : 0xdd);
        },
        [&] {
            require(status.read() == Bytes(4), "CSA status");
            auto r = out.read(), h = o.read(), p = scratch.read();
            r.insert(r.end(), h.begin(), h.end());
            r.insert(r.end(), p.begin(), p.end());
            return r;
        });
}
void chain(unsigned M) {
    constexpr unsigned rows = H * 512, codes = rows * K / 2, size = codes + rows * K / 16;
    const unsigned n = images(size);
    Buffer w(n * size), x(M * K / 2), xs(M * K / 4), q(M * rows * 4), freq(128), kv(M * 2048), src(M * 2048),
        ring(528 * 128);
    packed(w, n, codes);
    x.fill(0x35);
    xs.floats(.01f);
    freq.floats(.1f);
    src.floats();
    Kernel proj(M > 6 ? b::objects[0] : s::objects[0], M > 6 ? b::dense[0] : s::dense[M > 4][0]);
    Kernel rope("vj_ds41_verify_rope_ring_m.hsaco", a::kRopeRingMSymbol),
        fused("vj_ds41_verify_macro_chain.hsaco", f::chain);
    a::RopeRingMArgs r{};
    auto& p = r.ring.rope;
    p.n = 2;
    p.x[0] = q;
    p.x[1] = kv;
    p.rows[0] = H;
    p.rows[1] = 1;
    for (unsigned j = 0; j < 2; ++j) {
        p.table[j] = freq;
        p.dim[j] = 512;
        p.sign[j] = 1;
        r.x_stride[j] = 2048 * p.rows[j];
    }
    r.ring.ring_dst = ring;
    r.ring.ring_task = 1;
    r.ring.start_pos = 42;
    r.ring.m = 1;
    r.ring.D = 512;
    r.ring.ring_slots = 128;
    r.ring.fmt = 1;
    bench(
        "Qb+RoPE+KV", M, n,
        [&](bool fuse, unsigned i, unsigned) {
            auto d =
                s::single({w + i * size, w + i * size + codes, x, xs, q, rows, K, 0, 0, M, K / 2, K / 4, rows * 4});
            if (fuse)
                fused(f::Chain{p, ring, 0, 42, 1, {rows * 4, 2048}, M, d.w_a, d.ws_a, x, xs, K, K / 2, K / 4, 0},
                      rows / 32 + M);
            else {
                proj(d, s::grid(d), 192);
                rope(r, (H + 7) / 8 + 1, 256, 1, M);
            }
        },
        [&](bool arm) {
            check(hipMemcpy(kv.ptr, src.ptr, src.bytes, hipMemcpyDeviceToDevice));
            ring.fill(0);
            q.fill(arm ? 0xaa : 0xdd);
        },
        [&] {
            auto r = q.read(), h = ring.read(), k = kv.read();
            r.insert(r.end(), h.begin(), h.end());
            r.insert(r.end(), k.begin(), k.end());
            return r;
        });
}
} // namespace
int main(int argc, char** argv) {
    dir = std::string(argc > 1 ? argv[1] : VJ_HSACO_DIR) + "/";
    check(hipSetDevice(0));
    for (unsigned M : {2u, 4u, 6u, 12u}) {
        router(M);
        ar(M);
        woa(M, false);
        woa(M, true);
        chain(M);
        for (unsigned F : {0u, 1u, 2u})
            dense(M, F);
    }
    std::printf("timed %.1f ms; all retained stages faster=%d; bench-only dense faster=%d (not P2P)\n",
                total_ms, faster, dense_faster);
    return faster ? 0 : 2;
}
