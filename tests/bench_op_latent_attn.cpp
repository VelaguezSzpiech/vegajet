// SPDX-License-Identifier: AGPL-3.0-only
// Tier 1 bench for the absorbed-MLA LatentAttention op (vj_vm_mla_block, one op per launch, FP16 latent cache).
// The oracle replays the kernel's partition: per-thread FMA chains (k = tid, tid + 256), the xor-butterfly wave sum,
// the 4-wave partial sum, the online softmax recurrence and the per-wave value projection. Only __expf (the hardware
// exp approximation) differs from std::exp, so outputs are compared with a tight relative tolerance; each shape also
// reports an FNV-1a digest of the output bits so two builds can be checked for bit-identical results.
#include "tests/bench_op_common.hpp"
#include "tests/bench_op_shape_filter.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <cstdio>
#include <limits>

namespace {
using namespace vegajet;
using namespace vjbench;
struct Launch { uint64_t program; uint32_t ops, cache; uint64_t status; };
constexpr uint32_t kWorkgroups = 240, kThreads = 256;

uint16_t to_half(float f) {  // round-to-nearest-even FP32 -> FP16 (finite, normal-range fixture values)
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return uint16_t(sign);
    uint32_t h = sign | (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return uint16_t(h);
}
float from_half(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t x = sign;
    if (e) x |= ((e - 15 + 127) << 23) | (m << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}
float wave_sum(std::vector<float> v) {  // v has 64 lanes; xor 32, 16, 8, 4, 2, 1
    for (uint32_t off = 32; off; off >>= 1) {
        std::vector<float> n(64);
        for (uint32_t l = 0; l < 64; ++l) n[l] = v[l] + v[l ^ off];
        v.swap(n);
    }
    return v[0];
}

struct Shape { uint32_t heads, tokens, window, ratio; bool sinks, sel; };
constexpr uint32_t rank = 512, rot = 64, out_dim = 256;

std::vector<Shape> selected_shapes(int argc, char** argv) {
    const auto filter = ShapeFilter::parse(argc, argv, {"heads", "tokens", "window", "sinks", "sel"});
    std::vector<Shape> selected;
    for (const Shape& sh : {Shape{11, 73, 0, 1, false, false}, Shape{22, 73, 0, 1, true, false},
                            Shape{22, 600, 512, 1, true, false}, Shape{11, 300, 0, 4, false, true}}) {
        if (filter.matches({{"heads", std::to_string(sh.heads)}, {"tokens", std::to_string(sh.tokens)},
                            {"window", std::to_string(sh.window)}, {"sinks", shape_bool(sh.sinks)},
                            {"sel", shape_bool(sh.sel)}}))
            selected.push_back(sh);
    }
    require_matching_shape(!selected.empty());
    return selected;
}

std::string latent_shape_json(const Shape& sh) {
    return "{\"heads\":" + std::to_string(sh.heads) + ",\"tokens\":" + std::to_string(sh.tokens) +
           ",\"window\":" + std::to_string(sh.window) + ",\"sinks\":" + shape_bool(sh.sinks) +
           ",\"sel\":" + shape_bool(sh.sel) + ",\"ratio\":" + std::to_string(sh.ratio) +
           ",\"rank\":" + std::to_string(rank) + ",\"rot\":" + std::to_string(rot) +
           ",\"out_dim\":" + std::to_string(out_dim) + '}';
}

void bench(kfd::Device& dev, const kfd::LoadedKernel& kern, const Shape& sh, Summary& summary, double peak) {
    auto& a = dev.vram_arena(0);
    a.reset();
    const uint32_t H = sh.heads, T = sh.tokens;
    std::vector<float> q(size_t(H) * rank), rq(size_t(H) * rot), proj(size_t(H) * out_dim * rank), sinks(H);
    std::vector<uint16_t> lat(size_t(T) * rank), rk(size_t(T) * rot);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(i * 37 % 61) - 30) / 256.0f;
    for (size_t i = 0; i < rq.size(); ++i) rq[i] = float(int(i * 13 % 29) - 14) / 128.0f;
    for (size_t i = 0; i < proj.size(); ++i) proj[i] = float(int(i * 7 % 23) - 11) / 64.0f;
    for (uint32_t h = 0; h < H; ++h) sinks[h] = float(h % 5) * 0.25f;
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = to_half(float(int(i * 11 % 53) - 26) / 32.0f);
    for (size_t i = 0; i < rk.size(); ++i) rk[i] = to_half(float(int(i * 5 % 41) - 20) / 32.0f);
    const uint32_t blocks = (T + sh.ratio - 1) / sh.ratio;
    std::vector<uint32_t> selw((blocks + 31) / 32, 0);
    for (uint32_t b = 0; b < blocks; ++b) if (!sh.sel || b % 3 != 1) selw[b >> 5] |= 1u << (b & 31);

    const auto f32 = [&](size_t n) { return a.alloc(n * sizeof(float)); };
    const uint64_t dq = f32(q.size()), drq = f32(rq.size()), dproj = f32(proj.size()), dout = f32(size_t(H) * out_dim);
    const uint64_t dlat = a.alloc(lat.size() * 2 + 4), drk = a.alloc(rk.size() * 2 + 4), dsinks = f32(H);
    const uint64_t dsel = a.alloc(selw.size() * 4), dmask = a.alloc(sizeof(vm::AttnMaskDesc));
    const uint64_t ddesc = a.alloc(sizeof(vm::LatentDesc)), program = a.alloc(sizeof(vm::VjVmOpDesc));
    const uint64_t status = a.alloc(16 * sizeof(uint32_t));
    put(dev, 0, dq, q); put(dev, 0, drq, rq); put(dev, 0, dproj, proj); put(dev, 0, dlat, lat); put(dev, 0, drk, rk);
    put(dev, 0, dsinks, sinks); put(dev, 0, dsel, selw);
    vm::AttnMaskDesc mask{sh.sinks ? dsinks : 0, sh.sel ? dsel : 0, sh.window, sh.ratio};
    put(dev, 0, dmask, std::vector<vm::AttnMaskDesc>{mask});
    vm::LatentDesc ld{};
    ld.query = dq; ld.rot_query = drq; ld.latent = dlat; ld.rot_key = drk; ld.value_proj = dproj; ld.out = dout;
    ld.heads = H; ld.tokens = T; ld.rank = rank; ld.rot_dim = rot; ld.output_dim = out_dim;
    ld.scale = 1.0f / std::sqrt(float(rank + rot));
    put(dev, 0, ddesc, std::vector<vm::LatentDesc>{ld});
    vm::VjVmOpDesc op{};
    op.opcode = vm::LatentAttention; op.ptr0 = ddesc; op.ptr1 = dmask; op.flags = vm::F16LatentCache;
    put(dev, 0, program, std::vector<vm::VjVmOpDesc>{op});

    const auto read = [&] {
        auto out = get<float>(dev, 0, dout, size_t(H) * out_dim);
        out.push_back(float(get<uint32_t>(dev, 0, status, 1)[0]));
        return out;
    };
    const auto poison = [&] {
        put(dev, 0, dout, std::vector<float>(size_t(H) * out_dim, std::numeric_limits<float>::quiet_NaN()));
        put(dev, 0, status, std::vector<uint32_t>(16, 0));
    };
    const auto oracle = [&] {
        std::vector<float> out(size_t(H) * out_dim);
        const uint32_t t0 = (sh.window == 0 || T <= sh.window) ? 0 : T - sh.window;
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<float> acc(rank, 0.0f);
            float mx = sh.sinks ? sinks[h] : -std::numeric_limits<float>::infinity(), den = sh.sinks ? 1.0f : 0.0f;
            for (uint32_t t = t0; t < T; ++t) {
                const uint32_t b = t / sh.ratio;
                if (sh.sel && !((selw[b >> 5] >> (b & 31)) & 1u)) continue;
                float part[4];
                for (uint32_t w = 0; w < 4; ++w) {
                    std::vector<float> lanes(64);
                    for (uint32_t l = 0; l < 64; ++l) {
                        const uint32_t tid = w * 64 + l;
                        float sc = 0.0f;
                        for (uint32_t k = tid; k < rank; k += kThreads)
                            sc = std::fma(q[size_t(h) * rank + k], from_half(lat[size_t(t) * rank + k]), sc);
                        for (uint32_t k = tid; k < rot; k += kThreads)
                            sc = std::fma(rq[size_t(h) * rot + k], from_half(rk[size_t(t) * rot + k]), sc);
                        lanes[l] = sc;
                    }
                    part[w] = wave_sum(lanes);
                }
                const float score = (part[0] + part[1] + part[2] + part[3]) * ld.scale;
                const float next = std::max(mx, score);
                const float keep = std::isinf(mx) ? 0.0f : std::exp(mx - next);
                const float wt = std::exp(score - next);
                den = den * keep + wt;
                mx = next;
                for (uint32_t k = 0; k < rank; ++k) acc[k] = std::fma(wt, from_half(lat[size_t(t) * rank + k]), acc[k] * keep);
            }
            const float inv = den > 0.0f ? 1.0f / den : 0.0f;
            for (auto& v : acc) v *= inv;
            for (uint32_t d = 0; d < out_dim; ++d) {
                const float* pj = &proj[(size_t(h) * out_dim + d) * rank];
                std::vector<float> lanes(64);
                for (uint32_t l = 0; l < 64; ++l) {
                    float s = 0.0f;
                    for (uint32_t k = l; k < rank; k += 64) s = std::fma(pj[k], acc[k], s);
                    lanes[l] = s;
                }
                out[size_t(h) * out_dim + d] = wave_sum(lanes);
            }
        }
        out.push_back(0.0f);
        return out;
    };
    const auto matches = [&](const std::vector<float>& out, const std::vector<float>& expected) {
        if (out.size() != expected.size()) return false;
        float scale = 0.0f;
        for (size_t i = 0; i + 1 < expected.size(); ++i) scale = std::max(scale, std::abs(expected[i]));
        for (size_t i = 0; i < out.size(); ++i)
            if (!(std::abs(out[i] - expected[i]) <= 2e-5f * std::abs(expected[i]) + 2e-6f * scale + 1e-30f)) {
                std::cerr << "latent fixture " << H << '/' << T << " mismatch at " << i << ": " << out[i] << " vs "
                          << expected[i] << '\n';
                return false;
            }
        return true;
    };
    const auto enqueue = [&] {
        const Launch launch{program, 1, 0, status};
        check(dev.enqueue_kernel(0, kern, kWorkgroups * kThreads, 1, 1, kThreads, 1, 1, &launch, sizeof(launch)) &&
              dev.submit_batch(0), "latent attention submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "latent attention wait failed"); };
    auto flags = verify_outputs(poison, [&] { enqueue(); wait(); }, read, [&] {
        for (auto& v : q) v = -v;
        put(dev, 0, dq, q);
    }, oracle, matches);
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] { return matches(read(), expected); }, flags);
    summary.flags.combine(flags);
    const auto bits = read();
    uint64_t fnv = 1469598103934665603ull;
    for (float f : bits) { uint32_t x; std::memcpy(&x, &f, 4); for (int i = 0; i < 4; ++i) fnv = (fnv ^ ((x >> (8 * i)) & 0xff)) * 1099511628211ull; }
    char digest[24]; std::snprintf(digest, sizeof digest, "%016llx", static_cast<unsigned long long>(fnv));
    const uint32_t live_tokens = T - ((sh.window == 0 || T <= sh.window) ? 0 : T - sh.window);
    summary.sample(shape_digest(latent_shape_json(sh), digest), us,
                   2ull * live_tokens * (rank + rot) + 4ull * H * (rank + rot + size_t(out_dim) * rank + out_dim), peak);
}
} // namespace

int main(int argc, char** argv) try {
    const auto selected = selected_shapes(argc, argv);
    const auto dir = code_path(argc - (argc == 3), argv); // Keep the shared authorization gate.
    kfd::Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    const auto vm = dir + "/vj_universal_vm.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, vm, 0);
    Summary summary;
    const std::string kernel_name = "vj_vm_mla_block";
    const auto& k = kernel(dev, 0, vm, kernel_name, summary);
    const auto peak = peak_gbs(dev.devices().at(0));
    for (const auto& sh : selected) bench(dev, k, sh, summary, peak);
    require_matching_shape(!summary.samples.empty());
    return summary.print("latent_attn");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
