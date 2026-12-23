// SPDX-License-Identifier: AGPL-3.0-only
// Tier 1 bench for in-program VM opcodes that the other operator benches reach only through standalone kernels:
// GemvQ8Dp4a (gemv_q8), RmsF32 / QuantizeF32 / HcNorm / HcPost (Norm/HC/Q bucket) and MoeRouterTopK (router_topk),
// each launched alone (num_ops = 1) through the production VM block kernel that runs it in Hy4-Flash raw M=1 decode.
// Oracle: the CPU VM interpreter (core/vm_interp.cpp, shared math in ops/kernels/vj_vm_math.hpp) on byte-identical
// inputs at the same device addresses. Float outputs match within a reduction-order tolerance, int8 codes within one
// step at rounding ties, expert ids exactly; each case also reports an FNV-1a digest of its output bits so two builds
// can be compared for bit-identical results.
#include "tests/bench_op_common.hpp"
#include "tests/bench_op_shape_filter.hpp"
#include "core/vm_interp.hpp"
#include "core/vm_capture_io.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <cstdio>
#include <functional>
#include <limits>
#include <map>

namespace {
using namespace vegajet;
using namespace vjbench;
struct Launch { uint64_t program; uint32_t ops, cache; uint64_t status; };
constexpr uint32_t kWorkgroups = 240, kThreads = 256;
enum class Kind { F32, I8, U32 };

struct Buf {
    uint64_t va = 0;
    std::vector<uint8_t> init;  // contents before every run (outputs: poison; in-place operands: their input)
    bool out = false;
    Kind kind = Kind::F32;
};

struct Case {
    Case(std::string n, std::string k) : name(std::move(n)), kernel(std::move(k)) {}
    std::string name, kernel;
    vm::VjVmOpDesc op{};
    std::vector<Buf> bufs;
    uint64_t bytes = 0;  // modeled HBM traffic for one launch
};

template <class T>
std::vector<uint8_t> raw(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
uint16_t half_of(float f) {  // round-to-nearest-even, normal range fixtures
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = int32_t((x >> 23) & 0xff) - 112;
    if (e <= 0) return uint16_t(sign);
    uint32_t h = sign | (uint32_t(e) << 10) | ((x & 0x7fffffu) >> 13);
    const uint32_t rest = x & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return uint16_t(h);
}
float pattern(size_t i, uint32_t mod, float scale) { return float(int(i * 2654435761ull % mod) - int(mod / 2)) * scale; }

class Builder {
  public:
    Builder(kfd::KfdArena& a) : a_(a) {}
    template <class T>
    uint64_t in(Case& c, const std::vector<T>& v, Kind k = Kind::F32) { return add(c, raw(v), false, k); }
    uint64_t out(Case& c, size_t bytes, Kind k) {
        std::vector<uint8_t> poison(bytes, 0xff);  // NaN floats, -1 codes / ids
        return add(c, poison, true, k);
    }
    template <class T>
    uint64_t inout(Case& c, const std::vector<T>& v) { return add(c, raw(v), true, Kind::F32); }

  private:
    uint64_t add(Case& c, std::vector<uint8_t> init, bool out, Kind k) {
        const uint64_t va = a_.alloc(std::max<size_t>(init.size(), 4));
        check(va != 0, "arena exhausted");
        c.bufs.push_back({va, std::move(init), out, k});
        return va;
    }
    kfd::KfdArena& a_;
};

struct CaseFixture {
    std::string name, kernel;
    std::function<void(Case&, Builder&)> init;
};

std::string vm_case_json(const std::string& name, const std::string& kernel_name) {
    return "{\"case\":\"" + name + "\",\"kernel\":\"" + kernel_name + "\"}";
}

std::vector<CaseFixture> selected_cases(int argc, char** argv) {
    const auto filter = ShapeFilter::parse(argc, argv, {"case", "kernel"});
    std::vector<CaseFixture> selected;
    const auto add = [&](std::string name, std::string kernel_name, auto init) {
        if (filter.matches({{"case", name}, {"kernel", kernel_name}}))
            selected.push_back({std::move(name), std::move(kernel_name), std::move(init)});
    };
    // GemvQ8Dp4a: Q8_0 weights int8 [rows][cols] + fp16 row scales [rows][cols/32], int8 activation + fp32 scales.
    const auto init_gemv = [](Case& c, Builder& b, uint32_t rows, uint32_t cols) {
        const uint32_t ns = cols / 32;
        std::vector<int8_t> w(size_t(rows) * cols), x(cols);
        std::vector<uint16_t> wd(size_t(rows) * ns);
        std::vector<float> xd(ns);
        for (size_t i = 0; i < w.size(); ++i) w[i] = int8_t(int(i * 2654435761ull % 255) - 127);
        for (size_t i = 0; i < x.size(); ++i) x[i] = int8_t(int(i * 40503u % 251) - 125);
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = half_of(1.0f / 512 + float(i % 7) / 4096);
        for (size_t i = 0; i < xd.size(); ++i) xd[i] = 1.0f / 64 + float(i % 5) / 256;
        auto& op = c.op;
        op.opcode = vm::GemvQ8Dp4a; op.rows = rows; op.cols = cols;
        op.ptr0 = b.in(c, w, Kind::I8); op.ptr1 = b.in(c, wd); op.ptr2 = b.in(c, x, Kind::I8); op.ptr3 = b.in(c, xd);
        op.ptr4 = b.out(c, size_t(rows) * 4, Kind::F32);
        c.bytes = w.size() + wd.size() * 2 + x.size() + xd.size() * 4 + rows * 4ull;
    };
    for (const auto& size : {std::pair{4096u, 3072u}, {1536u, 3072u}, {3072u, 4096u}}) {
        add("gemv_q8_" + std::to_string(size.first) + "x" + std::to_string(size.second), "vj_vm_mla_block",
            [size, init_gemv](Case& c, Builder& b) { init_gemv(c, b, size.first, size.second); });
    }
    // RmsF32 (weighted, FP32 out + canonical Q8_1 codes/scales) over 1 and 4 hyper-connection rows.
    const auto init_rms = [](Case& c, Builder& b, uint32_t rows) {
        const uint32_t cols = 3072, nb = cols / 32;
        std::vector<float> x(size_t(rows) * cols), g(cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = pattern(i, 199, 1.0f / 32);
        for (size_t i = 0; i < g.size(); ++i) g[i] = 0.5f + pattern(i, 37, 1.0f / 64);
        auto& op = c.op;
        op.opcode = vm::RmsF32; op.rows = rows; op.cols = cols; op.eps = 1e-6f; op.flags = vm::CanonicalQ8_1;
        op.ptr0 = b.in(c, x); op.ptr1 = b.in(c, g); op.ptr2 = b.out(c, x.size() * 4, Kind::F32);
        op.ptr3 = b.out(c, x.size(), Kind::I8); op.ptr4 = b.out(c, size_t(rows) * nb * 4, Kind::F32);
        c.bytes = x.size() * 9ull + g.size() * 4 + rows * nb * 4ull;
    };
    for (uint32_t rows : {1u, 4u})
        add("rms_f32_q8_r" + std::to_string(rows), "vj_vm_mla_block",
            [rows, init_rms](Case& c, Builder& b) { init_rms(c, b, rows); });
    // QuantizeF32 (canonical int8 codes + fp32 block scales + dequantized plane).
    const auto init_quant = [](Case& c, Builder& b, uint32_t cols) {
        std::vector<float> x(cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = pattern(i, 211, 1.0f / 16);
        auto& op = c.op;
        op.opcode = vm::QuantizeF32; op.rows = 1; op.cols = cols; op.flags = vm::CanonicalQ8_1;
        op.ptr0 = b.in(c, x); op.ptr1 = b.out(c, cols, Kind::I8); op.ptr2 = b.out(c, cols / 32 * 4, Kind::F32);
        op.ptr3 = b.out(c, cols * 4ull, Kind::F32);
        c.bytes = cols * 9ull + cols / 8;
    };
    for (uint32_t cols : {3072u, 1536u})
        add("quantize_f32_" + std::to_string(cols), "vj_vm_ffn_block",
            [cols, init_quant](Case& c, Builder& b) { init_quant(c, b, cols); });
    // HcNorm over 4 streams with per-element gamma, FP32 out + canonical Q8_1.
    add("hc_norm_q8_4x3072", "vj_vm_ffn_block", [](Case& c, Builder& b) {
        const uint32_t rows = 4, cols = 3072, nb = cols / 32;
        std::vector<float> x(size_t(rows) * cols), g(x.size());
        for (size_t i = 0; i < x.size(); ++i) { x[i] = pattern(i, 173, 1.0f / 8); g[i] = 1.0f + pattern(i, 29, 1.0f / 128); }
        auto& op = c.op;
        op.opcode = vm::HcNorm; op.rows = rows; op.cols = cols; op.eps = 1e-6f; op.flags = vm::CanonicalQ8_1;
        op.ptr0 = b.in(c, x); op.ptr1 = b.in(c, g); op.ptr2 = b.out(c, x.size() * 4, Kind::F32);
        op.ptr3 = b.out(c, x.size(), Kind::I8); op.ptr4 = b.out(c, size_t(rows) * nb * 4, Kind::F32);
        c.bytes = x.size() * 13ull + rows * nb * 4ull;
    });
    // HcPost, independent (pre/post halves with base and scale): x[h][i] += arg[i] * w(h), in place.
    add("hc_post_ind_4x3072", "vj_vm_ffn_block", [](Case& c, Builder& b) {
        const uint32_t rows = 4, cols = 3072;
        std::vector<float> x(size_t(rows) * cols), arg(cols), gate(2 * rows), base(2 * rows), scale{0.75f, 1.25f};
        for (size_t i = 0; i < x.size(); ++i) x[i] = pattern(i, 131, 1.0f / 16);
        for (size_t i = 0; i < arg.size(); ++i) arg[i] = pattern(i, 97, 1.0f / 32);
        for (size_t i = 0; i < gate.size(); ++i) { gate[i] = pattern(i, 11, 0.125f); base[i] = pattern(i + 3, 13, 0.0625f); }
        auto& op = c.op;
        const float mag = 2.0f;
        op.opcode = vm::HcPost; op.rows = rows; op.cols = cols; op.eps = 1e-6f; op.flags = vm::HcIndependent;
        std::memcpy(&op.aux0, &mag, sizeof mag);
        op.ptr0 = b.inout(c, x); op.ptr1 = b.in(c, arg); op.ptr2 = b.in(c, gate); op.ptr3 = b.in(c, base);
        op.ptr4 = b.in(c, scale);
        c.bytes = x.size() * 8ull + arg.size() * 4;
    });
    // MoeRouterTopK: sigmoid + selection bias + renormalized weights, 512 experts, top-16 (from logits).
    const auto init_router = [](Case& c, Builder& b, bool norm) {
        const uint32_t experts = 512, k = 16;
        std::vector<float> logits(experts), bias(experts);
        for (uint32_t e = 0; e < experts; ++e) {  // distinct values: no ties in the selection
            logits[e] = float(int(e * 2654435761u % 1021) - 510) / 97.0f;
            bias[e] = float(int(e * 40503u % 61) - 30) / 1000.0f;
        }
        auto& op = c.op;
        op.opcode = vm::MoeRouterTopK; op.rows = 1; op.cols = experts; op.aux0 = k; op.eps = 2.5f;
        op.flags = vm::SigmoidRouter | (norm ? uint32_t(vm::RouterNorm) : 0u);
        op.ptr0 = b.in(c, logits); op.ptr1 = b.out(c, k * 4, Kind::U32); op.ptr2 = b.out(c, k * 4, Kind::F32);
        op.ptr3 = b.in(c, bias);
        c.bytes = experts * 8ull + k * 8;
    };
    for (bool norm : {true, false})
        add(std::string("router_sigmoid_512k16") + (norm ? "_norm" : ""), "vj_vm_ffn_block",
            [norm, init_router](Case& c, Builder& b) { init_router(c, b, norm); });
    require_matching_shape(!selected.empty());
    return selected;
}

std::vector<uint8_t> collect(const Case& c, const std::function<std::vector<uint8_t>(const Buf&)>& read) {
    std::vector<uint8_t> all;
    for (const auto& b : c.bufs)
        if (b.out) { auto v = read(b); all.insert(all.end(), v.begin(), v.end()); }
    return all;
}

bool close(const Case& c, const std::vector<uint8_t>& gpu, const std::vector<uint8_t>& ref, std::string* why) {
    if (gpu.size() != ref.size()) { *why = "size"; return false; }
    size_t at = 0;
    for (const auto& b : c.bufs) {
        if (!b.out) continue;
        const size_t n = b.init.size();
        if (b.kind == Kind::F32) {
            float scale = 0.0f;
            for (size_t i = 0; i < n; i += 4) { float r; std::memcpy(&r, &ref[at + i], 4); scale = std::max(scale, std::abs(r)); }
            for (size_t i = 0; i < n; i += 4) {
                float g, r; std::memcpy(&g, &gpu[at + i], 4); std::memcpy(&r, &ref[at + i], 4);
                if (!(std::abs(g - r) <= 3e-5f * std::abs(r) + 3e-6f * scale + 1e-30f)) {
                    *why = "f32 @" + std::to_string(i / 4) + ": " + std::to_string(g) + " vs " + std::to_string(r);
                    return false;
                }
            }
        } else if (b.kind == Kind::I8) {
            for (size_t i = 0; i < n; ++i)
                if (std::abs(int(int8_t(gpu[at + i])) - int(int8_t(ref[at + i]))) > 1) {
                    *why = "i8 @" + std::to_string(i); return false;
                }
        } else if (std::memcmp(&gpu[at], &ref[at], n)) {
            *why = "u32 ids differ"; return false;
        }
        at += n;
    }
    return true;
}

void bench(kfd::Device& dev, const std::string& vm, Case& c, Summary& summary, double peak) {
    const auto& kern = kernel(dev, 0, vm, c.kernel, summary);
    auto& a = dev.vram_arena(0);
    const uint64_t program = a.alloc(sizeof(vm::VjVmOpDesc)), status = a.alloc(16 * sizeof(uint32_t));
    put(dev, 0, program, std::vector<vm::VjVmOpDesc>{c.op});
    const auto poison = [&] {
        for (const auto& b : c.bufs) if (b.out) put(dev, 0, b.va, b.init);
        put(dev, 0, status, std::vector<uint32_t>(16, 0));
    };
    for (const auto& b : c.bufs) put(dev, 0, b.va, b.init);
    const auto read = [&] {
        auto v = collect(c, [&](const Buf& b) { return get<uint8_t>(dev, 0, b.va, b.init.size()); });
        const uint32_t st = get<uint32_t>(dev, 0, status, 1)[0];
        v.insert(v.end(), reinterpret_cast<const uint8_t*>(&st), reinterpret_cast<const uint8_t*>(&st) + 4);
        return v;
    };
    const auto reference = [&](vmcapture::Capture* capture) {
        vminterp::Memory mem;
        for (const auto& b : c.bufs) {
            uint8_t* p = mem.add_region(b.va, std::max<size_t>(b.init.size(), 4));
            std::memcpy(p, b.init.data(), b.init.size());
        }
        std::string why;
        check(vminterp::run_op(mem, c.op, &why), "interpreter: " + why);
        if (capture) capture->on_op(0, 0, c.op, mem, 0);
        auto v = collect(c, [&](const Buf& b) {
            const uint8_t* p = mem.raw(b.va, b.init.size());
            return std::vector<uint8_t>(p, p + b.init.size());
        });
        v.insert(v.end(), 4, 0);  // status 0
        return v;
    };
    const auto oracle = [&] { return reference(nullptr); };
    const auto matches = [&](const std::vector<uint8_t>& gpu, const std::vector<uint8_t>& ref) {
        std::string why;
        if (gpu.size() < 4 || std::memcmp(&gpu[gpu.size() - 4], &ref[ref.size() - 4], 4)) {
            std::cerr << c.name << ": kernel status set\n";
            return false;
        }
        if (!close(c, std::vector<uint8_t>(gpu.begin(), gpu.end() - 4), std::vector<uint8_t>(ref.begin(), ref.end() - 4), &why)) {
            std::cerr << c.name << " mismatch: " << why << '\n';
            return false;
        }
        return true;
    };
    const auto enqueue = [&] {
        const Launch launch{program, 1, 0, status};
        check(dev.enqueue_kernel(0, kern, kWorkgroups * kThreads, 1, 1, kThreads, 1, 1, &launch, sizeof(launch)) &&
              dev.submit_batch(0), c.name + " submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), c.name + " wait failed"); };
    // Staleness: negate the first non-output float input (the activation / logits), never reallocating.
    const auto mutate = [&] {
        for (auto& b : c.bufs)
            if (b.kind == Kind::F32 && !b.out) {
                for (size_t i = 0; i < b.init.size(); i += 4) b.init[i + 3] ^= 0x80;
                put(dev, 0, b.va, b.init);
                return;
            }
        for (auto& b : c.bufs)
            if (b.kind == Kind::I8 && !b.out) {
                for (auto& x : b.init) x = uint8_t(int8_t(x) == -128 ? int8_t(127) : int8_t(-int8_t(x)));
                put(dev, 0, b.va, b.init);
                return;
            }
    };
    auto flags = verify_outputs(poison, [&] { enqueue(); wait(); }, read, mutate, oracle, matches);
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] { return matches(read(), expected); }, flags);
    summary.flags.combine(flags);
    const auto bits = read();
    // Synthetic one-op diagnostics only. Read the completed launch before arena reuse,
    // outside timing, without changing the existing operator comparison or digest.
    if (const char* dir = std::getenv("VJ_BENCH_QUANT_CAPTURE_DIR"); dir && c.op.opcode == vm::QuantizeF32) {
        check(matches(bits, expected), "refusing invalid capture");
        struct Reader {
            kfd::Device& dev;
            size_t ranks() const { return 1; }
            bool download(uint32_t rank, void* dst, uint64_t va, size_t n, std::string*) {
                return dev.download_from_vram(rank, dst, va, n);
            }
        } reader{dev};
        vmcapture::Config config;
        config.enabled = true;
        config.n_steps = 1;
        config.boundaries.push_back({0, 0, 0, vm::QuantizeF32});
        vmcapture::Capture ref(config), actual(config);
        std::vector<vmcapture::ActivationRange> outputs;
        for (const auto& b : c.bufs) if (b.out) outputs.push_back({0, b.va, b.init.size()});
        check(reference(&ref) == expected, "unstable capture reference");
        actual.on_completed_op(0, 0, c.op, reader, 0, outputs, 0);
        check(ref.finish(nullptr) && actual.finish(nullptr), "incomplete activation capture");
        check(vmcapture::write_capture(ref, dir, c.name + ".ref.vjcap") &&
              vmcapture::write_capture(actual, dir, c.name + ".device.vjcap"), "private capture write failed");
    }
    uint64_t fnv = 1469598103934665603ull;
    for (uint8_t x : bits) fnv = (fnv ^ x) * 1099511628211ull;
    char digest[24];
    std::snprintf(digest, sizeof digest, "%016llx", static_cast<unsigned long long>(fnv));
    summary.sample(shape_digest(vm_case_json(c.name, c.kernel), digest), us,
                   c.bytes, peak);
}
} // namespace

int main(int argc, char** argv) try {
    const auto selected = selected_cases(argc, argv);
    const auto dir = code_path(argc - (argc == 3), argv); // Keep the shared authorization gate.
    kfd::Device dev;
    std::string why;
    check(dev.init(0.25, 16, &why), why);
    const auto vm = dir + "/vj_universal_vm.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, vm, 0);
    Summary summary;
    const auto peak = peak_gbs(dev.devices().at(0));
    auto& a = dev.vram_arena(0);
    a.reset();
    Builder b(a);
    std::vector<Case> all;
    for (const auto& fixture : selected) {
        auto& c = all.emplace_back(fixture.name, fixture.kernel);
        fixture.init(c, b);
    }
    for (auto& c : all) bench(dev, vm, c, summary, peak);
    require_matching_shape(!summary.samples.empty());
    return summary.print("vm_ops");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
