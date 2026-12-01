// SPDX-License-Identifier: AGPL-3.0-only
// VJ-309 kernels behind the CLI: one register, one deterministic fixture, one CPU oracle, and a
// two-dispatch check that costs a smoke run nothing and makes it fail when it would measure nothing.
//
// The oracles are small versions of tests/test_vk_ops.cpp, kept separate so `vegajet bench --backend
// vulkan --op` depends on the CLI target rather than on a test binary. The file is always part of
// vj_vk_kernels (cmake/lanes/vulkan.cmake); with the VJ-309 lane off the backend sources are not, so
// every register reports "not built" and nothing here touches a loader.
#include "core/vk_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(VEGAJET_VULKAN)

#include "backends/vulkan/vk_backend.hpp"
#include "ir/cpu.hpp"

namespace {

using vegajet::vkcli::Tested;
using vj::vk::Backend;
using vj::vk::Kernel;

// Deterministic generator: same bytes on every machine, so a mismatch is reproducible.
struct Rng {
    uint32_t state;
    float uniform(float low, float high) {
        state = state * 1664525u + 1013904223u;
        const float unit = float((state >> 8) & 0xFFFFFFu) / 16777216.0f;
        return low + (high - low) * unit;
    }
    int32_t code() {
        state = state * 1664525u + 1013904223u;
        return int32_t((state >> 16) % 255u) - 127;
    }
};

// Exact powers of two in fp16, so no fixture depends on host float16 support.
uint16_t half_pow2(int exponent) {
    if (exponent >= -14) return uint16_t((exponent + 15) << 10);
    return uint16_t(1u << (exponent + 24));
}

float half_to_float(uint16_t bits) {
    const int sign = (bits >> 15) & 1;
    const int exponent = (bits >> 10) & 0x1F;
    const int mantissa = bits & 0x3FF;
    const double magnitude =
        exponent == 0 ? std::ldexp(double(mantissa), -24) : std::ldexp(1.0 + mantissa / 1024.0, exponent - 15);
    return float(sign ? -magnitude : magnitude);
}

struct Mismatch {
    size_t index = 0;
    double actual = 0.0;
    double expected = 0.0;
    double tolerance = 0.0;
};

bool compare(const std::vector<float>& actual, const std::vector<float>& expected, double relative, double absolute,
             Mismatch& out) {
    if (actual.size() != expected.size()) {
        out = {0, double(actual.size()), double(expected.size()), 0.0};
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        const double difference = std::abs(double(actual[i]) - double(expected[i]));
        const double tolerance = absolute + relative * std::abs(double(expected[i]));
        if (!(difference <= tolerance)) {
            out = {i, double(actual[i]), double(expected[i]), tolerance};
            return false;
        }
    }
    return true;
}

// ir/cpu.cpp references, built through the same public graph API the oracles in tests/ use.
std::vector<float> cpu_linear(const std::vector<float>& weights, uint32_t rows, uint32_t cols,
                              const std::vector<float>& x) {
    universal::GraphBuilder builder;
    auto xv = builder.value("x", universal::DType::F32, {1, cols}, universal::Storage::Input);
    auto wv = builder.weight("w", {rows, cols});
    auto yv = builder.value("y", universal::DType::F32, {1, rows});
    builder.node(universal::OpKind::Linear, {xv, wv}, {yv});
    auto graph = builder.finish({yv});
    universal::CpuBindings bindings;
    universal::CpuState state;
    bindings[xv] = universal::CpuTensor::floats({1, cols}, x);
    bindings[wv] = universal::CpuTensor::floats({rows, cols}, weights);
    return universal::interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& x, const std::vector<float>& weight, uint32_t rows,
                               uint32_t cols, float eps) {
    universal::GraphBuilder builder;
    auto xv = builder.value("x", universal::DType::F32, {rows, cols}, universal::Storage::Input);
    auto wv = builder.weight("w", {cols});
    auto yv = builder.value("y", universal::DType::F32, {rows, cols});
    builder.node(universal::OpKind::RMSNorm, {xv, wv}, {yv}, universal::NormAttrs{eps});
    auto graph = builder.finish({yv});
    universal::CpuBindings bindings;
    universal::CpuState state;
    bindings[xv] = universal::CpuTensor::floats({rows, cols}, x);
    bindings[wv] = universal::CpuTensor::floats({cols}, weight);
    return universal::interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_swiglu(const std::vector<float>& gate, const std::vector<float>& up, uint32_t rows,
                              uint32_t cols) {
    universal::GraphBuilder builder;
    auto gv = builder.value("gate", universal::DType::F32, {rows, cols}, universal::Storage::Input);
    auto uv = builder.value("up", universal::DType::F32, {rows, cols}, universal::Storage::Input);
    auto yv = builder.value("y", universal::DType::F32, {rows, cols});
    builder.node(universal::OpKind::ActMul, {gv, uv}, {yv}, universal::ActivationAttrs{universal::Activation::SwiGLU});
    auto graph = builder.finish({yv});
    universal::CpuBindings bindings;
    universal::CpuState state;
    bindings[gv] = universal::CpuTensor::floats({rows, cols}, gate);
    bindings[uv] = universal::CpuTensor::floats({rows, cols}, up);
    return universal::interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_softmax(const std::vector<float>& x, uint32_t rows, uint32_t cols) {
    universal::GraphBuilder builder;
    auto xv = builder.value("x", universal::DType::F32, {rows, cols}, universal::Storage::Input);
    auto yv = builder.value("y", universal::DType::F32, {rows, cols});
    builder.node(universal::OpKind::Softmax, {xv}, {yv});
    auto graph = builder.finish({yv});
    universal::CpuBindings bindings;
    universal::CpuState state;
    bindings[xv] = universal::CpuTensor::floats({rows, cols}, x);
    return universal::interpret(graph, bindings, state).at(yv).f32;
}

struct Q8Fixture {
    std::vector<uint8_t> blocks; // rows * (cols/32) * 34
    std::vector<float> weights;  // dequantized row-major f32, the ir/cpu.cpp Linear operand
};

// Q8_0 blocks with alternating exact half scales (one of them subnormal): exercises the shader's
// normalisation branch as well as the product.
Q8Fixture make_q8(uint32_t rows, uint32_t cols, Rng& rng) {
    const uint32_t per_row = cols / 32;
    Q8Fixture fixture;
    fixture.blocks.resize(std::size_t(rows) * per_row * 34);
    fixture.weights.resize(std::size_t(rows) * cols);
    const int exponents[3] = {-6, -7, -20};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < per_row; ++b) {
            uint16_t half = half_pow2(exponents[(r + b) % 3]);
            if ((r + b) % 2) half |= 0x8000;
            const float scale = half_to_float(half);
            uint8_t* block = fixture.blocks.data() + (std::size_t(r) * per_row + b) * 34;
            block[0] = uint8_t(half & 0xFFu);
            block[1] = uint8_t(half >> 8);
            for (uint32_t i = 0; i < 32; ++i) {
                const int32_t code = rng.code();
                block[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(code));
                fixture.weights[std::size_t(r) * cols + std::size_t(b) * 32 + i] = scale * float(code);
            }
        }
    }
    return fixture;
}

// Q4_0 native blocks (fp16 d, 16 code bytes: low nibble = weights 0..15, high nibble = 16..31).
struct Q4Fixture {
    std::vector<uint8_t> blocks; // rows * (cols/32) * 18
    std::vector<float> weights;  // row-major f32, the ir/cpu.cpp Linear operand
};

Q4Fixture make_q4(uint32_t rows, uint32_t cols, Rng& rng) {
    const uint32_t per_row = cols / 32;
    Q4Fixture fixture;
    // Backend::gemv_q4 takes the transport block (fp16 d, fp16 m, 16 code bytes padded to 20), not the
    // 18-byte Q4_0 file block: rows * (cols/32) * 20, rebuilt after every row's codes are drawn.
    std::vector<uint8_t> file(std::size_t(rows) * per_row * 18, 0);
    fixture.weights.resize(std::size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < per_row; ++b) {
            const uint16_t half = half_pow2((r % 2) ? -7 : -6);
            const float scale = half_to_float(half);
            uint8_t* block = file.data() + (std::size_t(r) * per_row + b) * 18;
            block[0] = uint8_t(half & 0xFFu);
            block[1] = uint8_t(half >> 8);
            for (uint32_t i = 0; i < 32; ++i) {
                // Explicit 0..15 so the nibble is a magnitude: negative codes would put a sign bit
                // into code bit 3 and the sign into the neighbouring nibble.
                const int32_t code = ((rng.code() % 16) + 16) % 16;
                if (i < 16) {
                    block[2 + i] = uint8_t(code);
                } else {
                    block[2 + i - 16] |= uint8_t(code << 4);
                }
                fixture.weights[std::size_t(r) * cols + std::size_t(b) * 32 + i] = scale * float(code - 8);
            }
        }
    }
    fixture.blocks.assign(std::size_t(rows) * per_row * 20, 0);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < per_row; ++b) {
            const uint8_t* src = file.data() + (std::size_t(r) * per_row + b) * 18;
            uint8_t* dst = fixture.blocks.data() + (std::size_t(r) * per_row + b) * 20;
            std::memcpy(dst, src, 2);          // fp16 d
            std::memset(dst + 2, 0, 2);        // fp16 m: format 0 does not read it
            std::memcpy(dst + 4, src + 2, 16); // 16 code bytes
        }
    return fixture;
}

// Bitwise identity of two f32 buffers by their 4-byte words. std::memcmp on float* is
// bugprone-suspicious-memory-comparison (float has no unique object representation) and so is
// float ==; every dispatch writes complete values, so the words are the right comparison.
template <typename T> bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    static_assert(sizeof(T) == sizeof(uint32_t), "word comparison needs 32-bit elements");
    return a.size() == b.size() && std::memcmp(static_cast<const void*>(a.data()), static_cast<const void*>(b.data()),
                                               a.size() * sizeof(T)) == 0;
}

// Median of three timed repeats: a lavapipe or RADV one-off stall does not decide the number.
template <typename Fn> double timed_ms(Fn&& fn) {
    double samples[3];
    for (double& sample : samples) {
        const auto begin = std::chrono::steady_clock::now();
        fn();
        const auto end = std::chrono::steady_clock::now();
        sample = std::chrono::duration<double, std::milli>(end - begin).count();
    }
    std::sort(std::begin(samples), std::end(samples));
    return samples[1];
}

struct Ctx {
    Backend& backend;
    std::string& error;
    Mismatch mismatch;
    bool mismatch_set = false;
};

// Each oracle: dispatch, compare with ir/cpu.cpp, then dispatch the same buffers again and require
// identical bytes -- a backend that answered without running a shader shows up here.
//
// Launch latency, not throughput: these fixtures are a few KB, so the median dispatch time measures
// how expensive one command-buffer submit is on this device and driver. That is all a bench of this
// backend can mean before a persistent/pipelined executor exists (C309-4+).
bool oracle_f32_gemv(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 24, kCols = 64;
    Rng rng{12345u};
    std::vector<float> w(std::size_t(kRows) * kCols), x(kCols);
    for (auto& v : w)
        v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : x)
        v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> y(kRows), again(kRows);
    out.ms = timed_ms([&] {
        if (!c.backend.gemv_f32(w.data(), x.data(), y.data(), kRows, kCols))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.gemv_f32(w.data(), x.data(), again.data(), kRows, kCols)) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "gemv_f32 is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_linear(w, kRows, kCols, x), 1e-5, 1e-6, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = kRows;
    return true;
}

bool oracle_q8_gemv(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 16, kCols = 64;
    Rng rng{777u};
    const Q8Fixture f = make_q8(kRows, kCols, rng);
    std::vector<float> x(kCols);
    for (auto& v : x)
        v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> y(kRows), again(kRows);
    out.ms = timed_ms([&] {
        if (!c.backend.gemv_q8_0(f.blocks.data(), x.data(), y.data(), kRows, kCols))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.gemv_q8_0(f.blocks.data(), x.data(), again.data(), kRows, kCols)) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "gemv_q8_0 is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_linear(f.weights, kRows, kCols, x), 1e-5, 1e-6, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = kRows;
    return true;
}

bool oracle_q4_gemv(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 16, kCols = 64, kFormatQ4_0 = 0;
    Rng rng{424242u};
    const Q4Fixture f = make_q4(kRows, kCols, rng);
    std::vector<float> x(kCols);
    for (auto& v : x)
        v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> y(kRows), again(kRows);
    out.ms = timed_ms([&] {
        if (!c.backend.gemv_q4(f.blocks, x.data(), y.data(), kRows, kCols, kFormatQ4_0))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.gemv_q4(f.blocks, x.data(), again.data(), kRows, kCols, kFormatQ4_0)) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "gemv_q4 is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_linear(f.weights, kRows, kCols, x), 1e-5, 1e-6, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = kRows;
    return true;
}

bool oracle_rmsnorm(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 4, kCols = 64;
    constexpr float kEps = 1e-6f;
    Rng rng{9001u};
    std::vector<float> x(std::size_t(kRows) * kCols), w(kCols);
    for (auto& v : x)
        v = rng.uniform(-2.0f, 2.0f);
    for (auto& v : w)
        v = rng.uniform(0.5f, 1.5f);
    std::vector<float> y(x.size()), again(x.size());
    out.ms = timed_ms([&] {
        if (!c.backend.rmsnorm_f32(x.data(), w.data(), y.data(), kRows, kCols, kEps))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.rmsnorm_f32(x.data(), w.data(), again.data(), kRows, kCols, kEps)) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "rmsnorm_f32 is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_rmsnorm(x, w, kRows, kCols, kEps), 1e-5, 1e-6, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = y.size();
    return true;
}

bool oracle_swiglu(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 4, kCols = 64;
    Rng rng{31337u};
    std::vector<float> gate(std::size_t(kRows) * kCols), up(gate.size());
    for (auto& v : gate)
        v = rng.uniform(-4.0f, 4.0f);
    for (auto& v : up)
        v = rng.uniform(-1.0f, 1.0f);
    std::vector<float> y(gate.size()), again(gate.size());
    out.ms = timed_ms([&] {
        if (!c.backend.swiglu(gate.data(), up.data(), y.data(), uint32_t(gate.size())))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.swiglu(gate.data(), up.data(), again.data(), uint32_t(gate.size()))) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "swiglu is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_swiglu(gate, up, kRows, kCols), 1e-6, 1e-6, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = y.size();
    return true;
}

bool oracle_softmax(Ctx& c, Tested& out) {
    constexpr uint32_t kRows = 4, kCols = 64;
    Rng rng{2718u};
    std::vector<float> x(std::size_t(kRows) * kCols);
    for (auto& v : x)
        v = rng.uniform(-8.0f, 8.0f);
    std::vector<float> y(x.size()), again(x.size());
    out.ms = timed_ms([&] {
        if (!c.backend.softmax_f32(x.data(), y.data(), kRows, kCols))
            throw std::runtime_error("dispatch failed: " + c.backend.error());
    });
    if (!c.backend.softmax_f32(x.data(), again.data(), kRows, kCols)) {
        c.error = c.backend.error();
        return false;
    }
    if (!same_bytes(y, again)) {
        c.error = "softmax_f32 is not deterministic over identical inputs";
        return false;
    }
    Mismatch m;
    if (!compare(y, cpu_softmax(x, kRows, kCols), 1e-5, 1e-7, m)) {
        c.mismatch = m;
        c.mismatch_set = true;
        return false;
    }
    out.elements = y.size();
    return true;
}

} // namespace

namespace vegajet::vkcli {

const char* kernel_flag(Tested::Kernel k) {
    switch (k) {
    case Tested::Kernel::GemvF32:
        return "gemv_f32";
    case Tested::Kernel::GemvQ8:
        return "gemv_q8_0";
    case Tested::Kernel::GemvQ4:
        return "gemv_q4";
    case Tested::Kernel::RmsNorm:
        return "rmsnorm";
    case Tested::Kernel::SwiGlu:
        return "swiglu";
    case Tested::Kernel::Softmax:
        return "softmax";
    case Tested::Kernel::Rope:
    case Tested::Kernel::Attention:
    case Tested::Kernel::KvAppend:
    case Tested::Kernel::Embed:
    case Tested::Kernel::Elementwise:
    case Tested::Kernel::Count:
    case Tested::Kernel::All:
        break;
    }
    return "?";
}

const std::vector<Tested::Kernel>& supported() {
    static const std::vector<Tested::Kernel> kEntries = {
        Tested::Kernel::GemvF32, Tested::Kernel::GemvQ8, Tested::Kernel::GemvQ4,
        Tested::Kernel::RmsNorm, Tested::Kernel::SwiGlu, Tested::Kernel::Softmax,
    };
    return kEntries;
}

std::string supported_list() {
    std::string out;
    for (const auto k : supported()) {
        if (!out.empty()) out += "|";
        out += kernel_flag(k);
    }
    return out;
}

std::optional<Tested::Kernel> parse_kernel(const std::string& flag) {
    for (const auto k : supported()) {
        if (flag == kernel_flag(k)) return k;
    }
    return std::nullopt;
}

std::string describe(const Tested& t) {
    char line[256];
    std::snprintf(line, sizeof line, "%s: %s, %zu elements, %zu dispatches, %.3f ms/dispatch (median of 3)",
                  kernel_flag(t.kernel), t.context.c_str(), t.elements, t.runs, t.ms);
    return line;
}

Run run(const Options& opt) {
    Run result;
    if (opt.kernel == Tested::Kernel::Count || opt.kernel == Tested::Kernel::All ||
        !parse_kernel(kernel_flag(opt.kernel))) {
        result.init_error = std::string("op is not a wired Vulkan register (expected ") + supported_list() + ")";
        result.detail = result.init_error;
        return result;
    }
    Backend backend;
    if (!backend.init()) {
        result.skipped = backend.skippable();
        result.init_error = backend.error();
        result.detail = result.init_error;
        return result;
    }
    result.device = backend.caps().device_name;
    Ctx ctx{backend, result.detail, {}, false};
    Tested tested;
    tested.kernel = opt.kernel;
    tested.context = "VJ-309 correctness fixture";
    tested.runs = opt.repeat;
    bool ok = false;
    switch (opt.kernel) {
    // The registers are the RAM-backed GEMV band (a dense decoder projection): one 64-wide row.
    case Tested::Kernel::GemvF32:
        ok = oracle_f32_gemv(ctx, tested);
        break;
    case Tested::Kernel::GemvQ8:
        ok = oracle_q8_gemv(ctx, tested);
        break;
    case Tested::Kernel::GemvQ4:
        ok = oracle_q4_gemv(ctx, tested);
        break;
    // Norm/activation/softmax stay inside one workgroup's LDS budget at 64 lanes.
    case Tested::Kernel::RmsNorm:
        ok = oracle_rmsnorm(ctx, tested);
        break;
    case Tested::Kernel::SwiGlu:
        ok = oracle_swiglu(ctx, tested);
        break;
    case Tested::Kernel::Softmax:
        ok = oracle_softmax(ctx, tested);
        break;
    default:
        break;
    }
    if (ok) {
        result.ok = true;
        result.results.push_back(tested);
        return result;
    }
    std::string line = std::string(kernel_flag(opt.kernel)) + ": " +
                       (result.detail.empty() ? std::string("dispatch failed") : result.detail);
    if (ctx.mismatch_set) {
        char buffer[192];
        std::snprintf(buffer, sizeof buffer, " vs ir/cpu.cpp: element %zu actual=%.9g expected=%.9g |diff|=%.3g > %.3g",
                      ctx.mismatch.index, ctx.mismatch.actual, ctx.mismatch.expected,
                      std::abs(ctx.mismatch.actual - ctx.mismatch.expected), ctx.mismatch.tolerance);
        line += buffer;
    }
    result.detail = line;
    return result;
}

Run run_all(const Options& opt) {
    Run all;
    Options one = opt;
    for (const auto k : supported()) {
        one.kernel = k;
        const Run part = run(one);
        // The first register that cannot run decides: a skip is a skip, a mismatch is a failure
        // whose message already names the register and the element.
        if (part.skipped || !part.ok) {
            Run failure = part;
            failure.results = std::move(all.results);
            return failure;
        }
        if (all.device.empty()) all.device = part.device;
        for (const auto& t : part.results)
            all.results.push_back(t);
    }
    all.ok = true;
    return all;
}

int cli(const Options& opt, const std::string& mode) {
    if (opt.kernel != Tested::Kernel::All) {
        const Run result = run(opt);
        if (result.skipped) {
            std::printf("%s: SKIP: %s\n", mode.c_str(), result.init_error.c_str());
            return 77;
        }
        if (!result.ok) {
            std::printf("%s: FAIL: %s\n", mode.c_str(), result.detail.c_str());
            return 1;
        }
        std::printf("device (Vulkan): %s\n", result.device.c_str());
        std::printf("  %s\n", describe(result.results.front()).c_str());
        std::printf("%s: ok: %s matches ir/cpu.cpp and repeats bitwise on the same buffers\n", mode.c_str(),
                    kernel_flag(opt.kernel));
        return 0;
    }
    const Run all = run_all(opt);
    if (all.skipped) {
        std::printf("%s: SKIP: %s\n", mode.c_str(), all.init_error.c_str());
        return 77;
    }
    if (!all.device.empty()) std::printf("device (Vulkan): %s\n", all.device.c_str());
    for (const auto& t : all.results)
        std::printf("  %s\n", describe(t).c_str());
    if (!all.ok) {
        std::printf("%s: FAIL: %s\n", mode.c_str(), all.detail.c_str());
        return 1;
    }
    std::printf("%s: ok: %zu Vulkan registers match ir/cpu.cpp and repeat bitwise on the same buffers\n", mode.c_str(),
                all.results.size());
    return 0;
}

} // namespace vegajet::vkcli

#else // !VEGAJET_VULKAN -- the lane is not built: no loader, no backend, no device.

namespace vegajet::vkcli {

const char* kernel_flag(Tested::Kernel k) {
    switch (k) {
    case Tested::Kernel::GemvF32:
        return "gemv_f32";
    case Tested::Kernel::GemvQ8:
        return "gemv_q8_0";
    case Tested::Kernel::GemvQ4:
        return "gemv_q4";
    case Tested::Kernel::RmsNorm:
        return "rmsnorm";
    case Tested::Kernel::SwiGlu:
        return "swiglu";
    case Tested::Kernel::Softmax:
        return "softmax";
    case Tested::Kernel::Rope:
    case Tested::Kernel::Attention:
    case Tested::Kernel::KvAppend:
    case Tested::Kernel::Embed:
    case Tested::Kernel::Elementwise:
    case Tested::Kernel::Count:
    case Tested::Kernel::All:
        break;
    }
    return "?";
}

const std::vector<Tested::Kernel>& supported() {
    static const std::vector<Tested::Kernel> kEntries = {
        Tested::Kernel::GemvF32, Tested::Kernel::GemvQ8, Tested::Kernel::GemvQ4,
        Tested::Kernel::RmsNorm, Tested::Kernel::SwiGlu, Tested::Kernel::Softmax,
    };
    return kEntries;
}

std::string supported_list() {
    std::string out;
    for (const auto k : supported()) {
        if (!out.empty()) out += "|";
        out += kernel_flag(k);
    }
    return out;
}

std::optional<Tested::Kernel> parse_kernel(const std::string& flag) {
    for (const auto k : supported()) {
        if (flag == kernel_flag(k)) return k;
    }
    return std::nullopt;
}

std::string describe(const Tested& t) {
    char line[256];
    std::snprintf(line, sizeof line, "%s: %s, %zu elements, %zu dispatches, not run (VJ-309 not built)",
                  kernel_flag(t.kernel), t.context.c_str(), t.elements, t.runs);
    return line;
}

Run run(const Options& opt) {
    Run result;
    result.skipped = true;
    result.init_error = "Vulkan backend not built (VJ-309): configure with -DVEGAJET_VULKAN=ON to run " +
                        std::string(kernel_flag(opt.kernel)) + "; registers: " + supported_list();
    result.detail = result.init_error;
    return result;
}

Run run_all(const Options& opt) {
    return run(opt);
}

int cli(const Options& opt, const std::string& mode) {
    std::printf("%s: SKIP: %s\n", mode.c_str(), run(opt).init_error.c_str());
    return 77;
}

} // namespace vegajet::vkcli

#endif // VEGAJET_VULKAN