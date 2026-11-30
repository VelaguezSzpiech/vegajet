// SPDX-License-Identifier: AGPL-3.0-only
// VJ-309 oracle: every Vulkan kernel against the ir/cpu.cpp interpreter.
//
// Runs on any Vulkan device (CI uses Mesa's lavapipe) and skips with exit code 77 -- CTest
// SKIP_RETURN_CODE -- when the machine has no loader/ICD/device or the build embedded no SPIR-V.
#include "backends/vulkan/vk_backend.hpp"
#include "ir/cpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace universal;

namespace {
constexpr int kSkipExit = 77;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

void require(bool ok, const std::string& what) {
    if (!ok) fail(what);
}

void near(float actual, float expected, double relative, double absolute, const std::string& what, size_t index) {
    const double difference = std::abs(double(actual) - double(expected));
    if (!(difference <= absolute + relative * std::abs(double(expected)))) {
        char message[512];
        std::snprintf(message, sizeof message, "%s: element %zu actual=%.9g expected=%.9g |diff|=%.3g",
                      what.c_str(), index, double(actual), double(expected), difference);
        fail(message);
    }
}

void near_all(const std::vector<float>& actual, const std::vector<float>& expected, double relative,
              double absolute, const std::string& what) {
    require(actual.size() == expected.size(), what + ": size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) near(actual[i], expected[i], relative, absolute, what, i);
}

// Deterministic fixtures: same bytes on every machine, so a lavapipe failure is reproducible.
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

// fp16 encoding of exact powers of two, so the fixture never depends on host float16 support.
// Normal range covers 2^-14..2^15; below that the block scale is a subnormal (exercises the
// shader's normalisation branch).
uint16_t half_pow2(int exponent) {
    if (exponent >= -14) return uint16_t((exponent + 15) << 10);
    return uint16_t(1u << (exponent + 24));
}

// Independent decode through ldexp: deliberately not the bit twiddling the shader uses.
float half_to_float_reference(uint16_t bits) {
    const int sign = (bits >> 15) & 1;
    const int exponent = (bits >> 10) & 0x1F;
    const int mantissa = bits & 0x3FF;
    const double magnitude = exponent == 0 ? std::ldexp(double(mantissa), -24)
                                           : std::ldexp(1.0 + mantissa / 1024.0, exponent - 15);
    return float(sign ? -magnitude : magnitude);
}

struct Q8Fixture {
    std::vector<uint8_t> blocks; // rows * (cols/32) * 34
    std::vector<float> weights;  // dequantized row-major f32
};

Q8Fixture make_q8(uint32_t rows, uint32_t cols, Rng& rng) {
    require(cols % 32 == 0, "q8 fixture width must be a multiple of 32");
    const uint32_t per_row = cols / 32;
    Q8Fixture fixture;
    fixture.blocks.resize(size_t(rows) * per_row * 34);
    fixture.weights.resize(size_t(rows) * cols);
    const int exponents[3] = {-6, -7, -20};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < per_row; ++b) {
            uint16_t half = half_pow2(exponents[(r + b) % 3]);
            if ((r + b) % 2) half |= 0x8000; // alternating negative block scale
            const float scale = half_to_float_reference(half);
            uint8_t* block = fixture.blocks.data() + (size_t(r) * per_row + b) * 34;
            block[0] = uint8_t(half & 0xFFu);
            block[1] = uint8_t(half >> 8);
            for (uint32_t i = 0; i < 32; ++i) {
                const int32_t code = rng.code();
                block[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(code));
                fixture.weights[size_t(r) * cols + b * 32 + i] = scale * float(code);
            }
        }
    }
    return fixture;
}

std::vector<float> cpu_linear(const std::vector<float>& weights, Dims weight_shape, const std::vector<float>& x) {
    GraphBuilder builder;
    auto xv = builder.value("x", DType::F32, {1, weight_shape[1]}, Storage::Input);
    auto wv = builder.weight("w", weight_shape);
    auto yv = builder.value("y", DType::F32, {1, weight_shape[0]});
    builder.node(OpKind::Linear, {xv, wv}, {yv});
    auto graph = builder.finish({yv});
    CpuBindings bindings;
    CpuState state;
    bindings[xv] = CpuTensor::floats({1, weight_shape[1]}, x);
    bindings[wv] = CpuTensor::floats(weight_shape, weights);
    return interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& x, const std::vector<float>& weight, Dims shape, float epsilon) {
    GraphBuilder builder;
    auto xv = builder.value("x", DType::F32, shape, Storage::Input);
    auto wv = builder.weight("w", Dims{shape.back()});
    auto yv = builder.value("y", DType::F32, shape);
    builder.node(OpKind::RMSNorm, {xv, wv}, {yv}, NormAttrs{epsilon});
    auto graph = builder.finish({yv});
    CpuBindings bindings;
    CpuState state;
    bindings[xv] = CpuTensor::floats(shape, x);
    bindings[wv] = CpuTensor::floats(Dims{shape.back()}, weight);
    return interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_swiglu(const std::vector<float>& gate, const std::vector<float>& up, Dims shape) {
    GraphBuilder builder;
    auto gv = builder.value("gate", DType::F32, shape, Storage::Input);
    auto uv = builder.value("up", DType::F32, shape, Storage::Input);
    auto yv = builder.value("y", DType::F32, shape);
    builder.node(OpKind::ActMul, {gv, uv}, {yv}, ActivationAttrs{Activation::SwiGLU});
    auto graph = builder.finish({yv});
    CpuBindings bindings;
    CpuState state;
    bindings[gv] = CpuTensor::floats(shape, gate);
    bindings[uv] = CpuTensor::floats(shape, up);
    return interpret(graph, bindings, state).at(yv).f32;
}

std::vector<float> cpu_softmax(const std::vector<float>& x, Dims shape) {
    GraphBuilder builder;
    auto xv = builder.value("x", DType::F32, shape, Storage::Input);
    auto yv = builder.value("y", DType::F32, shape);
    builder.node(OpKind::Softmax, {xv}, {yv});
    auto graph = builder.finish({yv});
    CpuBindings bindings;
    CpuState state;
    bindings[xv] = CpuTensor::floats(shape, x);
    return interpret(graph, bindings, state).at(yv).f32;
}

void test_caps(vj::vk::Backend& backend) {
    const auto& caps = backend.caps();
    require(!caps.device_name.empty(), "device name is empty");
    require(caps.max_push_constants >= 20, "device push constant range is below the 20 B parameter block");
    require(caps.max_storage_range >= 1u << 20, "device storage buffer range is implausibly small");
    std::printf("vk device: %s (api %u.%u.%u, driver %u, vendor 0x%04x, device 0x%04x)\n", caps.device_name.c_str(),
                (caps.api_version >> 22) & 0x7Fu, (caps.api_version >> 12) & 0x3FFu, caps.api_version & 0xFFFu,
                caps.driver_version, caps.vendor_id, caps.device_id);
    std::printf("vk caps: max_push_constants=%u max_storage_range=%llu wave64_only=%d coopmat=%d\n",
                caps.max_push_constants, static_cast<unsigned long long>(caps.max_storage_range),
                int(caps.wave64_only), int(caps.cooperative_matrix));
}

void test_gemv_f32(vj::vk::Backend& backend) {
    const uint32_t rows = 17, cols = 96; // rows % 64 != 0: partial last workgroup
    Rng rng{0x5EED0001u};
    std::vector<float> weights(size_t(rows) * cols), x(cols), y(rows, 0.0f);
    for (auto& value : weights) value = rng.uniform(-1.0f, 1.0f);
    for (auto& value : x) value = rng.uniform(-1.0f, 1.0f);
    const auto expected = cpu_linear(weights, Dims{rows, cols}, x);
    require(backend.gemv_f32(weights.data(), x.data(), y.data(), rows, cols), "gemv_f32 dispatch failed: " + backend.error());
    near_all(y, expected, 1e-5, 1e-6, "gemv_f32 vs ir/cpu.cpp Linear");

    // Same inputs twice must give bit-identical results (no uninitialised accumulator lanes).
    std::vector<float> again(rows, 0.0f);
    require(backend.gemv_f32(weights.data(), x.data(), again.data(), rows, cols), "gemv_f32 second dispatch failed");
    require(std::memcmp(y.data(), again.data(), sizeof(float) * rows) == 0, "gemv_f32 is not deterministic");

    // Non-multiple-of-64 width exercises the reduction/tail handling.
    const uint32_t tail_cols = 37;
    std::vector<float> tail_w(size_t(3) * tail_cols), tail_x(tail_cols), tail_y(3, 0.0f);
    for (auto& value : tail_w) value = rng.uniform(-1.0f, 1.0f);
    for (auto& value : tail_x) value = rng.uniform(-1.0f, 1.0f);
    const auto tail_expected = cpu_linear(tail_w, Dims{3, tail_cols}, tail_x);
    require(backend.gemv_f32(tail_w.data(), tail_x.data(), tail_y.data(), 3, tail_cols), "gemv_f32 tail dispatch failed");
    near_all(tail_y, tail_expected, 1e-5, 1e-6, "gemv_f32 tail vs ir/cpu.cpp Linear");
}

void test_gemv_q8_0(vj::vk::Backend& backend) {
    const uint32_t rows = 17, cols = 96; // three Q8_0 blocks per row
    Rng rng{0x5EED0002u};
    const auto fixture = make_q8(rows, cols, rng);
    std::vector<float> x(cols), y(rows, 0.0f);
    for (auto& value : x) value = rng.uniform(-1.0f, 1.0f);
    // The reference is the same interpreter path on the dequantized weights, so the only
    // difference under test is the shader's block decode and accumulation.
    const auto expected = cpu_linear(fixture.weights, Dims{rows, cols}, x);
    require(backend.gemv_q8_0(fixture.blocks.data(), x.data(), y.data(), rows, cols),
            "gemv_q8_0 dispatch failed: " + backend.error());
    near_all(y, expected, 1e-4, 1e-5, "gemv_q8_0 vs ir/cpu.cpp Linear(dequantized)");

    std::vector<float> rejected(rows, 0.0f);
    require(!backend.gemv_q8_0(fixture.blocks.data(), x.data(), rejected.data(), rows, 40),
            "gemv_q8_0 accepted a width that is not a whole number of 32-element blocks");
}

void test_rmsnorm(vj::vk::Backend& backend) {
    const uint32_t tokens = 3, width = 80;
    const float epsilon = 1e-6f;
    Rng rng{0x5EED0003u};
    std::vector<float> x(size_t(tokens) * width), weight(width), y(size_t(tokens) * width, 0.0f);
    for (auto& value : x) value = rng.uniform(-2.0f, 2.0f);
    for (auto& value : weight) value = rng.uniform(0.5f, 1.5f);
    const auto expected = cpu_rmsnorm(x, weight, Dims{tokens, width}, epsilon);
    require(backend.rmsnorm_f32(x.data(), weight.data(), y.data(), tokens, width, epsilon),
            "rmsnorm_f32 dispatch failed: " + backend.error());
    near_all(y, expected, 1e-5, 1e-6, "rmsnorm_f32 vs ir/cpu.cpp RMSNorm");
}

void test_swiglu(vj::vk::Backend& backend) {
    const Dims shape{25, 8};
    const uint32_t count = 200;
    Rng rng{0x5EED0004u};
    std::vector<float> gate(count), up(count), y(count, 0.0f);
    for (auto& value : gate) value = rng.uniform(-6.0f, 6.0f);
    for (auto& value : up) value = rng.uniform(-3.0f, 3.0f);
    const auto expected = cpu_swiglu(gate, up, shape);
    require(backend.swiglu(gate.data(), up.data(), y.data(), count), "swiglu dispatch failed: " + backend.error());
    near_all(y, expected, 1e-6, 1e-6, "swiglu vs ir/cpu.cpp ActMul(SwiGLU)");
}

void test_softmax(vj::vk::Backend& backend) {
    const uint32_t rows = 4, width = 37; // width % 64 != 0
    Rng rng{0x5EED0005u};
    std::vector<float> x(size_t(rows) * width), y(size_t(rows) * width, 0.0f);
    for (auto& value : x) value = rng.uniform(-8.0f, 8.0f);
    const auto expected = cpu_softmax(x, Dims{rows, width});
    require(backend.softmax_f32(x.data(), y.data(), rows, width), "softmax dispatch failed: " + backend.error());
    near_all(y, expected, 1e-5, 1e-7, "softmax vs ir/cpu.cpp Softmax");
    for (uint32_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (uint32_t c = 0; c < width; ++c) sum += y[r * width + c];
        near(sum, 1.0f, 1e-5, 1e-6, "softmax row sum", r);
    }
}
} // namespace

int main() {
    vj::vk::Backend backend;
    if (!backend.init()) {
        if (backend.skippable()) {
            std::printf("SKIP test_vk_ops: %s\n", backend.error().c_str());
            return kSkipExit;
        }
        std::printf("FAIL test_vk_ops: %s\n", backend.error().c_str());
        return 1;
    }
    std::printf("vk shaders: embedded=1 tool=%s\n", vj::vk::shader_tool());
    try {
        test_caps(backend);
        test_gemv_f32(backend);
        test_gemv_q8_0(backend);
        test_rmsnorm(backend);
        test_swiglu(backend);
        test_softmax(backend);
    } catch (const std::exception& error) {
        std::printf("FAIL test_vk_ops: %s\n", error.what());
        return 1;
    }
    backend.shutdown();
    std::printf("ok: 5 kernels match ir/cpu.cpp\n");
    return 0;
}
